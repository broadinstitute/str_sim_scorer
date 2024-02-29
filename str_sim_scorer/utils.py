from __future__ import annotations

from typing import Tuple

import numpy as np
import pandas as pd
from scipy import sparse


def collect_alleles(
    df: pd.DataFrame, id_col_name: str, locus_col_names: list[str]
) -> pd.DataFrame:
    """
    Given a data frame and the column names containing ID and STR loci, return a long
    data frame of unique alleles at observed loci for every ID.

    :param df: a data frame of STR profile data
    :param id_col_name: the name of the column containing an ID
    :param locus_col_names: the names of columns containing STR loci
    :return: a data frame of unique (ID, locus, allele) records
    """

    # get all alleles as a long data frame (one allele per profile-locus)
    alleles = df.melt(
        id_vars=[id_col_name],
        value_vars=locus_col_names,
        var_name="locus",
        value_name="allele",
    ).dropna()

    alleles = alleles.rename(columns={id_col_name: "id"})

    alleles = alleles.set_index(["id", "locus"])

    # make data frame of unique (ID, locus, allele) records
    alleles = (
        alleles["allele"]
        .str.extractall(r"(?P<allele>\d+(?:\.\d)?)")
        .reset_index()
        .drop(columns="match")
        .drop_duplicates()
        .sort_values(["id", "locus", "allele"])
        .reset_index(drop=True)
    )

    # keep using categories since this data frame and its derivations might be large
    alleles[["id", "locus", "allele"]] = alleles[["id", "locus", "allele"]].astype(
        "category"
    )

    return alleles


def count_shared_alleles(alleles: pd.DataFrame) -> pd.DataFrame:
    """
    For all pairs of IDs in the `alleles` data frame, count the number of shared alleles
    at common loci.

    :param alleles: a data frame of unique (ID, locus, allele) records
    :return: a data frame counting the number of shared alleles at loci common to pairs
    of IDs
    """

    # pivot alleles table to indicate the presence of a locus+allele (the rows) in each
    # profile (the columns)
    alleles_loci = alleles.copy()
    alleles_loci["present"] = 1
    alleles_loci = alleles_loci.pivot(
        values="present", index=["locus", "allele"], columns="id"
    )
    alleles_loci = alleles_loci.fillna(0).astype("int")

    # save col names for later
    ids = alleles_loci.columns.tolist()

    # convert to sparse matrix (locus-allele by ID)
    m = sparse.bsr_array(alleles_loci)

    # get symmetric matrix (ID by ID) of pairwise locus-allele intersection set sizes
    x = m.transpose().dot(m)

    # we only need one of the triangulars to get every pair
    x = sparse.triu(x, k=1)

    # use dictionary-of-keys representation of matrix
    x = x.todok()

    # convert matrix to long df (rc = row-col index of cell in matrix, n = cell's value)
    x_df = pd.DataFrame(x.items(), columns=["rc", "n_shared_alleles"])
    x_df.set_index("rc", inplace=True)  # start with unique rc value for index
    x_df.index = pd.MultiIndex.from_tuples(x_df.index, names=("r", "c"))  # split index

    # replace r-c values with actual IDs, use this single-column df of IDs
    ids_df = pd.DataFrame(
        {"id": pd.Categorical(ids, categories=alleles["id"].cat.categories)}
    )

    # join based on first ID
    ids_df.index.name = "r"
    x_df = x_df.join(ids_df, on="r")

    # join based on second ID
    ids_df.index.name = "c"
    # because we used the upper triangular, id1 < id2
    x_df = x_df.join(ids_df, on="c", lsuffix="1", rsuffix="2")

    # no longer need r, c indexes
    shared_alleles = x_df.reset_index(drop=True)

    return shared_alleles


def count_common_markers(alleles: pd.DataFrame) -> pd.DataFrame:
    """
    For all pairs of IDs in the `alleles` data frame, sum the number of alleles observed
    in both records, excluding loci that are observed in only one of them.

    :param alleles: a data frame of unique (ID, locus, allele) records
    :return: a data frame counting the number of alleles at loci common to pairs of IDs
    """

    # count the number of alleles per locus for each profile
    alleles_per_locus = (
        alleles[["id", "locus"]]
        .value_counts()
        .to_frame(name="n_alleles")
        .reset_index()
        .pivot(values="n_alleles", index="id", columns="locus")
    )
    alleles_per_locus = alleles_per_locus.fillna(0).astype("int")

    # save the row names for later
    ids = alleles_per_locus.index.tolist()

    # Minkowski addition gives us the pairwise sums of the rows
    m = np.array(alleles_per_locus)
    x = (m[:, None] + m).reshape(-1, m.shape[1])

    # construct another matrix of the same shape, but this time use 0/1 to indicate
    # which markers are present in both profiles for each pair
    m[m > 0] = 1
    xz = (m[:, None] * m).reshape(-1, m.shape[1])

    # sum the number of alleles in each pair, but only at markers where both profiles
    # had allele data
    nz_pair_combs = x * xz  # element-wise
    nz_pair_sums = np.sum(nz_pair_combs, axis=1)

    # collect the pairs of IDs for the `nz_pair_sums` array using the same
    # method to ensure the labels match the data
    ids_arr = np.array(ids, dtype=np.object_)
    id_pairs = (ids_arr[:, None] + "|" + ids_arr).reshape(-1)

    # convert to a long data frame and extract the two IDs
    common_markers = pd.DataFrame(nz_pair_sums, columns=["n_common_markers"])
    common_markers["ids"] = id_pairs
    common_markers[["id1", "id2"]] = common_markers["ids"].str.split("|", expand=True)
    common_markers = common_markers.drop(columns=["ids"])

    # we only need pairs where id1 < id2 (like in `count_shared_alleles`)
    common_markers = common_markers.loc[
        common_markers["id1"].lt(common_markers["id2"])
    ].reset_index(drop=True)

    common_markers[["id1", "id2"]] = common_markers[["id1", "id2"]].astype(
        pd.CategoricalDtype(categories=alleles["id"].cat.categories)
    )

    return common_markers


def compute_tanabe_scores(
    shared_alleles: pd.DataFrame, common_markers: pd.DataFrame
) -> pd.DataFrame:
    """
    Compute the Tanabe score for pairs of IDs, given previously-calculated counts of
    shared alleles and common markers.

    :param shared_alleles: a data frame counting the number of shared alleles at loci
    common to pairs of IDs
    :param common_markers: a data frame counting the number of alleles at loci common to
    pairs of IDs
    :return: a data frame with Tanabe scores for pairs of IDs
    """

    # use common_markers as a base data frame, join the shared alleles (when available)
    tanabe_scores = common_markers.merge(shared_alleles, how="left", on=["id1", "id2"])

    # if `n` is NA in row id1-id2, then we know we have that data elsewhere as id2-id1
    tanabe_scores = tanabe_scores.dropna(subset="n_shared_alleles")

    tanabe_scores["n_shared_alleles"] = tanabe_scores["n_shared_alleles"].astype("int")
    tanabe_scores["tanabe"] = (
        2 * tanabe_scores["n_shared_alleles"] / tanabe_scores["n_common_markers"]
    )

    return tanabe_scores


def reflect_tanabe_scores(tanabe_scores: pd.DataFrame) -> pd.DataFrame:
    """
    Given a data frame of Tanabe scores for records like (id1, id2, score), append rows
    like (id2, id1, score).

    :param tanabe_scores: a data frame with Tanabe scores for pairs of IDs
    :return: a data frame of Tanabe scores with rows for both (id1, id2) and (id2, id1)
    pairs
    """

    tanabe_scores_reflect = tanabe_scores.copy()
    tanabe_scores_reflect[["id1", "id2"]] = tanabe_scores_reflect[["id2", "id1"]]

    return pd.concat([tanabe_scores, tanabe_scores_reflect], ignore_index=True)


def scores_df_to_np(tanabe_scores: pd.DataFrame) -> Tuple[np.ndarray, list[str]]:
    """
    Convert the symmetric Tanabe scores data frame to a numpy array

    :param tanabe_scores: a data frame of Tanabe scores
    :return: a symmetric numpy array and a list of IDs corresponding to the row and
    column names
    """

    symm_df = tanabe_scores.set_index(["id1", "id2"])["tanabe"].unstack()

    arr = symm_df.values
    arr = np.triu(arr) + np.triu(arr, 1).T
    np.fill_diagonal(arr, 1)

    return arr, symm_df.columns.tolist()
