import gumbo_rest_client
import numpy as np
import pandas as pd
from scipy import sparse

LOCUS_NAMES = [
    "csf1po",
    "d13s317",
    "d16s539",
    "d18s51",
    "d21s11",
    "d3s1358",
    "d5s818",
    "d7s820",
    "d8s1179",
    "fga",
    "penta_d",
    "penta_e",
    "th01",
    "tpox",
]


def get_str_profile_table():
    gumbo = gumbo_rest_client.Client(
        authed_session=gumbo_rest_client.create_authorized_session(
            use_default_service_account=False
        ),
        username="dmccabe",
        base_url=gumbo_rest_client.const.staging_url,
    )

    str_profile = gumbo.get("str_profile")
    str_profile = str_profile.replace("NA", pd.NA)

    str_profile["id"] = str_profile["id"].astype("category")

    return str_profile


def collect_alleles(str_profile):
    str_profile.loc[str_profile["source_group"].eq("WGS Inferred"), "d21s11"] = pd.NA

    alleles = str_profile.melt(
        id_vars=["id"], value_vars=LOCUS_NAMES, var_name="locus", value_name="allele"
    )
    alleles = alleles.set_index(["id", "locus"])
    alleles = (
        alleles["allele"]
        .str.split(r"[^\d\.]+", expand=False)
        .explode()
        .reset_index()
        .dropna()
        .drop_duplicates()
    )

    alleles[["locus", "allele"]] = alleles[["locus", "allele"]].astype("category")

    return alleles


def count_shared_alleles(alleles):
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

    # convert to sparse matrix (locus-allele by profile ID)
    m = sparse.bsr_array(alleles_loci)

    # get symmetric matrix (ID by ID) of pairwise locus-allele intersection set sizes
    x = m.transpose().dot(m)

    # we only need one of the triangulars
    x = sparse.tril(x, k=-1)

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

    # join based on first profile ID
    ids_df.index.name = "r"
    x_df = x_df.join(ids_df, on="r")

    # join based on second profile ID
    ids_df.index.name = "c"
    x_df = x_df.join(ids_df, on="c", lsuffix="1", rsuffix="2")

    # no longer need r, c indexes
    shared_alleles = x_df.reset_index(drop=True)

    return shared_alleles


def count_common_markers(alleles):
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

    # collect the pairs of profile IDs for the `nz_pair_sums` array using the same
    # method to ensure the labels match the data
    ids_arr = np.array(ids, dtype=np.object_)
    id_pairs = (ids_arr[:, None] + "|" + ids_arr).reshape(-1)

    # convert to a long data frame and extract the two profile IDs
    common_markers = pd.DataFrame(nz_pair_sums, columns=["n_common_markers"])
    common_markers["ids"] = id_pairs
    common_markers[["id1", "id2"]] = common_markers["ids"].str.split("|", expand=True)
    common_markers = common_markers.drop(columns=["ids"])

    # we don't need pairs representing self-intersections
    common_markers = common_markers.loc[common_markers["id1"].ne(common_markers["id2"])]

    common_markers[["id1", "id2"]] = common_markers[["id1", "id2"]].astype(
        pd.CategoricalDtype(categories=alleles["id"].cat.categories)
    )

    return common_markers


def compute_tanabe_scores(shared_alleles, common_markers):
    # use common_markers as a base data frame (contains all id1-id2 and id2-id1 pairs),
    # then join the shared alleles (no symmetric dups)
    tanabe_scores = common_markers.merge(shared_alleles, how="left", on=["id1", "id2"])

    # if `n` is NA in row id1-id2, then we know we have that data elsewhere as id2-id1
    tanabe_scores = tanabe_scores.dropna(subset="n_shared_alleles")

    tanabe_scores["n_shared_alleles"] = tanabe_scores["n_shared_alleles"].astype("int")
    tanabe_scores["tanabe"] = (
        2 * tanabe_scores["n_shared_alleles"] / tanabe_scores["n_common_markers"]
    )

    return tanabe_scores


def construct_validation_df(str_profile, tanabe_scores):
    str_profile_meta = str_profile[
        [
            "id",
            "is_reference",
            "comments",
            "model_condition_id",
            "mouse",
            "patient_id",
            "source",
            "source_group",
            "pellet_submitted_date",
            "sample_reference",
        ]
    ]

    vdf = tanabe_scores.merge(
        str_profile_meta, how="left", left_on="id1", right_on="id"
    ).drop(columns="id")
    vdf = vdf.merge(
        str_profile_meta, how="left", left_on="id2", right_on="id", suffixes=("1", "2")
    ).drop(columns="id")

    return vdf
