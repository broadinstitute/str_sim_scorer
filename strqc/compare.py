from __future__ import annotations

from typing import Literal

import numpy as np
import pandas as pd

from strqc.utils import (
    collect_alleles,
    compute_tanabe_scores,
    count_common_markers,
    count_shared_alleles,
    reflect_tanabe_scores,
    scores_df_to_np,
)


def compare(
    df: pd.DataFrame,
    id_col_name: str,
    locus_col_names: list[str],
    output: Literal["df", "symmetric_df", "array"],
) -> pd.DataFrame | (np.array, list[str]):
    """
    Given a data frame containing STR profile data and column name information, compute
    the Tanabe score ("non-empty markers" mode) for all pairs of records.

    :param df: a data frame of STR profile data
    :param id_col_name: the name of the column containing a sample/profile/patient ID
    :param locus_col_names: the names of columns containing STR loci
    :param output: the output format requested (data frame, symmetric data frame, array)
    :return: a data frame of Tanabe scores, or an array of Tanabe scores along with its
    row/column names
    """

    alleles = collect_alleles(df, id_col_name, locus_col_names)
    shared_alleles = count_shared_alleles(alleles)
    common_markers = count_common_markers(alleles)
    tanabe_scores = compute_tanabe_scores(shared_alleles, common_markers)

    if output != "df":
        tanabe_scores = reflect_tanabe_scores(tanabe_scores)

    if output == "array":
        return scores_df_to_np(tanabe_scores)

    # use original id col name format and reorder colums
    tanabe_scores = tanabe_scores.rename(
        columns={"id1": f"{id_col_name}1", "id2": f"{id_col_name}2"}
    )[
        [
            f"{id_col_name}1",
            f"{id_col_name}2",
            "n_shared_alleles",
            "n_common_markers",
            "tanabe",
        ]
    ]

    return tanabe_scores
