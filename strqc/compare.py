from __future__ import annotations

from typing import Literal

import numpy as np
import pandas as pd

from strqc.utils import (
    collect_alleles,
    compute_tanabe_scores,
    count_common_markers,
    count_shared_alleles,
)


def compare(
    df: pd.DataFrame,
    id_col_name: str,
    locus_col_names: list[str],
    output: Literal["df", "array"],
) -> pd.DataFrame | np.array:
    alleles = collect_alleles(df, id_col_name, locus_col_names)

    shared_alleles = count_shared_alleles(alleles)

    common_markers = count_common_markers(alleles)

    tanabe_scores = compute_tanabe_scores(shared_alleles, common_markers)

    if output == "array":
        raise NotImplementedError

    tanabe_scores = tanabe_scores.rename(
        columns={"id1": f"{id_col_name}1", "id2": f"{id_col_name}1"}
    )

    return tanabe_scores
