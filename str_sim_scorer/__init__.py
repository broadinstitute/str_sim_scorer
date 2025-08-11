from __future__ import annotations

from importlib import metadata as importlib_metadata

from .str_profile_comp import StrProfileComp
from .utils import (
    collect_alleles,
    compute_tanabe_scores,
    count_common_loci,
    count_matching_alleles,
    scores_array_to_df,
)


def get_version() -> str:
    try:
        return importlib_metadata.version(__name__)
    except importlib_metadata.PackageNotFoundError:
        return "unknown"


version: str = get_version()

__all__ = [
    "StrProfileComp",
    "collect_alleles",
    "compute_tanabe_scores",
    "count_common_loci",
    "count_matching_alleles",
    "scores_array_to_df",
    "version",
]
