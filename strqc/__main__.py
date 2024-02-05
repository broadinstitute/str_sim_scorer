from strqc.utils import (
    collect_alleles,
    compute_tanabe_scores,
    construct_validation_df,
    count_common_markers,
    count_shared_alleles,
    get_str_profile_table,
)

if __name__ == "__main__":
    str_profile = get_str_profile_table()

    alleles = collect_alleles(str_profile)

    shared_alleles = count_shared_alleles(alleles)

    common_markers = count_common_markers(alleles)

    tanabe_scores = compute_tanabe_scores(shared_alleles, common_markers)

    vdf = construct_validation_df(str_profile, tanabe_scores)
