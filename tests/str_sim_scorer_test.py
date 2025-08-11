from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from str_sim_scorer.str_sim_scorer import StrSimScorer


class TestStrSimScorer:
    def test_compare_two_profiles_as_array(self):
        df = pd.DataFrame(
            [
                {
                    "id": "a",
                    "source_group": "WGS Inferred",  # column isn't used
                    "csf1po": "11, 12",  # multi-allelic
                    "d13s317": "10",
                    "d16s539": pd.NA,
                    "d18s51": pd.NA,
                    "d21s11": "1",
                    "d3s1358": "15,14",  # no space after comma
                    "d5s818": pd.NA,
                    "d7s820": pd.NA,
                    "d8s1179": pd.NA,
                    "fga": pd.NA,
                    "penta_d": pd.NA,
                    "penta_e": "11.1",  # partial repeat
                    "th01": pd.NA,
                    "tpox": "9, 9",  # homozygous (should be treated as just "9")
                },
                {
                    "id": "b",
                    "source_group": "Mnemosyne",
                    "csf1po": "9, 12",
                    "d13s317": pd.NA,
                    "d16s539": pd.NA,
                    "d18s51": pd.NA,
                    "d21s11": "29, 30.2, 31.2",  # three of them
                    "d3s1358": pd.NA,
                    "d5s818": pd.NA,
                    "d7s820": "zzz",  # invalid (drop)
                    "d8s1179": pd.NA,
                    "fga": pd.NA,
                    "penta_d": "9,",  # trailing comma
                    "penta_e": pd.NA,
                    "th01": pd.NA,
                    "tpox": pd.NA,
                },
            ]
        )

        scorer = StrSimScorer(
            df,
            sample_id_col_name="id",
            locus_col_names=[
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
            ],
        )

        observed_sample_ids = scorer.sample_ids()
        observed_n_common_loci = scorer.n_common_loci()
        observed_n_matching_alleles = scorer.n_matching_alleles()
        observed_total = scorer.n_total_alleles()
        observed_tanabe_scores = scorer.tanabe_scores(output="array")

        expected_samples_ids = ["a", "b"]
        expected_n_common_loci = np.array([[6, 2], [2, 3]])
        expected_n_matching_alleles = np.array([[8, 1], [1, 6]])
        expected_n_total_alleles = np.array([[16, 8], [8, 12]])
        expected_tanabe_scores = np.array([[1.0, 0.25], [0.25, 1.0]])

        np.testing.assert_array_equal(observed_sample_ids, expected_samples_ids)
        np.testing.assert_array_equal(observed_n_common_loci, expected_n_common_loci)
        np.testing.assert_array_equal(
            observed_n_matching_alleles, expected_n_matching_alleles
        )
        np.testing.assert_array_equal(observed_total, expected_n_total_alleles)
        np.testing.assert_array_equal(observed_tanabe_scores, expected_tanabe_scores)

    def test_compare_two_profiles_one_empty_as_array(self):
        df = pd.DataFrame(
            [
                {
                    "id": "a",
                    "source_group": "WGS Inferred",  # column isn't used
                    "csf1po": "11, 12",  # multi-allelic
                    "d13s317": "10",
                    "d16s539": pd.NA,
                    "d18s51": pd.NA,
                    "d21s11": "1",
                    "d3s1358": "15,14",  # no space after comma
                    "d5s818": pd.NA,
                    "d7s820": pd.NA,
                    "d8s1179": pd.NA,
                    "fga": pd.NA,
                    "penta_d": pd.NA,
                    "penta_e": "11.1",  # partial repeat
                    "th01": pd.NA,
                    "tpox": "9, 9",  # homozygous (should be treated as just "9")
                },
                {
                    "id": "b",
                    "source_group": "Mnemosyne",
                    "csf1po": pd.NA,
                    "d13s317": pd.NA,
                    "d16s539": pd.NA,
                    "d18s51": pd.NA,
                    "d21s11": pd.NA,
                    "d3s1358": pd.NA,
                    "d5s818": pd.NA,
                    "d7s820": pd.NA,
                    "d8s1179": pd.NA,
                    "fga": pd.NA,
                    "penta_d": pd.NA,
                    "penta_e": pd.NA,
                    "th01": pd.NA,
                    "tpox": pd.NA,
                },
            ]
        )

        scorer = StrSimScorer(
            df,
            sample_id_col_name="id",
            locus_col_names=[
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
            ],
        )

        observed_sample_ids = scorer.sample_ids()
        observed_n_common_loci = scorer.n_common_loci()
        observed_n_matching_alleles = scorer.n_matching_alleles()
        observed_total = scorer.n_total_alleles()
        observed_tanabe_scores = scorer.tanabe_scores(output="array")

        expected_samples_ids = ["a", "b"]
        expected_n_common_loci = np.array([[6, 0], [0, 0]])
        expected_n_matching_alleles = np.array([[8, 0], [0, 0]])
        expected_n_total_alleles = np.array([[16, 0], [0, 0]])
        expected_tanabe_scores = np.array([[1.0, 0], [0, 0.0]])

        np.testing.assert_array_equal(observed_sample_ids, expected_samples_ids)
        np.testing.assert_array_equal(observed_n_common_loci, expected_n_common_loci)
        np.testing.assert_array_equal(
            observed_n_matching_alleles, expected_n_matching_alleles
        )
        np.testing.assert_array_equal(observed_total, expected_n_total_alleles)
        np.testing.assert_array_equal(observed_tanabe_scores, expected_tanabe_scores)

    def test_compare_two_profiles_both_empty_as_array(self):
        df = pd.DataFrame(
            [
                {
                    "id": "a",
                    "source_group": "WGS Inferred",  # column isn't used
                    "csf1po": pd.NA,
                    "d13s317": pd.NA,
                    "d16s539": pd.NA,
                    "d18s51": pd.NA,
                    "d21s11": pd.NA,
                    "d3s1358": pd.NA,
                    "d5s818": pd.NA,
                    "d7s820": pd.NA,
                    "d8s1179": pd.NA,
                    "fga": pd.NA,
                    "penta_d": pd.NA,
                    "penta_e": pd.NA,
                    "th01": pd.NA,
                    "tpox": pd.NA,
                },
                {
                    "id": "b",
                    "source_group": "Mnemosyne",
                    "csf1po": pd.NA,
                    "d13s317": pd.NA,
                    "d16s539": pd.NA,
                    "d18s51": pd.NA,
                    "d21s11": pd.NA,
                    "d3s1358": pd.NA,
                    "d5s818": pd.NA,
                    "d7s820": pd.NA,
                    "d8s1179": pd.NA,
                    "fga": pd.NA,
                    "penta_d": pd.NA,
                    "penta_e": pd.NA,
                    "th01": pd.NA,
                    "tpox": pd.NA,
                },
            ]
        )

        scorer = StrSimScorer(
            df,
            sample_id_col_name="id",
            locus_col_names=[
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
            ],
        )

        observed_sample_ids = scorer.sample_ids()
        observed_n_common_loci = scorer.n_common_loci()
        observed_n_matching_alleles = scorer.n_matching_alleles()
        observed_total = scorer.n_total_alleles()
        observed_tanabe_scores = scorer.tanabe_scores(output="array")

        expected_samples_ids = ["a", "b"]
        expected_n_common_loci = np.array([[0, 0], [0, 0]])
        expected_n_matching_alleles = np.array([[0, 0], [0, 0]])
        expected_n_total_alleles = np.array([[0, 0], [0, 0]])
        expected_tanabe_scores = np.array([[0, 0], [0, 0]])

        np.testing.assert_array_equal(observed_sample_ids, expected_samples_ids)
        np.testing.assert_array_equal(observed_n_common_loci, expected_n_common_loci)
        np.testing.assert_array_equal(
            observed_n_matching_alleles, expected_n_matching_alleles
        )
        np.testing.assert_array_equal(observed_total, expected_n_total_alleles)
        np.testing.assert_array_equal(observed_tanabe_scores, expected_tanabe_scores)

    def test_compare_two_profiles_as_df(self):
        df = pd.DataFrame(
            [
                {
                    "str_profile_id": "a",
                    "source_group": "WGS Inferred",  # column isn't used
                    "csf1po": "11, 12",  # multi-allelic
                    "d13s317": "10",
                    "d16s539": pd.NA,
                    "d18s51": pd.NA,
                    "d21s11": "1",
                    "d3s1358": "15,14",  # no space after comma
                    "d5s818": pd.NA,
                    "d7s820": pd.NA,
                    "d8s1179": pd.NA,
                    "fga": pd.NA,
                    "penta_d": pd.NA,
                    "penta_e": "11.1",  # partial repeat
                    "th01": pd.NA,
                    "tpox": "9, 9",  # homozygous (should be treated as just "9")
                },
                {
                    "str_profile_id": "b",
                    "source_group": "Mnemosyne",
                    "csf1po": "9, 12",
                    "d13s317": pd.NA,
                    "d16s539": pd.NA,
                    "d18s51": pd.NA,
                    "d21s11": "29, 30.2, 31.2",  # three of them
                    "d3s1358": pd.NA,
                    "d5s818": pd.NA,
                    "d7s820": "zzz",  # invalid (drop)
                    "d8s1179": pd.NA,
                    "fga": pd.NA,
                    "penta_d": "9,",  # trailing comma
                    "penta_e": pd.NA,
                    "th01": pd.NA,
                    "tpox": pd.NA,
                },
            ]
        )

        scorer = StrSimScorer(
            df,
            sample_id_col_name="str_profile_id",
            locus_col_names=[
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
            ],
        )

        observed = scorer.tanabe_scores(output="df")

        expected = pd.DataFrame(
            [
                {
                    "str_profile_id1": "a",
                    "str_profile_id2": "b",
                    # csf1po and d21s11 are common loci
                    "n_common_loci": 2,
                    # csf1po-12 is only shared allele
                    "n_matching_alleles": 1,
                    # csf1po*2+csf1po*2, d21s11+d21s11*3
                    "n_total_alleles": 8,
                    # 2*1/8
                    "tanabe_score": 0.25,
                },
            ]
        ).astype(
            {
                "n_common_loci": "uint16",
                "n_matching_alleles": "uint16",
                "n_total_alleles": "uint16",
                "tanabe_score": "float64",
            }
        )

        expected["str_profile_id1"] = pd.Categorical(
            expected["str_profile_id1"], categories=["a", "b"]
        )
        expected["str_profile_id2"] = pd.Categorical(
            expected["str_profile_id2"], categories=["a", "b"]
        )

        pd.testing.assert_frame_equal(observed, expected)

    def test_compare_two_profiles_as_symmetric_df(self):
        df = pd.DataFrame(
            [
                {
                    "id": "a",
                    "source_group": "WGS Inferred",  # column isn't used
                    "csf1po": "11, 12",  # multi-allelic
                    "d13s317": "10",
                    "d16s539": pd.NA,
                    "d18s51": pd.NA,
                    "d21s11": "1",
                    "d3s1358": "15,14",  # no space after comma
                    "d5s818": pd.NA,
                    "d7s820": pd.NA,
                    "d8s1179": pd.NA,
                    "fga": pd.NA,
                    "penta_d": pd.NA,
                    "penta_e": "11.1",  # partial repeat
                    "th01": pd.NA,
                    "tpox": "9, 9",  # homozygous (should be treated as just "9")
                },
                {
                    "id": "b",
                    "source_group": "Mnemosyne",
                    "csf1po": "9, 12",
                    "d13s317": pd.NA,
                    "d16s539": pd.NA,
                    "d18s51": pd.NA,
                    "d21s11": "29, 30.2, 31.2",  # three of them
                    "d3s1358": pd.NA,
                    "d5s818": pd.NA,
                    "d7s820": "zzz",  # invalid (drop)
                    "d8s1179": pd.NA,
                    "fga": pd.NA,
                    "penta_d": "9,",  # trailing comma
                    "penta_e": pd.NA,
                    "th01": pd.NA,
                    "tpox": pd.NA,
                },
            ]
        )

        scorer = StrSimScorer(
            df,
            sample_id_col_name="id",
            locus_col_names=[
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
            ],
        )

        observed = scorer.tanabe_scores(output="symmetric_df")

        expected = pd.DataFrame(
            [
                {
                    "id1": "a",
                    "id2": "b",
                    "n_common_loci": 2,
                    "n_matching_alleles": 1,
                    "n_total_alleles": 8,
                    "tanabe_score": 0.25,
                },
                {
                    "id1": "b",
                    "id2": "a",
                    "n_common_loci": 2,
                    "n_matching_alleles": 1,
                    "n_total_alleles": 8,
                    "tanabe_score": 0.25,
                },
            ]
        ).astype(
            {
                "n_common_loci": "uint16",
                "n_matching_alleles": "uint16",
                "n_total_alleles": "uint16",
                "tanabe_score": "float64",
            }
        )

        expected["id1"] = pd.Categorical(expected["id1"], categories=["a", "b"])
        expected["id2"] = pd.Categorical(expected["id2"], categories=["a", "b"])

        pd.testing.assert_frame_equal(observed, expected)

    def test_compare_three_profiles_as_df(self):
        df = pd.DataFrame(
            [
                {
                    "id": "a",
                    "source_group": "WGS Inferred",
                    "csf1po": "11, 12",
                    "d13s317": "10",
                    "d16s539": pd.NA,
                    "d18s51": pd.NA,
                    "d21s11": "1",
                    "d3s1358": "15,14",
                    "d5s818": pd.NA,
                    "d7s820": pd.NA,
                    "d8s1179": pd.NA,
                    "fga": pd.NA,
                    "penta_d": pd.NA,
                    "penta_e": "11.1",
                    "th01": pd.NA,
                    "tpox": "9, 9",
                },
                {
                    "id": "b",
                    "source_group": "Mnemosyne",
                    "csf1po": "9, 12",
                    "d13s317": pd.NA,
                    "d16s539": pd.NA,
                    "d18s51": pd.NA,
                    "d21s11": "29, 30.2, 31.2",
                    "d3s1358": pd.NA,
                    "d5s818": pd.NA,
                    "d7s820": "zzz",
                    "d8s1179": pd.NA,
                    "fga": pd.NA,
                    "penta_d": "9,",
                    "penta_e": pd.NA,
                    "th01": pd.NA,
                    "tpox": pd.NA,
                },
                # c is a copy of b but without data for d21s11
                {
                    "id": "c",
                    "source_group": "Mnemosyne",
                    "csf1po": "9, 12",
                    "d13s317": pd.NA,
                    "d16s539": pd.NA,
                    "d18s51": pd.NA,
                    "d21s11": pd.NA,
                    "d3s1358": pd.NA,
                    "d5s818": pd.NA,
                    "d7s820": "zzz",
                    "d8s1179": pd.NA,
                    "fga": pd.NA,
                    "penta_d": "9,",
                    "penta_e": pd.NA,
                    "th01": pd.NA,
                    "tpox": pd.NA,
                },
            ]
        )

        scorer = StrSimScorer(
            df,
            sample_id_col_name="id",
            locus_col_names=[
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
            ],
        )

        observed = scorer.tanabe_scores(output="df")

        expected = pd.DataFrame(
            [
                {
                    "id1": "a",
                    "id2": "b",
                    # csf1po and d21s11 are common loci
                    "n_common_loci": 2,
                    # csf1po-12 is only shared allele
                    "n_matching_alleles": 1,
                    # csf1po*2+csf1po*2, d21s11+d21s11*3
                    "n_total_alleles": 8,
                    # 2*1/8
                    "tanabe_score": 0.25,
                },
                {
                    "id1": "a",
                    "id2": "c",
                    # csf1po is only common locus
                    "n_common_loci": 1,
                    # csf1po-12 is only shared allele
                    "n_matching_alleles": 1,
                    # csf1po*2+csf1po*2
                    "n_total_alleles": 4,
                    # 2*1/4
                    "tanabe_score": 0.5,
                },
                {
                    "id1": "b",
                    "id2": "c",
                    # csf1po and penta_d are common loci
                    "n_common_loci": 2,
                    # csf1po*2, penta_d
                    "n_matching_alleles": 3,
                    # csf1po*4+penta_d*2
                    "n_total_alleles": 6,
                    # 2*3/6
                    "tanabe_score": 1.0,
                },
            ]
        ).astype(
            {
                "n_common_loci": "uint16",
                "n_matching_alleles": "uint16",
                "n_total_alleles": "uint16",
                "tanabe_score": "float64",
            }
        )

        expected["id1"] = pd.Categorical(expected["id1"], categories=["a", "b", "c"])
        expected["id2"] = pd.Categorical(expected["id2"], categories=["a", "b", "c"])

        pd.testing.assert_frame_equal(observed, expected)

    def test_large(self):
        test_data_path = Path(__file__).parent / "data"
        str_profiles = pd.read_parquet(test_data_path / "str_profiles.parquet")

        scorer = StrSimScorer(
            df=str_profiles,
            sample_id_col_name="str_profile_id",
            locus_col_names=[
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
            ],
        )

        observed = scorer.tanabe_scores(output="df")
        expected = pd.read_parquet(test_data_path / "tanabe_scores_df.parquet")

        for c in observed.columns:  # pyright: ignore
            # this is much faster than `assert_frame_equal` for this very long df
            np.testing.assert_array_equal(observed[c], expected[c])

    def test_properties(self):
        df = pd.DataFrame(
            [
                {"id": "a", "locus1": "1,2", "locus2": "3"},
                {"id": "b", "locus1": "2,3", "locus2": "4"},
                {"id": "c", "locus1": "1", "locus2": pd.NA},
            ]
        )

        scorer = StrSimScorer(
            df, sample_id_col_name="id", locus_col_names=["locus1", "locus2"]
        )

        assert scorer.n_profiles == 3
        assert scorer.n_loci == 2
        assert scorer.sample_ids() == ["a", "b", "c"]

    def test_cache_clearing(self):
        df = pd.DataFrame(
            [
                {"id": "a", "locus1": "1,2"},
                {"id": "b", "locus1": "2,3"},
            ]
        )

        scorer = StrSimScorer(df, sample_id_col_name="id", locus_col_names=["locus1"])

        # Compute some results to populate cache
        _ = scorer.alleles()
        _ = scorer.n_matching_alleles()
        _ = scorer.tanabe_scores(output="array")

        # Verify cache is populated
        assert scorer._alleles is not None
        assert scorer._n_matching_alleles is not None
        assert scorer._tanabe_scores is not None

        # Clear cache
        scorer.empty()

        # Verify cache is cleared
        assert scorer._alleles is None
        assert scorer._n_matching_alleles is None
        assert scorer._tanabe_scores is None
