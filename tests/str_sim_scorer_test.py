from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from str_sim_scorer.str_sim_scorer import StrSimScorer
from tests.test_utils import assert_np_arrays_equal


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

        observed_n_loci_used = scorer.n_loci_used()
        observed_scores = scorer.scores(output="array")

        expected_n_loci_used = np.ma.masked_array(
            [[0, 2], [2, 0]],
            mask=[[True, False], [False, True]],
            fill_value=0,
            dtype=np.int8,
        )

        expected_scores = np.ma.masked_array(
            [[0, 1 / 4], [1 / 4, 0]],
            mask=[[True, False], [False, True]],
            fill_value=0,
            dtype=np.float64,
        )

        assert_np_arrays_equal(observed_n_loci_used, expected_n_loci_used)
        assert isinstance(observed_scores, np.ma.MaskedArray)
        assert_np_arrays_equal(observed_scores, expected_scores)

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

        observed_n_loci_used = scorer.n_loci_used()
        observed_scores = scorer.scores(output="array")

        expected_n_loci_used = np.ma.masked_array(
            [[0, 0], [0, 0]],
            mask=[[True, False], [False, True]],
            fill_value=0,
            dtype=np.int8,
        )

        expected_scores = np.ma.masked_array(
            [[0, np.NaN], [np.NaN, 0]],
            mask=[[True, False], [False, True]],
            fill_value=0,
            dtype=np.float64,
        )

        assert_np_arrays_equal(observed_n_loci_used, expected_n_loci_used)
        assert isinstance(observed_scores, np.ma.MaskedArray)
        assert_np_arrays_equal(observed_scores, expected_scores)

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

        observed_n_loci_used = scorer.n_loci_used()
        observed_scores = scorer.scores(output="array")

        expected_n_loci_used = np.ma.masked_array(
            [[0, 0], [0, 0]],
            mask=[[True, False], [False, True]],
            fill_value=0,
            dtype=np.int8,
        )

        expected_scores = np.ma.masked_array(
            [[0, np.NaN], [np.NaN, 0]],
            mask=[[True, False], [False, True]],
            fill_value=0,
            dtype=np.float64,
        )

        assert_np_arrays_equal(observed_n_loci_used, expected_n_loci_used)
        assert isinstance(observed_scores, np.ma.MaskedArray)
        assert_np_arrays_equal(observed_scores, expected_scores)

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

        observed = scorer.scores(output="df")

        expected = pd.DataFrame(
            [
                {
                    "str_profile_id1": "a",
                    "str_profile_id2": "b",
                    # csf1po and d21s11 are common loci
                    "n_loci_used": 2,
                    # 2*1/8
                    "score": 0.25,
                },
            ]
        ).astype({"n_loci_used": "uint8", "score": "Float64"})

        expected["str_profile_id1"] = pd.Categorical(
            expected["str_profile_id1"], categories=["a", "b"], ordered=True
        )
        expected["str_profile_id2"] = pd.Categorical(
            expected["str_profile_id2"], categories=["a", "b"], ordered=True
        )

        pd.testing.assert_frame_equal(observed, expected)

    def test_compare_two_profiles_as_full_df(self):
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

        observed = scorer.scores(output="full_df")

        expected = pd.DataFrame(
            [
                {"id1": "a", "id2": "b", "n_loci_used": 2, "score": 0.25},
                {"id1": "b", "id2": "a", "n_loci_used": 2, "score": 0.25},
            ]
        ).astype({"n_loci_used": "uint8", "score": "Float64"})

        expected["id1"] = pd.Categorical(
            expected["id1"], categories=["a", "b"], ordered=True
        )
        expected["id2"] = pd.Categorical(
            expected["id2"], categories=["a", "b"], ordered=True
        )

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

        observed = scorer.scores(output="df")

        expected = pd.DataFrame(
            [
                {
                    "id1": "a",
                    "id2": "b",
                    # csf1po and d21s11 are common loci
                    "n_loci_used": 2,
                    # 2*1/8
                    "score": 0.25,
                },
                {
                    "id1": "a",
                    "id2": "c",
                    # csf1po is only common locus
                    "n_loci_used": 1,
                    # 2*1/4
                    "score": 0.5,
                },
                {
                    "id1": "b",
                    "id2": "c",
                    # csf1po and penta_d are common loci
                    "n_loci_used": 2,
                    # 2*3/6
                    "score": 1.0,
                },
            ]
        ).astype({"n_loci_used": "uint8", "score": "Float64"})

        expected["id1"] = pd.Categorical(
            expected["id1"], categories=["a", "b", "c"], ordered=True
        )
        expected["id2"] = pd.Categorical(
            expected["id2"], categories=["a", "b", "c"], ordered=True
        )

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

        observed = scorer.scores(output="df")
        assert isinstance(observed, pd.DataFrame)
        expected = pd.read_parquet(test_data_path / "large.parquet")

        np.testing.assert_array_equal(
            observed["str_profile_id1"], expected["str_profile_id1"]
        )
        np.testing.assert_array_equal(
            observed["str_profile_id2"], expected["str_profile_id2"]
        )
        np.testing.assert_array_equal(observed["n_loci_used"], expected["n_loci_used"])
        np.testing.assert_allclose(
            observed["score"].to_numpy(dtype="float64", na_value=-1),
            expected["score"].to_numpy(dtype="float64", na_value=-1),
        )

    def test_properties(self):
        df = pd.DataFrame(
            [
                {"id": "a", "is_reference": False, "locus1": "1,2", "locus2": "3"},
                {"id": "b", "is_reference": True, "locus1": "2,3", "locus2": "4"},
                {"id": "c", "is_reference": False, "locus1": "1", "locus2": pd.NA},
            ]
        )

        scorer = StrSimScorer(
            df,
            sample_id_col_name="id",
            locus_col_names=["locus1", "locus2"],
            is_reference_col_name="is_reference",
        )

        assert scorer.n_profiles == 3
        assert scorer.n_loci == 2
        assert scorer.sample_ids == ["a", "b", "c"]
        assert scorer.reference_sample_ids == ["b"]
