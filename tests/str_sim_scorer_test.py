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
            dtype=np.uint8,
        )

        expected_scores = np.ma.masked_array(
            [[0, 1 / 4], [1 / 4, 0]],
            mask=[[True, False], [False, True]],
            fill_value=0,
            dtype=np.float16,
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
            dtype=np.uint8,
        )

        expected_scores = np.ma.masked_array(
            [[0, np.NaN], [np.NaN, 0]],
            mask=[[True, False], [False, True]],
            fill_value=0,
            dtype=np.float16,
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
            dtype=np.uint8,
        )

        expected_scores = np.ma.masked_array(
            [[0, np.NaN], [np.NaN, 0]],
            mask=[[True, False], [False, True]],
            fill_value=0,
            dtype=np.float16,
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
        ).astype({"n_loci_used": "uint8", "score": "Float32"})

        expected["str_profile_id1"] = pd.Categorical(
            expected["str_profile_id1"], categories=["a", "b"]
        )
        expected["str_profile_id2"] = pd.Categorical(
            expected["str_profile_id2"], categories=["a", "b"]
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
        ).astype({"n_loci_used": "uint8", "score": "Float32"})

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
        ).astype({"n_loci_used": "uint8", "score": "Float32"})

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
                # "d21s11",
                "d3s1358",
                "d5s818",
                "d7s820",
                "d8s1179",
                "fga",
                "penta_d",
                "penta_e",
                "th01",
                "tpox",
                # "vwa",
            ],
            is_reference_col_name="is_reference",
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
            observed["score"].to_numpy(dtype="float16", na_value=-1),
            expected["score"].to_numpy(dtype="float16", na_value=-1),
        )

    def test_readme_ex_tanabe(self):
        df = pd.DataFrame(
            [
                {
                    "id": "sample1",
                    "csf1po": "11, 13",
                    "d13s317": "11, 12",
                    "d16s539": "9, 12",
                    "d18s51": "11, 19",
                    "d21s11": "29, 31.2",
                    "d3s1358": "17",
                    "d5s818": "13",
                    "d7s820": "10",
                    "d8s1179": "12, 13",
                    "fga": "24",
                    "penta_d": "9, 12",
                    "penta_e": "7, 13",
                    "th01": "6, 8",
                    "tpox": "11",
                },
                {
                    "id": "sample2",
                    "csf1po": "12",
                    "d13s317": "11, 12",
                    "d16s539": "8, 12",
                    "d18s51": "17, 18",
                    "d21s11": "28, 33.2",
                    "d3s1358": "16",
                    "d5s818": "11",
                    "d7s820": "8, 13",
                    "d8s1179": "9, 10",
                    "fga": "21, 25",
                    "penta_d": "9, 12",
                    "penta_e": "7",
                    "th01": "7, 9.3",
                    "tpox": "8",
                },
                {
                    "id": "sample3",
                    "csf1po": "11, 12",
                    "d13s317": "8",
                    "d16s539": "11",
                    "d18s51": "18",
                    "d21s11": pd.NA,
                    "d3s1358": "16",
                    "d5s818": "10, 11",
                    "d7s820": "12",
                    "d8s1179": "11",
                    "fga": "26",
                    "penta_d": pd.NA,
                    "penta_e": "13.1, 12.1",
                    "th01": "6, 9.3",
                    "tpox": "12",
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
                    "id1": "sample1",
                    "id2": "sample2",
                    "n_loci_used": 14,
                    "score": 0.260986328125,
                },
                {
                    "id1": "sample1",
                    "id2": "sample3",
                    "n_loci_used": 12,
                    "score": 0.1142578125,
                },
                {
                    "id1": "sample2",
                    "id2": "sample3",
                    "n_loci_used": 12,
                    "score": 0.28564453125,
                },
            ]
        ).astype({"n_loci_used": "uint8", "score": "Float32"})

        expected["id1"] = pd.Categorical(
            expected["id1"], categories=["sample1", "sample2", "sample3"]
        )
        expected["id2"] = pd.Categorical(
            expected["id2"], categories=["sample1", "sample2", "sample3"]
        )

        pd.testing.assert_frame_equal(observed, expected)

    def test_readme_ex_ref(self):
        df = pd.DataFrame(
            [
                {
                    "id": "sample1",
                    "is_ref": False,
                    "csf1po": "11, 13",
                    "d13s317": "11, 12",
                    "d16s539": "9, 12",
                    "d18s51": "11, 19",
                    "d21s11": "29, 31.2",
                    "d3s1358": "17",
                    "d5s818": "13",
                    "d7s820": "10",
                    "d8s1179": "12, 13",
                    "fga": "24",
                    "penta_d": "9, 12",
                    "penta_e": "7, 13",
                    "th01": "6, 8",
                    "tpox": "11",
                },
                {
                    "id": "sample2",
                    "is_ref": True,
                    "csf1po": "12",
                    "d13s317": "11, 12",
                    "d16s539": "8, 12",
                    "d18s51": "17, 18",
                    "d21s11": "28, 33.2",
                    "d3s1358": "16",
                    "d5s818": "11",
                    "d7s820": "8, 13",
                    "d8s1179": "9, 10",
                    "fga": "21, 25",
                    "penta_d": "9, 12",
                    "penta_e": "7",
                    "th01": "7, 9.3",
                    "tpox": "8",
                },
                {
                    "id": "sample3",
                    "is_ref": False,
                    "csf1po": "11, 12",
                    "d13s317": "8",
                    "d16s539": "11",
                    "d18s51": "18",
                    "d21s11": pd.NA,
                    "d3s1358": "16",
                    "d5s818": "10, 11",
                    "d7s820": "12",
                    "d8s1179": "11",
                    "fga": "26",
                    "penta_d": pd.NA,
                    "penta_e": "13.1, 12.1",
                    "th01": "6, 9.3",
                    "tpox": "12",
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
            is_reference_col_name="is_ref",
        )

        observed_n_loci_used = scorer.n_loci_used()
        observed_scores = scorer.scores(output="array")

        expected_n_loci_used = np.ma.masked_array(
            [[0, 14, 12], [0, 0, 0], [12, 14, 0]],
            mask=[[True, False, False], [True, True, True], [False, False, True]],
            fill_value=0,
            dtype=np.uint8,
        )

        expected_scores = np.ma.masked_array(
            [[0, 6 / 23, 4 / 35], [0, 0, 0], [4 / 35, 5 / 23, 0]],
            mask=[[True, False, False], [True, True, True], [False, False, True]],
            fill_value=0,
            dtype=np.float16,
        )

        assert_np_arrays_equal(observed_n_loci_used, expected_n_loci_used)
        assert isinstance(observed_scores, np.ma.MaskedArray)
        assert_np_arrays_equal(observed_scores, expected_scores)

    def test_real_vs_reference(self):
        df = pd.DataFrame(
            [
                {
                    "str_profile_id": "STR-f1Q2i1",
                    "is_reference": True,
                    "patient_id": None,
                    "csf1po": "10, 12",
                    "d13s317": "11",
                    "d16s539": "9, 12",
                    "d18s51": "13, 14",
                    "d3s1358": "16",
                    "d5s818": "10, 13",
                    "d7s820": "10",
                    "d8s1179": "10, 15",
                    "fga": "22, 26",
                    "penta_d": "10, 12",
                    "penta_e": "5, 14",
                    "th01": "7, 9",
                    "tpox": "8",
                    "vwa": "14, 18",
                    "screen_sequence": None,
                    "blacklist": False,
                    "patient_id_model_condition": "PT-OqrZ3f",
                    "blacklist_omics": False,
                    "patient_id_sequencing_alignment": None,
                    "patient_id_screen_sequence": None,
                },
                {
                    "str_profile_id": "STR-FCQzJW",
                    "is_reference": False,
                    "patient_id": None,
                    "csf1po": "10, 12",
                    "d13s317": "11",
                    "d16s539": "9, 12",
                    "d18s51": "13, 14",
                    "d3s1358": "16",
                    "d5s818": "10, 13",
                    "d7s820": "10",
                    "d8s1179": "10, 15",
                    "fga": "26, 22",
                    "penta_d": "9, 11",
                    "penta_e": "5.1",
                    "th01": "7, 9",
                    "tpox": "8",
                    "vwa": None,
                    "screen_sequence": None,
                    "blacklist": False,
                    "patient_id_model_condition": None,
                    "blacklist_omics": False,
                    "patient_id_sequencing_alignment": "PT-OqrZ3f",
                    "patient_id_screen_sequence": None,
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
                "d3s1358",
                "d5s818",
                "d7s820",
                "d8s1179",
                "fga",
                "penta_d",
                "penta_e",
                "th01",
                "tpox",
                "vwa",
            ],
            is_reference_col_name="is_reference",
        )

        observed_n_loci_used = scorer.n_loci_used()
        observed_scores = scorer.scores(output="array")

        expected_n_loci_used = np.ma.masked_array(
            [[0, 14], [0, 0]],
            mask=[[True, False], [True, True]],
            fill_value=0,
            dtype=np.uint8,
        )

        expected_scores = np.ma.masked_array(
            [[0, 18 / 24], [0, 0]],
            mask=[[True, False], [True, True]],
            fill_value=0,
            dtype=np.float16,
        )

        assert_np_arrays_equal(observed_n_loci_used, expected_n_loci_used)
        assert isinstance(observed_scores, np.ma.MaskedArray)
        assert_np_arrays_equal(observed_scores, expected_scores)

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
