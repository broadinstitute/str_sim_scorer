from __future__ import annotations

import numpy as np
import pandas as pd

from str_sim_scorer.utils import (
    collect_alleles,
    compute_scores,
    count_matching_alleles,
    scores_array_to_df,
)
from tests.test_utils import assert_np_arrays_equal


class TestCollectAlleles:
    def test_collect_alleles(self):
        df = pd.DataFrame(
            [
                {
                    "id": "a",
                    "source_group": "WGS Inferred",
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

        observed = collect_alleles(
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

        expected = pd.DataFrame(
            [
                {"id": "a", "locus": "csf1po", "allele": "11"},
                {"id": "a", "locus": "csf1po", "allele": "12"},
                {"id": "a", "locus": "d13s317", "allele": "10"},
                {"id": "a", "locus": "d21s11", "allele": "1"},
                {"id": "a", "locus": "d3s1358", "allele": "14"},
                {"id": "a", "locus": "d3s1358", "allele": "15"},
                {"id": "a", "locus": "penta_e", "allele": "11.1"},
                {"id": "a", "locus": "tpox", "allele": "9"},
                {"id": "b", "locus": "csf1po", "allele": "12"},
                {"id": "b", "locus": "csf1po", "allele": "9"},
                {"id": "b", "locus": "d21s11", "allele": "29"},
                {"id": "b", "locus": "d21s11", "allele": "30.2"},
                {"id": "b", "locus": "d21s11", "allele": "31.2"},
                {"id": "b", "locus": "penta_d", "allele": "9"},
            ]
        )

        pd.testing.assert_frame_equal(
            observed, expected, check_dtype=False, check_categorical=False
        )


class TestCountSharedAlleles:
    def test_count_matching_alleles(self):
        alleles = pd.DataFrame(
            [
                # partial overlaps
                {"id": "a", "locus": "csf1po", "allele": "11"},
                {"id": "a", "locus": "csf1po", "allele": "12"},
                {"id": "b", "locus": "csf1po", "allele": "12"},
                {"id": "b", "locus": "csf1po", "allele": "9"},
                {"id": "c", "locus": "csf1po", "allele": "9"},
                # overlap, but no allele for "a"
                {"id": "b", "locus": "d13s317", "allele": "7.1"},
                {"id": "c", "locus": "d13s317", "allele": "7.1"},
                # perfect overlap
                {"id": "a", "locus": "fga", "allele": "8"},
                {"id": "b", "locus": "fga", "allele": "8"},
                {"id": "c", "locus": "fga", "allele": "8"},
                # singular observation
                {"id": "c", "locus": "penta_d", "allele": "12"},
                # no overlap
                {"id": "a", "locus": "penta_e", "allele": "5"},
                {"id": "b", "locus": "penta_e", "allele": "5.1"},
                {"id": "c", "locus": "penta_e", "allele": "5.2"},
                # perfect multi-allelic overlap
                {"id": "a", "locus": "tpox", "allele": "10"},
                {"id": "a", "locus": "tpox", "allele": "12"},
                {"id": "b", "locus": "tpox", "allele": "10"},
                {"id": "b", "locus": "tpox", "allele": "12"},
                {"id": "c", "locus": "tpox", "allele": "10"},
                {"id": "c", "locus": "tpox", "allele": "12"},
                # profile sharing no alleles with others
                {"id": "d", "locus": "d7s820", "allele": "15"},
            ],
            dtype="category",
        )

        observed = count_matching_alleles(
            alleles,
            sample_id_col_name="id",
            locus_col_name="locus",
            allele_col_name="allele",
            sample_ids=["a", "b", "c", "d"],
        )

        expected = np.array(
            [
                [6, 4, 3, 0],
                [4, 7, 5, 0],
                [3, 5, 7, 0],
                [0, 0, 0, 1],
            ],
            dtype=np.uint16,
        )

        assert_np_arrays_equal(observed, expected)


class TestComputeScores:
    def test_compute_tanabe_score(self):
        alleles = pd.DataFrame(
            [
                # partial overlaps
                {"id": "a", "locus": "csf1po", "allele": "11"},
                {"id": "a", "locus": "csf1po", "allele": "12"},
                {"id": "b", "locus": "csf1po", "allele": "12"},
                {"id": "b", "locus": "csf1po", "allele": "9"},
                {"id": "c", "locus": "csf1po", "allele": "9"},
                # overlap, but no allele for "a"
                {"id": "b", "locus": "d13s317", "allele": "7.1"},
                {"id": "c", "locus": "d13s317", "allele": "7.1"},
                # perfect overlap
                {"id": "a", "locus": "fga", "allele": "8"},
                {"id": "b", "locus": "fga", "allele": "8"},
                {"id": "c", "locus": "fga", "allele": "8"},
                # singular observation
                {"id": "c", "locus": "penta_d", "allele": "12"},
                # no overlap
                {"id": "a", "locus": "penta_e", "allele": "5"},
                {"id": "b", "locus": "penta_e", "allele": "5.1"},
                {"id": "c", "locus": "penta_e", "allele": "5.2"},
                # perfect multi-allelic overlap
                {"id": "a", "locus": "tpox", "allele": "10"},
                {"id": "a", "locus": "tpox", "allele": "12"},
                {"id": "b", "locus": "tpox", "allele": "10"},
                {"id": "b", "locus": "tpox", "allele": "12"},
                {"id": "c", "locus": "tpox", "allele": "10"},
                {"id": "c", "locus": "tpox", "allele": "12"},
                # profile sharing no alleles with others
                {"id": "d", "locus": "d7s820", "allele": "15"},
            ],
            dtype="category",
        )

        observed_n_loci_used, observed_scores = compute_scores(
            alleles,
            sample_id_col_name="id",
            locus_col_name="locus",
            allele_col_name="allele",
            sample_ids=["a", "b", "c", "d"],
        )

        expected_n_loci_used = np.ma.masked_array(
            [
                [0, 4, 4, 0],
                [4, 0, 5, 0],
                [4, 5, 0, 0],
                [0, 0, 0, 0],
            ],
            mask=[
                [True, False, False, False],
                [False, True, False, False],
                [False, False, True, False],
                [False, False, False, True],
            ],
            fill_value=0,
            dtype=np.int8,
        )

        expected_scores = np.ma.masked_array(
            [
                [0, 8 / 12, 6 / 11, np.NaN],
                [8 / 12, 0, 10 / 13, np.NaN],
                [6 / 11, 10 / 13, 0, np.NaN],
                [np.NaN, np.NaN, np.NaN, 0],
            ],
            mask=[
                [True, False, False, False],
                [False, True, False, False],
                [False, False, True, False],
                [False, False, False, True],
            ],
            fill_value=0,
            dtype=np.float64,
        )

        assert_np_arrays_equal(observed_n_loci_used, expected_n_loci_used)
        assert_np_arrays_equal(observed_scores, expected_scores)

    def test_compute_tanabe_score_no_common_loci(self):
        alleles = pd.DataFrame(
            [
                {"id": "a", "locus": "csf1po", "allele": "11"},
                {"id": "b", "locus": "d13s317", "allele": "7.1"},
                {"id": "c", "locus": "fga", "allele": "8"},
            ],
            dtype="category",
        )

        observed_n_loci_used, observed_scores = compute_scores(
            alleles,
            sample_id_col_name="id",
            locus_col_name="locus",
            allele_col_name="allele",
            sample_ids=["a", "b", "c"],
        )

        expected_n_loci_used = np.ma.masked_array(
            [[0, 0, 0], [0, 0, 0], [0, 0, 0]],
            mask=[[True, False, False], [False, True, False], [False, False, True]],
            fill_value=0,
            dtype=np.int8,
        )

        expected_scores = np.ma.masked_array(
            [[0, np.NaN, np.NaN], [np.NaN, 0, np.NaN], [np.NaN, np.NaN, 0]],
            mask=[[True, False, False], [False, True, False], [False, False, True]],
            fill_value=0,
            dtype=np.float64,
        )

        assert_np_arrays_equal(observed_n_loci_used, expected_n_loci_used)
        assert_np_arrays_equal(observed_scores, expected_scores)

    def test_compute_tanabe_one_matching_allele_loci(self):
        alleles = pd.DataFrame(
            [
                {"id": "a", "locus": "fga", "allele": "8"},
                {"id": "b", "locus": "fga", "allele": "8"},
                {"id": "c", "locus": "fga", "allele": "8"},
            ],
            dtype="category",
        )

        observed_n_loci_used, observed_scores = compute_scores(
            alleles,
            sample_id_col_name="id",
            locus_col_name="locus",
            allele_col_name="allele",
            sample_ids=["a", "b", "c"],
        )

        expected_n_loci_used = np.ma.masked_array(
            [[0, 1, 1], [1, 0, 1], [1, 1, 0]],
            mask=[[True, False, False], [False, True, False], [False, False, True]],
            fill_value=0,
            dtype=np.int8,
        )

        expected_scores = np.ma.masked_array(
            [[0, 1, 1], [1, 0, 1], [1, 1, 0]],
            mask=[[True, False, False], [False, True, False], [False, False, True]],
            fill_value=0,
            dtype=np.float64,
        )

        assert_np_arrays_equal(observed_n_loci_used, expected_n_loci_used)
        assert_np_arrays_equal(observed_scores, expected_scores)

    def test_compute_reference_score(self):
        alleles = pd.DataFrame(
            [
                # partial overlaps
                {"id": "a", "locus": "csf1po", "allele": "11"},
                {"id": "a", "locus": "csf1po", "allele": "12"},
                {"id": "b", "locus": "csf1po", "allele": "12"},
                {"id": "b", "locus": "csf1po", "allele": "9"},
                {"id": "c", "locus": "csf1po", "allele": "9"},
                # overlap, but no allele for "a"
                {"id": "b", "locus": "d13s317", "allele": "7.1"},
                {"id": "c", "locus": "d13s317", "allele": "7.1"},
                # perfect overlap
                {"id": "a", "locus": "fga", "allele": "8"},
                {"id": "b", "locus": "fga", "allele": "8"},
                {"id": "c", "locus": "fga", "allele": "8"},
                # singular observation
                {"id": "c", "locus": "penta_d", "allele": "12"},
                # no overlap
                {"id": "a", "locus": "penta_e", "allele": "5"},
                {"id": "b", "locus": "penta_e", "allele": "5.1"},
                {"id": "c", "locus": "penta_e", "allele": "5.2"},
                # perfect multi-allelic overlap
                {"id": "a", "locus": "tpox", "allele": "10"},
                {"id": "a", "locus": "tpox", "allele": "12"},
                {"id": "b", "locus": "tpox", "allele": "10"},
                {"id": "b", "locus": "tpox", "allele": "12"},
                {"id": "c", "locus": "tpox", "allele": "10"},
                {"id": "c", "locus": "tpox", "allele": "12"},
                # profile sharing no alleles with others
                {"id": "d", "locus": "d7s820", "allele": "15"},
            ],
            dtype="category",
        )

        observed_n_loci_used, observed_scores = compute_scores(
            alleles,
            sample_id_col_name="id",
            locus_col_name="locus",
            allele_col_name="allele",
            sample_ids=["a", "b", "c", "d"],
            reference_sample_ids=["a", "c"],
        )

        expected_n_loci_used = np.ma.masked_array(
            [
                [0, 0, 0, 0],
                [4, 0, 6, 0],
                [0, 0, 0, 0],
                [4, 0, 6, 0],
            ],
            mask=[
                [True, True, True, True],
                [False, True, False, False],
                [True, True, True, True],
                [False, False, False, True],
            ],
            fill_value=0,
            dtype=np.int8,
        )

        expected_scores = np.ma.masked_array(
            [
                [0, 0, 0, 0],
                [4 / 6, 0, 5 / 7, np.NaN],
                [0, 0, 0, 0],
                [0, np.NaN, 0, 0],
            ],
            mask=[
                [True, True, True, True],
                [False, True, False, False],
                [True, True, True, True],
                [False, False, False, True],
            ],
            fill_value=0,
            dtype=np.float64,
        )

        assert_np_arrays_equal(observed_n_loci_used, expected_n_loci_used)
        assert_np_arrays_equal(observed_scores, expected_scores)

    def test_compute_no_references(self):
        alleles = pd.DataFrame(
            [
                {"id": "a", "locus": "csf1po", "allele": "11"},
                {"id": "b", "locus": "csf1po", "allele": "12"},
            ],
            dtype="category",
        )

        observed_n_loci_used, observed_scores = compute_scores(
            alleles,
            sample_id_col_name="id",
            locus_col_name="locus",
            allele_col_name="allele",
            sample_ids=["a", "b"],
            reference_sample_ids=[],
        )

        expected_n_loci_used = np.ma.masked_array(
            [[0, 1], [1, 0]],
            mask=[[True, False], [False, True]],
            fill_value=0,
            dtype=np.int8,
        )

        expected_scores = np.ma.masked_array(
            [[0, 0], [0, 0]],
            mask=[[True, False], [False, True]],
            fill_value=0,
            dtype=np.float64,
        )

        assert_np_arrays_equal(observed_n_loci_used, expected_n_loci_used)
        assert_np_arrays_equal(observed_scores, expected_scores)

    def test_compute_both_references(self):
        alleles = pd.DataFrame(
            [
                {"id": "a", "locus": "csf1po", "allele": "11"},
                {"id": "b", "locus": "csf1po", "allele": "12"},
            ],
            dtype="category",
        )

        observed_n_loci_used, observed_scores = compute_scores(
            alleles,
            sample_id_col_name="id",
            locus_col_name="locus",
            allele_col_name="allele",
            sample_ids=["a", "b"],
            reference_sample_ids=["a", "b"],
        )

        expected_n_loci_used = np.ma.masked_array(
            [[0, 0], [0, 0]],
            mask=[[True, True], [True, True]],
            fill_value=0,
            dtype=np.int8,
        )

        expected_scores = np.ma.masked_array(
            [[0, 0], [0, 0]],
            mask=[[True, True], [True, True]],
            fill_value=0,
            dtype=np.float64,
        )

        assert_np_arrays_equal(observed_n_loci_used, expected_n_loci_used)
        assert_np_arrays_equal(observed_scores, expected_scores)

    def test_compute_vs_references_no_allele_overlap(self):
        alleles = pd.DataFrame(
            [
                {"id": "a", "locus": "csf1po", "allele": "11"},
                {"id": "b", "locus": "csf1po", "allele": "12"},
            ],
            dtype="category",
        )

        observed_n_loci_used, observed_scores = compute_scores(
            alleles,
            sample_id_col_name="id",
            locus_col_name="locus",
            allele_col_name="allele",
            sample_ids=["a", "b"],
            reference_sample_ids=["a"],
        )

        expected_n_loci_used = np.ma.masked_array(
            [[0, 0], [1, 0]],
            mask=[[True, True], [False, True]],
            fill_value=0,
            dtype=np.int8,
        )

        expected_scores = np.ma.masked_array(
            [[0, 0], [0, 0]],
            mask=[[True, True], [False, True]],
            fill_value=0,
            dtype=np.float64,
        )

        assert_np_arrays_equal(observed_n_loci_used, expected_n_loci_used)
        assert_np_arrays_equal(observed_scores, expected_scores)

    def test_compute_vs_references_half_overlap(self):
        alleles = pd.DataFrame(
            [
                {"id": "a", "locus": "csf1po", "allele": "11"},
                {"id": "a", "locus": "csf1po", "allele": "12"},
                {"id": "b", "locus": "csf1po", "allele": "12"},
            ],
            dtype="category",
        )

        observed_n_loci_used, observed_scores = compute_scores(
            alleles,
            sample_id_col_name="id",
            locus_col_name="locus",
            allele_col_name="allele",
            sample_ids=["a", "b"],
            reference_sample_ids=["a"],
        )

        expected_n_loci_used = np.ma.masked_array(
            [[0, 0], [1, 0]],
            mask=[[True, True], [False, True]],
            fill_value=0,
            dtype=np.int8,
        )

        expected_scores = np.ma.masked_array(
            [[0, 0], [0.5, 0]],
            mask=[[True, True], [False, True]],
            fill_value=0,
            dtype=np.float64,
        )

        assert_np_arrays_equal(observed_n_loci_used, expected_n_loci_used)
        assert_np_arrays_equal(observed_scores, expected_scores)

    def test_compute_vs_references_half_overlap_converse(self):
        alleles = pd.DataFrame(
            [
                {"id": "a", "locus": "csf1po", "allele": "11"},
                {"id": "a", "locus": "csf1po", "allele": "12"},
                {"id": "b", "locus": "csf1po", "allele": "12"},
            ],
            dtype="category",
        )

        observed_n_loci_used, observed_scores = compute_scores(
            alleles,
            sample_id_col_name="id",
            locus_col_name="locus",
            allele_col_name="allele",
            sample_ids=["a", "b"],
            reference_sample_ids=["b"],
        )

        expected_n_loci_used = np.ma.masked_array(
            [[0, 1], [0, 0]],
            mask=[[True, False], [True, True]],
            fill_value=0,
            dtype=np.int8,
        )

        expected_scores = np.ma.masked_array(
            [[0, 1.0], [0, 0]],
            mask=[[True, False], [True, True]],
            fill_value=0,
            dtype=np.float64,
        )

        assert_np_arrays_equal(observed_n_loci_used, expected_n_loci_used)
        assert_np_arrays_equal(observed_scores, expected_scores)

    def test_compute_vs_references_full_allele_overlap(self):
        alleles = pd.DataFrame(
            [
                {"id": "a", "locus": "csf1po", "allele": "12"},
                {"id": "b", "locus": "csf1po", "allele": "12"},
                {"id": "a", "locus": "fga", "allele": "8"},
                {"id": "b", "locus": "fga", "allele": "8"},
            ],
            dtype="category",
        )

        observed_n_loci_used, observed_scores = compute_scores(
            alleles,
            sample_id_col_name="id",
            locus_col_name="locus",
            allele_col_name="allele",
            sample_ids=["a", "b"],
            reference_sample_ids=["a"],
        )

        expected_n_loci_used = np.ma.masked_array(
            [[0, 0], [2, 0]],
            mask=[[True, True], [False, True]],
            fill_value=0,
            dtype=np.int8,
        )

        expected_scores = np.ma.masked_array(
            [[0, 0], [1.0, 0]],
            mask=[[True, True], [False, True]],
            fill_value=0,
            dtype=np.float64,
        )

        assert_np_arrays_equal(observed_n_loci_used, expected_n_loci_used)
        assert_np_arrays_equal(observed_scores, expected_scores)


class TestScoresToDataFrame:
    def test_tanabe_scores_array_to_df(self):
        alleles = pd.DataFrame(
            [
                # partial overlaps
                {"id": "a", "locus": "csf1po", "allele": "11"},
                {"id": "a", "locus": "csf1po", "allele": "12"},
                {"id": "b", "locus": "csf1po", "allele": "12"},
                {"id": "b", "locus": "csf1po", "allele": "9"},
                {"id": "c", "locus": "csf1po", "allele": "9"},
                # overlap, but no allele for "a"
                {"id": "b", "locus": "d13s317", "allele": "7.1"},
                {"id": "c", "locus": "d13s317", "allele": "7.1"},
                # perfect overlap
                {"id": "a", "locus": "fga", "allele": "8"},
                {"id": "b", "locus": "fga", "allele": "8"},
                {"id": "c", "locus": "fga", "allele": "8"},
                # singular observation
                {"id": "c", "locus": "penta_d", "allele": "12"},
                # no overlap
                {"id": "a", "locus": "penta_e", "allele": "5"},
                {"id": "b", "locus": "penta_e", "allele": "5.1"},
                {"id": "c", "locus": "penta_e", "allele": "5.2"},
                # perfect multi-allelic overlap
                {"id": "a", "locus": "tpox", "allele": "10"},
                {"id": "a", "locus": "tpox", "allele": "12"},
                {"id": "b", "locus": "tpox", "allele": "10"},
                {"id": "b", "locus": "tpox", "allele": "12"},
                {"id": "c", "locus": "tpox", "allele": "10"},
                {"id": "c", "locus": "tpox", "allele": "12"},
                # profile sharing no alleles with others
                {"id": "d", "locus": "d7s820", "allele": "15"},
            ],
            dtype="category",
        )

        sample_ids = ["a", "b", "c", "d"]

        n_loci_used, scores = compute_scores(
            df=alleles,
            sample_id_col_name="id",
            locus_col_name="locus",
            allele_col_name="allele",
            sample_ids=sample_ids,
        )

        observed = scores_array_to_df(
            n_loci_used=n_loci_used,
            scores=scores,
            sample_id_col_name="id",
            sample_ids=sample_ids,
        )

        expected = pd.DataFrame(
            [
                {"id1": "a", "id2": "b", "n_loci_used": 4, "score": 8 / 12},
                {"id1": "a", "id2": "c", "n_loci_used": 4, "score": 6 / 11},
                {"id1": "a", "id2": "d", "n_loci_used": 0, "score": np.NaN},
                {"id1": "b", "id2": "c", "n_loci_used": 5, "score": 10 / 13},
                {"id1": "b", "id2": "d", "n_loci_used": 0, "score": np.NaN},
                {"id1": "c", "id2": "d", "n_loci_used": 0, "score": np.NaN},
            ]
        ).astype({"n_loci_used": "uint8", "score": "Float64"})

        expected["id1"] = pd.Categorical(
            expected["id1"], categories=["a", "b", "c", "d"], ordered=True
        )
        expected["id2"] = pd.Categorical(
            expected["id2"], categories=["a", "b", "c", "d"], ordered=True
        )

        pd.testing.assert_frame_equal(observed, expected)

    def test_tanabe_scores_array_to_full_df(self):
        alleles = pd.DataFrame(
            [
                # partial overlaps
                {"id": "a", "locus": "csf1po", "allele": "11"},
                {"id": "a", "locus": "csf1po", "allele": "12"},
                {"id": "b", "locus": "csf1po", "allele": "12"},
                {"id": "b", "locus": "csf1po", "allele": "9"},
                {"id": "c", "locus": "csf1po", "allele": "9"},
                # overlap, but no allele for "a"
                {"id": "b", "locus": "d13s317", "allele": "7.1"},
                {"id": "c", "locus": "d13s317", "allele": "7.1"},
                # perfect overlap
                {"id": "a", "locus": "fga", "allele": "8"},
                {"id": "b", "locus": "fga", "allele": "8"},
                {"id": "c", "locus": "fga", "allele": "8"},
                # singular observation
                {"id": "c", "locus": "penta_d", "allele": "12"},
                # no overlap
                {"id": "a", "locus": "penta_e", "allele": "5"},
                {"id": "b", "locus": "penta_e", "allele": "5.1"},
                {"id": "c", "locus": "penta_e", "allele": "5.2"},
                # perfect multi-allelic overlap
                {"id": "a", "locus": "tpox", "allele": "10"},
                {"id": "a", "locus": "tpox", "allele": "12"},
                {"id": "b", "locus": "tpox", "allele": "10"},
                {"id": "b", "locus": "tpox", "allele": "12"},
                {"id": "c", "locus": "tpox", "allele": "10"},
                {"id": "c", "locus": "tpox", "allele": "12"},
                # profile sharing no alleles with others
                {"id": "d", "locus": "d7s820", "allele": "15"},
            ],
            dtype="category",
        )

        sample_ids = ["a", "b", "c", "d"]

        n_loci_used, scores = compute_scores(
            df=alleles,
            sample_id_col_name="id",
            locus_col_name="locus",
            allele_col_name="allele",
            sample_ids=sample_ids,
        )

        observed = scores_array_to_df(
            n_loci_used=n_loci_used,
            scores=scores,
            sample_id_col_name="id",
            sample_ids=sample_ids,
            full=True,
        )

        expected = pd.DataFrame(
            [
                {"id1": "a", "id2": "b", "n_loci_used": 4, "score": 8 / 12},
                {"id1": "a", "id2": "c", "n_loci_used": 4, "score": 6 / 11},
                {"id1": "a", "id2": "d", "n_loci_used": 0, "score": np.NaN},
                {"id1": "b", "id2": "a", "n_loci_used": 4, "score": 8 / 12},
                {"id1": "b", "id2": "c", "n_loci_used": 5, "score": 10 / 13},
                {"id1": "b", "id2": "d", "n_loci_used": 0, "score": np.NaN},
                {"id1": "c", "id2": "a", "n_loci_used": 4, "score": 6 / 11},
                {"id1": "c", "id2": "b", "n_loci_used": 5, "score": 10 / 13},
                {"id1": "c", "id2": "d", "n_loci_used": 0, "score": np.NaN},
                {"id1": "d", "id2": "a", "n_loci_used": 0, "score": np.NaN},
                {"id1": "d", "id2": "b", "n_loci_used": 0, "score": np.NaN},
                {"id1": "d", "id2": "c", "n_loci_used": 0, "score": np.NaN},
            ]
        ).astype({"n_loci_used": "uint8", "score": "Float64"})

        expected["id1"] = pd.Categorical(
            expected["id1"], categories=["a", "b", "c", "d"], ordered=True
        )
        expected["id2"] = pd.Categorical(
            expected["id2"], categories=["a", "b", "c", "d"], ordered=True
        )

        pd.testing.assert_frame_equal(observed, expected)

    def test_mvr_scores_array_to_df(self):
        alleles = pd.DataFrame(
            [
                # partial overlaps
                {"id": "a", "locus": "csf1po", "allele": "11"},
                {"id": "a", "locus": "csf1po", "allele": "12"},
                {"id": "b", "locus": "csf1po", "allele": "12"},
                {"id": "b", "locus": "csf1po", "allele": "9"},
                {"id": "c", "locus": "csf1po", "allele": "9"},
                # overlap, but no allele for "a"
                {"id": "b", "locus": "d13s317", "allele": "7.1"},
                {"id": "c", "locus": "d13s317", "allele": "7.1"},
                # perfect overlap
                {"id": "a", "locus": "fga", "allele": "8"},
                {"id": "b", "locus": "fga", "allele": "8"},
                {"id": "c", "locus": "fga", "allele": "8"},
                # singular observation
                {"id": "c", "locus": "penta_d", "allele": "12"},
                # no overlap
                {"id": "a", "locus": "penta_e", "allele": "5"},
                {"id": "b", "locus": "penta_e", "allele": "5.1"},
                {"id": "c", "locus": "penta_e", "allele": "5.2"},
                # perfect multi-allelic overlap
                {"id": "a", "locus": "tpox", "allele": "10"},
                {"id": "a", "locus": "tpox", "allele": "12"},
                {"id": "b", "locus": "tpox", "allele": "10"},
                {"id": "b", "locus": "tpox", "allele": "12"},
                {"id": "c", "locus": "tpox", "allele": "10"},
                {"id": "c", "locus": "tpox", "allele": "12"},
                # profile sharing no alleles with others
                {"id": "d", "locus": "d7s820", "allele": "15"},
            ],
            dtype="category",
        )

        sample_ids = ["a", "b", "c", "d"]
        reference_sample_ids = ["a", "c"]

        n_loci_used, scores = compute_scores(
            df=alleles,
            sample_id_col_name="id",
            locus_col_name="locus",
            allele_col_name="allele",
            sample_ids=sample_ids,
            reference_sample_ids=reference_sample_ids,
        )

        observed = scores_array_to_df(
            n_loci_used=n_loci_used,
            scores=scores,
            sample_id_col_name="id",
            sample_ids=sample_ids,
            reference_sample_ids=reference_sample_ids,
        )

        expected = pd.DataFrame(
            [
                {"id1": "b", "id2": "a", "n_loci_used": 4, "score": 4 / 6},
                {"id1": "b", "id2": "c", "n_loci_used": 6, "score": 5 / 7},
                {"id1": "b", "id2": "d", "n_loci_used": 0, "score": np.NaN},
                {"id1": "d", "id2": "a", "n_loci_used": 4, "score": 0},
                {"id1": "d", "id2": "c", "n_loci_used": 6, "score": 0},
            ]
        ).astype({"n_loci_used": "uint8", "score": "Float64"})

        expected["id1"] = pd.Categorical(
            expected["id1"], categories=["a", "b", "c", "d"], ordered=True
        )
        expected["id2"] = pd.Categorical(
            expected["id2"], categories=["a", "b", "c", "d"], ordered=True
        )

        pd.testing.assert_frame_equal(observed, expected)

    def test_mvr_scores_array_to_full_df(self):
        alleles = pd.DataFrame(
            [
                # partial overlaps
                {"id": "a", "locus": "csf1po", "allele": "11"},
                {"id": "a", "locus": "csf1po", "allele": "12"},
                {"id": "b", "locus": "csf1po", "allele": "12"},
                {"id": "b", "locus": "csf1po", "allele": "9"},
                {"id": "c", "locus": "csf1po", "allele": "9"},
                # overlap, but no allele for "a"
                {"id": "b", "locus": "d13s317", "allele": "7.1"},
                {"id": "c", "locus": "d13s317", "allele": "7.1"},
                # perfect overlap
                {"id": "a", "locus": "fga", "allele": "8"},
                {"id": "b", "locus": "fga", "allele": "8"},
                {"id": "c", "locus": "fga", "allele": "8"},
                # singular observation
                {"id": "c", "locus": "penta_d", "allele": "12"},
                # no overlap
                {"id": "a", "locus": "penta_e", "allele": "5"},
                {"id": "b", "locus": "penta_e", "allele": "5.1"},
                {"id": "c", "locus": "penta_e", "allele": "5.2"},
                # perfect multi-allelic overlap
                {"id": "a", "locus": "tpox", "allele": "10"},
                {"id": "a", "locus": "tpox", "allele": "12"},
                {"id": "b", "locus": "tpox", "allele": "10"},
                {"id": "b", "locus": "tpox", "allele": "12"},
                {"id": "c", "locus": "tpox", "allele": "10"},
                {"id": "c", "locus": "tpox", "allele": "12"},
                # profile sharing no alleles with others
                {"id": "d", "locus": "d7s820", "allele": "15"},
            ],
            dtype="category",
        )

        sample_ids = ["a", "b", "c", "d"]
        reference_sample_ids = ["a", "c"]

        n_loci_used, scores = compute_scores(
            df=alleles,
            sample_id_col_name="id",
            locus_col_name="locus",
            allele_col_name="allele",
            sample_ids=sample_ids,
            reference_sample_ids=reference_sample_ids,
        )

        observed = scores_array_to_df(
            n_loci_used=n_loci_used,
            scores=scores,
            sample_id_col_name="id",
            sample_ids=sample_ids,
            reference_sample_ids=reference_sample_ids,
            full=True,
        )

        expected = pd.DataFrame(
            [
                {"id1": "b", "id2": "a", "n_loci_used": 4, "score": 4 / 6},
                {"id1": "b", "id2": "c", "n_loci_used": 6, "score": 5 / 7},
                {"id1": "b", "id2": "d", "n_loci_used": 0, "score": np.NaN},
                {"id1": "d", "id2": "a", "n_loci_used": 4, "score": 0},
                {"id1": "d", "id2": "b", "n_loci_used": 0, "score": np.NaN},
                {"id1": "d", "id2": "c", "n_loci_used": 6, "score": 0},
            ]
        ).astype({"n_loci_used": "uint8", "score": "Float64"})

        expected["id1"] = pd.Categorical(
            expected["id1"], categories=["a", "b", "c", "d"], ordered=True
        )
        expected["id2"] = pd.Categorical(
            expected["id2"], categories=["a", "b", "c", "d"], ordered=True
        )

        pd.testing.assert_frame_equal(observed, expected)
