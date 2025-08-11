from __future__ import annotations

import numpy as np
import pandas as pd

from str_sim_scorer.utils import (
    collect_alleles,
    compute_tanabe_scores,
    count_common_loci,
    count_matching_alleles,
    scores_array_to_df,
)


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

        df = df.sort_values("id")
        df["id"] = df["id"].astype("category")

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
        ).astype("category")

        pd.testing.assert_frame_equal(observed, expected)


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
            locus_names=[
                "csf1po",
                "d13s317",
                "fga",
                "penta_d",
                "penta_e",
                "tpox",
                "d7s820",
                "unobserved_locus_in_all",
            ],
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

        np.testing.assert_array_equal(observed, expected)


class TestCountCommonLoci:
    def test_count_common_loci(self):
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

        common_loci, n_total_alleles = count_common_loci(
            alleles,
            sample_id_col_name="id",
            locus_col_name="locus",
            sample_ids=["a", "b", "c", "d"],
            locus_names=[
                "csf1po",
                "d13s317",
                "fga",
                "penta_d",
                "penta_e",
                "tpox",
                "d7s820",
                "unobserved_locus_in_all",
            ],
        )

        expected_common_loci = np.array(
            [
                [4, 4, 4, 0],
                [4, 5, 5, 0],
                [4, 5, 6, 0],
                [0, 0, 0, 1],
            ],
            dtype=np.uint16,
        )

        expected_n_total_alleles = np.array(
            [
                [12, 12, 11, 0],
                [12, 14, 13, 0],
                [11, 13, 14, 0],
                [0, 0, 0, 2],
            ],
            dtype=np.uint16,
        )

        np.testing.assert_array_equal(common_loci, expected_common_loci)
        np.testing.assert_array_equal(n_total_alleles, expected_n_total_alleles)


class TestTanabeScore:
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

        matching_alleles = count_matching_alleles(
            alleles,
            sample_id_col_name="id",
            locus_col_name="locus",
            allele_col_name="allele",
            sample_ids=["a", "b", "c", "d"],
            locus_names=[
                "csf1po",
                "d13s317",
                "fga",
                "penta_d",
                "penta_e",
                "tpox",
                "d7s820",
                "unobserved_locus_in_all",
            ],
        )

        common_loci, n_total_alleles = count_common_loci(
            alleles,
            sample_id_col_name="id",
            locus_col_name="locus",
            sample_ids=["a", "b", "c", "d"],
            locus_names=[
                "csf1po",
                "d13s317",
                "fga",
                "penta_d",
                "penta_e",
                "tpox",
                "d7s820",
                "unobserved_locus_in_all",
            ],
        )

        observed = compute_tanabe_scores(matching_alleles, n_total_alleles)

        expected = np.array(
            [
                [1, 8 / 12, 6 / 11, 0],
                [8 / 12, 1, 10 / 13, 0],
                [6 / 11, 10 / 13, 1, 0],
                [0, 0, 0, 1],
            ],
            dtype=np.float64,
        )

        np.testing.assert_array_equal(observed, expected)


class TestScoresToDataFrame:
    def test_scores_array_to_df(self):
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

        n_matching_alleles = count_matching_alleles(
            alleles,
            sample_id_col_name="id",
            locus_col_name="locus",
            allele_col_name="allele",
            sample_ids=["a", "b", "c", "d"],
            locus_names=[
                "csf1po",
                "d13s317",
                "fga",
                "penta_d",
                "penta_e",
                "tpox",
                "d7s820",
                "unobserved_locus_in_all",
            ],
        )

        n_common_loci, n_total_alleles = count_common_loci(
            alleles,
            sample_id_col_name="id",
            locus_col_name="locus",
            sample_ids=["a", "b", "c", "d"],
            locus_names=[
                "csf1po",
                "d13s317",
                "fga",
                "penta_d",
                "penta_e",
                "tpox",
                "d7s820",
                "unobserved_locus_in_all",
            ],
        )

        tanabe_scores = compute_tanabe_scores(n_matching_alleles, n_total_alleles)

        observed = scores_array_to_df(
            sample_id_col_name="id",
            sample_ids=sample_ids,
            n_common_loci=n_common_loci,
            n_matching_alleles=n_matching_alleles,
            n_total_alleles=n_total_alleles,
            tanabe_scores=tanabe_scores,
            symmetric=False,
        )

        expected = pd.DataFrame(
            [
                {
                    "id1": "a",
                    "id2": "b",
                    "n_common_loci": 4,
                    "n_matching_alleles": 4,
                    "n_total_alleles": 12,
                    "tanabe_score": 8 / 12,
                },
                {
                    "id1": "a",
                    "id2": "c",
                    "n_common_loci": 4,
                    "n_matching_alleles": 3,
                    "n_total_alleles": 11,
                    "tanabe_score": 6 / 11,
                },
                {
                    "id1": "a",
                    "id2": "d",
                    "n_common_loci": 0,
                    "n_matching_alleles": 0,
                    "n_total_alleles": 0,
                    "tanabe_score": 0,
                },
                {
                    "id1": "b",
                    "id2": "c",
                    "n_common_loci": 5,
                    "n_matching_alleles": 5,
                    "n_total_alleles": 13,
                    "tanabe_score": 10 / 13,
                },
                {
                    "id1": "b",
                    "id2": "d",
                    "n_common_loci": 0,
                    "n_matching_alleles": 0,
                    "n_total_alleles": 0,
                    "tanabe_score": 0,
                },
                {
                    "id1": "c",
                    "id2": "d",
                    "n_common_loci": 0,
                    "n_matching_alleles": 0,
                    "n_total_alleles": 0,
                    "tanabe_score": 0,
                },
            ]
        ).astype(
            {
                "n_common_loci": "uint8",
                "n_matching_alleles": "uint8",
                "n_total_alleles": "uint8",
                "tanabe_score": "float64",
            }
        )

        expected["id1"] = pd.Categorical(
            expected["id1"], categories=["a", "b", "c", "d"]
        )
        expected["id2"] = pd.Categorical(
            expected["id2"], categories=["a", "b", "c", "d"]
        )

        pd.testing.assert_frame_equal(observed, expected)

    def test_scores_array_to_df_symmetric(self):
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

        n_matching_alleles = count_matching_alleles(
            alleles,
            sample_id_col_name="id",
            locus_col_name="locus",
            allele_col_name="allele",
            sample_ids=["a", "b", "c", "d"],
            locus_names=[
                "csf1po",
                "d13s317",
                "fga",
                "penta_d",
                "penta_e",
                "tpox",
                "d7s820",
                "unobserved_locus_in_all",
            ],
        )

        n_common_loci, n_total_alleles = count_common_loci(
            alleles,
            sample_id_col_name="id",
            locus_col_name="locus",
            sample_ids=["a", "b", "c", "d"],
            locus_names=[
                "csf1po",
                "d13s317",
                "fga",
                "penta_d",
                "penta_e",
                "tpox",
                "d7s820",
                "unobserved_locus_in_all",
            ],
        )

        tanabe_scores = compute_tanabe_scores(n_matching_alleles, n_total_alleles)

        observed = scores_array_to_df(
            sample_id_col_name="id",
            sample_ids=sample_ids,
            n_common_loci=n_common_loci,
            n_matching_alleles=n_matching_alleles,
            n_total_alleles=n_total_alleles,
            tanabe_scores=tanabe_scores,
            symmetric=True,
        )

        expected = pd.DataFrame(
            [
                {
                    "id1": "a",
                    "id2": "b",
                    "n_common_loci": 4,
                    "n_matching_alleles": 4,
                    "n_total_alleles": 12,
                    "tanabe_score": 8 / 12,
                },
                {
                    "id1": "a",
                    "id2": "c",
                    "n_common_loci": 4,
                    "n_matching_alleles": 3,
                    "n_total_alleles": 11,
                    "tanabe_score": 6 / 11,
                },
                {
                    "id1": "a",
                    "id2": "d",
                    "n_common_loci": 0,
                    "n_matching_alleles": 0,
                    "n_total_alleles": 0,
                    "tanabe_score": 0,
                },
                {
                    "id1": "b",
                    "id2": "c",
                    "n_common_loci": 5,
                    "n_matching_alleles": 5,
                    "n_total_alleles": 13,
                    "tanabe_score": 10 / 13,
                },
                {
                    "id1": "b",
                    "id2": "d",
                    "n_common_loci": 0,
                    "n_matching_alleles": 0,
                    "n_total_alleles": 0,
                    "tanabe_score": 0,
                },
                {
                    "id1": "c",
                    "id2": "d",
                    "n_common_loci": 0,
                    "n_matching_alleles": 0,
                    "n_total_alleles": 0,
                    "tanabe_score": 0,
                },
                {
                    "id1": "d",
                    "id2": "c",
                    "n_common_loci": 0,
                    "n_matching_alleles": 0,
                    "n_total_alleles": 0,
                    "tanabe_score": 0,
                },
                {
                    "id1": "d",
                    "id2": "b",
                    "n_common_loci": 0,
                    "n_matching_alleles": 0,
                    "n_total_alleles": 0,
                    "tanabe_score": 0,
                },
                {
                    "id1": "c",
                    "id2": "b",
                    "n_common_loci": 5,
                    "n_matching_alleles": 5,
                    "n_total_alleles": 13,
                    "tanabe_score": 10 / 13,
                },
                {
                    "id1": "d",
                    "id2": "a",
                    "n_common_loci": 0,
                    "n_matching_alleles": 0,
                    "n_total_alleles": 0,
                    "tanabe_score": 0,
                },
                {
                    "id1": "c",
                    "id2": "a",
                    "n_common_loci": 4,
                    "n_matching_alleles": 3,
                    "n_total_alleles": 11,
                    "tanabe_score": 6 / 11,
                },
                {
                    "id1": "b",
                    "id2": "a",
                    "n_common_loci": 4,
                    "n_matching_alleles": 4,
                    "n_total_alleles": 12,
                    "tanabe_score": 8 / 12,
                },
            ]
        ).astype(
            {
                "n_common_loci": "uint8",
                "n_matching_alleles": "uint8",
                "n_total_alleles": "uint8",
                "tanabe_score": "float64",
            }
        )

        expected["id1"] = pd.Categorical(
            expected["id1"], categories=["a", "b", "c", "d"]
        )
        expected["id2"] = pd.Categorical(
            expected["id2"], categories=["a", "b", "c", "d"]
        )

        pd.testing.assert_frame_equal(observed, expected)
