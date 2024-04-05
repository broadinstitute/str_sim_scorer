from __future__ import annotations

import pandas as pd

from str_sim_scorer.utils import (
    collect_alleles,
    count_common_markers,
    count_overlaps,
    reflect_tanabe_scores,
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
            id_col_name="id",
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
            observed,
            expected,
            check_names=False,
            check_categorical=False,
            check_dtype=False,
        )


class TestCountSharedAlleles:
    def test_count_shared_alleles(self):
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

        observed = count_overlaps(
            alleles,
            pivot_index_cols=["locus", "allele"],
            id_col_name="id",
            overlap_col_name="n_shared_alleles",
        )

        expected = pd.DataFrame(
            [
                # csf1po, fga, tpox*2
                {"n_shared_alleles": 4, "id1": "a", "id2": "b"},
                # fga, tpox*2
                {"n_shared_alleles": 3, "id1": "a", "id2": "c"},
                {"n_shared_alleles": 0, "id1": "a", "id2": "d"},
                # csf1po, d13s317, fga, tpox*2
                {"n_shared_alleles": 5, "id1": "b", "id2": "c"},
                {"n_shared_alleles": 0, "id1": "b", "id2": "d"},
                {"n_shared_alleles": 0, "id1": "c", "id2": "d"},
            ]
        )

        pd.testing.assert_frame_equal(
            observed,
            expected,
            check_names=False,
            check_categorical=False,
            check_dtype=False,
        )


class TestCountCommonMarkers:
    def test_count_common_markers(self):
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

        observed = count_common_markers(alleles)

        expected = pd.DataFrame(
            [
                # csf1po*4, fga*2, penta_e*2, tpox*4
                {"n_common_markers": 12, "id1": "a", "id2": "b"},
                # csf1po*3, fga*2, penta_e*2, tpox*4
                {"n_common_markers": 11, "id1": "a", "id2": "c"},
                # (none)
                {"n_common_markers": 0, "id1": "a", "id2": "d"},
                # csf1po*3, d13s317*2, fga*2, penta_e*2, tpox*4
                {"n_common_markers": 13, "id1": "b", "id2": "c"},
                # (none)
                {"n_common_markers": 0, "id1": "b", "id2": "d"},
                {"n_common_markers": 0, "id1": "c", "id2": "d"},
            ]
        )

        pd.testing.assert_frame_equal(
            observed,
            expected,
            check_names=False,
            check_categorical=False,
            check_dtype=False,
        )


class TestReflectTanabeScores:
    def test_reflect_tanabe_scores(self):
        tanabe_scores = pd.DataFrame(
            [
                {
                    "id1": "a",
                    "id2": "b",
                    "n_shared_alleles": 1,
                    "n_common_markers": 8,
                    "tanabe": 0.25,
                },
                {
                    "id1": "a",
                    "id2": "c",
                    "n_shared_alleles": 0,
                    "n_common_markers": 8,
                    "tanabe": 0,
                },
                {
                    "id1": "b",
                    "id2": "c",
                    "n_shared_alleles": 6,
                    "n_common_markers": 10,
                    "tanabe": 0.6,
                },
            ]
        )

        observed = reflect_tanabe_scores(tanabe_scores)

        expected = pd.DataFrame(
            [
                {
                    "id1": "a",
                    "id2": "b",
                    "n_shared_alleles": 1,
                    "n_common_markers": 8,
                    "tanabe": 0.25,
                },
                {
                    "id1": "a",
                    "id2": "c",
                    "n_shared_alleles": 0,
                    "n_common_markers": 8,
                    "tanabe": 0,
                },
                {
                    "id1": "b",
                    "id2": "c",
                    "n_shared_alleles": 6,
                    "n_common_markers": 10,
                    "tanabe": 0.6,
                },
                {
                    "id1": "b",
                    "id2": "a",
                    "n_shared_alleles": 1,
                    "n_common_markers": 8,
                    "tanabe": 0.25,
                },
                {
                    "id1": "c",
                    "id2": "a",
                    "n_shared_alleles": 0,
                    "n_common_markers": 8,
                    "tanabe": 0,
                },
                {
                    "id1": "c",
                    "id2": "b",
                    "n_shared_alleles": 6,
                    "n_common_markers": 10,
                    "tanabe": 0.6,
                },
            ]
        )

        pd.testing.assert_frame_equal(
            observed,
            expected,
            check_names=False,
            check_categorical=False,
            check_dtype=False,
        )
