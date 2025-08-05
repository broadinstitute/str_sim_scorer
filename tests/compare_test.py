from __future__ import annotations

import numpy as np
import pandas as pd

from str_sim_scorer import compare


class TestCompare:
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

        observed = compare(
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
            output="array",
        )

        expected = {
            "shared_alleles": np.array([[8, 1], [1, 6]]),
            "common_loci": np.array([[16, 8], [8, 12]]),
            "tanabe_scores": np.array([[1.0, 0.25], [0.25, 1.0]]),
            "names": ["a", "b"],
        }

        np.testing.assert_array_equal(
            observed["shared_alleles"], expected["shared_alleles"]
        )

        np.testing.assert_array_equal(observed["common_loci"], expected["common_loci"])

        np.testing.assert_array_equal(
            observed["tanabe_scores"], expected["tanabe_scores"]
        )

        np.testing.assert_array_equal(observed["names"], expected["names"])

    def test_compare_two_profiles_as_df(self):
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

        observed = compare(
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
            output="df",
        )

        expected = pd.DataFrame(
            [
                {
                    "id1": "a",
                    "id2": "b",
                    # csf1po-12 is only shared allele
                    "shared_alleles": 1,
                    # csf1po*2+csf1po*2, d21s11+d21s11*3
                    "common_loci": 8,
                    # 2*1/8
                    "tanabe_score": 0.25,
                },
            ]
        ).astype(
            {
                "shared_alleles": "uint8",
                "common_loci": "uint8",
                "tanabe_score": "float64",
            }
        )

        expected["id1"] = pd.Categorical(expected["id1"], categories=["a", "b"])
        expected["id2"] = pd.Categorical(expected["id2"], categories=["a", "b"])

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

        observed = compare(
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
            output="symmetric_df",
        )

        expected = pd.DataFrame(
            [
                {
                    "id1": "a",
                    "id2": "b",
                    "shared_alleles": 1,
                    "common_loci": 8,
                    "tanabe_score": 0.25,
                },
                {
                    "id1": "b",
                    "id2": "a",
                    "shared_alleles": 1,
                    "common_loci": 8,
                    "tanabe_score": 0.25,
                },
            ]
        ).astype(
            {
                "shared_alleles": "uint8",
                "common_loci": "uint8",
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

        observed = compare(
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
            output="df",
        )

        expected = pd.DataFrame(
            [
                {
                    "id1": "a",
                    "id2": "b",
                    # csf1po-12 is only shared allele
                    "shared_alleles": 1,
                    # csf1po*2+csf1po*2, d21s11+d21s11*3
                    "common_loci": 8,
                    # 2*1/8
                    "tanabe_score": 0.25,
                },
                {
                    "id1": "a",
                    "id2": "c",
                    # csf1po-12 is only shared allele
                    "shared_alleles": 1,
                    # csf1po*2+csf1po*2
                    "common_loci": 4,
                    # 2*1/4
                    "tanabe_score": 0.5,
                },
                {
                    "id1": "b",
                    "id2": "c",
                    # csf1po*2, penta_d
                    "shared_alleles": 3,
                    # csf1po*4+penta_d*2
                    "common_loci": 6,
                    # 2*1/8
                    "tanabe_score": 1.0,
                },
            ]
        ).astype(
            {
                "shared_alleles": "uint8",
                "common_loci": "uint8",
                "tanabe_score": "float64",
            }
        )

        expected["id1"] = pd.Categorical(expected["id1"], categories=["a", "b", "c"])
        expected["id2"] = pd.Categorical(expected["id2"], categories=["a", "b", "c"])

        pd.testing.assert_frame_equal(observed, expected)
