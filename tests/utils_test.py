import pandas as pd

from strqc.utils import collect_alleles


class TestCollectAlleles:
    def test_collect_alleles(self):
        str_profile = pd.DataFrame(
            [
                {
                    "id": "a",
                    "source_group": "WGS Inferred",
                    "csf1po": "11, 12",
                    "d13s317": "10",
                    "d16s539": pd.NA,
                    "d18s51": pd.NA,
                    "d21s11": "1",
                    "d3s1358": "15,14",  # no space between alleles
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
                    "penta_d": "9,",  # invalid (trailing comma)
                    "penta_e": pd.NA,
                    "th01": pd.NA,
                    "tpox": pd.NA,
                },
            ]
        )

        observed = collect_alleles(str_profile)

        expected = pd.DataFrame(
            [
                {"id": "a", "locus": "csf1po", "allele": "11"},
                {"id": "a", "locus": "csf1po", "allele": "12"},
                {"id": "a", "locus": "d13s317", "allele": "10"},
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
            check_dtype=False,  # TODO
        )
