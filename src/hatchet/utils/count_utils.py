from importlib.resources import path

import numpy as np
import pandas as pd
from numpy.typing import NDArray

import hatchet.data
from hatchet.utils import Supporting as sp


def load_centromere_table(chromosomes, ref_version, use_chr):
    # Read in centromere locations table
    with path(hatchet.data, f"{ref_version}.centromeres.txt") as centromeres:
        centromeres = pd.read_table(
            centromeres,
            header=None,
            names=["CHR", "START", "END", "NAME", "gieStain"],
            dtype={"CHR": "string", "gieStain": "category"},
            usecols=["CHR", "START", "END", "gieStain"],
        )

    centromeres = centromeres.loc[centromeres["gieStain"] == "acen"]

    group_size_transform = centromeres.groupby("CHR", sort=False).transform("size")
    centromeres = centromeres.loc[group_size_transform == 2]

    chrom_grouped = centromeres.groupby("CHR", sort=False)
    centromeres = centromeres.loc[chrom_grouped["START"].transform("max") == chrom_grouped["END"].transform("min")]

    centromeres["CHR"] = centromeres["CHR"].str.removeprefix("chr")
    if use_chr:
        centromeres["CHR"] = "chr" + centromeres["CHR"]

    chroms_in_table = set(centromeres["CHR"].unique())
    requested_chroms = set(chromosomes)
    missing_chroms = requested_chroms - chroms_in_table

    if len(missing_chroms) > 0:
        mising_chrom_string = "\n\t- " + "\n\t- ".join(missing_chroms)
        main_err_msg = (
            "Following chromosome(s) not found in centromeres file. Inspect file provided as -C argument:{}\n"
        )
        raise ValueError(sp.error(main_err_msg.format(mising_chrom_string)))

    dict_df = centromeres.groupby("CHR", sort=False).agg(START=("START", "min"), END=("END", "max"))

    if not dict_df.index.is_unique:
        raise ValueError("Centromere table parsed with duplicates, inspect centromere data file(s)")

    chr2centro = dict_df[["START", "END"]].apply(tuple, axis=1).to_dict()

    return chr2centro


def load_centromere_table_old(chromosomes, ref_version, use_chr):
    # Read in centromere locations table
    with path(hatchet.data, f"{ref_version}.centromeres.txt") as centromeres:
        centromeres = pd.read_table(
            centromeres,
            header=None,
            names=["CHR", "START", "END", "NAME", "gieStain"],
            dtype={"CHR": "string", "gieStain": "category"},
            usecols=["CHR", "START", "END", "gieStain"],
        )

    chr2centro = {}
    for ch in centromeres.CHR.unique():
        my_df = centromeres[centromeres.CHR == ch]
        assert (my_df.gieStain == "acen").all()
        # Each centromere should consist of 2 adjacent segments
        assert len(my_df == 2)
        assert my_df.START.max() == my_df.END.min()
        if use_chr:
            if ch.startswith("chr"):
                chr2centro[ch] = my_df.START.min(), my_df.END.max()
            else:
                chr2centro["chr" + ch] = my_df.START.min(), my_df.END.max()
        else:
            if ch.startswith("chr"):
                chr2centro[ch[3:]] = my_df.START.min(), my_df.END.max()
            else:
                chr2centro[ch] = my_df.START.min(), my_df.END.max()

    for ch in chromosomes:
        if ch not in chr2centro:
            raise ValueError(
                sp.error(f"Chromosome {ch} not found in centromeres file. Inspect file provided as -C argument.")
            )
    return chr2centro


class ReaderOfSNPs:
    __slots__ = (
        "all_names",
        "baf_file",
        "curr_chromosome",
    )

    def __init__(
        self,
        baf_file: str,
        curr_chromosome: str,
        all_names: list[str],
    ):
        self.curr_chromosome = curr_chromosome
        self.all_names = all_names[1:]
        self.baf_file = baf_file

    def read_those_SNPs(self) -> tuple[NDArray, NDArray, pd.DataFrame]:

        snpsv = self.load_snp_allele_counts()

        snpsv = self._filter_SNPs_if_not_present_in_all_samples(snpsv)
        snp_counts = snpsv.pivot(index="POS", columns="SAMPLE", values="TOTAL")

        self._validate_snp_counts(snp_counts)

        return snp_counts.index.to_numpy(), snp_counts.to_numpy(), snpsv

    # noinspection PyMethodMayBeStatic
    def _filter_SNPs_if_not_present_in_all_samples(self, snpsv: pd.DataFrame) -> pd.DataFrame:
        """Filters out all SNPs (as defined by unique position) that are either duplicates or not represented in all samples."""
        num_samples = snpsv["SAMPLE"].nunique()
        group_transform = snpsv.groupby("POS")["SAMPLE"].transform("size")
        snpsv = snpsv.loc[group_transform == num_samples]
        return snpsv

    # noinspection PyMethodMayBeStatic
    def _og_hatchet_filter(self, snpsv) -> tuple[pd.DataFrame, pd.DataFrame]:
        snp_counts = snpsv.pivot(index="POS", columns="SAMPLE", values="TOTAL")
        missing_pos = snp_counts.isna().any(axis=1)
        snp_counts = snp_counts.dropna(axis=0)
        snpsv = snpsv.loc[~snpsv["POS"].isin(missing_pos[missing_pos].index)]
        return snpsv, snp_counts

    def _validate_snp_counts(self, snp_counts):
        assert not snp_counts.isna().to_numpy().any(), "SNP file reading failed"

        actual_sample_order = list(snp_counts.columns)
        expected_sample_order = self.all_names

        assert np.array_equal(
            expected_sample_order, actual_sample_order
        ), f"{expected_sample_order} vs. {actual_sample_order}"

    def load_snp_allele_counts(self) -> pd.DataFrame:

        all_names = self.all_names

        all_snps = pd.read_table(
            self.baf_file,
            names=["CHR", "POS", "SAMPLE", "ALT", "REF"],
            dtype={
                "CHR": "category",
                "POS": np.uint32,
                "SAMPLE": "category",
                "ALT": np.uint32,
                "REF": np.uint32,
            },
        )

        snps = all_snps.loc[all_snps["CHR"] == self.curr_chromosome]
        snps = snps.drop_duplicates(keep="first")

        self._validate_baf_snps(all_names, all_snps, snps)

        snps["SAMPLE"] = snps["SAMPLE"].cat.reorder_categories(all_names, ordered=True)
        snps = snps.sort_values(by=["POS", "SAMPLE"], ignore_index=True)
        snps["TOTAL"] = snps["ALT"] + snps["REF"]

        return snps

    def _validate_baf_snps(self, all_names, all_snps, snps):
        if len(snps) == 0:
            raise ValueError(
                sp.error(
                    f"Chromosome {self.curr_chromosome} not found in SNPs file (chromosomes in file: {all_snps.CHR.unique()})"
                )
            )

        n_samples_expected = len(all_names)
        n_samples_actual = snps["SAMPLE"].nunique()
        if n_samples_expected != n_samples_actual:
            raise ValueError(
                sp.error(f"Expected {n_samples_expected} samples, found {n_samples_actual} samples in SNPs file.")
            )

        if set(all_names) != set(snps.SAMPLE.unique()):
            raise ValueError(sp.error(f"Expected sample names did not match sample names in SNPs file.\n\
                    Expected: {sorted(all_names)}\n  Found:{sorted(snps.SAMPLE.unique())}"))
