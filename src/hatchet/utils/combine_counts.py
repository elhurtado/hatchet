from dataclasses import dataclass
from multiprocessing import get_context
from concurrent.futures import ProcessPoolExecutor, as_completed
import os
import subprocess
import traceback
from typing import LiteralString

import numpy as np
import pandas as pd
from scipy.stats import binom, norm
from scipy.special import softmax
from numpy.typing import NDArray

from hatchet.utils.ArgParsing import parse_combine_counts_args
import hatchet.utils.Supporting as sp
from hatchet.utils.adaptive_binner import AdaptiveBinner
from hatchet.utils.count_utils import load_centromere_table
from hatchet.utils.rd_gccorrect import rd_gccorrect


@dataclass(slots=True)
class CombineCountsArgs:
    baffile: str
    outfile: str
    referencefasta: str
    sample_names: list[LiteralString]
    min_snp_reads: int
    min_total_reads: int
    use_chr: bool
    processes: int
    chromosomes: list[str]
    array: str
    totalcounts: str
    phase: str
    blocksize: int
    max_snps_per_block: int
    test_alpha: float
    multisample: bool
    ref_version: str


class PoolLauncher:
    __slots__ = "_args", "_n_workers", "_chr2centro"

    def __init__(self, combine_counts_args: CombineCountsArgs):
        self._args: CombineCountsArgs = combine_counts_args
        args = combine_counts_args
        self._n_workers: int = min(len(args.chromosomes), args.processes)
        self._chr2centro = load_centromere_table(args.chromosomes, args.ref_version, args.use_chr)

    def launch_that_pool(self):
        args = self._args
        chr2centro = self._chr2centro

        with ProcessPoolExecutor(max_workers=self._n_workers, mp_context=get_context("spawn")) as pool:
            pool_results = {
                pool.submit(
                    run_chromosome,
                    args.baffile,
                    args.sample_names,
                    chrom,
                    f"{args.outfile}.{chrom}",
                    chr2centro[chrom][0],
                    chr2centro[chrom][1],
                    args.min_snp_reads,
                    args.min_total_reads,
                    args.array,
                    chrom.endswith(("X", "Y")),
                    args.multisample,
                    args.phase,
                    args.blocksize,
                    args.max_snps_per_block,
                    args.test_alpha,
                )
                for chrom in args.chromosomes
            }

            for future in as_completed(pool_results):
                exception = future.exception()

                if exception is not None:
                    raise exception

                pool_results.remove(future)
                del future

    def get_outfiles(self):
        outfile = self._args.outfile
        return [f"{outfile}.{chrom}" for chrom in self._args.chromosomes]


def main(args=None):
    sp.log(msg="# Parsing and checking input arguments\n", level="STEP")
    args = parse_combine_counts_args(args)
    combine_counts_args = CombineCountsArgs(**args)
    sp.logArgs(args, 80)

    sweet_lil_launcher = PoolLauncher(combine_counts_args)

    sweet_lil_launcher.launch_that_pool()

    outfile = combine_counts_args.outfile
    # all_names = args["sample_names"]

    sp.log(
        msg="# Merging per-chromosome bb files and correcting read counts\n",
        level="STEP",
    )
    # merge all BB files together to get the one remaining BB file
    # outfiles = [a[3] for a in params]
    outfiles = sweet_lil_launcher.get_outfiles()
    bbs = [pd.read_table(bb, dtype={"#CHR": str}) for bb in outfiles]
    big_bb = pd.concat(bbs)
    big_bb = big_bb.sort_values(by=["#CHR", "START", "SAMPLE"])

    big_bb["CORRECTED_READS"] = np.NAN

    # For each sample, correct read counts to account for differences in coverage (as in HATCHet)
    # (i.e., multiply read counts by total-reads-normal/total-reads-sample)
    rc = pd.read_table(args["totalcounts"], header=None, names=["SAMPLE", "#READS"])
    normal_name = combine_counts_args.sample_names[0]
    nreads_normal = rc[rc.SAMPLE == normal_name].iloc[0]["#READS"]
    for sample in rc.SAMPLE.unique():
        if sample == normal_name:
            continue
        nreads_sample = rc[rc.SAMPLE == sample].iloc[0]["#READS"]
        correction = nreads_normal / nreads_sample
        my_bb = big_bb[big_bb.SAMPLE == sample]

        # Correct the tumor reads propotionally to the total reads in corresponding samples
        big_bb.loc[big_bb.SAMPLE == sample, "CORRECTED_READS"] = (my_bb.TOTAL_READS * correction).astype(np.int64)

        # Recompute RDR according to the corrected tumor reads
        big_bb.loc[big_bb.SAMPLE == sample, "RD"] = (
            big_bb.loc[big_bb.SAMPLE == sample, "CORRECTED_READS"] / big_bb.loc[big_bb.SAMPLE == sample, "NORMAL_READS"]
        )

    if "NORMAL_READS" not in big_bb:
        sp.log("# NOTE: adding NORMAL_READS column to bb file", level="INFO")
        big_bb["NORMAL_READS"] = (big_bb.CORRECTED_READS / big_bb.RD).astype(np.uint32)

    sp.log(
        msg="# Performing GC bias correction on read depth signal\n",
        level="STEP",
    )

    autosomes = set([ch for ch in big_bb["#CHR"] if not (ch.endswith("X") or ch.endswith("Y"))])
    autosomal_bb = big_bb[big_bb["#CHR"].isin(autosomes)].copy()

    # perform GC bias correction
    autosomal_bb = rd_gccorrect(autosomal_bb, combine_counts_args.referencefasta)

    # Convert intervals from closed to half-open to match .1bed/HATCHet standard format
    autosomal_bb.END = autosomal_bb.END + 1
    autosomal_bb.to_csv(outfile, index=False, sep="\t")

    big_bb.END = big_bb.END + 1
    big_bb.to_csv(outfile + ".withXY", index=False, sep="\t")

    # Remove intermediate BB files
    [os.remove(f) for f in outfiles]

    sp.log(msg="# Done\n", level="STEP")


class ReaderOfSNPs:
    __slots__ = "all_names", "baf_file", "curr_chromosome", "phasefile"

    def __init__(
        self, baf_file: str, curr_chromosome: str, all_names: list[str | LiteralString], phasefile: str | None = None
    ):
        self.all_names = all_names[1:]
        self.baf_file = baf_file
        self.curr_chromosome = curr_chromosome
        self.phasefile = phasefile

    def read_those_SNPs(self) -> tuple[NDArray, NDArray, pd.DataFrame]:

        snpsv = self.load_baf_file_snps()

        if self.phasefile is not None:
            snpsv = self._keep_only_phased_SNPs(snpsv)

        # snp_counts, snpsv = self._filter_SNPs_if_not_present_in_all_samples(snpsv)
        snpsv = self._filter_SNPs_if_not_present_in_all_samples(snpsv)
        snp_counts = snpsv.pivot(index="POS", columns="SAMPLE", values="TOTAL")

        self._validate_snp_counts(snp_counts)

        return snp_counts.index.to_numpy(), snp_counts.to_numpy(), snpsv

    # noinspection PyMethodMayBeStatic
    def _filter_SNPs_if_not_present_in_all_samples(self, snpsv) -> pd.DataFrame:
        # snp_counts = snpsv.pivot(index="POS", columns="SAMPLE", values="TOTAL")
        # missing_pos = snp_counts.isna().any(axis=1)
        # snp_counts = snp_counts.dropna(axis=0)
        # snpsv = snpsv.loc[~snpsv["POS"].isin(missing_pos[missing_pos].index)]

        num_samples = snpsv["SAMPLE"].nunique()

        if "PHASE" in snpsv.columns:
            grp_cols = ["POS", "PHASE"]
        else:
            grp_cols = "POS"

        group_transform = snpsv.groupby(grp_cols)["SAMPLE"].transform("size")
        snpsv = snpsv.loc[group_transform == num_samples]
        # snp_counts2 = new_snerpsv.pivot(index="POS", columns="SAMPLE", values="TOTAL")

        return snpsv

    def _keep_only_phased_SNPs(self, snpsv) -> pd.DataFrame:
        phases = self._build_phase_table()

        # unique_phase_set = set(phases["POS"].unique())
        # unique_snps_set = set(snpsv["POS"].unique())
        #
        # shared_snps = unique_phase_set.intersection(unique_snps_set)
        #
        # not_shared = unique_phase_set.difference(unique_snps_set)

        snpsv = pd.merge(snpsv, phases, on=["CHR", "POS"], how="inner")
        return snpsv

    def _validate_snp_counts(self, snp_counts):
        # Pivot table for dataframe should match counts array and have no missing entries
        # check_pivot = snpsv.pivot(index="POS", columns="SAMPLE", values="TOTAL")
        # assert np.array_equal(check_pivot, snp_counts), "SNP file reading failed"
        assert not np.any(snp_counts.isna()), "SNP file reading failed"
        assert np.array_equal(
            self.all_names, list(snp_counts.columns)
        ), f"{self.all_names} vs. {list(snp_counts.columns)}"  # make sure that sample order is the same

    def load_baf_file_snps(self) -> pd.DataFrame:

        all_names = self.all_names

        # Read in HATCHet BAF table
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

        n_samples = len(all_names)
        if n_samples != len(snps.SAMPLE.unique()):
            raise ValueError(
                sp.error(f"Expected {n_samples} samples, found {len(snps.SAMPLE.unique())} samples in SNPs file.")
            )

        if set(all_names) != set(snps.SAMPLE.unique()):
            raise ValueError(sp.error(f"Expected sample names did not match sample names in SNPs file.\n\
                    Expected: {sorted(all_names)}\n  Found:{sorted(snps.SAMPLE.unique())}"))

    def _build_phase_table(
        self,
    ) -> pd.DataFrame:

        if self.phasefile is None:
            raise ValueError("Naughty lil' coder, this (phase) file doesn't exist! (╯°□°)╯︵ ┻━┻")

        phases = pd.read_table(
            self.phasefile,
            comment="#",
            names=["CHR", "POS", "ID", "REF", "ALT", "QUAL", "FILTER", "INFO", "FORMAT", "PHASE"],
            usecols=["CHR", "POS", "FORMAT", "PHASE"],
            quoting=3,
            low_memory=False,
            dtype={"CHR": "category", "PHASE": "string", "POS": np.uint32, "FORMAT": "category"},
        )

        phases = phases.loc[phases["CHR"] == self.curr_chromosome]

        phases = self._parse_phase_column(phases)

        # phases["FLIP"] = phases["PHASE"].str.contains("1|0", regex=False).astype(np.int8)
        # phases["NOFLIP"] = phases["PHASE"].str.contains("0|1", regex=False).astype(np.int8)

        phases["FLIP"] = (phases["PHASE"] == "1|0").astype(np.int8)
        phases["NOFLIP"] = (phases["PHASE"] == "0|1").astype(np.int8)

        # Drop entries without phasing output
        phases = phases.loc[(phases["FLIP"] > 0) | (phases["NOFLIP"] > 0)]
        phases = phases.drop_duplicates()
        # For duplicate entries with the same (CHR, POS) but different phase, drop all
        phases = phases.drop_duplicates(subset=["CHR", "POS"], keep=False)
        return phases

    # noinspection PyMethodMayBeStatic
    def _parse_phase_column(self, phases: pd.DataFrame) -> pd.DataFrame:
        phase_col = "PHASE"
        grouped = phases.groupby("FORMAT")

        df_list = []

        for fmt, sub_df in grouped:
            fmt_split = str(fmt).split(":")
            try:
                gt_pos = fmt_split.index("GT")
            except ValueError as e:
                # TODO: warning about missing GT for this chunk?
                continue
            phase_col_splits = sub_df[phase_col].str.split(pat=":", regex=False, expand=True)
            sub_df[phase_col] = phase_col_splits[gt_pos]
            sub_df = sub_df.drop(columns=["FORMAT"])
            df_list.append(sub_df)

        phases = pd.concat(df_list, ignore_index=True)

        valid_phase_genotypes = {"1|0", "0|1"}
        phases = phases.loc[phases[phase_col].isin(valid_phase_genotypes)]
        phases[phase_col] = phases[phase_col].astype("category")

        return phases


def read_snps(baf_file, curr_chromosome, all_names, phasefile=None):
    """
    Read and validate SNP data for this patient (TSV table output from HATCHet deBAF.py).
    """
    snp_reader = ReaderOfSNPs(baf_file, curr_chromosome, all_names, phasefile)
    return snp_reader.read_those_SNPs()


def adaptive_bins_arm(
    snp_thresholds,
    total_counts,
    snp_positions,
    snp_counts,
    min_snp_reads=2000,
    min_total_reads=5000,
):
    """
    Compute adaptive bins for a single chromosome arm.
    Parameters:
        snp_thresholds: length <n> array of 1-based genomic positions of candidate bin thresholds

        total_counts: <n> x <2d> np.ndarray
            entry [i, 2j] contains the number of reads starting in [snp_thresholds[i], snp_thresholds[i + 1]) in sample
            j (only the first n-1 positions are populated) entry [i, 2j + 1] contains the number of reads covering
            position snp_thresholds[i] in sample j

        snp_positions: length <m> list of 1-based genomic positions of SNPs
            NOTE: this function requires that m = n-1 for convenience of programming (could be relaxed in a different
            implementation)
        snp_counts: <m> x <d> np.ndarray containing the number of overlapping reads at each of the <n - 1> snp
            positions in <d> samples

        min_snp_reads: the minimum number of SNP-covering reads required in each bin and each sample
        min_total_reads: the minimum number of total reads required in each bin and each sample

    """
    assert len(snp_thresholds) == len(total_counts)
    assert len(snp_positions) == len(snp_counts)
    assert len(snp_positions) == len(snp_thresholds) - 1, (
        len(snp_positions),
        len(snp_thresholds),
    )
    assert np.all(snp_positions > snp_thresholds[0])
    assert len(snp_positions) > 0
    assert len(snp_thresholds) >= 2

    n_samples = int(total_counts.shape[1] / 2)

    # number of reads that start between snp_thresholds[i] and snp_thresholds[i + 1]
    even_index = np.array([i * 2 for i in range(int(n_samples))], dtype=np.int8)
    # number of reads overlapping position snp_thresholds[i]
    odd_index = np.array([i * 2 + 1 for i in range(int(n_samples))], dtype=np.int8)

    bin_total = np.zeros(n_samples)
    bin_snp = np.zeros(n_samples - 1)

    starts = []
    ends = []

    my_start = snp_thresholds[0]

    rdrs = []
    totals = []
    i = 1
    while i < len(snp_thresholds - 1):
        # Extend the current bin to the next threshold
        next_threshold = snp_thresholds[i]

        # add the intervening reads to the current bin
        # adding SNP reads
        assert snp_positions[i - 1] >= snp_thresholds[i - 1]
        assert snp_positions[i - 1] <= snp_thresholds[i], (
            i,
            snp_positions[i - 1],
            snp_thresholds[i],
        )

        bin_snp += snp_counts[i - 1]

        # adding total reads
        bin_total += total_counts[i - 1, even_index]

        if np.all(bin_snp >= min_snp_reads) and np.all(bin_total - total_counts[i, odd_index] >= min_total_reads):
            # end this bin
            starts.append(my_start)
            ends.append(next_threshold)

            # to get the total reads, subtract the number of reads covering the threshold position
            bin_total -= total_counts[i, odd_index]
            totals.append(bin_total)

            # compute RDR
            rdrs.append(bin_total[1:] / bin_total[0])

            # and start a new one
            bin_total = np.zeros(n_samples)
            bin_snp = np.zeros(n_samples - 1)
            my_start = ends[-1] + 1

        i += 1

    # handle the case of 1 bin
    if len(ends) == 0:
        sp.log(
            msg="WARNING: found only 1 bin in chromosome arm, may not meet MSR and MTR\t",
            level="WARN",
        )
        assert len(starts) == 0
        starts.append(snp_thresholds[0])
        ends.append(snp_thresholds[-1])

        bin_total = np.sum(total_counts[:, even_index], axis=0) - total_counts[-1, odd_index]
        totals.append(bin_total)
        rdrs.append(bin_total[1:] / bin_total[0])

    # add whatever excess at the end to the last bin
    if ends[-1] < snp_thresholds[-1]:
        # combine the last complete bin with the remainder
        last_start_idx = np.where((snp_thresholds == starts[-1] - 1) | (snp_thresholds == starts[-1]))[0][0]
        bin_total = np.sum(total_counts[last_start_idx:, even_index], axis=0) - total_counts[-1, odd_index]
        totals[-1] = bin_total
        rdrs[-1] = bin_total[1:] / bin_total[0]
        ends[-1] = snp_thresholds[-1]

    return starts, ends, totals, rdrs


def adaptive_bins_arm2(
    snp_thresholds,
    total_counts,
    reads_df: pd.DataFrame,
    snp_counts_df: pd.DataFrame,
    min_snp_reads=2000,
    min_total_reads=5000,
):
    """
    Compute adaptive bins for a single chromosome arm.
    Parameters:
        snp_thresholds: length <n> array of 1-based genomic positions of candidate bin thresholds

        total_counts: <n> x <2d> np.ndarray
            entry [i, 2j] contains the number of reads starting in [snp_thresholds[i], snp_thresholds[i + 1]) in sample
            j (only the first n-1 positions are populated) entry [i, 2j + 1] contains the number of reads covering
            position snp_thresholds[i] in sample j

        snp_counts_df: <m> x <d> pandas DataFrame containing the number of overlapping reads at each of the <m> valid SNP
            positions in <d> samples, indexed by SNP 1-based genomic position

        min_snp_reads: the minimum number of SNP-covering reads required in each bin and each sample
        min_total_reads: the minimum number of total reads required in each bin and each sample

    """

    n_samples = int(total_counts.shape[1] / 2)

    # number of reads that start between snp_thresholds[i] and snp_thresholds[i + 1]
    even_index = np.array([i * 2 for i in range(int(n_samples))], dtype=np.int8)
    # number of reads overlapping position snp_thresholds[i]
    odd_index = np.array([i * 2 + 1 for i in range(int(n_samples))], dtype=np.int8)

    bin_total = np.zeros(n_samples)
    bin_snp = np.zeros(n_samples - 1)

    starts = []
    ends = []

    my_start = snp_thresholds[0]

    rdrs = []
    totals = []

    for i in range(1, len(snp_thresholds)):
        next_threshold = snp_thresholds[i]

        snp_window = snp_counts_df.loc[my_start:next_threshold]
        snp_window_total = np.sum(snp_window.to_numpy(copy=False), axis=0, out=bin_snp)

        bin_total += total_counts[i - 1, even_index]

        if np.all(bin_snp >= min_snp_reads) and np.all(bin_total - total_counts[i, odd_index] >= min_total_reads):
            # end this bin
            starts.append(my_start)
            ends.append(next_threshold)

            # to get the total reads, subtract the number of reads covering the threshold position
            bin_total -= total_counts[i, odd_index]
            totals.append(bin_total)

            # compute RDR
            rdrs.append(bin_total[1:] / bin_total[0])

            # and start a new one
            bin_total = np.zeros(n_samples)
            bin_snp = np.zeros(n_samples - 1)
            my_start = ends[-1] + 1

    # handle the case of 1 bin
    if len(ends) == 0:
        sp.log(
            msg="WARNING: found only 1 bin in chromosome arm, may not meet MSR and MTR\t",
            level="WARN",
        )
        assert len(starts) == 0
        starts.append(snp_thresholds[0])
        ends.append(snp_thresholds[-1])

        bin_total = np.sum(total_counts[:, even_index], axis=0) - total_counts[-1, odd_index]
        totals.append(bin_total)
        rdrs.append(bin_total[1:] / bin_total[0])

    # add whatever excess at the end to the last bin
    if ends[-1] < snp_thresholds[-1]:
        # combine the last complete bin with the remainder
        last_start_idx = np.where((snp_thresholds == starts[-1] - 1) | (snp_thresholds == starts[-1]))[0][0]
        bin_total = np.sum(total_counts[last_start_idx:, even_index], axis=0) - total_counts[-1, odd_index]
        totals[-1] = bin_total
        rdrs[-1] = bin_total[1:] / bin_total[0]
        ends[-1] = snp_thresholds[-1]

    return starts, ends, totals, rdrs


def EM(totals_in, alts_in, start, tol=1e-6):
    """
    Adapted from chisel/Combiner.py
    """
    totals = np.array(totals_in)
    alts = np.array(alts_in)
    assert totals.size == alts.size and 0 < start < 1 and np.all(totals >= alts)
    if np.all(np.logical_or(totals == alts, alts == 0)):
        return 0.0, np.ones(len(totals_in)) * 0.5, 0.0
    else:
        baf = start
        prev = None
        while prev is None or abs(prev - baf) >= tol:
            prev = baf

            # E-step
            assert 0 + tol < baf < 1 - tol, (baf, totals, alts, start)
            M = (totals - 2.0 * alts) * np.log(baf) + (2.0 * alts - totals) * np.log(1.0 - baf)
            M = np.exp(np.clip(a=M, a_min=-100, a_max=100))
            phases = np.reciprocal(1 + M)

            # M-step
            baf = float(np.sum(totals * (1 - phases) + alts * (2.0 * phases - 1))) / float(np.sum(totals))

        assert 0 + tol < baf < 1 - tol, (baf, totals, alts, start)
        lpmf = binom.logpmf
        log_likelihood = float(
            np.sum(phases * lpmf(k=alts, n=totals, p=baf) + (1 - phases) * lpmf(k=alts, n=totals, p=1 - baf))
        )
        return baf, phases, log_likelihood


def apply_EM(totals_in, alts_in):
    baf, phases, logl = max(
        (EM(totals_in, alts_in, start=st) for st in np.linspace(0.01, 0.49, 50)),
        key=(lambda x: x[2]),
    )
    refs = totals_in - alts_in
    phases = phases.round().astype(np.int8)
    return (
        baf,
        np.sum(np.choose(phases, [refs, alts_in])),
        np.sum(np.choose(phases, [alts_in, refs])),
    )


def compute_baf_wrapper(bin_snps, blocksize, max_snps_per_block, test_alpha, multisample):
    if multisample:
        return compute_baf_task_multi(bin_snps, blocksize, max_snps_per_block, test_alpha)
    else:
        return compute_baf_task_single(bin_snps, blocksize, max_snps_per_block, test_alpha)


def compute_baf_task_single(bin_snps, blocksize, max_snps_per_block, test_alpha):
    """
    Estimates the BAF for the bin containing exactly <bin_snps> SNPs.
    <bin_snps> is a dataframe with at least ALT and REF columns containing read counts.
    <blocksize>, <max_snps_per_block>, and <test_alpha> are used only for constructing phase blocks.
    """

    samples = sorted(bin_snps.SAMPLE.unique())
    result = {}

    phasing = "PHASE" in bin_snps.columns
    if phasing:
        # TODO: select the highest coverage sample to use for constructing phase blocks?
        # or maybe use all samples for BAF test?
        all_phase_data = [
            phase_blocks_sequential(
                d,
                blocksize=blocksize,
                max_snps_per_block=max_snps_per_block,
                alpha=test_alpha,
            )
            for _, d in bin_snps.groupby("SAMPLE")
        ]
        phase_data = merge_phasing(bin_snps, all_phase_data)

    for sample in samples:
        # Compute BAF
        my_snps = bin_snps[bin_snps.SAMPLE == sample]
        n_snps = len(my_snps)

        if phasing:
            my_snps = collapse_blocks(my_snps, *phase_data, bin_snps.iloc[0].CHR)

        baf, alpha, beta = apply_EM(totals_in=my_snps.TOTAL, alts_in=my_snps.ALT)

        cov = np.sum(alpha + beta) / n_snps

        result[sample] = n_snps, cov, baf, alpha, beta
    return result


def compute_baf_task_multi(bin_snps, blocksize, max_snps_per_block, test_alpha):
    """
    Estimates the BAF for the bin containing exactly <bin_snps> SNPs.
    <bin_snps> is a dataframe with at least ALT and REF columns containing read counts.
    <blocksize>, <max_snps_per_block>, and <test_alpha> are used only for constructing phase blocks.
    """

    samples = sorted(bin_snps.SAMPLE.unique())
    result = {}

    phasing = "PHASE" in bin_snps.columns
    if phasing:
        # TODO: select the highest coverage sample to use for constructing phase blocks?
        # or maybe use all samples for BAF test?
        all_phase_data = [
            phase_blocks_sequential(
                d,
                blocksize=blocksize,
                max_snps_per_block=max_snps_per_block,
                alpha=test_alpha,
            )
            for _, d in bin_snps.groupby("SAMPLE")
        ]
        phase_data = merge_phasing(bin_snps, all_phase_data)

        bin_snps = collapse_blocks(bin_snps, *phase_data, bin_snps.iloc[0].CHR)

        alts = bin_snps.pivot(index="SAMPLE", columns="START", values="ALT").to_numpy()
        refs = bin_snps.pivot(index="SAMPLE", columns="START", values="REF").to_numpy()
        n_snps = (bin_snps["#SNPS"].sum() / len(bin_snps.SAMPLE.unique())).astype(np.uint32)

    else:
        alts = bin_snps.pivot(index="SAMPLE", columns="POS", values="ALT").to_numpy()
        refs = bin_snps.pivot(index="SAMPLE", columns="POS", values="REF").to_numpy()
        n_snps = alts.shape[1]

    runs = {b: multisample_em(alts, refs, b) for b in np.arange(0.05, 0.5, 0.05)}
    bafs, phases, ll = max(runs.values(), key=lambda x: x[-1])

    # Need hard phasing to assign ref/alt reads to alpha/beta
    phases = np.round(phases).astype(np.int8)

    # Compose results table
    for i in range(len(samples)):
        sample = samples[i]

        # Check that sample indexing lines up
        my_snps = bin_snps[bin_snps.SAMPLE == sample]
        assert np.array_equal(my_snps.ALT, alts[i])
        assert np.array_equal(my_snps.REF, refs[i])

        alpha = np.sum(np.choose(phases, [refs[i], alts[i]]))
        beta = np.sum(np.choose(phases, [alts[i], refs[i]]))
        baf = bafs[i]
        cov = np.sum(alpha + beta) / n_snps

        result[sample] = n_snps, cov, baf, alpha, beta
    return result


def multisample_em(alts, refs, start, tol=10e-6):
    assert refs.shape == alts.shape, "Alternate and reference count arrays must have the same shape"
    assert 0 < start <= 0.5, "Initial estimate must be in (0, 0.5]"

    totals = alts + refs

    n_samples, n_snps = alts.shape
    totals_sum = np.sum(totals, axis=1)
    assert np.all(totals_sum > 0), "Every bin must have >0 SNP-covering reads in each sample!"

    e_arr = np.zeros((2, n_snps))

    if np.all(np.logical_or(refs == 0, alts == 0)):
        return np.array([0.0] * n_samples), np.ones(n_snps) * 0.5, 0.0
    else:
        theta = np.repeat(start, n_samples)
        prev = None
        while prev is None or np.all(np.abs(prev - theta) >= tol):
            prev = theta

            # Ensure that theta is not exactly 0 or 1 to avoid log(0)
            theta = np.clip(theta, tol, 1 - tol)

            # E-step in log space
            e_arr[0] = np.log(theta) @ refs + np.log(1 - theta) @ alts
            e_arr[1] = np.log(1 - theta) @ refs + np.log(theta) @ alts
            phases = softmax(e_arr, axis=0)[0, :]
            assert not np.any(np.isnan(phases)), (phases, e_arr)

            # M-step
            t1 = refs @ phases + alts @ (1 - phases)
            theta = t1 / totals_sum
            assert not np.any(np.isnan(theta)), (theta, t1)

    # If mean(BAF) > 0.5, flip phases accordingly
    if np.mean(theta) > 0.5:
        theta = np.clip(theta, tol, 1 - tol)

        theta = 1 - theta
        t1 = np.sum(np.log(theta) @ refs + np.log(1 - theta) @ alts, axis=0)
        t2 = np.sum(np.log(1 - theta) @ refs + np.log(theta) @ alts, axis=0)
        phases = softmax(np.vstack([t1, t2]), axis=0)[0, :]

    t1 = np.sum(np.log(theta) * (phases * refs).T, axis=0)
    t2 = np.sum(np.log(1 - theta) * (phases * alts).T, axis=0)
    t3 = np.sum(np.log(theta) * ((1 - phases) * alts).T, axis=0)
    t4 = np.sum(np.log(1 - theta) * ((1 - phases) * refs).T, axis=0)
    log_likelihood = np.sum(t1 + t2 + t3 + t4)

    return theta, phases, log_likelihood


def merge_phasing(_, all_phase_data):
    """
    Merge phasing results across all samples:
    if a pair of SNPs is split in any sample, they won't be split.
    """

    if len(all_phase_data) == 1:
        return all_phase_data[0]

    singletons = set()
    orphans = set()
    breaks = set()
    for i in range(len(all_phase_data)):
        # Merge singletons and orphans
        singletons = singletons.union(all_phase_data[i][1])
        orphans = orphans.union(all_phase_data[i][2])

        # Identify breaks
        blocking = all_phase_data[i][0]
        j = 0
        for j in range(len(blocking) - 1):
            if blocking[j][-1] == blocking[j + 1][0] - 1:
                breaks.add(blocking[j][-1])

    # Split blocking in sample 1 to match other breaks
    blocks = []
    for b in all_phase_data[0][0]:
        br = np.argwhere([a in breaks or a in orphans for a in b[:-1]])
        blocks.extend([list(a) for a in np.split(b, br.flatten() + 1)])

    orphans = orphans.union([a[0] for a in blocks if len(a) == 1])
    blocks = [b for b in blocks if len(b) > 1]

    return blocks, singletons, orphans


def binom_prop_test(alt1, ref1, flip1, alt2, ref2, flip2, alpha=0.1):
    """
    Returns True if there is sufficient evidence that SNPs 1 and 2 should not be merged, False otherwise.
    """
    if np.isnan(flip1) or np.isnan(flip2):
        return True

    x1 = ref1 if flip1 > 0 else alt1
    x2 = ref2 if flip2 > 0 else alt2
    n1 = max(1, alt1 + ref1)
    n2 = max(1, alt2 + ref2)

    p1 = x1 / n1
    p2 = x2 / n2

    p = (x1 + x2) / (n1 + n2)
    if p == 0:
        p = 0.001
    elif p == 1:
        p = 0.999
    denom = np.sqrt(p * (1 - p) * (1 / n1 + 1 / n2))
    z = (p1 - p2) / denom

    if z > 0:
        return 2 * (1 - norm.cdf(z)) < alpha
    else:
        return 2 * norm.cdf(z) < alpha


def block_segment(df, blocksize, max_snps_per_block):
    """
    Given a pandas dataframe containing read counts for a contiguous segment of SNPs,
    collects SNPs into phase blocks of size at most <blocksize> containing at most
    <max_snps_per_block> SNPs each.
    """
    splits = []
    df = df.copy().reset_index(drop=True)

    # walk along segment until either blocksize or max_snps_per_block is reached
    my_start = df.iloc[0].POS
    n = 1
    for i, r in df.iterrows():
        if i == 0:
            continue

        if n >= max_snps_per_block or r.POS - my_start > blocksize:
            splits.append(i)
            my_start = r.POS
            n = 1
        else:
            n += 1
    return np.split(np.arange(len(df)), splits)


def consecutive(data, stepsize=1):
    return np.split(data, np.where(np.diff(data) != stepsize)[0] + 1)


def phase_blocks_sequential(df, blocksize=50e3, max_snps_per_block=10, alpha=0):
    if len(df) == 0:
        return []

    """NOTE: this currently only supports single-sample data"""
    assert len(df.SAMPLE.unique()) == 1
    assert len(df.CHR.unique()) == 1

    df = df.copy()
    df = df.reset_index(drop=True)

    # Identify contiguous segments of SNPs with phasing information
    segments = consecutive(np.where(~df.PHASE.isna())[0])

    if alpha < 1:
        ### Use binomial test to split adjacent SNPs with very different phased BAFs
        # (further dividing the segments identified above)
        # identify indices of adj SNPs that are significantly different
        df_merged = pd.concat([df, df.shift(-1).add_prefix("next_")], axis=1)
        # no_merge is the left index of each such pair
        no_merge = np.where(
            df_merged[:-1].apply(
                lambda x: binom_prop_test(
                    x.ALT,
                    x.REF,
                    x.FLIP,
                    x.next_ALT,
                    x.next_REF,
                    x.next_FLIP,
                    alpha=alpha,
                ),
                axis=1,
            )
        )[0]
        # stack the adjacent indices (top is left, bottom is right = left + 1)
        nm = np.vstack([no_merge, no_merge + 1])

        new_segments = []
        orphans = set()
        for seg in segments:
            # identify adjacent pairs that violate test (p<alpha) and are both in this segment
            violations = np.all(np.isin(nm, seg), axis=0)

            # map violations to indices in the segment
            keys = nm[1, np.nonzero(violations)][0]
            to_split = [np.where(seg == k)[0][0] for k in keys]
            splitted = np.split(seg, to_split)
            orphans = orphans.union([a[0] for a in splitted if len(a) == 1])
            new_segments.extend([a for a in splitted if len(a) > 1])

        segments = new_segments

    blocks = []

    for segment in segments:
        if len(segment) == 0:
            pass
        elif len(segment) == 1:
            blocks.append(list(segment))
        else:
            my_df = df.iloc[segment]
            ## Run blocking on my_df
            my_blocks = block_segment(my_df, blocksize, max_snps_per_block)
            mapping = {i: my_df.iloc[i].name for i in range(len(my_df))}
            blocks.extend([[mapping[a] for a in b] for b in my_blocks])

    blocks = sorted(blocks, key=lambda x: x[0])
    singletons = set(np.where(df.PHASE.isna())[0])

    return blocks, singletons, orphans


def collapse_blocks(df, blocks, singletons, orphans, ch):
    ### Construct blocked 1-bed table
    # First, merge blocks for those SNPs that are in the same block

    rows = []
    for sample, df0 in df.groupby("SAMPLE"):
        i = 0
        j = 0
        while i < len(df0):
            if i in singletons or i in orphans:
                r = df0.iloc[i]
                rows.append([ch, r.POS, r.POS, sample, r.ALT, r.REF, r.TOTAL, 1])
                i += 1
            else:
                block = blocks[j]
                assert i in block, (block, i)
                i += len(block)
                j += 1

                my_snps = df0.iloc[block]
                start = my_snps.POS.min()
                end = my_snps.POS.max()
                alt = np.sum(my_snps.FLIP * my_snps.REF + (1 - my_snps.FLIP) * my_snps.ALT).astype(np.uint64)
                ref = np.sum(my_snps.FLIP * my_snps.ALT + (1 - my_snps.FLIP) * my_snps.REF).astype(np.uint64)
                total = np.sum(my_snps.TOTAL)
                n_snps = len(my_snps)
                rows.append([ch, start, end, sample, alt, ref, total, n_snps])

    return pd.DataFrame(
        rows,
        columns=[
            "CHR",
            "START",
            "END",
            "SAMPLE",
            "ALT",
            "REF",
            "TOTAL",
            "#SNPS",
        ],
    ).sort_values(by=["CHR", "START", "SAMPLE"])


def merge_data(bins, dfs, bafs, sample_names, chromosome):
    """
    Merge bins data (starts, ends, total counts, RDRs) with SNP data and BAF data for each bin.
    Parameters:
    bins: output from call to adaptive_bins_arm
    dfs: (only for troubleshooting) pandas DataFrame, each containing the SNP information for the corresponding bin
    bafs: the ith element is the output from compute_baf_task(dfs[i])

    Produces a BB file with a few additional columns.
    """

    rows = []
    sample_names = sample_names[1:]  # ignore the normal sample (first in the list)
    for i in range(len(bins[0])):
        start = bins[0][i]
        end = bins[1][i]
        totals = bins[2][i]
        rdrs = bins[3][i]

        if dfs is not None:
            assert dfs[i].POS.min() >= start and dfs[i].POS.max() <= end, (
                start,
                end,
                i,
                dfs[i].POS.min(),
                dfs[i].POS.max(),
            )
            snpcounts_from_df = dfs[i].pivot(index="POS", columns="SAMPLE", values="TOTAL").sum(axis=0)

        for j in range(len(sample_names)):
            sample = sample_names[j]
            total = totals[j + 1]
            normal_reads = totals[0]
            rdr = rdrs[j]

            if dfs is not None:
                nsnps, cov, baf, alpha, beta = bafs[i][sample]
                assert snpcounts_from_df[sample] == alpha + beta, (i, sample)
            else:
                nsnps, cov, baf, alpha, beta = 0, 0, 0, 0, 0

            rows.append(
                [
                    chromosome,
                    start,
                    end,
                    sample,
                    rdr,
                    nsnps,
                    cov,
                    alpha,
                    beta,
                    baf,
                    total,
                    normal_reads,
                ]
            )

    return pd.DataFrame(
        rows,
        columns=[
            "#CHR",
            "START",
            "END",
            "SAMPLE",
            "RD",
            "#SNPS",
            "COV",
            "ALPHA",
            "BETA",
            "BAF",
            "TOTAL_READS",
            "NORMAL_READS",
        ],
    )


def get_chr_end(stem, chromosome):
    fname = os.path.join(stem, chromosome + ".thresholds.gz")
    zcat = subprocess.Popen(("zcat", fname), stdout=subprocess.PIPE)
    tail = subprocess.Popen(("tail", "-1"), stdin=zcat.stdout, stdout=subprocess.PIPE)
    last_start = int(tail.stdout.read().decode("utf-8").strip())

    return last_start


def backtrack(bp):
    n, p = bp.shape

    starts = [bp[-1, -1]]
    for i in range(p - 1, 0, -1):
        starts.append(bp[starts[-1] - 1, i - 1])

    thresholds = starts[::-1] + [n]
    return thresholds


def segmented_piecewise(X, pieces=2):
    n, s = X.shape
    segcost_memo = {}

    def segment_cost(i, j):
        if (i, j) in segcost_memo:
            return segcost_memo[i, j]
        else:
            my_mean = np.mean(X[i:j], axis=0) if j > i else 0
            result = np.sum(np.square(X[i:j] - my_mean))
            segcost_memo[i, j] = result
            return result

    # penalty A[i, p] is the minimum error possible for fitting X[0] with p+1 pieces
    A = np.zeros((n, pieces))
    backpoint = np.zeros((n, pieces), dtype=int)

    A[:, 0] = [segment_cost(0, i) for i in range(n)]

    for p in range(1, pieces):
        for t in range(1, n):
            # search over t' < t
            best_cost = np.inf
            best_tprime = None
            for tprime in range(t + 1):
                # compute cost for making a new segment from tprime through t
                cost = A[tprime, p - 1] + segment_cost(tprime, t)
                if cost < best_cost:
                    best_cost = cost
                    best_tprime = tprime

            A[t, p] = best_cost
            backpoint[t, p] = best_tprime  # if this throws a TypeError for int(None), then X may have NaNs
    return A, backpoint


def correct_haplotypes(
    orig_bafs,
    min_prop_switch=0.01,
    n_segments=20,
    min_switch_density=0.1,
    min_mean_baf=0.48,
    minmax_al_imb=0.02,
):
    n_bins = orig_bafs.shape[0]
    if n_bins == 1:
        sp.log(
            msg="Only one bin in the chromosome arm, skipping correction.\n",
            level="INFO",
        )
        return orig_bafs, None
    elif n_bins < n_segments:
        # Assume that with this few bins, there is only 1 segment
        sp.log(
            msg=f"Only {orig_bafs.shape[0]} bins < {n_segments} segments parameter, using 1 segment instead.\n",
            level="INFO",
        )
        n_segments = 1

    # Count switches using only samples with mean allelic imbalance above <minmax_al_imb>
    imb_samples = np.where(np.mean(np.abs(orig_bafs - 0.5), axis=0) > minmax_al_imb)[0]

    if len(imb_samples) == 0:
        sp.log(
            msg=f"No sample with avg. allelic imbalance above [{minmax_al_imb}], skipping correction.\n",
            level="INFO",
        )
        return orig_bafs, None

    bafs = orig_bafs[:, imb_samples]

    # Look for haplotype switches
    above_mid = bafs > 0.5
    is_alternating = np.concatenate(
        [
            np.zeros((1, bafs.shape[1]), dtype=bool),
            np.logical_xor(above_mid[1:], above_mid[:-1]),
        ]
    )
    haplotype_switches = np.where(np.all(is_alternating, axis=1))[0]
    prop_switched = len(haplotype_switches) / len(is_alternating)
    sp.log(
        msg=f"Found haplotype switches in {prop_switched * 100 : .2f}% of bins\n",
        level="INFO",
    )

    if prop_switched > min_prop_switch:
        # If sufficient switches are found, run segmentation to identify segments w/ many switches

        sp.log(
            msg=f"Checking haplotype switching using [{n_segments}] segments\n",
            level="INFO",
        )
        # Segment using the mean BAFs only - faster and more reliable than using all samples
        A, bp = segmented_piecewise(np.mean(bafs, axis=1).reshape(-1, 1), pieces=n_segments)

        ts = backtrack(bp[:, :n_segments])

        for idx in np.where(np.diff(ts) == 0)[0]:
            del ts[idx]

        # hacky bugfix: handle bug where backtracking gets to 0 and then adds more segments...
        new_start = np.where(np.array(ts) == 0)[0][-1]
        ts = ts[new_start:]

        segments = [orig_bafs[ts[i] : ts[i + 1]] for i in range(len(ts) - 1)]

        # Identify problematic segments as those with many switches and mean near 0.5
        # (note that mean(BAF_i) across samples i is always <= 0.5 by def. from EM function)
        switch_densities = np.array(
            [
                len(haplotype_switches[(haplotype_switches >= ts[i]) & (haplotype_switches < ts[i + 1])])
                / (ts[i + 1] - ts[i])
                for i in range(len(ts) - 1)
            ]
        )
        segment_means = np.array([(np.mean(s) if len(s) > 0 else 0.5) for s in segments])

        # ALSO only correct segments with allelic imbalance at least <min_al_imb> in at least 1 sample
        segment_imbalances = np.array(
            [(np.max(np.abs(0.5 - np.mean(np.minimum(s, 1 - s), axis=0))) if len(s) > 0 else 0) for s in segments]
        )

        """
        segment_lengths = [len(s) for s in segments]
        [sp.log(msg=f'Segment {i}: length {a},\tmean {b:.3f},\timbalance {c:.3f},\tswitch prop. {d:.3f}\n',
                level = 'INFO')
               for i, (a,b,c, d)
               in enumerate(zip(segment_lengths, segment_means, segment_imbalances, switch_densities))]
        """

        bad_segments = np.where(
            np.logical_and(
                np.logical_and(
                    switch_densities >= min_switch_density,
                    segment_means >= min_mean_baf,
                ),
                segment_imbalances >= minmax_al_imb,
            )
        )[0]

        sp.log(
            msg=f"Identified {len(bad_segments)} segments with haplotype switching\n",
            level="INFO",
        )
        final_segments = []

        for s_idx in range(len(segments)):
            if s_idx in bad_segments:
                seg = segments[s_idx].copy()
                assert len(seg) > 0, "Haplotype switch correction flagged a length-0 segment"

                # Identify the sample with the most extreme allelic imbalance for this segment
                minseg = np.minimum(seg, 1 - seg)
                mmeans = np.mean(minseg, axis=0)
                extreme_sample = np.argmin(mmeans)

                # Flip all of those bins with mhBAF > 0.5 in the corresponding sample
                my_flips = np.where(seg[:, extreme_sample] > 0.5)

                seg[my_flips] = 1 - seg[my_flips]

                my_mean = np.mean(seg)

                # If this ends up choosing the haplotype that is more abundant on average,
                if my_mean > 0.5:
                    # flip all bins to select the minor haplotype instead
                    seg = 1 - seg

                final_segments.append(seg)
            else:
                final_segments.append(segments[s_idx])

        return np.concatenate(final_segments), ts
    else:
        sp.log(
            msg=f"Insufficient haplotype switching detected (<[{min_prop_switch}]), skipping correction.\n",
            level="INFO",
        )
        return orig_bafs, None


def run_chromosome(
    baffile,
    all_names,
    chromosome,
    outfile,
    centromere_start,
    centromere_end,
    min_snp_reads,
    min_total_reads,
    arraystem,
    xy,
    multisample,
    phasefile,
    blocksize,
    max_snps_per_block,
    test_alpha,
):
    """
    Perform adaptive binning and infer BAFs to produce a HATCHet BB file for a single chromosome.
    """

    try:
        if os.path.exists(outfile):
            sp.log(
                msg=f"Output file already exists, skipping chromosome {chromosome}\n",
                level="INFO",
            )
            return

        complete_thresholds, total_counts = load_chrom_reads_arrays_from_disk(arraystem, chromosome)

        # reads_df = pd.DataFrame(data=total_counts, index=complete_thresholds)
        # reads_df = reads_df.sort_index()

        # TODO: identify whether XX or XY, and only avoid SNPs/BAFs for XY
        if xy:
            sp.log(
                msg="Running on sex chromosome -- ignoring SNPs \n",
                level="INFO",
            )
            min_snp_reads = 0

            # TODO: do this procedure only for XY individuals
            ### construct dummy SNP positions and all-0 snpcounts array for binning
            before_centromere = complete_thresholds[complete_thresholds <= centromere_start]
            after_centromere = complete_thresholds[complete_thresholds >= centromere_end]
            positions_p = np.mean(
                np.vstack([before_centromere[:-1], before_centromere[1:]]),
                axis=0,
            ).astype(np.uint64)
            positions_q = np.mean(
                np.vstack([after_centromere[:-1], after_centromere[1:]]),
                axis=0,
            ).astype(np.uint64)
            positions = np.concatenate([positions_p, positions_q])
            snp_counts = np.zeros((len(positions), len(all_names) - 1), dtype=np.int8)
            snpsv = None

        else:
            # sp.log(msg=f"Reading SNPs file for chromosome {chromosome}\n", level = "INFO")
            # Load SNP positions and counts for this chromosome
            positions, snp_counts, snpsv = read_snps(baffile, chromosome, all_names, phasefile=phasefile)

        bin_builder = AdaptiveBinner(
            positions,
            snp_counts,
            complete_thresholds,
            total_counts,
            chromosome,
            centromere_start,
            centromere_end,
            min_snp_reads,
            min_total_reads,
        )

        bins_p = bin_builder.bin_p_arm()

        if bins_p is None:
            bb_p = None
        else:
            bb_p = infer_arm_baf(
                all_names,
                bins_p,
                blocksize,
                chromosome,
                max_snps_per_block,
                min_snp_reads,
                multisample,
                snpsv,
                test_alpha,
                xy,
                "p",
            )

        bins_q = bin_builder.bin_q_arm()

        if bins_q is None:
            bb_q = None
        else:
            bb_q = infer_arm_baf(
                all_names,
                bins_q,
                blocksize,
                chromosome,
                max_snps_per_block,
                min_snp_reads,
                multisample,
                snpsv,
                test_alpha,
                xy,
                "q",
            )


        # sp.log(msg=f"Binning p arm of chromosome {chromosome}\n", level="INFO")
        # if len(np.where(positions <= centromere_start)[0]) > 0:
        #     # There may not be a SNP between the centromere end and the next SNP threshold
        #     # Goal for p arm is to END at the FIRST threshold that is AFTER the LAST SNP BEFORE the centromere
        #     last_snp_before_centromere = positions[np.where(positions < centromere_start)[0][-1]]
        #     last_threshold_before_centromere = complete_thresholds[
        #         np.where(complete_thresholds > last_snp_before_centromere)[0][0]
        #     ]
        #
        #     p_idx = np.where(complete_thresholds <= last_threshold_before_centromere)[0]
        #     p_thresholds = complete_thresholds[p_idx]
        #     p_counts = total_counts[p_idx]
        #
        #     p_snp_idx = np.where(positions <= last_threshold_before_centromere)[0]
        #     p_positions = positions[p_snp_idx]
        #     p_snpcounts = snp_counts[p_snp_idx]
        #
        #     # Identify bins
        #     bins_p = adaptive_bins_arm(
        #         snp_thresholds=p_thresholds,
        #         total_counts=p_counts,
        #         snp_positions=p_positions,
        #         snp_counts=p_snpcounts,
        #         min_snp_reads=min_snp_reads,
        #         min_total_reads=min_total_reads,
        #     )
        #
        #     bb_p = infer_p_baf(
        #         all_names,
        #         bins_p,
        #         blocksize,
        #         chromosome,
        #         max_snps_per_block,
        #         min_snp_reads,
        #         multisample,
        #         snpsv,
        #         test_alpha,
        #         xy,
        #     )
        # else:
        #     sp.log(msg=f"No SNPs found in p arm for {chromosome}\n", level="INFO")
        #     bb_p = None

        # sp.log(msg=f"Binning q arm of chromosome {chromosome}\n", level="INFO")
        #
        # if len(np.where(positions >= centromere_end)[0]) > 0:
        #     # There may not be a SNP between the centromere end and the next SNP threshold
        #     # Goal for q arm is to start at the latest threshold that is before the first SNP after the centromere
        #     # first_snp_after_centromere = positions[
        #     #     np.where(positions > centromere_end)[0][0]
        #     # ]
        #
        #     # first_snp_after_centromere = positions[np.searchsorted(positions, centromere_end, side="right")]
        #
        #     snp_counts_df = pd.DataFrame(data=snp_counts, index=positions)
        #     snp_counts_df = snp_counts_df.sort_index()
        #
        #     first_snp_after_centromere_idx = positions.searchsorted(centromere_end, side="right")
        #     first_snp_after_centromere = positions[first_snp_after_centromere_idx]
        #
        #     # first_threshold_after_centromere = complete_thresholds[
        #     #     np.where(complete_thresholds < first_snp_after_centromere)[0][-1]
        #     # ]
        #
        #     first_threshold_after_centromere = complete_thresholds[
        #         complete_thresholds.searchsorted(first_snp_after_centromere, side="left") - 1
        #     ]
        #
        #     first_threshold_after_centromere2 = reads_df.index.searchsorted(first_snp_after_centromere, side="left") - 1
        #
        #     sub_reads_df = reads_df.iloc[first_threshold_after_centromere2:]
        #     sub_snp_counts_df = snp_counts_df.iloc[first_snp_after_centromere_idx:]
        #
        #     q_idx = np.where(complete_thresholds >= first_threshold_after_centromere)[0]
        #     q_thresholds = complete_thresholds[q_idx]
        #     q_counts = total_counts[q_idx]
        #
        #     # q_snp_idx = np.where(positions >= first_threshold_after_centromere)[0]
        #     # q_positions = positions[q_snp_idx]
        #     # q_snpcounts = snp_counts[q_snp_idx]
        #
        #     bins_q = adaptive_bins_arm2(
        #         snp_thresholds=q_thresholds,
        #         total_counts=q_counts,
        #         reads_df=sub_reads_df,
        #         snp_counts_df=sub_snp_counts_df,
        #         min_snp_reads=min_snp_reads,
        #         min_total_reads=min_total_reads,
        #     )
        #
        #     bb_q = infer_q_baf(
        #         all_names,
        #         bins_q,
        #         blocksize,
        #         chromosome,
        #         max_snps_per_block,
        #         min_snp_reads,
        #         multisample,
        #         snpsv,
        #         test_alpha,
        #         xy,
        #     )
        # else:
        #     sp.log(msg=f"No SNPs found in q arm for {chromosome}\n", level="INFO")
        #     bb_q = None

        if bb_p is None and bb_q is None:
            raise ValueError(sp.error(f"No SNPs found on either arm of chromosome {chromosome}!"))

        bb = pd.concat([bb_p, bb_q])
        bb.to_csv(outfile, index=False, sep="\t")
        # np.savetxt(outfile + '.totalcounts', total_counts)
        # np.savetxt(outfile + '.thresholds', complete_thresholds)

        sp.log(msg=f"Done chromosome {chromosome}\n", level="INFO")
    except Exception as e:
        sp.log(msg=f"Error in chromosome {chromosome}:", level="ERROR")
        sp.log(msg=str(e), level="ERROR")
        traceback.print_exc()
        raise e


# def infer_q_baf(
#     all_names, bins_q, blocksize, chromosome, max_snps_per_block, min_snp_reads, multisample, snpsv, test_alpha, xy, chrom_arm,
# ):
#     bin_starts = bins_q[0]
#     bin_ends = bins_q[1]
#
#     if xy:
#         dfs_q = None
#         bafs_q = None
#     else:
#         # Partition SNPs for BAF inference
#         dfs_q = [
#             snpsv.loc[snpsv["POS"].between(bin_starts[i], bin_ends[i])]
#             for i in range(len(bin_starts))
#         ]
#
#         if len(dfs_q) > 1:
#             for i in range(len(dfs_q)):
#                 assert np.all(
#                     dfs_q[i].pivot(index="POS", columns="SAMPLE", values="TOTAL").sum(axis=0) >= min_snp_reads
#                 ), i
#
#         # Infer BAF
#         bafs_q = [
#             compute_baf_wrapper(
#                 d,
#                 blocksize,
#                 max_snps_per_block,
#                 test_alpha,
#                 multisample,
#             )
#             for d in dfs_q
#         ]
#
#     bb_q = merge_data(bins_q, dfs_q, bafs_q, all_names, chromosome)
#
#     bafs_q = bb_q.pivot(index=["#CHR", "START"], columns="SAMPLE", values="BAF").to_numpy()
#     if bafs_q.shape[0] > 2:
#         sp.log(msg=f"Correcting haplotype switches on {chrom_arm} arm...\n", level="STEP")
#         # TODO: pass through other parameters to correct_haplotypes
#         corrected_bafs_q, _ = correct_haplotypes(bafs_q)
#
#         sp.log(
#             msg=f"{len(bb_q)}, {len(bb_q.SAMPLE.unique())}, \
#                         {bafs_q.shape}, {corrected_bafs_q.shape} {corrected_bafs_q.flatten().shape}\n",
#             level="DEBUG",
#         )
#
#         # flatten these results out and put them back into the BAF array
#         bb_q["ORIGINAL_BAF"] = bb_q.BAF
#         bb_q["BAF"] = corrected_bafs_q.flatten()
#     return bb_q
#
#
# def infer_p_baf(
#     all_names, bins_p, blocksize, chromosome, max_snps_per_block, min_snp_reads, multisample, snpsv, test_alpha, xy, chrom_arm,
# ):
#     bin_starts = bins_p[0]
#     bin_ends = bins_p[1]
#     # Partition SNPs for BAF inference
#
#     # Infer BAF
#     if xy:
#         # TODO: compute BAFs for XX
#         dfs_p = None
#         bafs_p = None
#     else:
#         dfs_p = [snpsv.loc[snpsv["POS"].between(bin_starts[i], bin_ends[i])] for i in range(len(bin_starts))]
#
#         if len(dfs_p) > 1:
#             for i in range(len(dfs_p)):
#                 assert np.all(
#                     dfs_p[i].pivot(index="POS", columns="SAMPLE", values="TOTAL").sum(axis=0) >= min_snp_reads
#                 ), i
#
#         bafs_p = [
#             compute_baf_wrapper(
#                 d,
#                 blocksize,
#                 max_snps_per_block,
#                 test_alpha,
#                 multisample,
#             )
#             for d in dfs_p
#         ]
#
#     bb_p = merge_data(bins_p, dfs_p, bafs_p, all_names, chromosome)
#
#     bafs_p = bb_p.pivot(index=["#CHR", "START"], columns="SAMPLE", values="BAF").to_numpy()
#     if bafs_p.shape[0] > 2:
#         sp.log(msg=f"Correcting haplotype switches on {chrom_arm} arm...\n", level="STEP")
#         # TODO: pass through other parameters to correct_haplotypes
#         corrected_bafs_p, _ = correct_haplotypes(bafs_p)
#
#         sp.log(
#             msg=f"{len(bb_p)}, {len(bb_p.SAMPLE.unique())}, \
#                         {bafs_p.shape}, {corrected_bafs_p.shape} {corrected_bafs_p.flatten().shape}\n",
#             level="DEBUG",
#         )
#
#         # flatten these results out and put them back into the BAF array
#         bb_p["ORIGINAL_BAF"] = bb_p.BAF
#         bb_p["BAF"] = corrected_bafs_p.flatten()
#     return bb_p


def infer_arm_baf(
    all_names, arm_bins, blocksize, chromosome, max_snps_per_block, min_snp_reads, multisample, snpsv, test_alpha, xy, chrom_arm,
):
    bin_starts = arm_bins[0]
    bin_ends = arm_bins[1]
    # Partition SNPs for BAF inference

    # Infer BAF
    if xy:
        # TODO: compute BAFs for XX
        dfs_arm = None
        bafs_arm = None
    else:
        dfs_arm = [snpsv.loc[snpsv["POS"].between(bin_starts[i], bin_ends[i])] for i in range(len(bin_starts))]

        if len(dfs_arm) > 1:
            for i in range(len(dfs_arm)):
                assert np.all(
                    dfs_arm[i].pivot(index="POS", columns="SAMPLE", values="TOTAL").sum(axis=0) >= min_snp_reads
                ), i

        bafs_arm = [
            compute_baf_wrapper(
                d,
                blocksize,
                max_snps_per_block,
                test_alpha,
                multisample,
            )
            for d in dfs_arm
        ]

    bb_arm = merge_data(arm_bins, dfs_arm, bafs_arm, all_names, chromosome)

    bafs_arm = bb_arm.pivot(index=["#CHR", "START"], columns="SAMPLE", values="BAF").to_numpy()
    if bafs_arm.shape[0] > 2:
        sp.log(msg=f"Correcting haplotype switches on {chrom_arm} arm...\n", level="STEP")
        # TODO: pass through other parameters to correct_haplotypes
        corrected_bafs_arm, _ = correct_haplotypes(bafs_arm)

        sp.log(
            msg=f"{len(bb_arm)}, {len(bb_arm.SAMPLE.unique())}, \
                        {bafs_arm.shape}, {corrected_bafs_arm.shape} {corrected_bafs_arm.flatten().shape}\n",
            level="DEBUG",
        )

        # flatten these results out and put them back into the BAF array
        bb_arm["ORIGINAL_BAF"] = bb_arm.BAF
        bb_arm["BAF"] = corrected_bafs_arm.flatten()
    return bb_arm


def load_chrom_reads_arrays_from_disk(arraystem, chromosome):
    sp.log(
        msg=f"Loading intermediate files for chromosome {chromosome}\n",
        level="INFO",
    )
    total_counts = np.loadtxt(os.path.join(arraystem, f"{chromosome}.total"), dtype=np.uint32)
    complete_thresholds = np.loadtxt(
        os.path.join(arraystem, f"{chromosome}.thresholds"),
        dtype=np.uint32,
    )
    return complete_thresholds, total_counts


if __name__ == "__main__":
    main()
