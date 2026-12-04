from dataclasses import dataclass
from multiprocessing import get_context
from concurrent.futures import ProcessPoolExecutor, as_completed
import os
import traceback
from typing import LiteralString

import numpy as np
import pandas as pd
from numpy.typing import NDArray

from hatchet.utils.ArgParsing import parse_combine_counts_args
import hatchet.utils.Supporting as sp
from hatchet.utils.combine_counts_utils.adaptive_binner import AdaptiveBinner, AdaptiveBinsResult
from hatchet.utils.combine_counts_utils.baf_inference import ComputeBafArmResult
from hatchet.utils.combine_counts_utils.baf_inference.multi_sample import compute_baf_task_multi
from hatchet.utils.combine_counts_utils.baf_inference.single_sample import compute_baf_task_single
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
    use_classic_phase_filter: bool


def main(args=None):
    sp.log(msg="# Parsing and checking input arguments\n", level="STEP")
    args = parse_combine_counts_args(args)
    combine_counts_args = CombineCountsArgs(**args)
    sp.logArgs(args, 80)

    sweet_lil_launcher = PoolLauncher(combine_counts_args)

    counts_outfiles, phase_outfiles = sweet_lil_launcher.launch_that_pool()

    outfile = combine_counts_args.outfile

    big_bb = merge_processed_chrom_bb_tables(counts_outfiles)

    correct_read_counts_per_sample(combine_counts_args.totalcounts, big_bb, combine_counts_args.sample_names)

    autosomal_bb = perform_GC_correction_on_autosomes(big_bb, combine_counts_args)

    # Convert intervals from closed to half-open to match .1bed/HATCHet standard format
    autosomal_bb.END = autosomal_bb.END + 1
    autosomal_bb.to_csv(outfile, index=False, sep="\t")

    big_bb.END = big_bb.END + 1
    big_bb.to_csv(outfile + ".withXY", index=False, sep="\t")

    del autosomal_bb
    del big_bb

    delete_intermediate_chrom_files(counts_outfiles)

    merge_and_write_phasing_table(outfile, phase_outfiles)

    delete_intermediate_chrom_files(phase_outfiles, deleted_file_descriptor="phasing")

    sp.log(msg="# Done\n", level="STEP")


def merge_and_write_phasing_table(outfile, phase_outfiles):
    sp.log(
        msg="# Merging per-chromosome phasing files\n",
        level="STEP",
    )

    phasing_df = pd.concat(map(pd.read_table, phase_outfiles), ignore_index=True)
    phasing_df.to_csv(outfile + "_phasing.tsv.gz", index=False, sep="\t")


class PoolLauncher:

    __slots__ = "_args", "_n_workers", "_chr2centro"

    def __init__(self, combine_counts_args: CombineCountsArgs):
        self._args: CombineCountsArgs = combine_counts_args
        args = combine_counts_args
        self._n_workers: int = min(len(args.chromosomes), args.processes)
        self._chr2centro = load_centromere_table(args.chromosomes, args.ref_version, args.use_chr)

    def launch_that_pool(self):
        args = self._args
        counts_files = []
        phase_files = []

        if self._n_workers == 1:
            # counts_files = [run_chromosome(*self._get_args_tuple(chrom)) for chrom in args.chromosomes]
            # counts_files = []
            # phase_files = []
            for chrom in args.chromosomes:
                chrom_counts_file, chrom_phases_file = run_chromosome(*self._get_args_tuple(chrom))
                counts_files.append(chrom_counts_file)
                phase_files.append(chrom_phases_file)
        else:

            with ProcessPoolExecutor(max_workers=self._n_workers, mp_context=get_context("spawn")) as pool:
                pool_results = {
                    pool.submit(
                        run_chromosome,
                        *self._get_args_tuple(chrom)
                    )
                    for chrom in args.chromosomes
                }

                for future in as_completed(pool_results):
                    exception = future.exception()

                    if exception is not None:
                        raise exception

                    chrom_counts_file, chrom_phases_file = future.result()
                    counts_files.append(chrom_counts_file)
                    phase_files.append(chrom_phases_file)
                    pool_results.remove(future)
                    del future
        return counts_files, phase_files

    def _get_args_tuple(self, chrom):
        args = self._args
        chr2centro = self._chr2centro

        args_tuple = (args.baffile,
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
                    args.use_classic_phase_filter,
                    f"{args.outfile}.phasing_{chrom}",)
        return args_tuple


def perform_GC_correction_on_autosomes(big_bb, combine_counts_args):
    sp.log(
        msg="# Performing GC bias correction on read depth signal\n",
        level="STEP",
    )

    autosomes = set([ch for ch in big_bb["#CHR"] if not (ch.endswith("X") or ch.endswith("Y"))])
    autosomal_bb = big_bb.loc[big_bb["#CHR"].isin(autosomes)].copy()

    # perform GC bias correction
    autosomal_bb = rd_gccorrect(autosomal_bb, combine_counts_args.referencefasta)
    return autosomal_bb


def correct_read_counts_per_sample(totalcounts: str, big_bb: pd.DataFrame, sample_names: list[str]):
    # For each sample, correct read counts to account for differences in coverage (as in HATCHet)
    # (i.e., multiply read counts by total-reads-normal/total-reads-sample)
    rc = pd.read_table(totalcounts, header=None, names=["SAMPLE", "#READS"])
    normal_name = sample_names[0]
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

    if "NORMAL_READS" not in big_bb.columns:
        sp.log("# NOTE: adding NORMAL_READS column to bb file", level="INFO")
        big_bb["NORMAL_READS"] = (big_bb.CORRECTED_READS / big_bb.RD).astype(np.uint32)


def delete_intermediate_chrom_files(outfiles, deleted_file_descriptor: str= "BB"):
    sp.log(
        msg=f"# Deleting intermediate chromosomal {deleted_file_descriptor} files:\n",
        level="STEP",
    )
    # [os.remove(f) for f in outfiles]
    for chrom_out_file in outfiles:
        sp.log(
            msg=f"\t- {chrom_out_file}\n",
            level="INFO",
        )
        os.remove(chrom_out_file)


def merge_processed_chrom_bb_tables(outfiles) -> pd.DataFrame:
    sp.log(
        msg="# Merging per-chromosome bb files and correcting read counts\n",
        level="STEP",
    )

    bbs = [pd.read_table(bb, dtype={"#CHR": "string"}) for bb in outfiles]
    big_bb = pd.concat(bbs)
    big_bb = big_bb.sort_values(by=["#CHR", "START", "SAMPLE"], ignore_index=True)

    big_bb["CORRECTED_READS"] = np.nan
    return big_bb


class ReaderOfSNPs:
    __slots__ = "all_names", "baf_file", "curr_chromosome", "phasefile", "use_og_hatchet_filter"

    def __init__(
        self,
        baf_file: str,
        curr_chromosome: str,
        all_names: list[str | LiteralString],
        use_og_hatchet_filter=False,
        phasefile: str | None = None,
    ):
        self.all_names = all_names[1:]
        self.baf_file = baf_file
        self.curr_chromosome = curr_chromosome
        self.phasefile = phasefile
        self.use_og_hatchet_filter: bool = use_og_hatchet_filter

        if self.use_og_hatchet_filter:
            sp.log(
                msg="NOTE: Classic SNP-phase filter is enabled, SNPs may include unphased SNPs, updated filter keeps only phased SNPs -- consider using it (ಠ_ಠ)\n",
                level="INFO",
            )

    def read_those_SNPs(self) -> tuple[NDArray, NDArray, pd.DataFrame]:

        snpsv = self.load_snp_allele_counts()

        if self.phasefile is not None:
            snpsv = self._keep_only_phased_SNPs(snpsv)

        if self.use_og_hatchet_filter:
            snpsv, snp_counts = self._og_hatchet_filter(snpsv)
        else:
            snpsv = self._filter_SNPs_if_not_present_in_all_samples(snpsv)
            snp_counts = snpsv.pivot(index="POS", columns="SAMPLE", values="TOTAL")

        self._validate_snp_counts(snp_counts)

        return snp_counts.index.to_numpy(), snp_counts.to_numpy(), snpsv

    # noinspection PyMethodMayBeStatic
    def _filter_SNPs_if_not_present_in_all_samples(self, snpsv) -> pd.DataFrame:
        num_samples = snpsv["SAMPLE"].nunique()

        # if "PHASE" in snpsv.columns:
        #     grp_cols = ["POS", "PHASE"]
        # else:
        grp_cols = "POS"

        group_transform = snpsv.groupby(grp_cols)["SAMPLE"].transform("size")
        snpsv = snpsv.loc[group_transform == num_samples]
        return snpsv

    def _og_hatchet_filter(self, snpsv) -> tuple[pd.DataFrame, pd.DataFrame]:
        snp_counts = snpsv.pivot(index="POS", columns="SAMPLE", values="TOTAL")
        missing_pos = snp_counts.isna().any(axis=1)
        snp_counts = snp_counts.dropna(axis=0)
        snpsv = snpsv.loc[~snpsv["POS"].isin(missing_pos[missing_pos].index)]
        return snpsv, snp_counts

    def _keep_only_phased_SNPs(self, snpsv) -> pd.DataFrame:
        phases = self._build_phase_table()
        how_merge = "inner"
        if self.use_og_hatchet_filter:
            how_merge = "left"
        snpsv = pd.merge(snpsv, phases, on=["CHR", "POS"], how=how_merge)
        return snpsv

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
            raise ValueError(" Naughty lil' coder, this (phase) file doesn't exist! (╯°□°)╯︵ ┻━┻\n")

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

        if len(df_list) == 0:
            raise ValueError(
                "Phased VCF FORMAT column has no GT value, VCF assumed to be either unphased or misconstructed"
            )

        phases = pd.concat(df_list, ignore_index=True)

        valid_phase_genotypes = {"1|0", "0|1"}
        phases = phases.loc[phases[phase_col].isin(valid_phase_genotypes)]
        phases[phase_col] = phases[phase_col].astype("category")

        return phases


def read_snps(baf_file, curr_chromosome, all_names, use_classic_phase_filter: bool, phasefile=None):
    """
    Read and validate SNP data for this patient (TSV table output from HATCHet deBAF.py).
    """
    snp_reader = ReaderOfSNPs(
        baf_file, curr_chromosome, all_names, phasefile=phasefile, use_og_hatchet_filter=use_classic_phase_filter
    )
    return snp_reader.read_those_SNPs()


def compute_baf_wrapper(bin_snps, blocksize, max_snps_per_block, test_alpha, multisample):
    if multisample:
        return compute_baf_task_multi(bin_snps, blocksize, max_snps_per_block, test_alpha)
    else:
        return compute_baf_task_single(bin_snps, blocksize, max_snps_per_block, test_alpha)


def merge_data(bins: AdaptiveBinsResult, dfs: None | list[pd.DataFrame], bafs: list[dict[str, ComputeBafArmResult]] | None, sample_names: list[str], chromosome: str|int):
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
    for i in range(len(bins.starts)):
        start = bins.starts[i]
        end = bins.ends[i]
        totals = bins.totals[i]
        rdrs = bins.rdrs[i]

        if dfs is not None:
            assert dfs[i].POS.min() >= start and dfs[i].POS.max() <= end, (
                start,
                end,
                i,
                dfs[i].POS.min(),
                dfs[i].POS.max(),
            )
            # snpcounts_from_df = dfs[i].pivot(index="POS", columns="SAMPLE", values="TOTAL").sum(axis=0)

        for j in range(len(sample_names)):
            sample = sample_names[j]
            total = totals[j + 1]
            normal_reads = totals[0]
            rdr = rdrs[j]

            if dfs is not None:
                # nsnps, cov, baf, alpha, beta = bafs[i][sample]
                # nsnps, cov, baf, alpha, beta = bafs[i][sample]
                bafs_obj = bafs[i][sample]
                nsnps = bafs_obj.n_snps
                cov = bafs_obj.cov
                baf = bafs_obj.baf
                alpha = bafs_obj.alpha
                beta = bafs_obj.beta
                snpcounts_from_df = dfs[i].pivot(index="POS", columns="SAMPLE", values="TOTAL").sum(axis=0)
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
    chromosome: str,
    chrom_arm,
    min_prop_switch=0.01,
    n_segments=20,
    min_switch_density=0.1,
    min_mean_baf=0.48,
    minmax_al_imb=0.02,
):
    sp.log(msg=f"Attempting haplotype corrections in {chromosome} {chrom_arm} arm\n", level="INFO")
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
    chrom_counts_outfile,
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
    use_classic_phase_filter: bool,
    chrom_phases_outfile,
) -> tuple[str, str]:
    """
    Perform adaptive binning and infer BAFs to produce a HATCHet BB file for a single chromosome.
    """

    try:
        if os.path.exists(chrom_counts_outfile):
            sp.log(
                msg=f"Output file already exists, skipping chromosome {chromosome}\n",
                level="INFO",
            )
            return chrom_counts_outfile

        bin_builder, min_snp_reads, snpsv = parse_chrom_input_init_bin_builder(
            all_names,
            arraystem,
            baffile,
            centromere_end,
            centromere_start,
            chromosome,
            min_snp_reads,
            min_total_reads,
            phasefile,
            xy,
            use_classic_phase_filter,
        )

        bins_p = bin_builder.bin_p_arm()
        bins_q = bin_builder.bin_q_arm()
        del bin_builder

        infer_baf_runner = InferBAFRunner(
            all_names,
            blocksize,
            chromosome,
            max_snps_per_block,
            min_snp_reads,
            multisample,
            snpsv,
            test_alpha,
            xy,
        )

        bb_p, phases_p = infer_baf_runner.infer_arm_baf(bins_p, "p")
        bb_q, phases_q = infer_baf_runner.infer_arm_baf(bins_q, "q")

        if bb_p is None and bb_q is None:
            raise ValueError(sp.error(f"No SNPs found on either arm of chromosome {chromosome}!"))

        bb = pd.concat([bb_p, bb_q])
        bb.to_csv(chrom_counts_outfile, index=False, sep="\t")

        chrom_phases = pd.concat([phases_p, phases_q], ignore_index=True)
        chrom_phases.to_csv(chrom_phases_outfile, index=False, sep="\t")

        sp.log(msg=f"Done chromosome {chromosome}\n", level="INFO")

        return chrom_counts_outfile, chrom_phases_outfile
    except Exception as e:
        sp.log(msg=f"Error in chromosome {chromosome}:", level="ERROR")
        sp.log(msg=str(e), level="ERROR")
        traceback.print_exc()
        raise e


def parse_chrom_input_init_bin_builder(
    all_names,
    arraystem,
    baffile,
    centromere_end,
    centromere_start,
    chromosome,
    min_snp_reads,
    min_total_reads,
    phasefile,
    xy,
    use_classic_phase_filter: bool,
) -> tuple[AdaptiveBinner, int, pd.DataFrame | None]:
    complete_thresholds, total_counts = load_chrom_reads_arrays_from_disk(arraystem, chromosome)

    # TODO: identify whether XX or XY, and only avoid SNPs/BAFs for XY
    if xy:
        sp.log(
            msg="Running on sex chromosome -- ignoring SNPs \n",
            level="INFO",
        )
        min_snp_reads = 0

        positions, snp_counts, snpsv = build_sex_chromosome_dummy_snp_tables(
            all_names,
            centromere_end,
            centromere_start,
            complete_thresholds,
        )

    else:
        positions, snp_counts, snpsv = read_snps(
            baffile,
            chromosome,
            all_names,
            use_classic_phase_filter,
            phasefile=phasefile,
        )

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
    return bin_builder, min_snp_reads, snpsv


def build_sex_chromosome_dummy_snp_tables(
    all_names,
    centromere_end,
    centromere_start,
    complete_thresholds,
):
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
    return positions, snp_counts, snpsv


class InferBAFRunner:
    __slots__ = (
        "_xy",
        "_test_alpha",
        "_snpsv",
        "_multisample",
        "_min_snp_reads",
        "_max_snps_per_block",
        "_all_names",
        "_blocksize",
        "_chromosome",
        "_compute_baf_fxn"
    )

    def __init__(
        self,
        all_names: list[str],
        blocksize: int,
        chromosome: str,
        max_snps_per_block: int,
        min_snp_reads: int,
        multisample: bool,
        snpsv: pd.DataFrame | None,
        test_alpha: float,
        xy: bool,
    ):
        self._xy = xy
        self._test_alpha = test_alpha
        self._snpsv = snpsv
        self._multisample = multisample
        self._min_snp_reads = min_snp_reads
        self._max_snps_per_block = max_snps_per_block
        self._all_names = all_names
        self._blocksize = blocksize
        self._chromosome = chromosome

        if multisample:
            self._compute_baf_fxn = compute_baf_task_multi
        else:
            self._compute_baf_fxn = compute_baf_task_single

    def infer_arm_baf(self, arm_bins: AdaptiveBinsResult | None, chrom_arm: str) -> tuple[pd.DataFrame | None, pd.DataFrame | None]:

        if arm_bins is None:
            return None, None

        bin_starts = arm_bins.starts
        bin_ends = arm_bins.ends
        snpsv = self._snpsv
        # Partition SNPs for BAF inference

        sp.log(
            msg=f"Computing BAF for {self._chromosome} {chrom_arm} arm\n",
            level="INFO",
        )

        # Infer BAF
        if self._xy:
            # TODO: compute BAFs for XX
            dfs_arm = None
            bafs_arm = None
            arm_phase_df = None
        else:
            dfs_arm = [snpsv.loc[snpsv["POS"].between(bin_starts[i], bin_ends[i])] for i in range(len(bin_starts))]

            if len(dfs_arm) > 1:
                for i in range(len(dfs_arm)):
                    assert np.all(
                        dfs_arm[i].pivot(index="POS", columns="SAMPLE", values="TOTAL").sum(axis=0)
                        >= self._min_snp_reads
                    ), i

            bafs_arm = []
            phase_df_list = []
            for d in dfs_arm:
                bin_baf_res, bin_phase_df = self._compute_baf_fxn(
                    d,
                    self._blocksize,
                    self._max_snps_per_block,
                    self._test_alpha,
                )
                bafs_arm.append(bin_baf_res)
                phase_df_list.append(bin_phase_df)

            arm_phase_df = pd.concat(phase_df_list, ignore_index=True)

        bb_arm = merge_data(arm_bins, dfs_arm, bafs_arm, self._all_names, self._chromosome)

        self._correct_haplotype_switches(bb_arm, chrom_arm)

        return bb_arm, arm_phase_df

    def _correct_haplotype_switches(self, bb_arm, chrom_arm):
        bafs_arm = bb_arm.pivot(index=["#CHR", "START"], columns="SAMPLE", values="BAF").to_numpy()
        if bafs_arm.shape[0] > 2:
            sp.log(msg=f"Correcting haplotype switches on {self._chromosome} {chrom_arm} arm...\n", level="STEP")
            # TODO: pass through other parameters to correct_haplotypes
            corrected_bafs_arm, _ = correct_haplotypes(
                bafs_arm,
                chromosome=self._chromosome,
                chrom_arm=chrom_arm,
            )

            sp.log(
                msg=f"{len(bb_arm)}, {len(bb_arm.SAMPLE.unique())}, \
                            {bafs_arm.shape}, {corrected_bafs_arm.shape} {corrected_bafs_arm.flatten().shape}\n",
                level="DEBUG",
            )

            # flatten these results out and put them back into the BAF array
            bb_arm["ORIGINAL_BAF"] = bb_arm.BAF
            bb_arm["BAF"] = corrected_bafs_arm.flatten()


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
