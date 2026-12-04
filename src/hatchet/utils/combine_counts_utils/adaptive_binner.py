import hatchet.utils.Supporting as sp
import pandas as pd
import numpy as np
from numpy.typing import NDArray


from dataclasses import dataclass


@dataclass(slots=True, frozen=True)
class AdaptiveBinsResult:
    starts: list[int]
    ends: list[int]
    totals: list[list[float | int]]
    rdrs: list[list[float]]


class AdaptiveBinner:
    __slots__ = (
        "_min_snp_reads",
        "_min_total_reads",
        "_chromosome",
        "_centromere_start",
        "_centromere_end",
        "_complete_thresholds",
        "_total_counts",
        "_snp_counts_df",
    )

    def __init__(
        self,
        positions: NDArray,
        snp_counts: NDArray,
        complete_thresholds: NDArray,
        total_counts: NDArray,
        chromosome: str,
        centromere_start: int,
        centromere_end: int,
        min_snp_reads: int,
        min_total_reads: int,
    ):
        self._min_snp_reads = min_snp_reads
        self._min_total_reads = min_total_reads
        self._chromosome = chromosome
        self._centromere_start = centromere_start
        self._centromere_end = centromere_end
        self._complete_thresholds = complete_thresholds
        self._total_counts = total_counts

        snp_counts_df = pd.DataFrame(data=snp_counts, index=positions)
        self._snp_counts_df = snp_counts_df.sort_index(ascending=True)

    def bin_p_arm(self) -> AdaptiveBinsResult | None:
        snp_counts_df = self._snp_counts_df
        total_counts = self._total_counts
        all_thresholds = self._complete_thresholds
        chrom_arm = "p"

        self._print_binning_begin_msg(chrom_arm)

        has_snps_before_centromere = snp_counts_df.index.searchsorted(self._centromere_start, side="right") > 0

        if has_snps_before_centromere:
            last_snp_before_centromere_idx = snp_counts_df.index.searchsorted(self._centromere_start, side="left") - 1
            last_snp_before_centromere = snp_counts_df.index[last_snp_before_centromere_idx]

            last_threshold_before_centromere_idx = all_thresholds.searchsorted(last_snp_before_centromere, side="right")
            last_threshold_before_centromere = all_thresholds[last_threshold_before_centromere_idx]

            p_idx = np.where(all_thresholds <= last_threshold_before_centromere)[0]
            p_thresholds = all_thresholds[p_idx]
            p_counts = total_counts[p_idx]

            sub_snp_counts_df = snp_counts_df.iloc[:last_snp_before_centromere_idx]

            arm_bins = self._adaptive_bins_arm(
                snp_thresholds=p_thresholds,
                total_counts=p_counts,
                snp_counts_df=sub_snp_counts_df,
                chrom_arm=chrom_arm,
            )

            return arm_bins

        else:
            self._print_no_snps_msg(chrom_arm)
            return None

    def _print_no_snps_msg(self, chrom_arm):
        sp.log(msg=f"No SNPs found in {chrom_arm} arm for {self._chromosome}\n", level="INFO")

    def bin_q_arm(self) -> AdaptiveBinsResult | None:
        snp_counts_df = self._snp_counts_df
        total_counts = self._total_counts
        all_thresholds = self._complete_thresholds

        chrom_arm = "q"

        self._print_binning_begin_msg(chrom_arm)

        has_snps_after_centromere = (snp_counts_df.index.to_numpy() >= self._centromere_end).any()

        if has_snps_after_centromere:
            first_snp_after_centromere_idx = snp_counts_df.index.searchsorted(self._centromere_end, side="right")
            first_snp_after_centromere = snp_counts_df.index[first_snp_after_centromere_idx]

            first_threshold_after_centromere_idx = (
                all_thresholds.searchsorted(first_snp_after_centromere, side="left") - 1
            )
            first_threshold_after_centromere = all_thresholds[first_threshold_after_centromere_idx]

            sub_snp_counts_df = snp_counts_df.iloc[first_snp_after_centromere_idx:]

            q_idx = np.where(all_thresholds >= first_threshold_after_centromere)[0]
            q_thresholds = all_thresholds[q_idx]
            q_counts = total_counts[q_idx]

            arm_bins = self._adaptive_bins_arm(
                snp_thresholds=q_thresholds,
                total_counts=q_counts,
                snp_counts_df=sub_snp_counts_df,
                chrom_arm=chrom_arm,
            )
            return arm_bins
        else:
            self._print_no_snps_msg(chrom_arm)
            return None

    def _print_binning_begin_msg(self, chrom_arm):
        sp.log(msg=f"Binning {chrom_arm} arm of chromosome {self._chromosome}\n", level="INFO")

    def _adaptive_bins_arm(
        self,
        snp_thresholds,
        total_counts,
        snp_counts_df: pd.DataFrame,
        chrom_arm: str,
    ) -> AdaptiveBinsResult:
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
        """

        min_snp_reads = self._min_snp_reads
        min_total_reads = self._min_total_reads

        n_samples = int(total_counts.shape[1] / 2)

        # number of reads that start between snp_thresholds[i] and snp_thresholds[i + 1]
        even_index = np.array([i * 2 for i in range(int(n_samples))], dtype=np.int8)
        # number of reads overlapping position snp_thresholds[i]
        odd_index = np.array([i * 2 + 1 for i in range(int(n_samples))], dtype=np.int8)

        bin_total = np.zeros(n_samples)
        bin_snp = np.zeros(n_samples - 1, dtype=np.uint64)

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
                bin_snp = np.zeros(n_samples - 1, dtype=np.uint64)
                my_start = ends[-1] + 1

        # handle the case of 1 bin
        if len(ends) == 0:
            sp.log(
                msg=f"WARNING: found only 1 bin in {self._chromosome} {chrom_arm} arm, may not meet MSR and MTR\t",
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

        # return starts, ends, totals, rdrs
        return AdaptiveBinsResult(starts=starts, ends=ends, totals=totals, rdrs=rdrs)
