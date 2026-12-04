import numpy as np
import pandas as pd
from scipy.stats import norm
from dataclasses import dataclass


@dataclass(slots=True, frozen=True)
class PhasingResult:
    blocks: list[list[int]]
    singletons: set[int]
    orphans: set[int]


def merge_phasing(all_phase_data: list[PhasingResult]) -> PhasingResult:
    """
    Merge phasing results across all samples:
    if a pair of SNPs is split in any sample, they won't be split.
    """

    if len(all_phase_data) == 1:
        return all_phase_data[0]

    singletons = set()
    orphans = set()
    breaks = set()

    for sample_phase_data in all_phase_data:
        singletons = singletons.union(sample_phase_data.singletons)
        orphans = orphans.union(sample_phase_data.orphans)

        # Identify breaks
        blocking = sample_phase_data.blocks

        for j in range(len(blocking) - 1):
            if blocking[j][-1] == blocking[j + 1][0] - 1:
                breaks.add(blocking[j][-1])

    # Split blocking in sample 1 to match other breaks
    blocks = []
    for b in all_phase_data[0].blocks:
        br = np.argwhere([a in breaks or a in orphans for a in b[:-1]])
        blocks.extend([list(a) for a in np.split(b, br.flatten() + 1)])

    orphans = orphans.union([a[0] for a in blocks if len(a) == 1])
    blocks = [b for b in blocks if len(b) > 1]

    block_set = {e for block in blocks for e in block}

    orphans = orphans - block_set
    singletons = singletons - block_set

    return PhasingResult(blocks=blocks, singletons=singletons, orphans=orphans)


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


class BinomPropTester:
    __slots__ = (
        "_alpha",
        "_original_df",
        "_orig_cols",
        "_res_col_label",
        "_x_label",
        "_n_label",
        "_p_label",
        "_flip_label",
        "_orig_cols_to_keep",
        "_df_shift",
        "_df",
    )

    def __init__(self, df_orig: pd.DataFrame, alpha: float | int):
        self._alpha = alpha
        self._original_df = df_orig
        self._orig_cols = df_orig.columns.tolist()
        self._res_col_label = "should_not_merge_with_next"
        self._x_label = "x"
        self._n_label = "n"
        self._p_label = "p"
        self._flip_label = "FLIP"
        self._orig_cols_to_keep = ["POS", self._flip_label]

        self._compute_unshifted_x_n_p_columns()

        self._df_shift = self._build_shifted_df()
        self._df = self._build_subset_unshifted_df()

    def binom_prop_test(self):
        df = self._df
        z_label = "z"
        z_cdf_label = "z_cdf"
        z_check_label = "z_check"
        res_col_label = self._res_col_label

        z = self._compute_z()

        df[z_label] = z
        df[z_cdf_label] = norm.cdf(z)
        z_gt_zero_indices = df[z_label] > 0
        df[z_check_label] = 0.0

        pre_z_gt_zero = 1 - df[z_cdf_label].loc[z_gt_zero_indices].to_numpy()
        pre_z_gt_zero *= 2
        df.loc[z_gt_zero_indices, z_check_label] = pre_z_gt_zero
        df.loc[~z_gt_zero_indices, z_check_label] = 2 * df[z_cdf_label].loc[~z_gt_zero_indices].to_numpy()

        df[res_col_label] = df[z_check_label] < self._alpha
        df.loc[(df[self._flip_label].isna()) | (self._df_shift[self._flip_label].isna()), res_col_label] = True
        df = df[[*self._orig_cols_to_keep, res_col_label]]

        ret_df = pd.merge(self._original_df[self._orig_cols], df, how="left")
        ret_df[res_col_label] = ret_df[res_col_label].fillna(False)
        return ret_df

    def _compute_unshifted_x_n_p_columns(self):
        df = self._original_df
        x_label = self._x_label
        n_label = self._n_label
        alt_col = "ALT"
        ref_col = "REF"

        df[x_label] = df[alt_col]
        df.loc[df[self._flip_label] > 0, x_label] = df[ref_col]
        df[n_label] = (df[alt_col] + df[ref_col]).clip(lower=1)
        df[self._p_label] = df[x_label] / df[n_label]

    def _build_shifted_df(self) -> pd.DataFrame:
        cols_to_shift = self._get_cols_to_shift_list()
        df_shift = self._original_df[cols_to_shift].shift(-1)
        df_shift = df_shift.iloc[:-1]
        return df_shift

    def _get_cols_to_shift_list(self):
        cols_to_shift = [self._flip_label, self._x_label, self._n_label, self._p_label]
        return cols_to_shift

    def _build_subset_unshifted_df(self) -> pd.DataFrame:
        cols_to_shift = self._get_cols_to_shift_list()
        shifted_merge_cols = self._orig_cols_to_keep + cols_to_shift[1:]
        df = self._original_df[shifted_merge_cols]
        df = df.iloc[:-1]
        return df

    def _compute_z(self):
        # (p1 - p2) / denom
        z_denominator = self._compute_z_denominator()

        p1 = self._df[self._p_label].to_numpy()
        p2 = self._df_shift[self._p_label].to_numpy()

        z = p1 - p2
        z /= z_denominator
        return z

    def _compute_z_denominator(self):
        # z_denominator = np.sqrt(p * (1 - p) * (1 / n1 + 1 / n2))
        p = self._compute_p()
        n1 = self._df[self._n_label].to_numpy()
        n2 = self._df_shift[self._n_label].to_numpy()

        one_minus_p = 1 - p
        z_denominator = np.multiply(p, one_minus_p, out=p)

        z_denominator_t2 = 1 / n1
        z_denominator_t2 += 1 / n2

        z_denominator *= z_denominator_t2
        z_denominator = np.sqrt(z_denominator, out=z_denominator)

        return z_denominator

    def _compute_p(self):
        x1 = self._df[self._x_label].to_numpy()
        x2 = self._df_shift[self._x_label].to_numpy()
        n1 = self._df[self._n_label].to_numpy()
        n2 = self._df_shift[self._n_label].to_numpy()

        p_numerator = x1 + x2
        p_denominator = n1 + n2

        # p = p_numerator / p_denominator
        p = np.divide(p_numerator, p_denominator, out=p_numerator)
        p = p.clip(min=0.001, max=0.999, out=p)

        return p


def binom_prop_test_vectorised(df_orig: pd.DataFrame, alpha=0.1):
    binom_prop_tester = BinomPropTester(df_orig, alpha)
    ret_df = binom_prop_tester.binom_prop_test()
    return ret_df


def block_segment(df: pd.DataFrame, blocksize, max_snps_per_block):
    """
    Given a pandas dataframe containing read counts for a contiguous segment of SNPs,
    collects SNPs into phase blocks of size at most <blocksize> containing at most
    <max_snps_per_block> SNPs each.
    """
    splits = []

    my_start = df.iloc[0].POS
    n = 1
    for r in df.itertuples(index=True):
        i = df.index.get_loc(r[0])
        if i == 0:
            continue

        if n >= max_snps_per_block or r.POS - my_start > blocksize:
            splits.append(i)
            my_start = r.POS
            n = 1
        else:
            n += 1
    return np.split(df.index.to_numpy(), splits)


def block_segment_batched(df: pd.DataFrame, blocksize: int, max_snps_per_block: int):
    """
    Given a pandas dataframe containing read counts for a contiguous segment of SNPs,
    collects SNPs into phase blocks of size at most <blocksize> containing at most
    <max_snps_per_block> SNPs each.
    """
    splits = []

    while len(df) > 0:
        start_pos = df.iloc[0]["POS"]
        candidate_max_snps = df.iloc[:max_snps_per_block]
        block_size_series = candidate_max_snps["POS"] - start_pos
        block_size_idx = block_size_series.searchsorted(blocksize, side="right")

        len_snps = len(candidate_max_snps)
        len_blocksize = block_size_idx

        if len_snps < len_blocksize:
            curr_block = candidate_max_snps
        elif len_blocksize < len_snps:
            curr_block = candidate_max_snps.iloc[:block_size_idx]
        else:
            curr_block = candidate_max_snps

        splits.append(curr_block.index.to_numpy())
        curr_block_last_idx_label = curr_block.index[-1]
        new_block_idx = curr_block.index.get_loc(curr_block_last_idx_label) + 1
        df = df.iloc[new_block_idx:]

    return splits


def consecutive(data, stepsize=1):
    return np.split(data, np.where(np.diff(data) != stepsize)[0] + 1)


def phase_blocks_sequential(df: pd.DataFrame, blocksize=50e3, max_snps_per_block=10, alpha=0) -> PhasingResult:
    if len(df) == 0:
        return PhasingResult([], set(), set())

    """NOTE: this currently only supports single-sample data"""
    assert df["SAMPLE"].nunique() == 1
    assert df["CHR"].nunique() == 1

    df = df.sort_values("POS", ignore_index=True)

    # Identify contiguous segments of SNPs with phasing information
    segments = consecutive(np.where(~df.PHASE.isna())[0])
    orphans = set()

    if alpha < 1:

        df = binom_prop_test_vectorised(
            df,
            alpha=alpha,
        )

        no_merge = np.where(df["should_not_merge_with_next"].iloc[:-1])[0]
        nm = np.vstack([no_merge, no_merge + 1])

        new_segments = []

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

    for i, segment in enumerate(segments):
        if len(segment) == 0:
            pass
        elif len(segment) == 1:
            blocks.append(list(segment))
        else:
            my_df = df.iloc[segment]
            new_blocks = block_segment_batched(my_df, blocksize, max_snps_per_block)
            blocks.extend(new_blocks)

    blocks = sorted(blocks, key=lambda x: x[0])
    singletons = set(np.where(df.PHASE.isna())[0])

    return PhasingResult(blocks=blocks, singletons=singletons, orphans=orphans)


def collapse_blocks(df: pd.DataFrame, phase_data: PhasingResult, chromosome: int|str):
    ### Construct blocked 1-bed table
    # First, merge blocks for those SNPs that are in the same block

    singletons_orphans_union = phase_data.singletons.union(phase_data.orphans)
    singletons_orphans_arr = np.array(sorted(singletons_orphans_union))
    blocks = phase_data.blocks

    col_order = [
            "CHR",
            "START",
            "END",
            "SAMPLE",
            "ALT",
            "REF",
            "TOTAL",
            "#SNPS",
        ]

    sample_df_list = []
    flip_mask = df["FLIP"] > 0
    df["phased_alt"] = df["ALT"]
    df.loc[flip_mask, "phased_alt"] = df["REF"]
    df["phased_ref"] = df["REF"]
    df.loc[flip_mask, "phased_ref"] = df["ALT"]

    for sample, sample_df in df.groupby("SAMPLE"):

        orphans_singletons_df = sample_df.iloc[singletons_orphans_arr]
        orphans_singletons_df["#SNPS"] = 1
        orphans_singletons_df["START"] = orphans_singletons_df["POS"]
        orphans_singletons_df["END"] = orphans_singletons_df["POS"]
        orphans_singletons_df = orphans_singletons_df[col_order]

        block_records = []
        for block in blocks:
            block_df: pd.DataFrame = sample_df.iloc[block]

            record = {"CHR": chromosome,
                      "START": block_df["POS"].min(),
                      "END": block_df["POS"].max(),
                      "SAMPLE": sample,
                      "ALT": block_df["phased_alt"].sum(),
                      "REF": block_df["phased_ref"].sum(),
                      "TOTAL": block_df["TOTAL"].sum(),
                      "#SNPS": len(block_df)}
            block_records.append(record)

        all_blocks_df = pd.DataFrame(block_records)
        sample_blocks_df = pd.concat([all_blocks_df, orphans_singletons_df], ignore_index=True)
        sample_df_list.append(sample_blocks_df)

    ret_df = pd.concat(sample_df_list, ignore_index=True)
    ret_df = ret_df[col_order]
    ret_df = ret_df.sort_values(by=["CHR", "START", "SAMPLE"], ignore_index=True)
    return ret_df


def perform_phasing_preproc(bin_snps, blocksize, max_snps_per_block, test_alpha):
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
    phase_data = merge_phasing(all_phase_data)

    bin_snps = collapse_blocks(bin_snps, phase_data, bin_snps.iloc[0].CHR)
    return bin_snps


def build_phase_table(base_phase_table, phases, raw_phases):
    base_phase_table["haplotype_0_phase"] = phases
    base_phase_table["haplotype_1_phase"] = 1 - phases
    base_phase_table["haplotype_0_raw_phase_val"] = raw_phases
    base_phase_table["haplotype_1_raw_phase_val"] = 1 - raw_phases
    base_phase_table["haplotype_0_allele"] = "REF"
    base_phase_table.loc[base_phase_table["haplotype_0_phase"] == 1, "haplotype_0_allele"] = "ALT"
    base_phase_table["haplotype_1_allele"] = "ALT"
    base_phase_table.loc[base_phase_table["haplotype_0_phase"] == 1, "haplotype_1_allele"] = "REF"
    return base_phase_table
