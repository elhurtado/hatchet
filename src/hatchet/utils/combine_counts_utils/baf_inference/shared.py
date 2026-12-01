import numpy as np
import pandas as pd
from scipy.stats import norm
from numpy.typing import NDArray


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

    block_set = {e for block in blocks for e in block}

    orphans = orphans - block_set
    singletons = singletons - block_set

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


class BinomPropTester:
    __slots__ = (
        "alpha",
        "original_df",
        "orig_cols",
        "res_col_label",
        "x_label",
        "n_label",
        "p_label",
        "flip_label",
        "orig_cols_to_keep",
        "df_shift",
        "df",
    )

    def __init__(self, df_orig: pd.DataFrame, alpha: float | int):
        self.alpha = alpha
        self.original_df = df_orig
        self.orig_cols = df_orig.columns.tolist()
        self.res_col_label = "should_not_merge_with_next"
        self.x_label = "x"
        self.n_label = "n"
        self.p_label = "p"
        self.flip_label = "FLIP"
        self.orig_cols_to_keep = ["POS", self.flip_label]

        self._compute_unshifted_x_n_p_columns()

        self.df_shift = self._build_shifted_df()
        self.df = self._build_subset_unshifted_df()

    def binom_prop_test(self):
        df = self.df
        z_label = "z"
        z_cdf_label = "z_cdf"
        z_check_label = "z_check"
        res_col_label = self.res_col_label

        z = self._compute_z()

        df[z_label] = z
        df[z_cdf_label] = norm.cdf(z)
        z_gt_zero_indices = df[z_label] > 0
        df[z_check_label] = 0.0

        pre_z_gt_zero = 1 - df[z_cdf_label].loc[z_gt_zero_indices].to_numpy()
        pre_z_gt_zero *= 2
        df.loc[z_gt_zero_indices, z_check_label] = pre_z_gt_zero
        df.loc[~z_gt_zero_indices, z_check_label] = 2 * df[z_cdf_label].loc[~z_gt_zero_indices].to_numpy()

        df[res_col_label] = df[z_check_label] < self.alpha
        df.loc[(df[self.flip_label].isna()) | (self.df_shift[self.flip_label].isna()), res_col_label] = True
        df = df[[*self.orig_cols_to_keep, res_col_label]]

        ret_df = pd.merge(self.original_df[self.orig_cols], df, how="left")
        ret_df[res_col_label] = ret_df[res_col_label].fillna(False)
        return ret_df

    def _compute_unshifted_x_n_p_columns(self):
        df = self.original_df
        x_label = self.x_label
        n_label = self.n_label
        alt_col = "ALT"
        ref_col = "REF"

        df[x_label] = df[alt_col]
        df.loc[df[self.flip_label] > 0, x_label] = df[ref_col]
        df[n_label] = (df[alt_col] + df[ref_col]).clip(lower=1)
        df[self.p_label] = df[x_label] / df[n_label]

    def _build_shifted_df(self) -> pd.DataFrame:
        cols_to_shift = self._get_cols_to_shift_list()
        df_shift = self.original_df[cols_to_shift].shift(-1)
        df_shift = df_shift.iloc[:-1]
        return df_shift

    def _get_cols_to_shift_list(self):
        cols_to_shift = [self.flip_label, self.x_label, self.n_label, self.p_label]
        return cols_to_shift

    def _build_subset_unshifted_df(self) -> pd.DataFrame:
        cols_to_shift = self._get_cols_to_shift_list()
        shifted_merge_cols = self.orig_cols_to_keep + cols_to_shift[1:]
        df = self.original_df[shifted_merge_cols]
        df = df.iloc[:-1]
        return df

    def _compute_z(self):
        # (df[p_label].to_numpy() - df[p2].to_numpy()) / denom
        z_denominator = self._compute_z_denominator()

        p1 = self.df[self.p_label].to_numpy()
        p2 = self.df_shift[self.p_label].to_numpy()

        z = p1 - p2
        z /= z_denominator
        return z

    def _compute_z_denominator(self):
        # z_denominator = np.sqrt(p * (1 - p) * (1 / n1 + 1 / n2))
        p = self._compute_p()
        n1 = self.df[self.n_label].to_numpy()
        n2 = self.df_shift[self.n_label].to_numpy()

        one_minus_p = 1 - p
        z_denominator = np.multiply(p, one_minus_p, out=p)

        z_denominator_t2 = 1 / n1
        z_denominator_t2 += 1 / n2

        z_denominator *= z_denominator_t2
        z_denominator = np.sqrt(z_denominator, out=z_denominator)

        return z_denominator

    def _compute_p(self):
        x1 = self.df[self.x_label].to_numpy()
        x2 = self.df_shift[self.x_label].to_numpy()
        n1 = self.df[self.n_label].to_numpy()
        n2 = self.df_shift[self.n_label].to_numpy()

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


def phase_blocks_sequential(df: pd.DataFrame, blocksize=50e3, max_snps_per_block=10, alpha=0):
    if len(df) == 0:
        return []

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

    return blocks, singletons, orphans


def collapse_blocks_old(df, blocks, singletons, orphans, ch):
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

def collapse_blocks(df, blocks, singletons: set[int], orphans: set[int], chromosome):
    ### Construct blocked 1-bed table
    # First, merge blocks for those SNPs that are in the same block

    singletons_orphans_union = singletons.union(orphans)
    singletons_orphans_arr = np.array(sorted(singletons_orphans_union))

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

    rows = []
    sample_df_list = []
    flip_mask = df["FLIP"] > 0
    df["phased_alt"] = df["ALT"]
    df.loc[flip_mask, "phased_alt"] = df["REF"]
    df["phased_ref"] = df["REF"]
    df.loc[flip_mask, "phased_ref"] = df["ALT"]

    # df["phased_alt"] =

    for sample, sample_df in df.groupby("SAMPLE"):
        i = 0
        j = 0
        # sample_df_list = []

        orphans_singletons_df = sample_df.iloc[singletons_orphans_arr]
        orphans_singletons_df["#SNPS"] = 1
        orphans_singletons_df["START"] = orphans_singletons_df["POS"]
        orphans_singletons_df["END"] = orphans_singletons_df["POS"]
        orphans_singletons_df = orphans_singletons_df[col_order]

        # sample_df_list.append(orphans_singletons_df)

        block_records = []
        for block in blocks:
            block_df: pd.DataFrame = sample_df.iloc[block]
            # df[x_label] = df[alt_col]
            # df.loc[df[self.flip_label] > 0, x_label] = df[ref_col]
            # flip_mask = block_df["FLIP"] > 0
            # block_df["phased_alt"] = block_df["ALT"]
            # block_df.loc[flip_mask, "phased_alt"] = block_df["REF"]
            # block_df["phased_ref"] = block_df["REF"]
            # block_df.loc[flip_mask, "phased_ref"] = block_df["ALT"]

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

    # block_df_aggr = block_df.aggregate(
    #     # CHR=("CHR", "first"),
    #     START=("POS", "min"),
    #     END=("POS", "max"),
    #     # SAMPLE=("SAMPLE", "first"),
    #     nALT=("phased_alt", "sum"),
    #     nREF=("phased_ref", "sum"),
    #     nTOTAL=("TOTAL", "sum"),
    #     SNPS=("POS", "size"),
    #     # axis="columns",
    # )
    # print('d')

    # while i < len(sample_df):
    #     if i in singletons or i in orphans:
    #         r = sample_df.iloc[i]
    #         rows.append([chromosome, r.POS, r.POS, sample, r.ALT, r.REF, r.TOTAL, 1])
    #         i += 1
    #     else:
    #         block = blocks[j]
    #         assert i in block, (block, i)
    #         i += len(block)
    #         j += 1
    #
    #         my_snps = sample_df.iloc[block]
    #         start = my_snps.POS.min()
    #         end = my_snps.POS.max()
    #         alt = np.sum(my_snps.FLIP * my_snps.REF + (1 - my_snps.FLIP) * my_snps.ALT).astype(np.uint64)
    #         ref = np.sum(my_snps.FLIP * my_snps.ALT + (1 - my_snps.FLIP) * my_snps.REF).astype(np.uint64)
    #         total = np.sum(my_snps.TOTAL)
    #         n_snps = len(my_snps)
    #         rows.append([chromosome, start, end, sample, alt, ref, total, n_snps])

    # return pd.DataFrame(
    #     rows,
    #     columns=[
    #         "CHR",
    #         "START",
    #         "END",
    #         "SAMPLE",
    #         "ALT",
    #         "REF",
    #         "TOTAL",
    #         "#SNPS",
    #     ],
    # ).sort_values(by=["CHR", "START", "SAMPLE"])
