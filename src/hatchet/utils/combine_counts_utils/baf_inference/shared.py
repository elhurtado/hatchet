import numpy as np
import pandas as pd
from scipy.stats import norm
from line_profiler import profile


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


def binom_prop_test_vectorised(df_orig: pd.DataFrame, alpha=0.1):
    """
    Returns True if there is sufficient evidence that SNPs 1 and 2 should not be merged, False otherwise.
    """

    flip_1 = "FLIP"
    flip_2 = "next_FLIP"
    alt_1 = "ALT"
    ref_1 = "REF"
    x1 = "x"
    x2 = "next_x"
    n1 = "n"
    n2 = "next_n"
    p1 = "pre_p"
    p2 = "next_pre_p"
    z_label = "z"
    z_cdf_label = "z_cdf"
    res_col_label = "should_not_merge_with_next"

    df = df_orig
    orig_cols = df_orig.columns.tolist()

    df[x1] = df[alt_1]
    df.loc[df[flip_1] > 0, x1] = df[ref_1]
    df[n1] = (df[alt_1] + df[ref_1]).clip(lower=1)
    df[p1] = df[x1] / df[n1]

    orig_cols_to_keep = ["POS", flip_1]
    cols_to_shift = [flip_1, x1, n1, p1]
    shifted_merge_cols = orig_cols_to_keep + cols_to_shift[1:]

    df = pd.concat([df[shifted_merge_cols], df[cols_to_shift].shift(-1).add_prefix("next_")], axis=1)
    df: pd.DataFrame = df.iloc[:-1]

    # TODO: this doesn't exactly replicate original, but I think it was the intent
    p = df[x1].to_numpy() + df[x2].to_numpy()
    p /= (df[n1].to_numpy() + df[n2].to_numpy())

    p = p.clip(min=0.001, max=0.999, out=p)
    # p = ((df[x1] + df[x2]) / (df[n1] + df[n2])).clip(lower=0.001, upper=0.999).to_numpy(copy=True)
    p_minus_1 = 1 - p
    p *= p_minus_1
    #
    t3 = 1 / df[n1].to_numpy()
    t3 += 1 / df[n2].to_numpy()
    #
    p *= t3

    # denom = np.sqrt(p * (1 - p) * (1 / df[n1].to_numpy() + 1 / df[n2].to_numpy()))

    denom = np.sqrt(p)

    z = (df[p1].to_numpy() - df[p2].to_numpy()) / denom

    df[z_label] = z

    # z_cdf = norm.cdf(z)

    df[z_cdf_label] = norm.cdf(z)

    z_gt_zero_indices = df[z_label] > 0
    df["z_check"] = 0.0

    pre_z_gt_zero = 1 - df[z_cdf_label].loc[z_gt_zero_indices].to_numpy()
    pre_z_gt_zero *= 2

    # df.loc[z_gt_zero_indices, "z_check"] = 2 * (1 - df[z_cdf_label].loc[z_gt_zero_indices].to_numpy())
    df.loc[z_gt_zero_indices, "z_check"] = pre_z_gt_zero

    df.loc[~z_gt_zero_indices, "z_check"] = 2 * df[z_cdf_label].loc[~z_gt_zero_indices].to_numpy()

    df[res_col_label] = df["z_check"] < alpha

    df.loc[(df[flip_1].isna()) | (df[flip_2].isna()), res_col_label] = True

    df = df[[*orig_cols_to_keep, res_col_label]]

    ret_df = pd.merge(df_orig[orig_cols], df, how="left")
    ret_df[res_col_label] = ret_df[res_col_label].fillna(False)
    return ret_df


def block_segment3(df: pd.DataFrame, blocksize, max_snps_per_block):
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


def block_segment_batched(df: pd.DataFrame, blocksize:int, max_snps_per_block:int):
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

    if alpha < 1:

        df = binom_prop_test_vectorised(df, alpha=alpha,)

        no_merge = np.where(df["should_not_merge_with_next"].iloc[:-1])[0]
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


# def phase_blocks_sequential(df, blocksize=50e3, max_snps_per_block=10, alpha=0):
#     if len(df) == 0:
#         return []
#
#     """NOTE: this currently only supports single-sample data"""
#     assert len(df.SAMPLE.unique()) == 1
#     assert len(df.CHR.unique()) == 1
#
#     df = df.copy()
#     df = df.reset_index(drop=True)
#
#     # Identify contiguous segments of SNPs with phasing information
#     segments = consecutive(np.where(~df.PHASE.isna())[0])
#
#     if alpha < 1:
#         ### Use binomial test to split adjacent SNPs with very different phased BAFs
#         # (further dividing the segments identified above)
#         # identify indices of adj SNPs that are significantly different
#         df_merged = pd.concat([df, df.shift(-1).add_prefix("next_")], axis=1)
#         # no_merge is the left index of each such pair
#         no_merge = np.where(
#             df_merged[:-1].apply(
#                 lambda x: binom_prop_test(
#                     x.ALT,
#                     x.REF,
#                     x.FLIP,
#                     x.next_ALT,
#                     x.next_REF,
#                     x.next_FLIP,
#                     alpha=alpha,
#                 ),
#                 axis=1,
#             )
#         )[0]
#         # stack the adjacent indices (top is left, bottom is right = left + 1)
#         nm = np.vstack([no_merge, no_merge + 1])
#
#         new_segments = []
#         orphans = set()
#         for seg in segments:
#             # identify adjacent pairs that violate test (p<alpha) and are both in this segment
#             violations = np.all(np.isin(nm, seg), axis=0)
#
#             # map violations to indices in the segment
#             keys = nm[1, np.nonzero(violations)][0]
#             to_split = [np.where(seg == k)[0][0] for k in keys]
#             splitted = np.split(seg, to_split)
#             orphans = orphans.union([a[0] for a in splitted if len(a) == 1])
#             new_segments.extend([a for a in splitted if len(a) > 1])
#
#         segments = new_segments
#
#     blocks = []
#
#     for segment in segments:
#         if len(segment) == 0:
#             pass
#         elif len(segment) == 1:
#             blocks.append(list(segment))
#         else:
#             my_df = df.iloc[segment]
#             ## Run blocking on my_df
#             my_blocks = block_segment(my_df, blocksize, max_snps_per_block)
#             mapping = {i: my_df.iloc[i].name for i in range(len(my_df))}
#             blocks.extend([[mapping[a] for a in b] for b in my_blocks])
#
#     blocks = sorted(blocks, key=lambda x: x[0])
#     singletons = set(np.where(df.PHASE.isna())[0])
#
#     return blocks, singletons, orphans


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
