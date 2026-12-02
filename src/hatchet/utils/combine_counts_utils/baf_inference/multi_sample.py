import numpy as np
from scipy.special import softmax

from hatchet.utils.combine_counts_utils.baf_inference.shared import (
    phase_blocks_sequential,
    merge_phasing,
    collapse_blocks,
)
from line_profiler import profile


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
        n_snps = (bin_snps["#SNPS"].sum() / bin_snps.SAMPLE.nunique()).astype(np.uint32)

    else:
        alts = bin_snps.pivot(index="SAMPLE", columns="POS", values="ALT").to_numpy()
        refs = bin_snps.pivot(index="SAMPLE", columns="POS", values="REF").to_numpy()
        n_snps = alts.shape[1]

    start_val = 0.05
    stop_val = 0.5
    step_size = 0.05
    # oldrange = np.arange(start_val, stop_val, step_size)
    num_steps = int(np.rint((stop_val - start_val) / step_size))
    new_range = np.linspace(start_val, stop_val, num=num_steps, endpoint=False)
    runs = {b: multisample_em(alts, refs, b) for b in new_range}
    bafs, phases, ll = max(runs.values(), key=lambda x: x[-1])

    # Need hard phasing to assign ref/alt reads to alpha/beta
    phases = np.rint(phases).astype(np.int8)

    # Compose results table
    for i, sample in enumerate(samples):
        # sample = samples[i]

        # Check that sample indexing lines up
        my_snps = bin_snps.loc[bin_snps.SAMPLE == sample]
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
