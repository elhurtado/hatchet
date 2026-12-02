import numpy as np
from scipy.stats import binom

from hatchet.utils.combine_counts_utils.baf_inference import ComputeBafArmResult
from hatchet.utils.combine_counts_utils.baf_inference.shared import perform_phasing_preproc


def compute_baf_task_single(bin_snps, blocksize, max_snps_per_block, test_alpha) -> dict[str, ComputeBafArmResult]:
    """
    Estimates the BAF for the bin containing exactly <bin_snps> SNPs.
    <bin_snps> is a dataframe with at least ALT and REF columns containing read counts.
    <blocksize>, <max_snps_per_block>, and <test_alpha> are used only for constructing phase blocks.
    """

    samples = sorted(bin_snps.SAMPLE.unique())
    result = {}

    phasing = "PHASE" in bin_snps.columns
    if phasing:
        bin_snps = perform_phasing_preproc(bin_snps, blocksize, max_snps_per_block, test_alpha)

    for sample in samples:
        # Compute BAF
        curr_snps = bin_snps.loc[bin_snps.SAMPLE == sample]
        n_snps = len(curr_snps)

        if phasing:
            n_snps = curr_snps["#SNPS"].sum()

        baf, alpha, beta = apply_EM(totals_in=curr_snps.TOTAL, alts_in=curr_snps.ALT)

        cov = np.sum(alpha + beta) / n_snps

        # result[sample] = n_snps, cov, baf, alpha, beta
        result[sample] = ComputeBafArmResult(n_snps=n_snps, cov=cov, baf=baf, alpha=alpha, beta=beta)
    return result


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
