import numpy as np
from scipy.special import softmax
from numpy.typing import NDArray
from hatchet.utils.combine_counts_utils.baf_inference.shared import perform_phasing_preproc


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
        bin_snps = perform_phasing_preproc(bin_snps, blocksize, max_snps_per_block, test_alpha)

        alts = bin_snps.pivot(index="SAMPLE", columns="START", values="ALT").to_numpy()
        refs = bin_snps.pivot(index="SAMPLE", columns="START", values="REF").to_numpy()
        # n_snpsold = (bin_snps["#SNPS"].sum() / bin_snps.SAMPLE.nunique()).astype(np.uint32)
        n_snps = bin_snps.loc[bin_snps["SAMPLE"] == samples[0], "#SNPS"].sum()

        base_phase_table = bin_snps[["CHR", "START", "END", "#SNPS"]].drop_duplicates(ignore_index=True)

    else:
        alts = bin_snps.pivot(index="SAMPLE", columns="POS", values="ALT").to_numpy()
        refs = bin_snps.pivot(index="SAMPLE", columns="POS", values="REF").to_numpy()
        n_snps = alts.shape[1]

        base_phase_table = bin_snps[["CHR", "POS"]].drop_duplicates(ignore_index=True)

    bafs, phases, raw_phases = _run_phasing_inference(alts, refs)

    base_phase_table = build_phase_table(base_phase_table, phases, raw_phases)

    print(base_phase_table)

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


def _run_phasing_inference(alts, refs):
    start_val = 0.05
    stop_val = 0.5
    step_size = 0.05

    num_steps = int(np.rint((stop_val - start_val) / step_size))
    b_range = np.linspace(start_val, stop_val, num=num_steps, endpoint=False)

    multi_em_runner = MultiSampleEMRunner(alts, refs, b_range)

    bafs, raw_phases, ll = multi_em_runner.multisample_em()

    # Need hard phasing to assign ref/alt reads to alpha/beta
    phases = np.rint(raw_phases).astype(np.int8)
    return bafs, phases, raw_phases


class MultiSampleEMRunner:

    __slots__ = "tol", "start_range", "refs", "alts", "totals_sum"

    def __init__(self, alts: NDArray, refs: NDArray, start_range: NDArray, tol: float = 10e-6):
        self.tol = tol
        self.start_range = start_range
        self.refs = refs
        self.alts = alts

        totals = alts + refs
        self.totals_sum = totals.sum(axis=1)

        self._validate_input()

    def _validate_input(self):
        assert self.refs.shape == self.alts.shape, "Alternate and reference count arrays must have the same shape"

        # TODO: this is fine for smaller arrays, larger ones should use numpy
        for start in self.start_range:
            assert 0 < start <= 0.5, "Initial estimate must be in (0, 0.5]"

        assert np.all(self.totals_sum > 0), "Every bin must have >0 SNP-covering reads in each sample!"

    def multisample_em(self):

        n_samples, n_snps = self.alts.shape

        if np.all(np.logical_or(self.refs == 0, self.alts == 0)):
            return np.array([0.0] * n_samples), np.full(n_snps, 0.5), 0.0

        best_theta = None
        best_phases = None
        best_log_likelihood = -np.inf

        for start in self.start_range:
            phases, theta = self._run_em(n_samples, n_snps, start)

            # If mean(BAF) > 0.5, flip phases accordingly
            if np.mean(theta) > 0.5:
                phases, theta = self._flip_phases(theta)

            log_likelihood = self._compute_log_likelihood(phases, theta)

            if log_likelihood > best_log_likelihood:
                best_theta = theta
                best_phases = phases
                best_log_likelihood = log_likelihood

        return best_theta, best_phases, best_log_likelihood

    def _compute_log_likelihood(self, phases, theta):
        theta = np.clip(theta, self.tol, 1 - self.tol)

        log_theta = np.log(theta)
        log_flip_theta = np.log(1 - theta)

        flipped_phases = 1 - phases

        temp_arr = np.empty_like(self.refs, dtype=np.float64)
        temp_arr2 = np.empty_like(theta, dtype=np.float64)

        t1 = np.multiply(phases, self.refs, out=temp_arr).T
        t1 *= log_theta
        result = t1.sum(axis=0)

        t2 = np.multiply(phases, self.alts, out=temp_arr).T
        t2 *= log_flip_theta
        result += t2.sum(axis=0, out=temp_arr2)

        t3 = np.multiply(flipped_phases, self.alts, out=temp_arr).T
        t3 *= log_theta
        result += t3.sum(axis=0, out=temp_arr2)

        t4 = np.multiply(flipped_phases, self.refs, out=temp_arr).T
        t4 *= log_flip_theta
        result += t4.sum(axis=0, out=temp_arr2)

        log_likelihood = result.sum()
        return log_likelihood

    def _flip_phases(self, theta):
        theta = np.clip(theta, self.tol, 1 - self.tol)
        theta = 1 - theta

        log_theta = np.log(theta)
        log_flip_theta = np.log(1 - theta)

        # t1 = np.sum(log_theta @ self.refs + log_flip_theta @ self.alts, axis=0)
        t1 = log_theta @ self.refs
        t1 += log_flip_theta @ self.alts
        t1 = t1.sum(axis=0)

        # t2 = np.sum(log_flip_theta @ self.refs + log_theta @ self.alts, axis=0)
        t2 = log_flip_theta @ self.refs
        t2 += log_theta @ self.alts
        t2 = t2.sum(axis=0)

        phases = softmax(np.vstack([t1, t2]), axis=0)[0, :]
        return phases, theta

    def _run_em(self, n_samples, n_snps, start):
        alts = self.alts
        refs = self.refs
        tol = self.tol
        totals_sum = self.totals_sum

        e_arr = np.zeros((2, n_snps))
        theta = np.full(n_samples, fill_value=start)
        prev = None
        phases = None

        temp_theta_arr = np.empty_like(theta)
        temp_flip_theta_arr = np.empty_like(theta)
        temp_log_theta_arr = np.empty_like(theta)
        temp_log_flip_theta_arr = np.empty_like(theta)

        temp_theta_is_nan_arr = np.empty_like(theta, dtype=np.bool_)
        temp_phases_is_nan_arr = np.empty(n_snps, dtype=np.bool_)

        clip_max = 1 - tol

        # while prev is None or np.all(np.abs(prev - theta) >= tol):
        while prev is None or (np.abs(prev - theta) >= tol).all():
            prev = theta

            # Ensure that theta is not exactly 0 or 1 to avoid log(0)
            theta = theta.clip(min=tol, max=clip_max, out=temp_theta_arr)
            flip_theta = np.subtract(1, theta, out=temp_flip_theta_arr)

            log_theta = np.log(theta, out=temp_log_theta_arr)
            log_flip_theta = np.log(flip_theta, out=temp_log_flip_theta_arr)

            # E-step in log space
            # e_arr[0] = log_theta @ refs + log_flip_theta @ alts
            e_arr[0] = log_theta @ refs
            e_arr[0] += log_flip_theta @ alts

            # e_arr[1] = log_flip_theta @ refs + log_theta @ alts
            e_arr[1] = log_flip_theta @ refs
            e_arr[1] += log_theta @ alts

            phases_all = softmax(e_arr, axis=0)
            phases = phases_all[0, :]
            flipped_phases = phases_all[1, :]
            assert not np.isnan(phases, out=temp_phases_is_nan_arr).any(), (phases, e_arr)

            # M-step
            # t1 = refs @ phases + alts @ (1 - phases)
            t1 = refs @ phases
            # t1 += alts @ (1 - phases)
            t1 += alts @ flipped_phases
            theta = t1 / totals_sum
            assert not np.isnan(theta, out=temp_theta_is_nan_arr).any(), (theta, t1)
        return phases, theta

    def _theta_diff_ge_tol(self, prev, temp_theta_arr, temp_theta_is_nan_arr, theta, threshold):
        """
        Computes the equivalent of np.all(np.abs(prev - theta) >= tol), but uses already created arrays to avoid new allocations

        :param prev: Previous iteration's theta
        :type prev: NDArray
        :param temp_theta_arr: Allocated array that matches the shape and dtype of theta
        :type temp_theta_arr: NDArray
        :param temp_theta_is_nan_arr: Allocated boolean array that matches the shape of theta
        :type temp_theta_is_nan_arr: NDArray[np.bool_]
        :param theta: Current theta array
        :type theta: NDArray
        :param threshold: The tolerance threshold to test against
        :type threshold: float
        :return: Whether the absolute differences between current and previous theta are all >= threshold (tol)
        :rtype: bool
        """
        prev_theta_diff = np.subtract(prev, theta, out=temp_theta_arr)
        abs_prev_theta_diff = np.fabs(prev_theta_diff, out=prev_theta_diff)
        bool_test_arr = np.greater_equal(abs_prev_theta_diff, threshold, out=temp_theta_is_nan_arr)
        return bool_test_arr.all()
