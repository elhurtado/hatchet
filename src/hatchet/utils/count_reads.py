import sys
import os
from abc import ABCMeta, abstractmethod
import numpy as np
import gzip
import subprocess
import traceback
from concurrent.futures import ProcessPoolExecutor, as_completed
from multiprocessing import get_context
from hatchet.utils.ArgParsing import parse_count_reads_args
from hatchet.utils.Supporting import log, logArgs, error
import hatchet.utils.TotalCounting as tc
from hatchet.utils.count_utils import load_centromere_table, ReaderOfSNPs

from itertools import product
from dataclasses import dataclass, field, InitVar


@dataclass(slots=True)
class CountReadsArgs:
    bams: list[str]
    names: list[str]
    chromosomes: list[str]
    samtools: str
    mosdepth: str
    tabix: str
    j: InitVar[int]
    processes: int = field(init=False)
    outdir: str
    use_chr: bool
    refversion: str
    baf_file: str
    readquality: int

    def __post_init__(self, j: int):
        self.processes = j

        bams = self.bams
        names = self.names
        tbams, tnames = zip(*sorted(zip(*(bams[1:], names[1:])), key=lambda x: x[1]))
        self.bams = [bams[0]] + list(tbams)
        self.names = [names[0]] + list(tnames)


class BasePoolLauncher(metaclass=ABCMeta):
    __slots__ = "_args", "_n_workers"

    def __init__(self, count_reads_args: CountReadsArgs):
        self._args = count_reads_args
        self._n_workers = self._compute_num_workers()

    @abstractmethod
    def launch_that_pool(self):
        pass

    @abstractmethod
    def _compute_num_workers(self) -> int:
        pass

    # noinspection PyMethodMayBeStatic
    def _generic_futures_handling_no_result(self, pool, pool_results):
        for future in as_completed(pool_results):
            exception = future.exception()

            if exception is not None:
                pool.shutdown(wait=False, cancel_futures=True)
                raise exception

            pool_results.remove(future)
            del future


class MosdepthPoolLauncher(BasePoolLauncher):
    __slots__ = ()

    def _compute_num_workers(self) -> int:
        args = self._args
        num_workers = min(args.processes, len(args.bams))
        return num_workers

    def _compute_threads_per_task(self) -> list[int]:
        processes = self._args.processes
        num_bams = len(self._args.bams)
        n_workers_mosdepth = self._n_workers

        if processes > num_bams:
            base = min(int(processes / n_workers_mosdepth), 4)
            threads_per_task = [base] * num_bams

            if base < 4:
                remainder = processes % n_workers_mosdepth
                i = 0
                while remainder > 0:
                    threads_per_task[i] += 1
                    i += 1
                    remainder -= 1
        else:
            threads_per_task = [1] * num_bams

        return threads_per_task

    def launch_that_pool(self):
        args = self._args
        threads_per_task = self._compute_threads_per_task()

        with ProcessPoolExecutor(max_workers=self._n_workers, mp_context=get_context("spawn")) as pool:
            pool_results = {
                pool.submit(
                    run_mosdepth,
                    args.outdir,
                    sample_name,
                    bam,
                    num_threads,
                    args.mosdepth,
                    args.readquality,
                )
                for bam, sample_name, num_threads in zip(args.bams, args.names, threads_per_task)
            }

            self._generic_futures_handling_no_result(pool, pool_results)


class SamtoolsPoolLauncher(BasePoolLauncher):

    __slots__ = "_bam_name_dict"

    def __init__(self, count_reads_args: CountReadsArgs):
        super().__init__(count_reads_args)
        self._bam_name_dict = dict(zip(count_reads_args.bams, count_reads_args.names))

    def _compute_num_workers(self) -> int:
        args = self._args
        num_workers = min(args.processes, len(args.bams) * len(args.chromosomes))
        return num_workers

    def launch_that_pool(self):
        args = self._args
        outdir = args.outdir
        samtools = args.samtools
        readquality = args.readquality
        bam_name_dict = self._bam_name_dict

        with ProcessPoolExecutor(max_workers=self._n_workers, mp_context=get_context("spawn")) as pool:
            pool_results = {
                pool.submit(
                    count_chromosome,
                    chromosome,
                    outdir,
                    samtools,
                    bam,
                    bam_name_dict[bam],
                    readquality,
                )
                for bam, chromosome in product(args.bams, args.chromosomes)
            }

            self._generic_futures_handling_no_result(pool, pool_results)


class ChromosomeArraysPoolLauncher(BasePoolLauncher):
    __slots__ = ()

    def _compute_num_workers(self) -> int:
        n_workers = min(len(self._args.chromosomes), self._args.processes)
        return n_workers

    def launch_that_pool(self):
        args = self._args
        chromosomes = args.chromosomes

        chr2centro = load_centromere_table(chromosomes, args.refversion, args.use_chr)

        with ProcessPoolExecutor(max_workers=self._n_workers, mp_context=get_context("spawn")) as pool:
            pool_results = {
                pool.submit(
                    run_chromosome,
                    args.outdir,
                    args.names,
                    chromosome,
                    chr2centro[chromosome][0],
                    chr2centro[chromosome][1],
                    args.baf_file,
                    args.tabix,
                )
                for chromosome in chromosomes
            }

            self._generic_futures_handling_no_result(pool, pool_results)


def main(args=None):
    log(msg="# Parsing and checking input arguments\n", level="STEP")
    args = parse_count_reads_args(args)
    logArgs(args, 80)
    count_reads_args = CountReadsArgs(**args)

    if len(check_array_files(count_reads_args.outdir, count_reads_args.chromosomes)) == 0:
        log(
            msg="# Found all array files, skipping to total read counting. \n",
            level="STEP",
        )
    else:
        if len(check_counts_files(count_reads_args.outdir, count_reads_args.chromosomes, count_reads_args.names)) == 0:
            log(
                msg="# Found all count files, skipping to forming arrays\n",
                level="STEP",
            )

        else:
            build_counts_files(count_reads_args)

        build_aggregated_count_arrays(count_reads_args)

    totals_file = os.path.join(count_reads_args.outdir, "total.tsv")
    if os.path.exists(totals_file):
        log(msg="# Found total reads file, exiting. \n", level="STEP")
        return
    else:
        # TODO: take -q option and pass in here
        log(
            msg="# Counting total number of reads for normal and tumor samples\n",
            level="STEP",
        )
        total_counts = tc.tcount(
            samtools=count_reads_args.samtools,
            # samples=[(bams[i], names[i]) for i in range(len(names))],
            samples=list(zip(count_reads_args.bams, count_reads_args.names)),
            chromosomes=count_reads_args.chromosomes,
            num_workers=count_reads_args.processes,
            q=count_reads_args.readquality,
        )

        try:
            total = {
                name: sum(total_counts[name, chromosome] for chromosome in count_reads_args.chromosomes)
                for name in count_reads_args.names
            }
        except KeyError:
            raise KeyError(error("Either a chromosome or a sample has not been considered in the total counting!"))

        log(
            msg="# Writing the total read counts for all samples in {}\n".format(totals_file),
            level="STEP",
        )
        with open(totals_file, "w") as f:
            for name in count_reads_args.names:
                f.write("{}\t{}\n".format(name, total[name]))


def build_aggregated_count_arrays(count_reads_args: CountReadsArgs):
    outdir = count_reads_args.outdir

    # Use Tabix to index per-position coverage bed files for each sample
    for name in count_reads_args.names:
        perpos_file = os.path.join(outdir, name + ".per-base.bed.gz")
        subprocess.run([count_reads_args.tabix, "-f", perpos_file])

    chrom_arrays_launcher = ChromosomeArraysPoolLauncher(count_reads_args)
    chrom_arrays_launcher.launch_that_pool()

    np.savetxt(os.path.join(outdir, "samples.txt"), count_reads_args.names, fmt="%s")

    if len(check_array_files(outdir, count_reads_args.chromosomes)) > 0:
        raise ValueError(error("Missing some output arrays!"))
    else:
        log(
            msg="# Array forming completed successfully, removing intermediate count files. \n",
            level="STEP",
        )
        [os.remove(f) for f in expected_counts_files(outdir, count_reads_args.chromosomes, count_reads_args.names)]


def build_counts_files(count_reads_args: CountReadsArgs):
    samtools_launcher = SamtoolsPoolLauncher(count_reads_args)
    samtools_launcher.launch_that_pool()

    mosdepth_launcher = MosdepthPoolLauncher(count_reads_args)
    mosdepth_launcher.launch_that_pool()

    if len(check_counts_files(count_reads_args.outdir, count_reads_args.chromosomes, count_reads_args.names)) > 0:
        raise ValueError(error("Missing some counts files!"))


def mosdepth_wrapper(params):
    run_mosdepth(*params)


def run_mosdepth(outdir, sample_name, bam, threads, mosdepth, readquality):
    try:
        last_file = os.path.join(outdir, sample_name + ".per-base.bed.gz.csi")
        if os.path.exists(last_file):
            log(
                f"Skipping mosdepth on sample {sample_name} (output file {last_file} exists)\n",
                level="STEP",
            )
            return

        log(
            f"Starting mosdepth on sample {sample_name} with {threads} threads\n",
            level="STEP",
        )
        sys.stderr.flush()

        md = subprocess.run(
            [
                mosdepth,
                "-t",
                str(threads),
                "-Q",
                str(readquality),
                os.path.join(outdir, sample_name),
                bam,
            ]
        )
        md.check_returncode()
        log(f"Done mosdepth on sample {sample_name}\n", level="STEP")

    except Exception as e:
        log("Exception in countPos: {}\n".format(e), level="ERROR")
        raise e


def count_chromosome(chromosome, outdir, samtools, bam, sample_name, readquality, compression_level=6):
    try:
        outfile = os.path.join(outdir, f"{sample_name}.{chromosome}.starts")
        if os.path.exists(outfile):
            log(
                f"Skipping sample {sample_name} chromosome {chromosome} (output file exists)\n",
                level="STEP",
            )
            return

        log(f"Sample {sample_name} -- Starting chromosome {chromosome}\n", level="STEP")
        sys.stderr.flush()

        # Get start positions
        st = subprocess.Popen((samtools, "view", "-q", str(readquality), bam, chromosome), stdout=subprocess.PIPE)
        cut = subprocess.Popen(("cut", "-f", "4"), stdin=st.stdout, stdout=subprocess.PIPE)
        gzip_sub_proc = subprocess.Popen(
            ("gzip", "-{}".format(compression_level)),
            stdin=cut.stdout,
            stdout=open(outfile + ".gz", "w"),
        )
        st.wait()
        cut.wait()
        gzip_sub_proc.wait()
        if st.returncode != 0:
            raise ValueError("samtools subprocess returned nonzero value: {}".format(st.returncode))
        if cut.returncode != 0:
            raise ValueError("cut subprocess returned nonzero value: {}".format(cut.returncode))

        log(f"Sample {sample_name} -- Done chromosome {chromosome}\n", level="STEP")

    except Exception as e:
        log("Exception in countPos: {}\n".format(e), level="ERROR")
        raise e


def count_chromosome_wrapper(param):
    count_chromosome(*param)


def read_snps(baf_file, chromosome, all_names):
    """
    Read and validate SNP data for this patient (TSV table output from HATCHet deBAF.py).
    """
    snp_reader = ReaderOfSNPs(baf_file, chromosome, all_names)
    return snp_reader.read_those_SNPs()


def form_counts_array(starts_files, perpos_files, thresholds, chromosome, tabix, chunksize=1e5):
    """
    NOTE: Assumes that starts_files[i] corresponds to the same sample as perpos_files[i]
    Parameters:
        starts_files: list of <sample>.<chromosome>.starts.gz files each containing a list of start positions
        perpos_files: list of <sample>.per-base.bed.gz files containing per-position coverage from mosdepth
        thresholds: list of potential bin start positions (thresholds between SNPs)
        chromosome: chromosome to extract read counts for

    Returns: <n> x <2d> np.ndarray
        entry [i, 2j] contains the number of reads starting in (starts[i], starts[i + 1]) in sample j
        entry [i, 2j + 1] contains the number of reads covering position starts[i] in sample j
    """
    arr = np.zeros((thresholds.shape[0] + 1, len(starts_files) * 2))  # add one for the end of the chromosome

    for i in range(len(starts_files)):
        # populate starts in even entries
        fname = starts_files[i]
        if fname.endswith(".gz"):
            f = gzip.open(fname)
        else:
            f = open(fname)

        read_starts = [int(a) for a in gzip.open(fname, "r")]
        end = thresholds[0]
        j = 0
        for idx in range(1, len(thresholds)):
            start = end
            end = thresholds[idx]

            my_count = 0
            while j < len(read_starts) and read_starts[j] < end:
                assert read_starts[j] >= start
                my_count += 1
                j += 1

            arr[idx - 1, i * 2] = my_count

        arr[idx - 1, i * 2] += len(read_starts) - j
        f.close()

    for i in range(len(perpos_files)):
        # populate threshold coverage in odd entries
        fname = perpos_files[i]

        chr_sample_file = os.path.join(fname[:-3] + "." + chromosome)

        if not os.path.exists(chr_sample_file):
            with open(chr_sample_file, "w") as f:
                subprocess.run([tabix, fname, chromosome], stdout=f)

        with open(chr_sample_file, "r") as records:
            idx = 0
            last_record = None
            for line in records:
                tokens = line.split()
                if len(tokens) == 4:
                    start = int(tokens[1])
                    end = int(tokens[2])
                    nreads = int(tokens[3])

                    while idx < len(thresholds) and thresholds[idx] - 1 < end:
                        assert thresholds[idx] - 1 >= start
                        arr[idx, (2 * i) + 1] = nreads
                        idx += 1
                    last_record = line

            if i == 0:
                # identify the (effective) chromosome end as the last well-formed record
                assert idx == len(thresholds)
                _, _, chr_end, end_reads = last_record.split()
                chr_end = int(chr_end)
                end_reads = int(end_reads)

                assert chr_end > thresholds[-1]
                assert len(thresholds) == len(arr) - 1

                # add the chromosome end to thresholds
                thresholds = np.concatenate([thresholds, [chr_end]])

                # count the number of reads covering the chromosome end
                arr[idx, 0] = end_reads

        if os.path.exists(chr_sample_file):
            os.remove(chr_sample_file)

    return arr, thresholds


def get_chr_end(stem, all_names, chromosome):
    starts_files = []
    for name in all_names:
        starts_files.append(os.path.join(stem, name + "." + chromosome + ".starts.gz"))

    last_start = 0
    for sfname in starts_files:
        zcat = subprocess.Popen(("zcat", sfname), stdout=subprocess.PIPE)
        tail = subprocess.Popen(("tail", "-1"), stdin=zcat.stdout, stdout=subprocess.PIPE)
        my_last = int(tail.stdout.read().decode("utf-8").strip())

        if my_last > last_start:
            last_start = my_last

    return last_start


def run_chromosome(
    outdir,
    all_names,
    chromosome,
    centromere_start,
    centromere_end,
    baf_file,
    tabix,
):
    """
    Construct arrays that contain all counts needed to perform adaptive binning for a single chromosome
    (across all samples).
    """

    try:
        totals_out = os.path.join(outdir, f"{chromosome}.total.gz")
        thresholds_out = os.path.join(outdir, f"{chromosome}.thresholds.gz")

        if os.path.exists(totals_out) and os.path.exists(thresholds_out):
            log(
                msg=f"Output files already exist, skipping chromosome {chromosome}\n",
                level="INFO",
            )
            return

        log(msg=f"Loading chromosome {chromosome}\n", level="INFO")
        # Per-position coverage bed files for each sample
        perpos_files = [os.path.join(outdir, name + ".per-base.bed.gz") for name in all_names]

        # Identify the start-positions files for this chromosome
        starts_files = []
        for name in all_names:
            starts_files.append(os.path.join(outdir, name + "." + chromosome + ".starts.gz"))

        log(
            msg=f"Reading SNPs file for chromosome {chromosome}\n",
            level="INFO",
        )
        # Load SNP positions and counts for this chromosome

        if chromosome.endswith("X") or chromosome.endswith("Y"):
            log(
                msg="Running on sex chromosome -- ignoring SNPs and min SNP reads\n",
                level="INFO",
            )

            # TODO: do this procedure only for XY
            last_start = get_chr_end(outdir, all_names, chromosome)
            positions = np.arange(5000, last_start, 5000)

        else:
            positions, _, _ = read_snps(baf_file, chromosome, all_names)

        thresholds = np.trunc(np.vstack([positions[:-1], positions[1:]]).mean(axis=0)).astype(np.uint32)
        last_idx_p = np.argwhere(thresholds > centromere_start)[0][0]
        first_idx_q = np.argwhere(thresholds > centromere_end)[0][0]
        all_thresholds = np.concatenate(
            [
                [1],
                thresholds[:last_idx_p],
                [centromere_start],
                [centromere_end],
                thresholds[first_idx_q:],
            ]
        )

        log(msg=f"Loading counts for chromosome {chromosome}\n", level="INFO")
        # Load read count arrays from file (also adds end of chromosome as a threshold)
        total_counts, complete_thresholds = form_counts_array(
            starts_files, perpos_files, all_thresholds, chromosome, tabix=tabix
        )

        np.savetxt(totals_out, total_counts, fmt="%d")
        np.savetxt(thresholds_out, complete_thresholds, fmt="%d")

        log(msg=f"Done chromosome {chromosome}\n", level="INFO")
    except Exception as e:
        print(f"Error in chromosome {chromosome}:")
        print(e)
        traceback.print_exc()
        raise e


def run_chromosome_wrapper(param):
    run_chromosome(*param)


def expected_counts_files(dcounts, all_chromosomes, all_names):
    expected = []

    for chromosome in all_chromosomes:
        for name in all_names:
            fname = os.path.join(dcounts, ".".join([name, chromosome, "starts.gz"]))
            expected.append(fname)

    # mosdepth output
    for name in all_names:
        fname = os.path.join(dcounts, name + ".mosdepth.global.dist.txt")
        expected.append(fname)

        fname = os.path.join(dcounts, name + ".mosdepth.summary.txt")
        expected.append(fname)

        fname = os.path.join(dcounts, name + ".per-base.bed.gz")
        expected.append(fname)

        fname = os.path.join(dcounts, name + ".per-base.bed.gz.csi")
        expected.append(fname)

    return expected


def check_counts_files(dcounts, chrs, all_names):
    return [a for a in expected_counts_files(dcounts, chrs, all_names) if not os.path.exists(a)]


def expected_arrays(darray, all_chromosomes):
    expected = []
    # formArray (abin/<chr>.<total/thresholds> files))

    fname = os.path.join(darray, "samples.txt")
    expected.append(fname)

    for chromosome in all_chromosomes:
        fname = os.path.join(darray, f"{chromosome}.total.gz")
        expected.append(fname)

        fname = os.path.join(darray, f"{chromosome}.thresholds.gz")
        expected.append(fname)

    return expected


def check_array_files(darray, all_chromosomes):
    return [a for a in expected_arrays(darray, all_chromosomes) if not os.path.exists(a)]


if __name__ == "__main__":
    main()
