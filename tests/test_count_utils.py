from importlib.resources import path
import pandas as pd
import hatchet.data
from hatchet.utils import Supporting as sp
from hatchet.utils.count_utils import load_centromere_table
import pytest


def load_centromere_table_old(chromosomes, ref_version, use_chr):
    with path(hatchet.data, f"{ref_version}.centromeres.txt") as centromeres:
        centromeres = pd.read_table(
            centromeres,
            header=None,
            names=["CHR", "START", "END", "NAME", "gieStain"],
            dtype={"CHR": "string", "gieStain": "category"},
            usecols=["CHR", "START", "END", "gieStain"],
        )

    chr2centro = {}
    for ch in centromeres.CHR.unique():
        my_df = centromeres[centromeres.CHR == ch]
        assert (my_df.gieStain == "acen").all()
        # Each centromere should consist of 2 adjacent segments
        assert len(my_df == 2)
        assert my_df.START.max() == my_df.END.min()
        if use_chr:
            if ch.startswith("chr"):
                chr2centro[ch] = my_df.START.min(), my_df.END.max()
            else:
                chr2centro["chr" + ch] = my_df.START.min(), my_df.END.max()
        else:
            if ch.startswith("chr"):
                chr2centro[ch[3:]] = my_df.START.min(), my_df.END.max()
            else:
                chr2centro[ch] = my_df.START.min(), my_df.END.max()

    for ch in chromosomes:
        if ch not in chr2centro:
            raise ValueError(
                sp.error(f"Chromosome {ch} not found in centromeres file. Inspect file provided as -C argument.")
            )
    return chr2centro


def get_all_chromosomes(use_chr: bool):
    autosomal_chromos = range(1, 23)
    sex_chromos = ["X", "Y"]

    if use_chr:
        fmt_string = "chr{chromo}"
    else:
        fmt_string = "{chromo}"

    final_chromo_list = [fmt_string.format(chromo=chromo) for chromo in autosomal_chromos]
    final_chromo_list.extend(fmt_string.format(chromo=chromo) for chromo in sex_chromos)
    return final_chromo_list


@pytest.mark.parametrize(
    ("ref_version", "use_chr"),
    [
        ("hg19", True),
        ("hg38", True),
        ("hg19", False),
        ("hg38", False),
    ],
)
def test_load_centromeres_table_all_chromosomes(ref_version, use_chr):
    chromosomes = get_all_chromosomes(use_chr)
    expected = load_centromere_table_old(chromosomes, ref_version, use_chr)
    actual = load_centromere_table(chromosomes, ref_version, use_chr)

    assert actual == expected

    if use_chr:
        assert all(k.startswith("chr") for k in actual.keys()), "All keys should start with `chr`"
    else:
        assert all(not k.startswith("chr") for k in actual.keys()), "No keys should start with `chr`"


@pytest.mark.parametrize(
    ("ref_version", "use_chr"),
    [
        ("hg19", True),
        ("hg38", True),
        ("hg19", False),
        ("hg38", False),
    ],
)
def test_load_centromeres_table_requested_chroms_missing(ref_version, use_chr):
    chromosomes = get_all_chromosomes(use_chr)
    chromosomes.extend(["NOPE", "zero"])

    with pytest.raises(ValueError):
        load_centromere_table(chromosomes, ref_version, use_chr)
