from importlib.resources import path

import pandas as pd

import hatchet.data
from hatchet.utils import Supporting as sp


def load_centromere_table(chromosomes, ref_version, use_chr):
    # Read in centromere locations table
    with path(hatchet.data, f'{ref_version}.centromeres.txt') as centromeres:
        centromeres = pd.read_table(
            centromeres,
            header=None,
            names=["CHR", "START", "END", "NAME", "gieStain"],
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
                sp.error(
                    f"Chromosome {ch} not found in centromeres file. Inspect file provided as -C argument."
                )
            )
    return chr2centro
