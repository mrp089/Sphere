"""Every figure of the manuscript from the raw simulation data in results/.

    python plots/make_figures.py            # all figures -> manuscript/figures/
    python plots/make_figures.py tier1      # one group

Each figure has its own function fig_<name>(); the functions read only files
under results/ and write manuscript/figures/<name>.pdf, so the manuscript can
be rebuilt from the published raw data alone.
"""
import argparse
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
RESULTS = os.path.join(ROOT, "results")
FIGURES = os.path.join(ROOT, "manuscript", "figures")

FIGURES_BY_GROUP = {
    "tier1": [],   # verification against 3D finite elements
    "tier2": [],   # idealized left ventricles
    "tier3": [],   # patient-specific ventricles
    "tier4": [],   # experiments
}


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("groups", nargs="*", default=list(FIGURES_BY_GROUP))
    a = p.parse_args(argv)
    os.makedirs(FIGURES, exist_ok=True)
    for g in a.groups:
        for fig in FIGURES_BY_GROUP[g]:
            fig()


if __name__ == "__main__":
    main()
