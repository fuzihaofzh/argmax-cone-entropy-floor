"""Spearman correlation between the margin floor and the observed floor.

Usage:
    python evaluate.py --margin margin.csv --observed observed.csv
"""
import argparse

import pandas as pd
from scipy.stats import spearmanr


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--margin", required=True)
    ap.add_argument("--observed", required=True)
    a = ap.parse_args()
    df = pd.read_csv(a.observed).merge(pd.read_csv(a.margin), on="token_id")
    # a larger margin means a lower floor, so rank by -d (independent of the radius)
    for name, col, sign in [("margin floor", "d", -1), ("nearest-row distance", "nearest_row_distance", -1),
                            ("frequency", "count", 1)]:
        rho = spearmanr(sign * df[col], df["observed_floor"]).correlation
        print(f"{name:22s} Spearman {rho:+.3f}   (n = {len(df)})")


if __name__ == "__main__":
    main()
