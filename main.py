#!/usr/bin/env python3
"""Correlation analysis of financial instruments from CSV price files."""

import argparse
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns

import plots
from correlation import METHODS, load_prices, log_returns, p_values, partial_correlation, rolling_pairs, tail_dependence

PLOTS = ["matrix", "clustered", "dendrogram", "distribution", "partial", "network", "average", "dashboard"]


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("paths", nargs="+", type=Path, help="CSV files, or folders of CSV files")
    p.add_argument("--method", choices=METHODS, default="pearson")
    p.add_argument("--window", type=int, default=60, help="rolling window, in periods (default: 60)")
    p.add_argument("--pair", nargs=2, metavar=("A", "B"), help="also study this pair in detail")
    p.add_argument("--plots", nargs="+", choices=PLOTS, default=["matrix", "dashboard"], metavar="PLOT",
                   help=f"among {', '.join(PLOTS)} (default: matrix dashboard)")  # fmt: skip
    p.add_argument("--threshold", type=float, default=0.5, help="minimum |correlation| of a network edge (default: 0.5)")
    p.add_argument("--out", type=Path, default=Path("output"), help="output folder (default: output)")
    p.add_argument("--format", choices=["png", "jpg", "svg", "pdf"], default="png")
    p.add_argument("--dpi", type=int, default=200)
    p.add_argument("--show", action="store_true", help="also open the figures")
    return p.parse_args()


def main() -> None:
    args = parse_args()
    prices = load_prices(args.paths)
    returns = log_returns(prices)
    if not 2 < args.window <= len(returns):
        raise ValueError(f"--window must be between 3 and {len(returns)}")
    if args.pair and (args.pair[0] == args.pair[1] or not set(args.pair) <= set(returns)):
        raise ValueError(f"--pair needs two different names among {', '.join(returns)}")

    period = f"{prices.index[0]:%Y-%m-%d} to {prices.index[-1]:%Y-%m-%d}"
    print(f"{prices.shape[1]} instruments, {len(prices)} common timestamps, {period}\n")
    corr, rolling = returns.corr(method=args.method), rolling_pairs(returns, args.window)
    print(corr.round(2).to_string())

    sns.set_theme(style="darkgrid")
    title = f"{args.method.capitalize()} correlation, {period}"
    figures = {
        "matrix": lambda: plots.matrix(corr, title),
        "clustered": lambda: plots.clustered(corr),
        "dendrogram": lambda: plots.dendrogram(corr),
        "distribution": lambda: plots.distribution(corr),
        "partial": lambda: plots.matrix(partial_correlation(returns), "Partial correlation"),
        "network": lambda: plots.network(corr, args.threshold),
        "average": lambda: plots.average(rolling, args.window),
        "dashboard": lambda: plots.dashboard(corr, rolling, args.window, title),
    }
    drawn = {name: figures[name]() for name in args.plots}

    if args.pair:
        a, b = sorted(args.pair, key=list(returns).index)
        low, high = tail_dependence(returns, a, b)
        print(f"\n{a}-{b}: 5% tail dependence {low:.2f} (lower), {high:.2f} (upper)")
        drawn[f"rolling_{a}_{b}"] = plots.rolling_pair(rolling[f"{a}-{b}"], args.window)

    args.out.mkdir(parents=True, exist_ok=True)
    for name, fig in drawn.items():
        fig.savefig(args.out / f"{name}.{args.format}", dpi=args.dpi, bbox_inches="tight")
    with pd.ExcelWriter(args.out / "correlation.xlsx") as writer:
        corr.to_excel(writer, sheet_name="Correlation")
        p_values(returns, args.method).to_excel(writer, sheet_name="P-values")
        partial_correlation(returns).to_excel(writer, sheet_name="Partial")
        rolling.std().rename("std").to_excel(writer, sheet_name="Stability")
        prices.tz_localize(None).to_excel(writer, sheet_name="Prices")
    print(f"\nSaved {len(drawn)} figures and correlation.xlsx to {args.out}/")
    if args.show:
        plt.show()


if __name__ == "__main__":
    try:
        main()
    except (OSError, ValueError) as error:
        sys.exit(f"error: {error}")
