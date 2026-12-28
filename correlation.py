"""Load price files and compute correlation statistics on log returns."""

from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats
from scipy.cluster import hierarchy
from scipy.spatial.distance import squareform

METHODS = {"pearson": stats.pearsonr, "spearman": stats.spearmanr, "kendall": stats.kendalltau}
COLUMNS = ["Time", "Open", "High", "Low", "Close", "Volume"]
TIME_NAMES = {"time", "date", "datetime", "timestamp"}


def load_close(path: Path) -> pd.Series:
    """Closing prices of one CSV file, indexed by time and named after the file."""
    with path.open(encoding="utf-8-sig", errors="replace") as f:
        header, first_row = f.readline().strip(), f.readline().strip()
    sep = "\t" if "\t" in header else ","
    names = [name.strip() for name in header.split(sep)]
    has_header = any(name.lower() in TIME_NAMES | {"close"} for name in names)
    if not has_header:
        names, first_row = COLUMNS, header
    # MetaTrader writes one more field per row (the spread) than the header names.
    # Unnamed, it would make pandas shift every column by one.
    names = names + [f"Extra{i}" for i in range(first_row.count(sep) + 1 - len(names))]
    df = pd.read_csv(path, sep=sep, names=names, header=0 if has_header else None, index_col=False, encoding="utf-8-sig")

    time = next((name for name in names if name.lower() in TIME_NAMES), names[0])
    close = next((name for name in names if name.lower() == "close"), None)
    if close is None:
        raise ValueError(f"{path}: no 'Close' column")
    index = pd.to_datetime(df[time], errors="coerce")
    if index.isna().any():
        raise ValueError(f"{path}: {index.isna().sum()} unreadable dates in column '{time}'")
    prices = pd.Series(df[close].to_numpy(), index=pd.DatetimeIndex(index), name=path.stem)
    return prices[~prices.index.duplicated()].sort_index()


def load_prices(paths: list[Path]) -> pd.DataFrame:
    """Closing prices of several files, on the timestamps they all share."""
    files = [f for p in paths for f in (sorted(p.glob("[!.]*.csv")) if p.is_dir() else [p])]
    if len(files) < 2:
        raise ValueError("at least two CSV files are needed")
    prices = pd.concat([load_close(f) for f in files], axis=1, join="inner").dropna()
    if len(prices) < 3:
        raise ValueError("the files have fewer than three timestamps in common")
    return prices


def log_returns(prices: pd.DataFrame) -> pd.DataFrame:
    return np.log(prices).diff().dropna()


def p_values(returns: pd.DataFrame, method: str) -> pd.DataFrame:
    test = METHODS[method]
    p = returns.corr(method=lambda a, b: test(a, b).pvalue)
    return p.mask(np.eye(len(p), dtype=bool), 0.0)


def partial_correlation(returns: pd.DataFrame) -> pd.DataFrame:
    """Correlation of each pair with the effect of all the others removed."""
    precision = np.linalg.inv(returns.cov())
    scale = np.sqrt(np.diag(precision))
    partial = -precision / np.outer(scale, scale)
    np.fill_diagonal(partial, 1)
    return pd.DataFrame(partial, index=returns.columns, columns=returns.columns)


def linkage(corr: pd.DataFrame) -> np.ndarray:
    """Ward clustering on the distance sqrt((1 - correlation) / 2)."""
    distance = np.sqrt(((1 - corr) / 2).clip(lower=0))
    return hierarchy.linkage(squareform(distance, checks=False), method="ward")


def rolling_pairs(returns: pd.DataFrame, window: int) -> pd.DataFrame:
    """Rolling Pearson correlation, one column per pair."""
    names = returns.columns
    return pd.DataFrame(
        {f"{a}-{b}": returns[a].rolling(window).corr(returns[b]) for i, a in enumerate(names) for b in names[i + 1 :]}
    ).dropna()


def tail_dependence(returns: pd.DataFrame, a: str, b: str, q: float = 0.05) -> tuple[float, float]:
    """Share of the worst and best moves of `a` that are also extreme for `b`."""
    x, y = returns[a], returns[b]
    low, high = x <= x.quantile(q), x >= x.quantile(1 - q)
    return (y[low] <= y.quantile(q)).mean(), (y[high] >= y.quantile(1 - q)).mean()


def pair_values(corr: pd.DataFrame) -> np.ndarray:
    return corr.to_numpy()[np.triu_indices(len(corr), k=1)]
