"""Matplotlib figures. Each function returns a figure and leaves saving to the caller."""

import matplotlib.pyplot as plt
import networkx as nx
import numpy as np
import pandas as pd
import seaborn as sns
from matplotlib.figure import Figure
from scipy.cluster import hierarchy

from correlation import linkage, pair_values

BLUE = "#2E86AB"


def _heatmap(ax: plt.Axes, corr: pd.DataFrame, title: str) -> None:
    mask = np.triu(np.ones_like(corr, dtype=bool), k=1)
    sns.heatmap(corr, mask=mask, annot=True, fmt=".2f", cmap="RdBu_r", vmin=-1, vmax=1, square=True, linewidths=1, ax=ax)
    ax.grid(False)
    ax.set_title(title)


def _histogram(ax: plt.Axes, corr: pd.DataFrame) -> None:
    values = pair_values(corr)
    ax.hist(values, bins=20, range=(-1, 1), color=BLUE, edgecolor="white")
    ax.axvline(values.mean(), color="black", linestyle="--", label=f"Mean: {values.mean():.2f}")
    ax.set(title="Distribution of pair correlations", xlabel="Correlation", ylabel="Pairs")
    ax.legend()


def _average(ax: plt.Axes, rolling: pd.DataFrame, window: int) -> None:
    ax.plot(rolling.mean(axis=1), color=BLUE)
    ax.axhline(0, color="black", linewidth=0.8)
    ax.set(title=f"Average pair correlation, {window}-period window", ylabel="Correlation")
    ax.tick_params(axis="x", rotation=30)


def matrix(corr: pd.DataFrame, title: str) -> Figure:
    fig, ax = plt.subplots(figsize=(10, 8))
    _heatmap(ax, corr, title)
    return fig


def clustered(corr: pd.DataFrame) -> Figure:
    links = linkage(corr)
    grid = sns.clustermap(
        corr, row_linkage=links, col_linkage=links, annot=True, fmt=".2f", cmap="RdBu_r", vmin=-1, vmax=1, figsize=(10, 9)
    )
    grid.figure.suptitle("Clustered correlation matrix", y=1.02)
    return grid.figure


def dendrogram(corr: pd.DataFrame) -> Figure:
    fig, ax = plt.subplots(figsize=(12, 5))
    hierarchy.dendrogram(linkage(corr), labels=list(corr.columns), leaf_rotation=45, ax=ax)
    ax.set(title="Hierarchical clustering", ylabel="Distance")
    return fig


def distribution(corr: pd.DataFrame) -> Figure:
    fig, ax = plt.subplots(figsize=(10, 5))
    _histogram(ax, corr)
    return fig


def network(corr: pd.DataFrame, threshold: float) -> Figure:
    graph = nx.Graph()
    graph.add_nodes_from(corr.columns)
    for i, a in enumerate(corr.columns):
        for b in corr.columns[i + 1 :]:
            if abs(corr.loc[a, b]) >= threshold:
                graph.add_edge(a, b, weight=corr.loc[a, b])
    weights = [w for _, _, w in graph.edges(data="weight")]
    fig, ax = plt.subplots(figsize=(10, 10))
    nx.draw_networkx(
        graph, nx.circular_layout(graph), ax=ax, node_size=2500, node_color="lightblue", font_size=9,
        edge_color=weights, edge_cmap=plt.colormaps["RdBu_r"], edge_vmin=-1, edge_vmax=1, width=3,
    )  # fmt: skip
    ax.set_title(f"Pairs with |correlation| ≥ {threshold} (red: positive, blue: negative)")
    ax.axis("off")
    return fig


def average(rolling: pd.DataFrame, window: int) -> Figure:
    fig, ax = plt.subplots(figsize=(12, 5))
    _average(ax, rolling, window)
    return fig


def rolling_pair(series: pd.Series, window: int) -> Figure:
    fig, ax = plt.subplots(figsize=(12, 5))
    ax.plot(series, color=BLUE)
    ax.fill_between(series.index, 0, series, where=series > 0, alpha=0.3, color="green")
    ax.fill_between(series.index, 0, series, where=series < 0, alpha=0.3, color="red")
    ax.axhline(0, color="black", linewidth=0.8)
    ax.set(title=f"{series.name}, {window}-period rolling correlation", ylabel="Correlation", ylim=(-1, 1))
    return fig


def dashboard(corr: pd.DataFrame, rolling: pd.DataFrame, window: int, title: str) -> Figure:
    fig = plt.figure(figsize=(18, 13), layout="constrained")
    grid = fig.add_gridspec(3, 3)
    _heatmap(fig.add_subplot(grid[:2, :2]), corr, title)
    _histogram(fig.add_subplot(grid[0, 2]), corr)
    _average(fig.add_subplot(grid[1, 2]), rolling, window)
    ax = fig.add_subplot(grid[2, :])
    unstable = rolling.std().nlargest(10)[::-1]
    ax.barh(unstable.index, unstable, color="coral")
    ax.set(title="Least stable pairs", xlabel="Standard deviation of the rolling correlation")
    return fig
