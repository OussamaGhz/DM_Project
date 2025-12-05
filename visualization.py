"""Visualization helpers for the clustering comparison tool."""

from __future__ import annotations

import io
from typing import Iterable, List, Sequence

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib import cm
from mpl_toolkits.mplot3d import Axes3D  # noqa: F401 - required for 3D projection
from scipy.cluster.hierarchy import dendrogram
from sklearn.cluster import KMeans


COLORMAP = cm.get_cmap("tab10")


def _label_colors(labels: np.ndarray) -> List:
    unique_labels = sorted(set(labels))
    color_map = {
        label: COLORMAP(idx % COLORMAP.N) for idx, label in enumerate(unique_labels)
    }
    return [color_map[label] for label in labels]


def plot_scatter_2d(
    data: np.ndarray,
    labels: np.ndarray,
    centroids: np.ndarray | None = None,
    title: str = "2D Scatter",
):
    fig, ax = plt.subplots(figsize=(6, 4))
    colors = _label_colors(labels)
    ax.scatter(data[:, 0], data[:, 1], c=colors, alpha=0.8, edgecolor="k")

    if centroids is not None and centroids.shape[1] >= 2:
        ax.scatter(
            centroids[:, 0],
            centroids[:, 1],
            marker="X",
            s=200,
            c="black",
            label="Centroids",
        )
        ax.legend()

    ax.set_title(title)
    ax.set_xlabel("Component 1")
    ax.set_ylabel("Component 2")
    ax.grid(True, alpha=0.3)
    fig.tight_layout()
    return fig


def plot_scatter_3d(
    data: np.ndarray,
    labels: np.ndarray,
    centroids: np.ndarray | None = None,
    title: str = "3D Scatter",
):
    fig = plt.figure(figsize=(6, 5))
    ax = fig.add_subplot(111, projection="3d")
    colors = _label_colors(labels)
    ax.scatter(data[:, 0], data[:, 1], data[:, 2], c=colors, alpha=0.8, edgecolor="k")

    if centroids is not None and centroids.shape[1] >= 3:
        ax.scatter(
            centroids[:, 0],
            centroids[:, 1],
            centroids[:, 2],
            marker="X",
            s=200,
            c="black",
            label="Centroids",
        )
        ax.legend()

    ax.set_title(title)
    ax.set_xlabel("Component 1")
    ax.set_ylabel("Component 2")
    ax.set_zlabel("Component 3")
    fig.tight_layout()
    return fig


def plot_elbow_curve(
    data: np.ndarray, k_range: Sequence[int]
) -> tuple[plt.Figure, List[float]]:
    inertias: List[float] = []
    for k in k_range:
        model = KMeans(n_clusters=k, random_state=42, n_init="auto")
        model.fit(data)
        inertias.append(model.inertia_)

    fig, ax = plt.subplots(figsize=(5, 3))
    ax.plot(list(k_range), inertias, marker="o")
    ax.set_xlabel("k")
    ax.set_ylabel("Inertia")
    ax.set_title("Elbow Curve")
    ax.grid(True, alpha=0.3)
    fig.tight_layout()
    return fig, inertias


def plot_dendrogram(
    linkage_matrix: np.ndarray, truncate_mode: str | None = None, p: int = 30
):
    fig, ax = plt.subplots(figsize=(6, 4))
    dendrogram(linkage_matrix, ax=ax, truncate_mode=truncate_mode, p=p)
    ax.set_title("Hierarchical Dendrogram")
    ax.set_ylabel("Distance")
    fig.tight_layout()
    return fig


def plot_histograms(df: pd.DataFrame, columns: Iterable[str]) -> plt.Figure:
    columns = list(columns)
    count = len(columns)
    cols = min(3, count)
    rows = int(np.ceil(count / cols))
    fig, axes = plt.subplots(rows, cols, figsize=(cols * 3.5, rows * 3))
    axes = np.array(axes).reshape(-1)

    for ax, column in zip(axes, columns):
        ax.hist(df[column].dropna(), bins=20, color="#4C72B0", alpha=0.85)
        ax.set_title(column)
    for ax in axes[count:]:
        ax.axis("off")

    fig.tight_layout()
    return fig


def fig_to_png_bytes(fig: plt.Figure) -> bytes:
    buffer = io.BytesIO()
    fig.savefig(buffer, format="png", bbox_inches="tight")
    buffer.seek(0)
    return buffer.getvalue()
