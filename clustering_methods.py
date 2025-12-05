"""Wrappers around scikit-learn clustering algorithms with consistent outputs."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, Optional

import numpy as np
from scipy.cluster.hierarchy import linkage
from sklearn.cluster import AgglomerativeClustering, DBSCAN, KMeans
from sklearn.mixture import GaussianMixture


@dataclass
class ClusteringResult:
    name: str
    labels: np.ndarray
    params: Dict[str, float | int | str]
    model: object
    extras: Dict[str, object] = field(default_factory=dict)


def run_kmeans(
    data: np.ndarray,
    n_clusters: int,
    random_state: int = 42,
    init: str = "k-means++",
    max_iter: int = 300,
) -> ClusteringResult:
    model = KMeans(
        n_clusters=n_clusters,
        random_state=random_state,
        init=init,
        n_init="auto",
        max_iter=max_iter,
    )
    labels = model.fit_predict(data)
    extras = {
        "centroids": model.cluster_centers_,
        "inertia": model.inertia_,
    }
    return ClusteringResult(
        name="K-Means",
        labels=labels,
        params={"k": n_clusters, "init": init},
        model=model,
        extras=extras,
    )


def run_agglomerative(
    data: np.ndarray,
    n_clusters: int,
    linkage_method: str = "ward",
    affinity: str = "euclidean",
) -> ClusteringResult:
    model = AgglomerativeClustering(
        n_clusters=n_clusters, linkage=linkage_method, metric=affinity
    )
    labels = model.fit_predict(data)
    linkage_matrix = linkage(data, method=linkage_method, metric=affinity)
    extras = {
        "linkage_matrix": linkage_matrix,
    }
    return ClusteringResult(
        name="Hierarchical",
        labels=labels,
        params={"k": n_clusters, "linkage": linkage_method, "affinity": affinity},
        model=model,
        extras=extras,
    )


def run_dbscan(
    data: np.ndarray,
    eps: float = 0.5,
    min_samples: int = 5,
    metric: str = "euclidean",
) -> ClusteringResult:
    model = DBSCAN(eps=eps, min_samples=min_samples, metric=metric)
    labels = model.fit_predict(data)
    extras = {
        "core_sample_indices": getattr(model, "core_sample_indices_", None),
    }
    return ClusteringResult(
        name="DBSCAN",
        labels=labels,
        params={"eps": eps, "min_samples": min_samples, "metric": metric},
        model=model,
        extras=extras,
    )


def run_gaussian_mixture(
    data: np.ndarray,
    n_components: int,
    covariance_type: str = "full",
    random_state: int = 42,
) -> ClusteringResult:
    model = GaussianMixture(
        n_components=n_components,
        covariance_type=covariance_type,
        random_state=random_state,
    )
    labels = model.fit_predict(data)
    extras = {
        "probabilities": model.predict_proba(data),
    }
    return ClusteringResult(
        name="Gaussian Mixture",
        labels=labels,
        params={"components": n_components, "covariance": covariance_type},
        model=model,
        extras=extras,
    )
