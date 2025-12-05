"""Metric utilities for clustering quality evaluation."""

from __future__ import annotations

from typing import Dict, Iterable, List, Tuple

import numpy as np
import pandas as pd
from sklearn.metrics import (
    calinski_harabasz_score,
    davies_bouldin_score,
    silhouette_score,
)


def _safe_metric(metric_func, data: np.ndarray, labels: np.ndarray) -> float | None:
    unique_clusters = (
        np.unique(labels[labels != -1]) if -1 in labels else np.unique(labels)
    )
    if unique_clusters.size < 2:
        return None
    try:
        return float(metric_func(data, labels))
    except Exception:  # noqa: BLE001 - metrics occasionally fail for degenerate cases
        return None


def evaluate_clustering(
    data: np.ndarray, labels: np.ndarray
) -> Dict[str, float | None]:
    return {
        "silhouette": _safe_metric(silhouette_score, data, labels),
        "davies_bouldin": _safe_metric(davies_bouldin_score, data, labels),
        "calinski_harabasz": _safe_metric(calinski_harabasz_score, data, labels),
    }


def build_metrics_table(
    rows: Iterable[Tuple[str, Dict[str, float | None]]],
) -> pd.DataFrame:
    entries: List[Dict[str, float | None]] = []
    for name, metric_dict in rows:
        row = {"Algorithm": name}
        row.update(
            {
                "Silhouette Score": metric_dict.get("silhouette"),
                "Davies-Bouldin": metric_dict.get("davies_bouldin"),
                "Calinski-Harabasz": metric_dict.get("calinski_harabasz"),
            }
        )
        entries.append(row)

    df = pd.DataFrame(entries)
    return df
