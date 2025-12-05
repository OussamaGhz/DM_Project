"""Utilities for loading, validating and preparing datasets for clustering experiments."""

from __future__ import annotations

from dataclasses import dataclass
from io import BytesIO, StringIO
from typing import Iterable, List, Optional, Sequence, Tuple, Union

import numpy as np
import pandas as pd
from sklearn.decomposition import PCA
from sklearn.preprocessing import StandardScaler

FileLike = Union[str, BytesIO, StringIO]


@dataclass
class PreparedData:
    """Container that keeps both the processed array and human-friendly metadata."""

    features: np.ndarray
    feature_names: List[str]
    scaler: Optional[StandardScaler]
    clean_df: pd.DataFrame
    encoded_columns: Optional[List[str]] = None


class DatasetError(Exception):
    """Domain specific exception used to surface user friendly error messages."""


def load_csv(file_buffer: FileLike) -> pd.DataFrame:
    """Load a CSV file (path or file-like) into a DataFrame with safety checks."""

    try:
        df = pd.read_csv(file_buffer)
    except Exception as exc:  # noqa: BLE001 - show a clean message to the UI
        raise DatasetError("Unable to read the provided CSV file.") from exc

    if df.empty:
        raise DatasetError("The uploaded dataset is empty.")

    return df


def preview_dataframe(df: pd.DataFrame, num_rows: int = 5) -> pd.DataFrame:
    """Return a lightweight preview of the dataset for UI display."""

    if num_rows <= 0:
        num_rows = 5
    return df.head(num_rows)


def _resolve_columns(
    df: pd.DataFrame, selected_columns: Optional[Sequence[str]]
) -> List[str]:
    if selected_columns:
        missing = [col for col in selected_columns if col not in df.columns]
        if missing:
            raise DatasetError(f"Column(s) not found in dataset: {', '.join(missing)}")
        return list(selected_columns)

    numeric_columns = df.select_dtypes(include=["number"]).columns.tolist()
    if not numeric_columns:
        raise DatasetError(
            "No numeric columns detected. Please select at least one numeric column or preprocess the dataset."
        )
    return numeric_columns


def prepare_features(
    df: pd.DataFrame,
    selected_columns: Optional[Sequence[str]] = None,
    dropna: bool = True,
    scale: bool = True,
    encode_categoricals: bool = True,
) -> PreparedData:
    """Return a numerical matrix suitable for clustering along with metadata."""

    columns = _resolve_columns(df, selected_columns)
    working_df = df[columns].copy()

    if dropna:
        working_df = working_df.dropna()

    clean_df = working_df.copy()

    encoded_columns: Optional[List[str]] = None
    if encode_categoricals:
        categorical_cols = working_df.select_dtypes(
            include=["object", "category"]
        ).columns
        if categorical_cols.any():
            working_df = pd.get_dummies(
                working_df, columns=categorical_cols, drop_first=True
            )
            encoded_columns = working_df.columns.tolist()

    matrix = working_df.to_numpy(dtype=float, copy=True)
    if matrix.size == 0:
        raise DatasetError(
            "No data available after preprocessing. Try disabling dropna or selecting other columns."
        )

    scaler: Optional[StandardScaler] = None
    if scale:
        scaler = StandardScaler()
        matrix = scaler.fit_transform(matrix)

    feature_names = encoded_columns or columns
    return PreparedData(
        features=matrix,
        feature_names=feature_names,
        scaler=scaler,
        clean_df=clean_df,
        encoded_columns=encoded_columns,
    )


def reduce_dimensions(
    data: np.ndarray, n_components: int = 2
) -> Tuple[np.ndarray, PCA]:
    """Helper that performs PCA for visualization purposes."""

    if data.ndim != 2:
        raise ValueError("Input data must be a 2D matrix.")

    n_components = max(1, min(n_components, min(data.shape)))
    pca = PCA(n_components=n_components, random_state=42)
    reduced = pca.fit_transform(data)
    return reduced, pca
