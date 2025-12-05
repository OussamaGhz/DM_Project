"""Streamlit application for comparing clustering algorithms."""

from __future__ import annotations

from typing import Dict, List

import numpy as np
import pandas as pd
import streamlit as st

from clustering_methods import (
    ClusteringResult,
    run_agglomerative,
    run_dbscan,
    run_gaussian_mixture,
    run_kmeans,
)
from data_loader import (
    DatasetError,
    PreparedData,
    load_csv,
    prepare_features,
    preview_dataframe,
    reduce_dimensions,
)
from metrics import build_metrics_table, evaluate_clustering
from visualization import (
    fig_to_png_bytes,
    plot_dendrogram,
    plot_elbow_curve,
    plot_histograms,
    plot_scatter_2d,
    plot_scatter_3d,
)

st.set_page_config(page_title="Clustering Lab TP4", layout="wide")

STATE_DEFAULTS = {
    "dataset": None,
    "dataset_name": None,
    "prepared": None,
    "reduced_2d": None,
    "reduced_3d": None,
    "pca2": None,
    "pca3": None,
    "results": None,
    "metrics": None,
}


def _ensure_state():
    for key, value in STATE_DEFAULTS.items():
        st.session_state.setdefault(key, value)
    st.session_state.setdefault(
        "algo_configs",
        {
            "K-Means": {"k": 3, "max_iter": 300},
            "Hierarchical": {"k": 3, "linkage": "ward", "affinity": "euclidean"},
            "DBSCAN": {"eps": 0.5, "min_samples": 5},
            "Gaussian Mixture": {"components": 3, "covariance": "full"},
        },
    )


def _prepare_and_cache(
    df: pd.DataFrame,
    feature_selection: List[str],
    dropna: bool,
    scale: bool,
    encode: bool,
) -> PreparedData:
    prepared = prepare_features(
        df,
        selected_columns=feature_selection or None,
        dropna=dropna,
        scale=scale,
        encode_categoricals=encode,
    )
    if prepared.features.shape[1] >= 2:
        reduced_2d, pca2 = reduce_dimensions(prepared.features, n_components=2)
    else:
        reduced_2d, pca2 = None, None

    if prepared.features.shape[1] >= 3:
        reduced_3d, pca3 = reduce_dimensions(prepared.features, n_components=3)
    else:
        reduced_3d, pca3 = None, None

    st.session_state.prepared = prepared
    st.session_state.reduced_2d = reduced_2d
    st.session_state.reduced_3d = reduced_3d
    st.session_state.pca2 = pca2
    st.session_state.pca3 = pca3
    return prepared


def _project_centroids(centroids: np.ndarray | None, pca_model) -> np.ndarray | None:
    if centroids is None or pca_model is None:
        return None
    try:
        return pca_model.transform(centroids)
    except Exception:
        return None


def _run_selected_algorithms(
    data: np.ndarray, selected: List[str]
) -> Dict[str, ClusteringResult]:
    configs = st.session_state["algo_configs"]
    results: Dict[str, ClusteringResult] = {}
    for algo in selected:
        if algo == "K-Means":
            cfg = configs["K-Means"]
            results[algo] = run_kmeans(
                data, n_clusters=cfg["k"], max_iter=cfg["max_iter"]
            )
        elif algo == "Hierarchical":
            cfg = configs["Hierarchical"]
            results[algo] = run_agglomerative(
                data,
                n_clusters=cfg["k"],
                linkage_method=cfg["linkage"],
                affinity=cfg["affinity"],
            )
        elif algo == "DBSCAN":
            cfg = configs["DBSCAN"]
            results[algo] = run_dbscan(
                data,
                eps=cfg["eps"],
                min_samples=cfg["min_samples"],
            )
        elif algo == "Gaussian Mixture":
            cfg = configs["Gaussian Mixture"]
            results[algo] = run_gaussian_mixture(
                data,
                n_components=cfg["components"],
                covariance_type=cfg["covariance"],
            )
    return results


def _export_metrics_df(metrics_df: pd.DataFrame):
    csv_bytes = metrics_df.to_csv(index=False).encode("utf-8")
    st.download_button(
        "Download metrics CSV",
        data=csv_bytes,
        file_name="metrics_comparison.csv",
        mime="text/csv",
    )


def _export_clusters(prepared: PreparedData, results: Dict[str, ClusteringResult]):
    if prepared is None:
        return
    combined = prepared.clean_df.reset_index(drop=True).copy()
    for name, result in results.items():
        combined[f"{name}_label"] = result.labels
    st.download_button(
        "Download cluster assignments",
        data=combined.to_csv(index=False).encode("utf-8"),
        file_name="cluster_assignments.csv",
        mime="text/csv",
    )


def _export_figure(fig, label: str):
    png_bytes = fig_to_png_bytes(fig)
    st.download_button(
        label,
        data=png_bytes,
        file_name=f"{label.lower().replace(' ', '_')}.png",
        mime="image/png",
    )


def _step_import_dataset():
    st.subheader("Step 1 · Import dataset")
    uploaded = st.file_uploader(
        "Upload a CSV file", type=["csv"], accept_multiple_files=False
    )
    if uploaded:
        try:
            df = load_csv(
                uploaded
            )  # caching handled implicitly by Streamlit's uploader
            st.session_state.dataset = df
            st.session_state.dataset_name = uploaded.name
            st.success(f"Loaded {uploaded.name} with shape {df.shape}")
            st.dataframe(preview_dataframe(df, 8))
        except DatasetError as err:
            st.error(str(err))

    if st.session_state.dataset is not None:
        df = st.session_state.dataset
        st.markdown("**Select the columns to include in the analysis**")
        selected_columns = st.multiselect(
            "Feature columns",
            options=df.columns.tolist(),
            default=df.select_dtypes(include=["number"]).columns.tolist(),
        )
        dropna = st.checkbox("Drop rows with missing values", value=True)
        scale = st.checkbox("Standardize features", value=True)
        encode = st.checkbox("One-hot encode categorical columns", value=True)
        if st.button("Prepare data for clustering"):
            try:
                prepared = _prepare_and_cache(
                    df, selected_columns, dropna, scale, encode
                )
                st.success(f"Prepared matrix with shape {prepared.features.shape}")
            except DatasetError as err:
                st.error(str(err))


def _step_select_algorithms():
    st.subheader("Step 2 · Configure algorithms")
    selected = st.multiselect(
        "Choose one or multiple algorithms",
        options=["K-Means", "Hierarchical", "DBSCAN", "Gaussian Mixture"],
        default=["K-Means", "Hierarchical"],
        key="selected_algorithms",
    )

    configs = st.session_state["algo_configs"]
    if "K-Means" in selected:
        with st.expander("K-Means parameters", expanded=True):
            configs["K-Means"]["k"] = st.slider(
                "Number of clusters (k)", 2, 15, value=configs["K-Means"]["k"]
            )
            configs["K-Means"]["max_iter"] = st.slider(
                "Max iterations",
                100,
                600,
                value=configs["K-Means"]["max_iter"],
                step=50,
            )
    if "Hierarchical" in selected:
        with st.expander("Hierarchical parameters", expanded=True):
            configs["Hierarchical"]["k"] = st.slider(
                "Number of clusters", 2, 15, value=configs["Hierarchical"]["k"]
            )
            configs["Hierarchical"]["linkage"] = st.selectbox(
                "Linkage",
                ["ward", "complete", "average", "single"],
                index=["ward", "complete", "average", "single"].index(
                    configs["Hierarchical"]["linkage"]
                ),
            )
            configs["Hierarchical"]["affinity"] = st.selectbox(
                "Distance metric",
                ["euclidean", "l1", "l2", "manhattan", "cosine"],
                index=["euclidean", "l1", "l2", "manhattan", "cosine"].index(
                    configs["Hierarchical"]["affinity"]
                ),
            )
    if "DBSCAN" in selected:
        with st.expander("DBSCAN parameters", expanded=True):
            configs["DBSCAN"]["eps"] = st.slider(
                "Neighborhood radius (eps)",
                0.1,
                5.0,
                value=float(configs["DBSCAN"]["eps"]),
                step=0.1,
            )
            configs["DBSCAN"]["min_samples"] = st.slider(
                "Minimum samples", 2, 50, value=int(configs["DBSCAN"]["min_samples"])
            )
    if "Gaussian Mixture" in selected:
        with st.expander("Gaussian Mixture parameters", expanded=False):
            configs["Gaussian Mixture"]["components"] = st.slider(
                "Components",
                2,
                15,
                value=int(configs["Gaussian Mixture"]["components"]),
            )
            configs["Gaussian Mixture"]["covariance"] = st.selectbox(
                "Covariance type",
                ["full", "tied", "diag", "spherical"],
                index=["full", "tied", "diag", "spherical"].index(
                    configs["Gaussian Mixture"]["covariance"]
                ),
            )

    st.session_state["algo_configs"] = configs


def _step_run_clustering():
    st.subheader("Step 3 · Run clustering")
    prepared: PreparedData | None = st.session_state.prepared
    selected = st.session_state.get("selected_algorithms", [])
    if prepared is None:
        st.info("Please prepare the dataset in Step 1.")
        return
    if not selected:
        st.info("Pick at least one algorithm in Step 2.")
        return

    elbow_max_k = st.slider("Elbow curve max k", 4, 15, value=10)
    run_clicked = st.button("Run / Rerun clustering", type="primary")
    if run_clicked:
        with st.spinner("Running clustering experiments..."):
            results = _run_selected_algorithms(prepared.features, selected)
            st.session_state.results = results
            metric_rows = []
            for name, result in results.items():
                metric_rows.append(
                    (name, evaluate_clustering(prepared.features, result.labels))
                )
            st.session_state.metrics = build_metrics_table(metric_rows)
            if "K-Means" in results:
                fig, inertias = plot_elbow_curve(
                    prepared.features, range(2, elbow_max_k + 1)
                )
                st.session_state["elbow_fig"] = fig
                st.session_state["elbow_scores"] = inertias
            else:
                st.session_state["elbow_fig"] = None
            st.success("Clustering finished. Review the results in Step 4.")


def _step_results():
    st.subheader("Step 4 · Review metrics & visuals")
    results: Dict[str, ClusteringResult] | None = st.session_state.get("results")
    metrics_df: pd.DataFrame | None = st.session_state.get("metrics")
    prepared: PreparedData | None = st.session_state.prepared
    if not results or prepared is None:
        st.info("Run clustering in Step 3 to see results here.")
        return

    st.dataframe(metrics_df.set_index("Algorithm"))
    _export_metrics_df(metrics_df)
    _export_clusters(prepared, results)

    hist_columns = st.multiselect(
        "Histogram columns",
        options=prepared.clean_df.columns.tolist(),
        default=prepared.clean_df.columns.tolist()[:3],
    )
    if hist_columns:
        hist_fig = plot_histograms(prepared.clean_df, hist_columns)
        st.pyplot(hist_fig, use_container_width=True)
        _export_figure(hist_fig, "Histogram plot")

    if (elbow_fig := st.session_state.get("elbow_fig")) is not None:
        st.pyplot(elbow_fig, use_container_width=True)
        _export_figure(elbow_fig, "Elbow curve")

    for name, result in results.items():
        with st.expander(f"Details · {name}", expanded=True):
            st.write("Parameters:", result.params)
            st.write("Cluster counts:", pd.Series(result.labels).value_counts())
            reduced_2d = st.session_state.get("reduced_2d")
            reduced_3d = st.session_state.get("reduced_3d")
            if reduced_2d is not None:
                centroids_2d = _project_centroids(
                    result.extras.get("centroids"), st.session_state.get("pca2")
                )
                fig2d = plot_scatter_2d(
                    reduced_2d,
                    result.labels,
                    centroids_2d,
                    title=f"{name} · 2D projection",
                )
                st.pyplot(fig2d, use_container_width=True)
                _export_figure(fig2d, f"{name} 2D scatter")
            if reduced_3d is not None:
                centroids_3d = _project_centroids(
                    result.extras.get("centroids"), st.session_state.get("pca3")
                )
                fig3d = plot_scatter_3d(
                    reduced_3d,
                    result.labels,
                    centroids_3d,
                    title=f"{name} · 3D projection",
                )
                st.pyplot(fig3d, use_container_width=True)
                _export_figure(fig3d, f"{name} 3D scatter")
            if name == "Hierarchical" and "linkage_matrix" in result.extras:
                dendro_fig = plot_dendrogram(result.extras["linkage_matrix"])
                st.pyplot(dendro_fig, use_container_width=True)
                _export_figure(dendro_fig, "Hierarchical dendrogram")


_def_improvement_notes = """Suggested next steps:
- Add clustering-specific hyper-parameter sweeps and automatic best-model selection.
- Persist experiment history for quick recall and comparisons across datasets.
- Provide feature-importance explanations (e.g., SHAP for cluster attribution).
"""


def main():
    _ensure_state()
    st.title("Clustering Comparison Workbench · TP4")
    st.caption(
        "Upload a dataset, configure clustering algorithms, and compare them visually and quantitatively."
    )

    tabs = st.tabs(["1 · Import", "2 · Configure", "3 · Run", "4 · Results"])
    with tabs[0]:
        _step_import_dataset()
    with tabs[1]:
        _step_select_algorithms()
    with tabs[2]:
        _step_run_clustering()
    with tabs[3]:
        _step_results()

    st.info(_def_improvement_notes)


if __name__ == "__main__":
    main()
