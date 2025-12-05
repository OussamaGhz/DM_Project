# Clustering Comparison Workbench (TP4)

## Student: Ghazi Oussama Soheib 

An interactive Streamlit dashboard that lets you upload any CSV dataset, configure multiple clustering algorithms, and compare their performance visually and quantitatively for practical data mining labs.

## Features

- **Step-based workflow** guiding you through dataset import, algorithm configuration, execution, and result exploration.
- **Algorithms included:** K-Means, Hierarchical (Agglomerative), DBSCAN, and Gaussian Mixture (optional extra).
- **Parameter controls** via sliders, dropdowns, and checkboxes for quick experimentation.
- **Automatic preprocessing** with column selection, missing-value handling, scaling, and one-hot encoding when needed.
- **Visual analytics**
  - PCA-powered 2D and 3D scatter plots with centroid overlays
  - Elbow curve (SSE) for K-Means
  - Hierarchical dendrogram
  - Column histograms for context
- **Quality metrics** (Silhouette, Davies-Bouldin, Calinski-Harabasz) aggregated into a comparison table.
- **Export helpers** for metrics, cluster assignments, and every generated plot (PNG/CSV).

## Project structure

```
project-dm/
├── data_loader.py          # Dataset loading, validation, preprocessing and PCA support
├── clustering_methods.py   # Wrappers around scikit-learn clustering algorithms
├── metrics.py              # Metric calculations & comparison table builders
├── visualization.py        # Matplotlib helpers for all plots and figure exports
├── main_gui.py             # Streamlit application orchestrating the workflow
├── requirements.txt        # Python dependencies
└── README.md               # This document
```

## Getting started

1. Ensure Python 3.10+ is available.
2. Install the required packages:

```bash
pip install -r requirements.txt
```

3. Launch the Streamlit app:

```bash
streamlit run main_gui.py
```

4. Follow the on-screen steps:
   - Upload a CSV dataset and preview the top rows.
   - Pick the columns you want to cluster and prepare the data.
   - Select one or more algorithms plus their hyper-parameters.
   - Run clustering, compare metrics, and analyze the visuals.
   - Export metrics, labels, or plots as needed.

