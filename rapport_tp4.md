# Lab Report N°4: Comparison of Clustering Methods



## Table of Contents

1. [Introduction](#1-introduction)
2. [Implemented Clustering Algorithms](#2-implemented-clustering-algorithms)
3. [Application Architecture](#3-application-architecture)
4. [Interface User Guide](#4-interface-user-guide)
5. [Evaluation Metrics](#5-evaluation-metrics)
6. [Visualizations](#6-visualizations)

---

## 1. Introduction

Data mining is an approach that aims to extract relevant and novel information from large datasets. Clustering, or data partitioning, is one of the fundamental techniques in this field.

This practical work presents an interactive application that allows:
- Loading and preprocessing datasets
- Applying multiple clustering algorithms
- Comparing results visually and quantitatively
- Exporting results for further analysis

---

## 2. Implemented Clustering Algorithms

### 2.1 K-Means

**Principle:** Iterative partitioning algorithm that divides data into *k* clusters by minimizing intra-cluster variance.

**How it works:**
1. Initialize *k* centroids (k-means++ method)
2. Assign each point to the nearest centroid
3. Recalculate centroids as the mean of assigned points
4. Repeat until convergence

**Parameters:**
| Parameter | Description | Default Value |
|-----------|-------------|---------------|
| k | Number of clusters | 3 |
| max_iter | Maximum iterations | 300 |

**Advantages:** Simple, fast, effective on spherical data  
**Limitations:** Requires specifying *k*, sensitive to outliers

---

### 2.2 Hierarchical Clustering (Agglomerative)

**Principle:** Builds a hierarchy of clusters by successively merging the most similar groups.

**How it works:**
1. Each point initially forms its own cluster
2. Merge the two closest clusters
3. Repeat until *k* clusters are obtained

**Linkage Methods:**
| Method | Description |
|--------|-------------|
| Ward | Minimizes total intra-cluster variance |
| Complete | Maximum distance between clusters |
| Average | Average distance between clusters |
| Single | Minimum distance between clusters |

**Advantages:** No need to specify *k* in advance, dendrogram visualization  
**Limitations:** O(n²) complexity, sensitive to noise

---

### 2.3 DBSCAN (Density-Based Spatial Clustering)

**Principle:** Groups points based on local density.

**Key Concepts:**
- **Core point:** Point with at least *min_samples* neighbors within radius *eps*
- **Border point:** Point in the neighborhood of a core point
- **Noise:** Point not belonging to any cluster (label = -1)

**Parameters:**
| Parameter | Description | Default Value |
|-----------|-------------|---------------|
| eps | Neighborhood radius | 0.5 |
| min_samples | Minimum number of neighbors | 5 |

**Advantages:** Detects arbitrary shapes, automatically identifies noise  
**Limitations:** Parameter-sensitive, difficulty with varying densities

---

### 2.4 Gaussian Mixture Model (GMM)

**Principle:** Probabilistic modeling assuming data comes from a mixture of Gaussian distributions.

**How it works:**
1. Initialize parameters (means, covariances, weights)
2. Estimate membership probabilities (E-step)
3. Update parameters (M-step)
4. Repeat until convergence (EM algorithm)

**Covariance Types:**
| Type | Description |
|------|-------------|
| Full | Full covariance matrix |
| Tied | Same covariance for all clusters |
| Diag | Diagonal covariance |
| Spherical | Scalar variance |

**Advantages:** Soft clustering, models elliptical shapes  
**Limitations:** Sensitive to initialization, assumes Gaussian distributions

---

## 3. Application Architecture

The application follows a modular architecture:

```
project-dm/
├── main_gui.py           # Streamlit interface (orchestration)
├── data_loader.py        # Data loading and preprocessing
├── clustering_methods.py # Algorithm implementations
├── metrics.py            # Evaluation metrics calculation
├── visualization.py      # Chart generation
└── requirements.txt      # Python dependencies
```

### Data Flow Diagram

```
┌─────────────────┐     ┌──────────────────┐     ┌─────────────────┐
│  Load           │────▶│  Preprocessing   │────▶│  Clustering     │
│  CSV            │     │  (scaling, PCA)  │     │  (algorithms)   │
└─────────────────┘     └──────────────────┘     └────────┬────────┘
                                                          │
                        ┌──────────────────┐              │
                        │  Visualization   │◀─────────────┤
                        │  & Metrics       │              │
                        └──────────────────┘              ▼
                                                 ┌─────────────────┐
                                                 │  Export         │
                                                 │  (CSV, PNG)     │
                                                 └─────────────────┘
```

---

## 4. Interface User Guide

The interface is organized into **4 steps** accessible via tabs:

### Step 1: Data Import

1. Click "Browse files" to load a CSV file
2. Automatic preview of the first rows
3. Select columns to use for clustering
4. Preprocessing options:
   - ☑️ Remove missing values
   - ☑️ Standardization (z-score)
   - ☑️ One-hot encoding for categories
5. Click "Prepare data for clustering"

### Step 2: Algorithm Configuration

1. Select one or more algorithms from the list
2. Adjust parameters via interactive controls:
   - **Sliders** for numeric values
   - **Dropdown menus** for categorical options
3. Parameters are saved automatically

### Step 3: Execution

1. Set the maximum *k* for the elbow curve
2. Click "Run / Rerun clustering"
3. Wait for execution to complete

### Step 4: Results

This section displays:
- **Comparative table** of metrics
- **Histograms** of column distributions
- **Elbow curve** (if K-Means selected)
- **2D/3D scatter plots** with centroids
- **Dendrogram** (if Hierarchical selected)
- **Export buttons** to download results

---

## 5. Evaluation Metrics

### 5.1 Silhouette Score

**Formula:** For each point *i*:
$$s(i) = \frac{b(i) - a(i)}{\max(a(i), b(i))}$$

Where:
- *a(i)* = average intra-cluster distance
- *b(i)* = average distance to nearest cluster

**Interpretation:**
| Value | Quality |
|-------|---------|
| +1 | Perfect clustering |
| 0 | Overlapping clusters |
| -1 | Poor assignment |

---

### 5.2 Davies-Bouldin Index

**Formula:**
$$DB = \frac{1}{k} \sum_{i=1}^{k} \max_{j \neq i} \left( \frac{\sigma_i + \sigma_j}{d(c_i, c_j)} \right)$$

**Interpretation:** The **lower** the value, the better the clustering.

---

### 5.3 Calinski-Harabasz Index

**Formula:**
$$CH = \frac{SS_B / (k-1)}{SS_W / (n-k)}$$

Where:
- *SS_B* = between-cluster variance
- *SS_W* = within-cluster variance

**Interpretation:** The **higher** the value, the better the clustering.

---

## 6. Visualizations

### 6.1 2D/3D Scatter Plots

- PCA projection of data into 2 or 3 dimensions
- Points colored by cluster
- Centroids displayed (for K-Means)

### 6.2 Elbow Curve

- X-axis: number of clusters *k*
- Y-axis: inertia (sum of squared distances)
- The "elbow" indicates the optimal *k*

### 6.3 Dendrogram

- Visualization of the fusion hierarchy
- Height = distance between merged clusters
- Helps choose the cut-off level

### 6.4 Histograms

- Distribution of values per column
- Useful for understanding data characteristics

---
