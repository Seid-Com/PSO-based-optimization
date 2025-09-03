# Fuzzy DBSCAN with PSO Optimization

## Overview

This is a comprehensive clustering application that implements and compares traditional DBSCAN clustering with a fuzzy DBSCAN variant, enhanced with Particle Swarm Optimization (PSO) for automatic parameter tuning. The application provides a complete pipeline from data preprocessing through clustering analysis to results visualization and export.

The system addresses the challenge of parameter selection in DBSCAN clustering algorithms by implementing PSO-based optimization to find optimal eps and min_pts parameters. It extends traditional DBSCAN with fuzzy logic concepts to handle border point reachability and provide membership degrees for cluster assignments.

## User Preferences

Preferred communication style: Simple, everyday language.

## System Architecture

### Frontend Architecture
The application uses Streamlit as the web framework, providing an interactive multi-page interface with the following components:
- **Page-based Navigation**: Six distinct pages for different stages of the clustering workflow
- **Session State Management**: Persistent storage of data, clustering results, and optimization outcomes across page transitions
- **Real-time Visualization**: Interactive Plotly charts for data exploration and results analysis

### Core Algorithm Components
The system implements three main algorithmic components:

**Traditional DBSCAN (`algorithms/dbscan.py`)**
- Classic density-based clustering with configurable distance metrics
- Implements the standard core point identification and cluster expansion logic
- Supports multiple distance metrics (Euclidean, Manhattan, Cosine)

**Fuzzy DBSCAN (`algorithms/fuzzy_dbscan.py`)**
- Extension of traditional DBSCAN with fuzzy core point determination
- Uses dual thresholds (min_pts_min and min_pts_max) for fuzzy membership calculation
- Provides membership degrees for points in addition to crisp cluster labels
- Handles border point reachability through fuzzy logic

**PSO Optimizer (`algorithms/pso_optimizer.py`)**
- Particle Swarm Optimization for automatic parameter tuning
- Optimizes both eps and min_pts parameters simultaneously
- Uses silhouette score as the fitness function
- Configurable swarm parameters (particles, iterations, inertia weights)

### Data Processing Pipeline
The system follows a structured data processing approach:

1. **Data Upload and Validation**: Accepts CSV files with automatic data type detection
2. **Z-Score Normalization**: Implements standardization as described in clustering literature
3. **Preprocessing Utilities**: Handles missing values, outliers, and feature scaling
4. **Dimensionality Considerations**: Supports high-dimensional data with visualization through PCA/t-SNE

### Evaluation and Metrics System
Comprehensive clustering evaluation through multiple metrics:
- **Internal Validation**: Silhouette score, Davies-Bouldin index, Calinski-Harabasz index
- **External Validation**: Adjusted Rand Index, Normalized Mutual Information (when ground truth available)
- **Custom Metrics**: Noise ratio, cluster count, fuzzy membership analysis

### Visualization Architecture
Multi-layered visualization system using Plotly:
- **Data Exploration**: Distribution plots, correlation matrices, feature analysis
- **Clustering Results**: 2D/3D scatter plots with cluster coloring
- **Algorithm Comparison**: Side-by-side result comparisons
- **Optimization Tracking**: PSO convergence plots and parameter evolution
- **Dimensional Reduction**: PCA and t-SNE for high-dimensional data visualization

### Design Patterns and Principles
- **Modular Architecture**: Clear separation between algorithms, utilities, and presentation layers
- **Factory Pattern**: Consistent interfaces for different clustering algorithms
- **Strategy Pattern**: Pluggable distance metrics and evaluation functions
- **State Management**: Session-based persistence for interactive workflows
- **Error Handling**: Comprehensive exception handling with user-friendly messages

## External Dependencies

### Core Scientific Computing
- **NumPy**: Numerical computations and array operations for all algorithmic implementations
- **Pandas**: Data manipulation, CSV processing, and structured data handling
- **Scikit-learn**: Distance metrics, preprocessing utilities, and baseline evaluation metrics

### Visualization and UI
- **Streamlit**: Web application framework providing the interactive user interface
- **Plotly Express/Graph Objects**: Interactive plotting library for all visualizations
- **Plotly Subplots**: Multi-panel chart arrangements for algorithm comparisons

### Machine Learning and Optimization
- **Scikit-learn Neighbors**: NearestNeighbors for efficient neighborhood queries in DBSCAN
- **Scikit-learn Metrics**: Pairwise distance calculations and clustering evaluation metrics
- **Scikit-learn Decomposition**: PCA for dimensionality reduction in visualizations
- **Scikit-learn Manifold**: t-SNE for non-linear dimensionality reduction

### Data Processing
- **Scikit-learn Preprocessing**: StandardScaler for Z-score normalization implementation
- **JSON**: Configuration and results serialization for export functionality
- **IO**: File handling for data import/export operations

The application is designed as a self-contained system with no external database dependencies, using Streamlit's session state for temporary data persistence during user sessions.