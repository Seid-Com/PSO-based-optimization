import streamlit as st
import pandas as pd
import numpy as np
import plotly.express as px
import plotly.graph_objects as go
from plotly.subplots import make_subplots
import io
import json

from algorithms.dbscan import DBSCAN
from algorithms.fuzzy_dbscan import FuzzyDBSCAN
from algorithms.pso_optimizer import PSOOptimizer
from utils.data_processor import DataProcessor
from utils.visualization import Visualizer
from utils.metrics import ClusteringMetrics

def main():
    st.set_page_config(
        page_title="Fuzzy DBSCAN with PSO Optimization",
        page_icon="🔬",
        layout="wide"
    )
    
    st.title("🔬 Fuzzy DBSCAN with PSO Optimization")
    st.markdown("A comprehensive clustering application implementing traditional and fuzzy DBSCAN with PSO parameter optimization")
    
    # Sidebar for navigation
    st.sidebar.title("Navigation")
    page = st.sidebar.selectbox("Choose a page", [
        "Data Upload & Preprocessing",
        "Traditional DBSCAN",
        "Fuzzy DBSCAN",
        "PSO Parameter Optimization",
        "Algorithm Comparison",
        "Results Export"
    ])
    
    # Initialize session state
    if 'data' not in st.session_state:
        st.session_state.data = None
    if 'normalized_data' not in st.session_state:
        st.session_state.normalized_data = None
    if 'dbscan_results' not in st.session_state:
        st.session_state.dbscan_results = None
    if 'fuzzy_results' not in st.session_state:
        st.session_state.fuzzy_results = None
    if 'pso_results' not in st.session_state:
        st.session_state.pso_results = None
    
    if page == "Data Upload & Preprocessing":
        data_upload_page()
    elif page == "Traditional DBSCAN":
        traditional_dbscan_page()
    elif page == "Fuzzy DBSCAN":
        fuzzy_dbscan_page()
    elif page == "PSO Parameter Optimization":
        pso_optimization_page()
    elif page == "Algorithm Comparison":
        comparison_page()
    elif page == "Results Export":
        export_page()

def data_upload_page():
    st.header("📁 Data Upload & Preprocessing")
    
    # Data source selection
    data_source = st.selectbox(
        "Choose data source",
        ["Upload CSV File", "Generate Sample Data"]
    )
    
    if data_source == "Upload CSV File":
        # File upload
        uploaded_file = st.file_uploader("Choose a CSV file", type="csv")
        
        if uploaded_file is not None:
            try:
                # Load data
                data = pd.read_csv(uploaded_file)
                st.session_state.data = data
                
                st.success(f"Data loaded successfully! Shape: {data.shape}")
                
                # Display data info
                col1, col2 = st.columns(2)
                
                with col1:
                    st.subheader("Dataset Preview")
                    st.dataframe(data.head())
                    
                with col2:
                    st.subheader("Dataset Statistics")
                    st.write(data.describe())
                
                # Feature selection
                st.subheader("🔧 Feature Selection")
                numeric_columns = data.select_dtypes(include=[np.number]).columns.tolist()
                
                if len(numeric_columns) < 2:
                    st.error("Please upload a dataset with at least 2 numeric columns for clustering.")
                    return
                
                selected_features = st.multiselect(
                    "Select features for clustering",
                    numeric_columns,
                    default=numeric_columns[:min(len(numeric_columns), 5)]
                )
                
                if len(selected_features) >= 2:
                    # Data preprocessing
                    st.subheader("🔄 Data Preprocessing")
                    
                    processor = DataProcessor()
                    
                    # Handle missing values
                    handle_missing = st.selectbox(
                        "Handle missing values",
                        ["Remove rows", "Fill with mean", "Fill with median"]
                    )
                    
                    # Normalization
                    normalize_data = st.checkbox("Apply Z-score normalization", value=True)
                    
                    if st.button("Process Data"):
                        try:
                            # Select features
                            feature_data = data[selected_features].copy()
                            
                            # Handle missing values
                            if handle_missing == "Remove rows":
                                feature_data = feature_data.dropna()
                            elif handle_missing == "Fill with mean":
                                feature_data = feature_data.fillna(feature_data.mean())
                            elif handle_missing == "Fill with median":
                                feature_data = feature_data.fillna(feature_data.median())
                            
                            # Normalization
                            if normalize_data:
                                normalized_data = processor.z_score_normalize(feature_data)
                                st.session_state.normalized_data = normalized_data
                                
                                st.success("Data normalized using Z-score normalization")
                                
                                # Show before/after comparison
                                col1, col2 = st.columns(2)
                                with col1:
                                    st.subheader("Original Data")
                                    st.dataframe(feature_data.head())
                                    
                                with col2:
                                    st.subheader("Normalized Data")
                                    if isinstance(normalized_data, pd.DataFrame):
                                        st.dataframe(normalized_data.head())
                                    else:
                                        st.dataframe(pd.DataFrame(normalized_data).head())
                            else:
                                st.session_state.normalized_data = feature_data
                                st.success("Data processed without normalization")
                            
                            # Visualize data distribution
                            visualizer = Visualizer()
                            if len(selected_features) >= 2:
                                fig = visualizer.plot_data_distribution(st.session_state.normalized_data)
                                st.plotly_chart(fig, width='stretch')
                                
                        except Exception as e:
                            st.error(f"Error processing data: {str(e)}")
                else:
                    st.warning("Please select at least 2 features for clustering.")
                
            except Exception as e:
                st.error(f"Error loading file: {str(e)}")
        else:
            st.info("Please upload a CSV file to get started.")
    
    elif data_source == "Generate Sample Data":
        st.subheader("🎲 Generate Sample Dataset")
        
        # Dataset type selection
        dataset_type = st.selectbox(
            "Choose dataset type",
            [
                "Simple Clusters - Well-separated circular clusters",
                "Overlapping Clusters - Good for fuzzy clustering",
                "Noisy Data - With outliers and noise points",
                "Different Shapes - Non-spherical clusters",
                "High Dimensional - 5D dataset with clusters"
            ]
        )
        
        col1, col2 = st.columns(2)
        
        with col1:
            n_samples = st.slider("Number of samples", 100, 1000, 300, 50)
            n_clusters = st.slider("Number of clusters", 2, 6, 3, 1)
            
        with col2:
            noise_level = st.slider("Noise level", 0.0, 0.3, 0.1, 0.05)
            random_seed = st.number_input("Random seed", value=42, min_value=0)
        
        if st.button("Generate Dataset"):
            try:
                np.random.seed(random_seed)
                
                if dataset_type.startswith("Simple Clusters"):
                    # Well-separated circular clusters
                    from sklearn.datasets import make_blobs
                    X, y_true = make_blobs(
                        n_samples=n_samples,
                        centers=n_clusters,
                        cluster_std=1.0,
                        center_box=(-10.0, 10.0),
                        random_state=random_seed
                    )
                    feature_names = ['Feature_1', 'Feature_2']
                    
                elif dataset_type.startswith("Overlapping Clusters"):
                    # Overlapping clusters with varying densities
                    from sklearn.datasets import make_blobs
                    X, y_true = make_blobs(
                        n_samples=n_samples,
                        centers=n_clusters,
                        cluster_std=2.5,
                        center_box=(-5.0, 5.0),
                        random_state=random_seed
                    )
                    feature_names = ['Feature_1', 'Feature_2']
                    
                elif dataset_type.startswith("Noisy Data"):
                    # Clusters with noise and outliers
                    from sklearn.datasets import make_blobs
                    X, y_true = make_blobs(
                        n_samples=int(n_samples * 0.8),
                        centers=n_clusters,
                        cluster_std=1.5,
                        random_state=random_seed
                    )
                    
                    # Add noise points
                    n_noise = int(n_samples * 0.2)
                    noise_points = np.random.uniform(-15, 15, size=(n_noise, 2))
                    X = np.vstack([X, noise_points])
                    y_true = np.concatenate([y_true, np.full(n_noise, -1)])
                    feature_names = ['Feature_1', 'Feature_2']
                    
                elif dataset_type.startswith("Different Shapes"):
                    # Non-spherical clusters (moons, circles)
                    from sklearn.datasets import make_moons, make_circles
                    if n_clusters == 2:
                        X, y_true = make_moons(
                            n_samples=n_samples,
                            noise=noise_level,
                            random_state=random_seed
                        )
                    elif n_clusters == 3:
                        X1, y1 = make_moons(
                            n_samples=n_samples//2,
                            noise=noise_level,
                            random_state=random_seed
                        )
                        X2, y2 = make_circles(
                            n_samples=n_samples//2,
                            noise=noise_level,
                            factor=0.5,
                            random_state=random_seed+1
                        )
                        X2 = X2.copy()
                        X2[:, 0] += 3  # Shift circles
                        y2 = y2.copy()
                        y2 += 2  # Adjust labels
                        X = np.vstack([X1, X2])
                        y_true = np.concatenate([y1, y2])
                    else:
                        # Fall back to blobs for more clusters
                        from sklearn.datasets import make_blobs
                        X, y_true = make_blobs(
                            n_samples=n_samples,
                            centers=n_clusters,
                            cluster_std=1.5,
                            random_state=random_seed
                        )
                    feature_names = ['Feature_1', 'Feature_2']
                    
                elif dataset_type.startswith("High Dimensional"):
                    # 5D dataset
                    from sklearn.datasets import make_blobs
                    X, y_true = make_blobs(
                        n_samples=n_samples,
                        centers=n_clusters,
                        n_features=5,
                        cluster_std=2.0,
                        random_state=random_seed
                    )
                    feature_names = [f'Feature_{i+1}' for i in range(5)]
                
                # Create DataFrame
                if 'X' in locals() and 'feature_names' in locals():
                    data = pd.DataFrame(X, columns=feature_names)
                    data['True_Cluster'] = y_true
                else:
                    st.error("Error: Failed to generate dataset")
                    return
                
                # Store in session state
                st.session_state.data = data
                
                if 'X' in locals():
                    st.success(f"Generated {dataset_type.split(' -')[0]} dataset with {X.shape[0]} samples and {X.shape[1]} features!")
                else:
                    st.error("Error: Failed to generate dataset")
                    return
                
                # Display generated data info
                col1, col2 = st.columns(2)
                
                with col1:
                    st.subheader("Generated Dataset Preview")
                    st.dataframe(data.head())
                    
                with col2:
                    st.subheader("Dataset Statistics")
                    st.write(data.describe())
                
                # Visualize generated data
                visualizer = Visualizer()
                if 'X' in locals() and 'feature_names' in locals() and X.shape[1] >= 2:
                    fig = visualizer.plot_data_distribution(data[feature_names])
                    st.plotly_chart(fig, width='stretch')
                
                # Auto-process the generated data
                st.subheader("🔄 Auto-Processing Generated Data")
                
                processor = DataProcessor()
                
                # Apply Z-score normalization
                if 'feature_names' in locals():
                    feature_data = data[feature_names].copy()
                else:
                    st.error("Error: Feature names not defined")
                    return
                normalized_data = processor.z_score_normalize(feature_data)
                st.session_state.normalized_data = normalized_data
                
                st.success("Data automatically normalized using Z-score normalization")
                
                # Show normalized data visualization
                fig_norm = visualizer.plot_data_distribution(normalized_data)
                st.plotly_chart(fig_norm, use_container_width=True)
                
            except Exception as e:
                st.error(f"Error generating dataset: {str(e)}")
    
    else:
        st.info("Please choose a data source to get started.")

def traditional_dbscan_page():
    st.header("🎯 Traditional DBSCAN Clustering")
    
    if st.session_state.normalized_data is None:
        st.warning("Please upload and preprocess data first.")
        return
    
    data = st.session_state.normalized_data
    
    # Parameter configuration
    st.subheader("⚙️ Parameter Configuration")
    
    col1, col2 = st.columns(2)
    
    with col1:
        eps = st.slider("Epsilon (eps)", 0.1, 2.0, 0.5, 0.1)
        
    with col2:
        min_pts = st.slider("Minimum Points (MinPts)", 2, 20, 5, 1)
    
    # Distance metric
    distance_metric = st.selectbox(
        "Distance Metric",
        ["euclidean", "manhattan", "cosine"],
        index=0
    )
    
    if st.button("Run Traditional DBSCAN"):
        try:
            with st.spinner("Running DBSCAN clustering..."):
                # Initialize DBSCAN
                dbscan = DBSCAN(eps=eps, min_pts=min_pts, metric=distance_metric)
                
                # Fit the algorithm
                labels = dbscan.fit_predict(data.values)
                
                # Store results
                results = {
                    'labels': labels,
                    'eps': eps,
                    'min_pts': min_pts,
                    'metric': distance_metric,
                    'n_clusters': len(set(labels)) - (1 if -1 in labels else 0),
                    'n_noise': list(labels).count(-1)
                }
                
                st.session_state.dbscan_results = results
                
                # Display results
                st.success(f"Clustering completed! Found {results['n_clusters']} clusters and {results['n_noise']} noise points.")
                
                # Visualization
                visualizer = Visualizer()
                
                if data.shape[1] >= 2:
                    fig = visualizer.plot_clustering_results(
                        data.values, labels, "Traditional DBSCAN Results"
                    )
                    st.plotly_chart(fig, width='stretch')
                
                # Metrics
                metrics = ClusteringMetrics()
                if results['n_clusters'] > 1:
                    silhouette = metrics.silhouette_score(data.values, labels)
                    davies_bouldin = metrics.davies_bouldin_score(data.values, labels)
                    
                    col1, col2, col3 = st.columns(3)
                    with col1:
                        st.metric("Number of Clusters", results['n_clusters'])
                    with col2:
                        st.metric("Silhouette Score", f"{silhouette:.3f}")
                    with col3:
                        st.metric("Davies-Bouldin Index", f"{davies_bouldin:.3f}")
                else:
                    st.warning("Clustering resulted in only one cluster or no clusters. Try adjusting parameters.")
                
        except Exception as e:
            st.error(f"Error running DBSCAN: {str(e)}")

def fuzzy_dbscan_page():
    st.header("🌊 Fuzzy DBSCAN Clustering")
    
    if st.session_state.normalized_data is None:
        st.warning("Please upload and preprocess data first.")
        return
    
    data = st.session_state.normalized_data
    
    # Parameter configuration
    st.subheader("⚙️ Parameter Configuration")
    
    col1, col2 = st.columns(2)
    
    with col1:
        eps = st.slider("Epsilon (eps)", 0.1, 2.0, 0.5, 0.1, key="fuzzy_eps")
        min_pts_min = st.slider("MinPts Min", 2, 15, 3, 1)
        
    with col2:
        min_pts_max = st.slider("MinPts Max", 5, 25, 8, 1)
        distance_metric = st.selectbox(
            "Distance Metric",
            ["euclidean", "manhattan", "cosine"],
            index=0,
            key="fuzzy_metric"
        )
    
    # Validation
    if min_pts_max <= min_pts_min:
        st.error("MinPts Max must be greater than MinPts Min")
        return
    
    if st.button("Run Fuzzy DBSCAN"):
        try:
            with st.spinner("Running Fuzzy DBSCAN clustering..."):
                # Initialize Fuzzy DBSCAN
                fuzzy_dbscan = FuzzyDBSCAN(
                    eps=eps,
                    min_pts_min=min_pts_min,
                    min_pts_max=min_pts_max,
                    metric=distance_metric
                )
                
                # Fit the algorithm
                labels, memberships = fuzzy_dbscan.fit_predict(data.values)
                
                # Store results
                results = {
                    'labels': labels,
                    'memberships': memberships,
                    'eps': eps,
                    'min_pts_min': min_pts_min,
                    'min_pts_max': min_pts_max,
                    'metric': distance_metric,
                    'n_clusters': len(set(labels)) - (1 if -1 in labels else 0),
                    'n_noise': list(labels).count(-1)
                }
                
                st.session_state.fuzzy_results = results
                
                # Display results
                st.success(f"Fuzzy clustering completed! Found {results['n_clusters']} clusters and {results['n_noise']} noise points.")
                
                # Visualization
                visualizer = Visualizer()
                
                if data.shape[1] >= 2:
                    # Regular clustering plot
                    fig1 = visualizer.plot_clustering_results(
                        data.values, labels, "Fuzzy DBSCAN Results"
                    )
                    st.plotly_chart(fig1, use_container_width=True)
                    
                    # Membership visualization
                    fig2 = visualizer.plot_membership_degrees(
                        data.values, labels, memberships
                    )
                    st.plotly_chart(fig2, use_container_width=True)
                
                # Metrics
                metrics = ClusteringMetrics()
                if results['n_clusters'] > 1:
                    silhouette = metrics.silhouette_score(data.values, labels)
                    davies_bouldin = metrics.davies_bouldin_score(data.values, labels)
                    avg_membership = np.mean([m for m in memberships if m > 0])
                    
                    col1, col2, col3, col4 = st.columns(4)
                    with col1:
                        st.metric("Number of Clusters", results['n_clusters'])
                    with col2:
                        st.metric("Silhouette Score", f"{silhouette:.3f}")
                    with col3:
                        st.metric("Davies-Bouldin Index", f"{davies_bouldin:.3f}")
                    with col4:
                        st.metric("Avg Membership", f"{avg_membership:.3f}")
                else:
                    st.warning("Clustering resulted in only one cluster or no clusters. Try adjusting parameters.")
                
        except Exception as e:
            st.error(f"Error running Fuzzy DBSCAN: {str(e)}")

def pso_optimization_page():
    st.header("🚀 PSO Parameter Optimization")
    
    if st.session_state.normalized_data is None:
        st.warning("Please upload and preprocess data first.")
        return
    
    data = st.session_state.normalized_data
    
    # PSO Configuration
    st.subheader("⚙️ PSO Configuration")
    
    col1, col2 = st.columns(2)
    
    with col1:
        n_particles = st.slider("Number of Particles", 10, 50, 20, 5)
        max_iterations = st.slider("Max Iterations", 10, 100, 30, 5)
        
    with col2:
        eps_min = st.slider("Eps Min", 0.1, 1.0, 0.1, 0.1)
        eps_max = st.slider("Eps Max", 1.0, 3.0, 2.0, 0.1)
    
    # Algorithm selection
    algorithm_type = st.selectbox(
        "Optimize for",
        ["Traditional DBSCAN", "Fuzzy DBSCAN"]
    )
    
    if st.button("Start PSO Optimization"):
        try:
            with st.spinner("Running PSO optimization... This may take a while."):
                # Initialize PSO optimizer
                pso = PSOOptimizer(
                    n_particles=n_particles,
                    max_iterations=max_iterations,
                    eps_bounds=(eps_min, eps_max)
                )
                
                # Progress bar
                progress_bar = st.progress(0)
                status_text = st.empty()
                
                # Run optimization
                if algorithm_type == "Traditional DBSCAN":
                    best_params, best_score, history = pso.optimize_dbscan(
                        data.values,
                        progress_callback=lambda i, score: (
                            progress_bar.progress((i + 1) / max_iterations),
                            status_text.text(f"Iteration {i+1}/{max_iterations}, Best Score: {score:.3f}")
                        )
                    )
                else:
                    best_params, best_score, history = pso.optimize_fuzzy_dbscan(
                        data.values,
                        progress_callback=lambda i, score: (
                            progress_bar.progress((i + 1) / max_iterations),
                            status_text.text(f"Iteration {i+1}/{max_iterations}, Best Score: {score:.3f}")
                        )
                    )
                
                # Store results
                results = {
                    'best_params': best_params,
                    'best_score': best_score,
                    'history': history,
                    'algorithm_type': algorithm_type
                }
                
                st.session_state.pso_results = results
                
                # Display results
                st.success(f"PSO optimization completed! Best score: {best_score:.3f}")
                
                # Show best parameters
                st.subheader("🏆 Optimal Parameters")
                
                if algorithm_type == "Traditional DBSCAN":
                    col1, col2 = st.columns(2)
                    with col1:
                        st.metric("Optimal Eps", f"{best_params['eps']:.3f}")
                    with col2:
                        st.metric("Optimal MinPts", int(best_params['min_pts']))
                else:
                    col1, col2, col3 = st.columns(3)
                    with col1:
                        st.metric("Optimal Eps", f"{best_params['eps']:.3f}")
                    with col2:
                        st.metric("Optimal MinPts Min", int(best_params['min_pts_min']))
                    with col3:
                        st.metric("Optimal MinPts Max", int(best_params['min_pts_max']))
                
                # Plot optimization history
                visualizer = Visualizer()
                fig = visualizer.plot_pso_history(history)
                st.plotly_chart(fig, width='stretch')
                
                # Run clustering with optimal parameters
                if st.button("Apply Optimal Parameters"):
                    if algorithm_type == "Traditional DBSCAN":
                        dbscan = DBSCAN(
                            eps=best_params['eps'],
                            min_pts=int(best_params['min_pts'])
                        )
                        labels = dbscan.fit_predict(data.values)
                        
                        fig = visualizer.plot_clustering_results(
                            data.values, labels, "PSO-Optimized DBSCAN Results"
                        )
                        st.plotly_chart(fig, width='stretch')
                    else:
                        fuzzy_dbscan = FuzzyDBSCAN(
                            eps=best_params['eps'],
                            min_pts_min=int(best_params['min_pts_min']),
                            min_pts_max=int(best_params['min_pts_max'])
                        )
                        labels, memberships = fuzzy_dbscan.fit_predict(data.values)
                        
                        fig1 = visualizer.plot_clustering_results(
                            data.values, labels, "PSO-Optimized Fuzzy DBSCAN Results"
                        )
                        st.plotly_chart(fig1, use_container_width=True)
                        
                        fig2 = visualizer.plot_membership_degrees(
                            data.values, labels, memberships
                        )
                        st.plotly_chart(fig2, use_container_width=True)
                
        except Exception as e:
            st.error(f"Error running PSO optimization: {str(e)}")

def comparison_page():
    st.header("📊 Algorithm Comparison")
    
    if st.session_state.normalized_data is None:
        st.warning("Please upload and preprocess data first.")
        return
    
    # Check if we have results to compare
    has_dbscan = st.session_state.dbscan_results is not None
    has_fuzzy = st.session_state.fuzzy_results is not None
    has_pso = st.session_state.pso_results is not None
    
    if not (has_dbscan or has_fuzzy):
        st.warning("Please run at least one clustering algorithm to see comparisons.")
        return
    
    data = st.session_state.normalized_data
    visualizer = Visualizer()
    metrics = ClusteringMetrics()
    
    # Side-by-side comparison
    st.subheader("🔄 Side-by-Side Comparison")
    
    if has_dbscan and has_fuzzy:
        col1, col2 = st.columns(2)
        
        with col1:
            st.subheader("Traditional DBSCAN")
            dbscan_results = st.session_state.dbscan_results
            
            if data.shape[1] >= 2:
                fig1 = visualizer.plot_clustering_results(
                    data.values, dbscan_results['labels'], "Traditional DBSCAN"
                )
                st.plotly_chart(fig1, use_container_width=True)
            
            # Metrics
            if dbscan_results['n_clusters'] > 1:
                sil_score = metrics.silhouette_score(data.values, dbscan_results['labels'])
                db_score = metrics.davies_bouldin_score(data.values, dbscan_results['labels'])
                
                st.metric("Clusters", dbscan_results['n_clusters'])
                st.metric("Noise Points", dbscan_results['n_noise'])
                st.metric("Silhouette Score", f"{sil_score:.3f}")
                st.metric("Davies-Bouldin Index", f"{db_score:.3f}")
        
        with col2:
            st.subheader("Fuzzy DBSCAN")
            fuzzy_results = st.session_state.fuzzy_results
            
            if data.shape[1] >= 2:
                fig2 = visualizer.plot_clustering_results(
                    data.values, fuzzy_results['labels'], "Fuzzy DBSCAN"
                )
                st.plotly_chart(fig2, use_container_width=True)
            
            # Metrics
            if fuzzy_results['n_clusters'] > 1:
                sil_score = metrics.silhouette_score(data.values, fuzzy_results['labels'])
                db_score = metrics.davies_bouldin_score(data.values, fuzzy_results['labels'])
                avg_membership = np.mean([m for m in fuzzy_results['memberships'] if m > 0])
                
                st.metric("Clusters", fuzzy_results['n_clusters'])
                st.metric("Noise Points", fuzzy_results['n_noise'])
                st.metric("Silhouette Score", f"{sil_score:.3f}")
                st.metric("Davies-Bouldin Index", f"{db_score:.3f}")
                st.metric("Avg Membership", f"{avg_membership:.3f}")
    
    # Performance comparison table
    st.subheader("📈 Performance Metrics Comparison")
    
    comparison_data = []
    
    if has_dbscan:
        dbscan_results = st.session_state.dbscan_results
        if dbscan_results['n_clusters'] > 1:
            sil_score = metrics.silhouette_score(data.values, dbscan_results['labels'])
            db_score = metrics.davies_bouldin_score(data.values, dbscan_results['labels'])
            
            comparison_data.append({
                'Algorithm': 'Traditional DBSCAN',
                'Clusters': dbscan_results['n_clusters'],
                'Noise Points': dbscan_results['n_noise'],
                'Silhouette Score': sil_score,
                'Davies-Bouldin Index': db_score,
                'Parameters': f"eps={dbscan_results['eps']}, MinPts={dbscan_results['min_pts']}"
            })
    
    if has_fuzzy:
        fuzzy_results = st.session_state.fuzzy_results
        if fuzzy_results['n_clusters'] > 1:
            sil_score = metrics.silhouette_score(data.values, fuzzy_results['labels'])
            db_score = metrics.davies_bouldin_score(data.values, fuzzy_results['labels'])
            
            comparison_data.append({
                'Algorithm': 'Fuzzy DBSCAN',
                'Clusters': fuzzy_results['n_clusters'],
                'Noise Points': fuzzy_results['n_noise'],
                'Silhouette Score': sil_score,
                'Davies-Bouldin Index': db_score,
                'Parameters': f"eps={fuzzy_results['eps']}, MinPts=[{fuzzy_results['min_pts_min']}, {fuzzy_results['min_pts_max']}]"
            })
    
    if comparison_data:
        comparison_df = pd.DataFrame(comparison_data)
        st.dataframe(comparison_df, use_container_width=True)
        
        # Statistical analysis
        if len(comparison_data) > 1:
            st.subheader("📊 Statistical Analysis")
            
            # Best algorithm based on silhouette score
            best_algo = comparison_df.loc[comparison_df['Silhouette Score'].idxmax(), 'Algorithm']
            st.success(f"Best performing algorithm (Silhouette Score): **{best_algo}**")
            
            # Performance comparison chart
            fig = visualizer.plot_performance_comparison(comparison_df)
            st.plotly_chart(fig, width='stretch')

def export_page():
    st.header("💾 Results Export")
    
    if st.session_state.normalized_data is None:
        st.warning("Please upload and preprocess data first.")
        return
    
    # Check available results
    has_dbscan = st.session_state.dbscan_results is not None
    has_fuzzy = st.session_state.fuzzy_results is not None
    has_pso = st.session_state.pso_results is not None
    
    if not any([has_dbscan, has_fuzzy, has_pso]):
        st.warning("No results available for export. Please run clustering algorithms first.")
        return
    
    data = st.session_state.normalized_data
    
    # Export options
    st.subheader("📋 Export Options")
    
    export_format = st.selectbox(
        "Select export format",
        ["CSV", "JSON", "Excel"]
    )
    
    # Results selection
    results_to_export = st.multiselect(
        "Select results to export",
        [
            "Traditional DBSCAN" if has_dbscan else None,
            "Fuzzy DBSCAN" if has_fuzzy else None,
            "PSO Optimization" if has_pso else None
        ],
        default=[
            "Traditional DBSCAN" if has_dbscan else None,
            "Fuzzy DBSCAN" if has_fuzzy else None,
            "PSO Optimization" if has_pso else None
        ]
    )
    
    # Filter out None values
    results_to_export = [r for r in results_to_export if r is not None]
    
    if st.button("Generate Export Files"):
        try:
            export_data = {}
            
            # Prepare data for export
            if "Traditional DBSCAN" in results_to_export and has_dbscan:
                dbscan_results = st.session_state.dbscan_results
                export_data['traditional_dbscan'] = {
                    'data': data.copy(),
                    'labels': dbscan_results['labels'],
                    'parameters': {
                        'eps': dbscan_results['eps'],
                        'min_pts': dbscan_results['min_pts'],
                        'metric': dbscan_results['metric']
                    },
                    'metrics': {
                        'n_clusters': dbscan_results['n_clusters'],
                        'n_noise': dbscan_results['n_noise']
                    }
                }
                
                # Add cluster labels to data
                dbscan_data = data.copy()
                dbscan_data['cluster'] = dbscan_results['labels']
                export_data['traditional_dbscan']['data_with_clusters'] = dbscan_data
            
            if "Fuzzy DBSCAN" in results_to_export and has_fuzzy:
                fuzzy_results = st.session_state.fuzzy_results
                export_data['fuzzy_dbscan'] = {
                    'data': data.copy(),
                    'labels': fuzzy_results['labels'],
                    'memberships': fuzzy_results['memberships'],
                    'parameters': {
                        'eps': fuzzy_results['eps'],
                        'min_pts_min': fuzzy_results['min_pts_min'],
                        'min_pts_max': fuzzy_results['min_pts_max'],
                        'metric': fuzzy_results['metric']
                    },
                    'metrics': {
                        'n_clusters': fuzzy_results['n_clusters'],
                        'n_noise': fuzzy_results['n_noise']
                    }
                }
                
                # Add cluster labels and memberships to data
                fuzzy_data = data.copy()
                fuzzy_data['cluster'] = fuzzy_results['labels']
                fuzzy_data['membership'] = fuzzy_results['memberships']
                export_data['fuzzy_dbscan']['data_with_clusters'] = fuzzy_data
            
            if "PSO Optimization" in results_to_export and has_pso:
                pso_results = st.session_state.pso_results
                export_data['pso_optimization'] = {
                    'best_parameters': pso_results['best_params'],
                    'best_score': pso_results['best_score'],
                    'optimization_history': pso_results['history'],
                    'algorithm_type': pso_results['algorithm_type']
                }
            
            # Generate download files
            if export_format == "CSV":
                files_generated = []
                
                for result_type, result_data in export_data.items():
                    if 'data_with_clusters' in result_data:
                        csv_buffer = io.StringIO()
                        result_data['data_with_clusters'].to_csv(csv_buffer, index=False)
                        csv_data = csv_buffer.getvalue()
                        
                        st.download_button(
                            label=f"Download {result_type.replace('_', ' ').title()} CSV",
                            data=csv_data,
                            file_name=f"{result_type}_results.csv",
                            mime="text/csv"
                        )
                        files_generated.append(f"{result_type}_results.csv")
                
                if files_generated:
                    st.success(f"Generated {len(files_generated)} CSV files for download.")
            
            elif export_format == "JSON":
                # Convert numpy arrays to lists for JSON serialization
                def convert_numpy(obj):
                    if isinstance(obj, np.ndarray):
                        return obj.tolist()
                    elif isinstance(obj, np.integer):
                        return int(obj)
                    elif isinstance(obj, np.floating):
                        return float(obj)
                    elif isinstance(obj, pd.DataFrame):
                        return obj.to_dict('records')
                    return obj
                
                # Clean export data for JSON
                json_export_data = {}
                for key, value in export_data.items():
                    json_export_data[key] = {}
                    for k, v in value.items():
                        json_export_data[key][k] = convert_numpy(v)
                
                json_data = json.dumps(json_export_data, indent=2, default=convert_numpy)
                
                st.download_button(
                    label="Download Results JSON",
                    data=json_data,
                    file_name="clustering_results.json",
                    mime="application/json"
                )
                
                st.success("Generated JSON file for download.")
            
            elif export_format == "Excel":
                # Create Excel file with multiple sheets
                excel_buffer = io.BytesIO()
                
                with pd.ExcelWriter(excel_buffer, engine='openpyxl') as writer:
                    for result_type, result_data in export_data.items():
                        if 'data_with_clusters' in result_data:
                            sheet_name = result_type.replace('_', ' ').title()[:31]  # Excel sheet name limit
                            result_data['data_with_clusters'].to_excel(
                                writer, sheet_name=sheet_name, index=False
                            )
                
                excel_data = excel_buffer.getvalue()
                
                st.download_button(
                    label="Download Results Excel",
                    data=excel_data,
                    file_name="clustering_results.xlsx",
                    mime="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet"
                )
                
                st.success("Generated Excel file for download.")
            
        except Exception as e:
            st.error(f"Error generating export files: {str(e)}")
    
    # Export visualizations
    st.subheader("📊 Export Visualizations")
    
    if st.button("Generate Visualization Report"):
        try:
            # Create a comprehensive visualization report
            visualizer = Visualizer()
            
            # Generate summary report
            report_html = visualizer.generate_html_report(
                data,
                st.session_state.dbscan_results if has_dbscan else None,
                st.session_state.fuzzy_results if has_fuzzy else None,
                st.session_state.pso_results if has_pso else None
            )
            
            st.download_button(
                label="Download HTML Report",
                data=report_html,
                file_name="clustering_analysis_report.html",
                mime="text/html"
            )
            
            st.success("Generated HTML visualization report for download.")
            
        except Exception as e:
            st.error(f"Error generating visualization report: {str(e)}")

if __name__ == "__main__":
    main()
