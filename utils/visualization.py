import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
from plotly.subplots import make_subplots
import plotly.figure_factory as ff
from sklearn.decomposition import PCA
from sklearn.manifold import TSNE
import warnings

warnings.filterwarnings('ignore')

class Visualizer:
    """
    Comprehensive visualization utilities for clustering analysis.
    
    Provides various plotting functions for data exploration, clustering results,
    and algorithm comparison.
    """
    
    def __init__(self):
        """Initialize the visualizer."""
        self.color_palette = px.colors.qualitative.Set3
    
    def plot_data_distribution(self, data, sample_size=1000):
        """
        Plot data distribution for exploratory data analysis.
        
        Args:
            data (DataFrame): Input data.
            sample_size (int): Maximum number of points to plot.
            
        Returns:
            fig: Plotly figure object.
        """
        if isinstance(data, pd.DataFrame):
            data_array = data.values
            feature_names = data.columns.tolist()
        else:
            data_array = data
            feature_names = [f'Feature_{i}' for i in range(data.shape[1])]
        
        # Sample data if too large
        if len(data_array) > sample_size:
            indices = np.random.choice(len(data_array), sample_size, replace=False)
            data_array = data_array[indices]
        
        n_features = data_array.shape[1]
        
        if n_features >= 2:
            # Create scatter plot for first two dimensions
            fig = go.Figure()
            
            fig.add_trace(go.Scatter(
                x=data_array[:, 0],
                y=data_array[:, 1],
                mode='markers',
                marker=dict(
                    size=6,
                    color='lightblue',
                    opacity=0.7,
                    line=dict(width=1, color='darkblue')
                ),
                name='Data Points',
                text=[f'Point {i}' for i in range(len(data_array))],
                hovertemplate='<b>%{text}</b><br>' +
                             f'{feature_names[0]}: %{{x:.3f}}<br>' +
                             f'{feature_names[1]}: %{{y:.3f}}<extra></extra>'
            ))
            
            fig.update_layout(
                title='Data Distribution',
                xaxis_title=feature_names[0],
                yaxis_title=feature_names[1],
                showlegend=True,
                hovermode='closest',
                template='plotly_white'
            )
            
            return fig
        
        else:
            # For 1D data, create histogram
            fig = go.Figure()
            
            fig.add_trace(go.Histogram(
                x=data_array[:, 0],
                nbinsx=30,
                name='Distribution',
                marker_color='lightblue',
                opacity=0.7
            ))
            
            fig.update_layout(
                title='Data Distribution',
                xaxis_title=feature_names[0],
                yaxis_title='Frequency',
                template='plotly_white'
            )
            
            return fig
    
    def plot_clustering_results(self, data, labels, title="Clustering Results", 
                               sample_size=1000, use_pca=True):
        """
        Plot clustering results with different colors for each cluster.
        
        Args:
            data (array): Input data.
            labels (array): Cluster labels.
            title (str): Plot title.
            sample_size (int): Maximum number of points to plot.
            use_pca (bool): Use PCA for dimensionality reduction if data has >2 features.
            
        Returns:
            fig: Plotly figure object.
        """
        # Sample data if too large
        if len(data) > sample_size:
            indices = np.random.choice(len(data), sample_size, replace=False)
            data_sampled = data[indices]
            labels_sampled = labels[indices]
        else:
            data_sampled = data
            labels_sampled = labels
        
        # Dimensionality reduction if needed
        if data_sampled.shape[1] > 2 and use_pca:
            pca = PCA(n_components=2)
            data_2d = pca.fit_transform(data_sampled)
            x_label = f'PC1 ({pca.explained_variance_ratio_[0]:.2%} variance)'
            y_label = f'PC2 ({pca.explained_variance_ratio_[1]:.2%} variance)'
        else:
            data_2d = data_sampled[:, :2]
            x_label = 'Feature 1'
            y_label = 'Feature 2'
        
        # Create figure
        fig = go.Figure()
        
        # Get unique labels and assign colors
        unique_labels = np.unique(labels_sampled)
        n_clusters = len(unique_labels) - (1 if -1 in unique_labels else 0)
        
        # Plot each cluster
        for i, label in enumerate(unique_labels):
            cluster_mask = labels_sampled == label
            cluster_points = data_2d[cluster_mask]
            
            if label == -1:
                # Noise points
                color = 'black'
                name = 'Noise'
                symbol = 'x'
                size = 8
            else:
                # Regular cluster
                color = self.color_palette[i % len(self.color_palette)]
                name = f'Cluster {label}'
                symbol = 'circle'
                size = 6
            
            fig.add_trace(go.Scatter(
                x=cluster_points[:, 0],
                y=cluster_points[:, 1],
                mode='markers',
                marker=dict(
                    size=size,
                    color=color,
                    symbol=symbol,
                    opacity=0.7,
                    line=dict(width=1, color='white')
                ),
                name=name,
                hovertemplate=f'<b>{name}</b><br>' +
                             f'{x_label}: %{{x:.3f}}<br>' +
                             f'{y_label}: %{{y:.3f}}<extra></extra>'
            ))
        
        fig.update_layout(
            title=f'{title}<br><sub>Clusters: {n_clusters}, Noise: {np.sum(labels_sampled == -1)}</sub>',
            xaxis_title=x_label,
            yaxis_title=y_label,
            showlegend=True,
            hovermode='closest',
            template='plotly_white',
            legend=dict(
                orientation="v",
                yanchor="top",
                y=1,
                xanchor="left",
                x=1.02
            )
        )
        
        return fig
    
    def plot_membership_degrees(self, data, labels, memberships, title="Fuzzy Membership Degrees",
                               sample_size=1000):
        """
        Plot fuzzy clustering results with membership degrees as color intensity.
        
        Args:
            data (array): Input data.
            labels (array): Cluster labels.
            memberships (array): Membership degrees.
            title (str): Plot title.
            sample_size (int): Maximum number of points to plot.
            
        Returns:
            fig: Plotly figure object.
        """
        # Sample data if too large
        if len(data) > sample_size:
            indices = np.random.choice(len(data), sample_size, replace=False)
            data_sampled = data[indices]
            labels_sampled = labels[indices]
            memberships_sampled = memberships[indices]
        else:
            data_sampled = data
            labels_sampled = labels
            memberships_sampled = memberships
        
        # Dimensionality reduction if needed
        if data_sampled.shape[1] > 2:
            pca = PCA(n_components=2)
            data_2d = pca.fit_transform(data_sampled)
            x_label = f'PC1 ({pca.explained_variance_ratio_[0]:.2%} variance)'
            y_label = f'PC2 ({pca.explained_variance_ratio_[1]:.2%} variance)'
        else:
            data_2d = data_sampled
            x_label = 'Feature 1'
            y_label = 'Feature 2'
        
        # Create figure
        fig = go.Figure()
        
        # Plot points with membership degrees as color intensity
        fig.add_trace(go.Scatter(
            x=data_2d[:, 0],
            y=data_2d[:, 1],
            mode='markers',
            marker=dict(
                size=8,
                color=memberships_sampled,
                colorscale='Viridis',
                opacity=0.8,
                colorbar=dict(
                    title="Membership<br>Degree",
                    titleside="right"
                ),
                line=dict(width=1, color='white'),
                cmin=0,
                cmax=1
            ),
            text=[f'Cluster: {l}, Membership: {m:.3f}' 
                  for l, m in zip(labels_sampled, memberships_sampled)],
            hovertemplate='<b>%{text}</b><br>' +
                         f'{x_label}: %{{x:.3f}}<br>' +
                         f'{y_label}: %{{y:.3f}}<extra></extra>'
        ))
        
        # Add cluster boundaries visualization
        unique_labels = np.unique(labels_sampled)
        for label in unique_labels:
            if label != -1:  # Skip noise
                cluster_mask = labels_sampled == label
                cluster_points = data_2d[cluster_mask]
                
                if len(cluster_points) > 2:
                    # Create convex hull for cluster boundary
                    try:
                        from scipy.spatial import ConvexHull
                        hull = ConvexHull(cluster_points)
                        hull_points = cluster_points[hull.vertices]
                        
                        fig.add_trace(go.Scatter(
                            x=np.append(hull_points[:, 0], hull_points[0, 0]),
                            y=np.append(hull_points[:, 1], hull_points[0, 1]),
                            mode='lines',
                            line=dict(
                                color=self.color_palette[label % len(self.color_palette)],
                                width=2,
                                dash='dash'
                            ),
                            name=f'Cluster {label} Boundary',
                            showlegend=True,
                            hoverinfo='skip'
                        ))
                    except:
                        # Skip convex hull if scipy is not available or computation fails
                        pass
        
        fig.update_layout(
            title=title,
            xaxis_title=x_label,
            yaxis_title=y_label,
            showlegend=True,
            hovermode='closest',
            template='plotly_white'
        )
        
        return fig
    
    def plot_pso_history(self, history):
        """
        Plot PSO optimization history.
        
        Args:
            history (list): PSO optimization history.
            
        Returns:
            fig: Plotly figure object.
        """
        iterations = [h['iteration'] for h in history]
        best_scores = [h['best_score'] for h in history]
        mean_scores = [h['mean_score'] for h in history]
        
        fig = go.Figure()
        
        # Best score evolution
        fig.add_trace(go.Scatter(
            x=iterations,
            y=best_scores,
            mode='lines+markers',
            name='Best Score',
            line=dict(color='red', width=2),
            marker=dict(size=6)
        ))
        
        # Mean score evolution
        fig.add_trace(go.Scatter(
            x=iterations,
            y=mean_scores,
            mode='lines+markers',
            name='Mean Score',
            line=dict(color='blue', width=2, dash='dash'),
            marker=dict(size=4)
        ))
        
        fig.update_layout(
            title='PSO Optimization History',
            xaxis_title='Iteration',
            yaxis_title='Fitness Score',
            showlegend=True,
            template='plotly_white',
            hovermode='x unified'
        )
        
        return fig
    
    def plot_performance_comparison(self, comparison_df):
        """
        Plot performance comparison between algorithms.
        
        Args:
            comparison_df (DataFrame): Comparison results.
            
        Returns:
            fig: Plotly figure object.
        """
        metrics = ['Silhouette Score', 'Davies-Bouldin Index', 'Clusters', 'Noise Points']
        
        # Create subplots
        fig = make_subplots(
            rows=2, cols=2,
            subplot_titles=metrics,
            specs=[[{"secondary_y": False}, {"secondary_y": False}],
                   [{"secondary_y": False}, {"secondary_y": False}]]
        )
        
        algorithms = comparison_df['Algorithm'].tolist()
        colors = ['blue', 'red', 'green', 'orange']
        
        for i, metric in enumerate(metrics):
            row = (i // 2) + 1
            col = (i % 2) + 1
            
            if metric in comparison_df.columns:
                values = comparison_df[metric].tolist()
                
                fig.add_trace(
                    go.Bar(
                        x=algorithms,
                        y=values,
                        name=metric,
                        marker_color=colors[i],
                        showlegend=False,
                        text=[f'{v:.3f}' if isinstance(v, float) else str(v) for v in values],
                        textposition='auto',
                    ),
                    row=row, col=col
                )
        
        fig.update_layout(
            title='Algorithm Performance Comparison',
            showlegend=False,
            template='plotly_white',
            height=600
        )
        
        return fig
    
    def plot_parameter_space(self, data, algorithm='dbscan', resolution=20):
        """
        Plot parameter space exploration for DBSCAN.
        
        Args:
            data (array): Input data.
            algorithm (str): Algorithm type ('dbscan' or 'fuzzy_dbscan').
            resolution (int): Resolution of parameter grid.
            
        Returns:
            fig: Plotly figure object.
        """
        from .metrics import ClusteringMetrics
        from ..algorithms.dbscan import DBSCAN
        from ..algorithms.fuzzy_dbscan import FuzzyDBSCAN
        
        metrics = ClusteringMetrics()
        
        # Define parameter ranges
        eps_range = np.linspace(0.1, 2.0, resolution)
        min_pts_range = np.arange(2, 15, max(1, (15-2)//resolution))
        
        scores = np.zeros((len(eps_range), len(min_pts_range)))
        
        for i, eps in enumerate(eps_range):
            for j, min_pts in enumerate(min_pts_range):
                try:
                    if algorithm == 'dbscan':
                        clusterer = DBSCAN(eps=eps, min_pts=min_pts)
                        labels = clusterer.fit_predict(data)
                    else:
                        clusterer = FuzzyDBSCAN(
                            eps=eps, 
                            min_pts_min=min_pts, 
                            min_pts_max=min_pts+3
                        )
                        labels, _ = clusterer.fit_predict(data)
                    
                    # Calculate score
                    unique_labels = np.unique(labels)
                    n_clusters = len(unique_labels) - (1 if -1 in unique_labels else 0)
                    
                    if n_clusters > 1:
                        non_noise_mask = labels != -1
                        if np.sum(non_noise_mask) > 1:
                            score = metrics.silhouette_score(data[non_noise_mask], labels[non_noise_mask])
                        else:
                            score = -1
                    else:
                        score = -1
                        
                except:
                    score = -1
                
                scores[i, j] = score
        
        # Create heatmap
        fig = go.Figure(data=go.Heatmap(
            z=scores,
            x=min_pts_range,
            y=eps_range,
            colorscale='Viridis',
            hoverongaps=False,
            hovertemplate='Eps: %{y:.2f}<br>MinPts: %{x}<br>Score: %{z:.3f}<extra></extra>'
        ))
        
        fig.update_layout(
            title=f'{algorithm.upper()} Parameter Space',
            xaxis_title='MinPts',
            yaxis_title='Eps',
            template='plotly_white'
        )
        
        return fig
    
    def generate_html_report(self, data, dbscan_results=None, fuzzy_results=None, pso_results=None):
        """
        Generate a comprehensive HTML report with all visualizations.
        
        Args:
            data (DataFrame): Original data.
            dbscan_results (dict): DBSCAN results.
            fuzzy_results (dict): Fuzzy DBSCAN results.
            pso_results (dict): PSO optimization results.
            
        Returns:
            html_report (str): HTML content for the report.
        """
        html_parts = []
        
        # HTML header
        html_parts.append("""
        <!DOCTYPE html>
        <html>
        <head>
            <title>Clustering Analysis Report</title>
            <script src="https://cdn.plot.ly/plotly-latest.min.js"></script>
            <style>
                body { font-family: Arial, sans-serif; margin: 20px; }
                .section { margin-bottom: 40px; }
                .plot-container { margin: 20px 0; }
                h1, h2 { color: #333; }
                .metrics-table { border-collapse: collapse; width: 100%; }
                .metrics-table th, .metrics-table td { border: 1px solid #ddd; padding: 8px; }
                .metrics-table th { background-color: #f2f2f2; }
            </style>
        </head>
        <body>
        """)
        
        # Title and summary
        html_parts.append(f"""
        <h1>Clustering Analysis Report</h1>
        <div class="section">
            <h2>Dataset Summary</h2>
            <p><strong>Shape:</strong> {data.shape}</p>
            <p><strong>Features:</strong> {', '.join(data.columns)}</p>
        </div>
        """)
        
        # Add visualizations for each algorithm
        plot_id = 0
        
        if dbscan_results:
            html_parts.append('<div class="section"><h2>Traditional DBSCAN Results</h2>')
            
            # Create clustering plot
            fig = self.plot_clustering_results(
                data.values, dbscan_results['labels'], "Traditional DBSCAN"
            )
            html_parts.append(f'<div class="plot-container" id="plot{plot_id}"></div>')
            html_parts.append(f'<script>Plotly.newPlot("plot{plot_id}", {fig.to_json()});</script>')
            plot_id += 1
            
            html_parts.append('</div>')
        
        if fuzzy_results:
            html_parts.append('<div class="section"><h2>Fuzzy DBSCAN Results</h2>')
            
            # Create clustering plot
            fig1 = self.plot_clustering_results(
                data.values, fuzzy_results['labels'], "Fuzzy DBSCAN"
            )
            html_parts.append(f'<div class="plot-container" id="plot{plot_id}"></div>')
            html_parts.append(f'<script>Plotly.newPlot("plot{plot_id}", {fig1.to_json()});</script>')
            plot_id += 1
            
            # Create membership plot
            fig2 = self.plot_membership_degrees(
                data.values, fuzzy_results['labels'], fuzzy_results['memberships']
            )
            html_parts.append(f'<div class="plot-container" id="plot{plot_id}"></div>')
            html_parts.append(f'<script>Plotly.newPlot("plot{plot_id}", {fig2.to_json()});</script>')
            plot_id += 1
            
            html_parts.append('</div>')
        
        if pso_results:
            html_parts.append('<div class="section"><h2>PSO Optimization Results</h2>')
            
            # Create PSO history plot
            fig = self.plot_pso_history(pso_results['history'])
            html_parts.append(f'<div class="plot-container" id="plot{plot_id}"></div>')
            html_parts.append(f'<script>Plotly.newPlot("plot{plot_id}", {fig.to_json()});</script>')
            plot_id += 1
            
            html_parts.append('</div>')
        
        # HTML footer
        html_parts.append("""
        </body>
        </html>
        """)
        
        return ''.join(html_parts)
