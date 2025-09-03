import numpy as np
from sklearn.metrics import silhouette_score, davies_bouldin_score, adjusted_rand_score
from sklearn.metrics import normalized_mutual_info_score, calinski_harabasz_score
import warnings

warnings.filterwarnings('ignore')

class ClusteringMetrics:
    """
    Comprehensive clustering evaluation metrics.
    
    Provides various metrics for evaluating clustering quality including
    internal and external validation measures.
    """
    
    def __init__(self):
        """Initialize the metrics calculator."""
        pass
    
    def silhouette_score(self, X, labels):
        """
        Calculate silhouette score for clustering evaluation.
        
        The silhouette score measures how similar an object is to its own cluster
        compared to other clusters. Higher values indicate better clustering.
        
        Args:
            X (array): Input data.
            labels (array): Cluster labels.
            
        Returns:
            score (float): Silhouette score [-1, 1].
        """
        try:
            # Remove noise points for silhouette calculation
            non_noise_mask = labels != -1
            if np.sum(non_noise_mask) < 2:
                return -1.0
            
            X_clean = X[non_noise_mask]
            labels_clean = labels[non_noise_mask]
            
            # Check if we have at least 2 clusters
            unique_labels = np.unique(labels_clean)
            if len(unique_labels) < 2:
                return -1.0
            
            return silhouette_score(X_clean, labels_clean)
            
        except Exception as e:
            return -1.0
    
    def davies_bouldin_score(self, X, labels):
        """
        Calculate Davies-Bouldin index for clustering evaluation.
        
        The Davies-Bouldin index measures the average similarity ratio of each
        cluster with its most similar cluster. Lower values indicate better clustering.
        
        Args:
            X (array): Input data.
            labels (array): Cluster labels.
            
        Returns:
            score (float): Davies-Bouldin index (lower is better).
        """
        try:
            # Remove noise points
            non_noise_mask = labels != -1
            if np.sum(non_noise_mask) < 2:
                return float('inf')
            
            X_clean = X[non_noise_mask]
            labels_clean = labels[non_noise_mask]
            
            # Check if we have at least 2 clusters
            unique_labels = np.unique(labels_clean)
            if len(unique_labels) < 2:
                return float('inf')
            
            return davies_bouldin_score(X_clean, labels_clean)
            
        except Exception as e:
            return float('inf')
    
    def calinski_harabasz_score(self, X, labels):
        """
        Calculate Calinski-Harabasz index (Variance Ratio Criterion).
        
        Higher values indicate better clustering.
        
        Args:
            X (array): Input data.
            labels (array): Cluster labels.
            
        Returns:
            score (float): Calinski-Harabasz index (higher is better).
        """
        try:
            # Remove noise points
            non_noise_mask = labels != -1
            if np.sum(non_noise_mask) < 2:
                return 0.0
            
            X_clean = X[non_noise_mask]
            labels_clean = labels[non_noise_mask]
            
            # Check if we have at least 2 clusters
            unique_labels = np.unique(labels_clean)
            if len(unique_labels) < 2:
                return 0.0
            
            return calinski_harabasz_score(X_clean, labels_clean)
            
        except Exception as e:
            return 0.0
    
    def adjusted_rand_score(self, true_labels, predicted_labels):
        """
        Calculate Adjusted Rand Index for external validation.
        
        Measures the similarity between two clusterings by considering all pairs
        of samples and counting pairs that are assigned in the same or different
        clusters in the predicted and true clusterings.
        
        Args:
            true_labels (array): True cluster labels.
            predicted_labels (array): Predicted cluster labels.
            
        Returns:
            score (float): Adjusted Rand Index [-1, 1].
        """
        try:
            return adjusted_rand_score(true_labels, predicted_labels)
        except Exception as e:
            return 0.0
    
    def normalized_mutual_info_score(self, true_labels, predicted_labels):
        """
        Calculate Normalized Mutual Information score for external validation.
        
        Args:
            true_labels (array): True cluster labels.
            predicted_labels (array): Predicted cluster labels.
            
        Returns:
            score (float): Normalized Mutual Information [0, 1].
        """
        try:
            return normalized_mutual_info_score(true_labels, predicted_labels)
        except Exception as e:
            return 0.0
    
    def cluster_purity(self, true_labels, predicted_labels):
        """
        Calculate cluster purity for external validation.
        
        Purity measures the extent to which clusters contain a single class.
        
        Args:
            true_labels (array): True cluster labels.
            predicted_labels (array): Predicted cluster labels.
            
        Returns:
            purity (float): Cluster purity [0, 1].
        """
        try:
            # Remove noise points from both labelings
            non_noise_mask = predicted_labels != -1
            if np.sum(non_noise_mask) == 0:
                return 0.0
            
            true_clean = true_labels[non_noise_mask]
            pred_clean = predicted_labels[non_noise_mask]
            
            # Calculate purity
            total_samples = len(pred_clean)
            cluster_labels = np.unique(pred_clean)
            
            purity_sum = 0
            for cluster in cluster_labels:
                cluster_mask = pred_clean == cluster
                cluster_true_labels = true_clean[cluster_mask]
                
                if len(cluster_true_labels) > 0:
                    # Find the most common true label in this cluster
                    unique_true, counts = np.unique(cluster_true_labels, return_counts=True)
                    max_count = np.max(counts)
                    purity_sum += max_count
            
            return purity_sum / total_samples
            
        except Exception as e:
            return 0.0
    
    def inertia(self, X, labels):
        """
        Calculate within-cluster sum of squares (inertia).
        
        Args:
            X (array): Input data.
            labels (array): Cluster labels.
            
        Returns:
            inertia (float): Within-cluster sum of squares.
        """
        try:
            # Remove noise points
            non_noise_mask = labels != -1
            if np.sum(non_noise_mask) == 0:
                return float('inf')
            
            X_clean = X[non_noise_mask]
            labels_clean = labels[non_noise_mask]
            
            unique_labels = np.unique(labels_clean)
            total_inertia = 0.0
            
            for label in unique_labels:
                cluster_mask = labels_clean == label
                cluster_points = X_clean[cluster_mask]
                
                if len(cluster_points) > 0:
                    # Calculate cluster centroid
                    centroid = np.mean(cluster_points, axis=0)
                    
                    # Calculate within-cluster sum of squares
                    distances_squared = np.sum((cluster_points - centroid) ** 2, axis=1)
                    total_inertia += np.sum(distances_squared)
            
            return total_inertia
            
        except Exception as e:
            return float('inf')
    
    def dunn_index(self, X, labels):
        """
        Calculate Dunn index for clustering evaluation.
        
        The Dunn index is the ratio of the minimum inter-cluster distance to the
        maximum intra-cluster distance. Higher values indicate better clustering.
        
        Args:
            X (array): Input data.
            labels (array): Cluster labels.
            
        Returns:
            dunn (float): Dunn index (higher is better).
        """
        try:
            # Remove noise points
            non_noise_mask = labels != -1
            if np.sum(non_noise_mask) == 0:
                return 0.0
            
            X_clean = X[non_noise_mask]
            labels_clean = labels[non_noise_mask]
            
            unique_labels = np.unique(labels_clean)
            if len(unique_labels) < 2:
                return 0.0
            
            # Calculate minimum inter-cluster distance
            min_inter_distance = float('inf')
            for i, label1 in enumerate(unique_labels):
                cluster1_points = X_clean[labels_clean == label1]
                
                for j, label2 in enumerate(unique_labels):
                    if i >= j:
                        continue
                    
                    cluster2_points = X_clean[labels_clean == label2]
                    
                    # Calculate minimum distance between clusters
                    for point1 in cluster1_points:
                        for point2 in cluster2_points:
                            distance = np.linalg.norm(point1 - point2)
                            if distance < min_inter_distance:
                                min_inter_distance = distance
            
            # Calculate maximum intra-cluster distance
            max_intra_distance = 0.0
            for label in unique_labels:
                cluster_points = X_clean[labels_clean == label]
                
                if len(cluster_points) > 1:
                    for i in range(len(cluster_points)):
                        for j in range(i + 1, len(cluster_points)):
                            distance = np.linalg.norm(cluster_points[i] - cluster_points[j])
                            if distance > max_intra_distance:
                                max_intra_distance = distance
            
            if max_intra_distance == 0:
                return float('inf')
            
            return min_inter_distance / max_intra_distance
            
        except Exception as e:
            return 0.0
    
    def comprehensive_evaluation(self, X, labels, true_labels=None):
        """
        Perform comprehensive clustering evaluation with multiple metrics.
        
        Args:
            X (array): Input data.
            labels (array): Predicted cluster labels.
            true_labels (array, optional): True cluster labels for external validation.
            
        Returns:
            metrics_dict (dict): Dictionary containing all calculated metrics.
        """
        metrics_dict = {}
        
        # Basic cluster statistics
        unique_labels = np.unique(labels)
        n_clusters = len(unique_labels) - (1 if -1 in unique_labels else 0)
        n_noise = np.sum(labels == -1)
        
        metrics_dict['n_clusters'] = n_clusters
        metrics_dict['n_noise'] = n_noise
        metrics_dict['noise_ratio'] = n_noise / len(labels)
        
        # Internal validation metrics
        metrics_dict['silhouette_score'] = self.silhouette_score(X, labels)
        metrics_dict['davies_bouldin_score'] = self.davies_bouldin_score(X, labels)
        metrics_dict['calinski_harabasz_score'] = self.calinski_harabasz_score(X, labels)
        metrics_dict['inertia'] = self.inertia(X, labels)
        metrics_dict['dunn_index'] = self.dunn_index(X, labels)
        
        # External validation metrics (if true labels are provided)
        if true_labels is not None:
            metrics_dict['adjusted_rand_score'] = self.adjusted_rand_score(true_labels, labels)
            metrics_dict['normalized_mutual_info'] = self.normalized_mutual_info_score(true_labels, labels)
            metrics_dict['cluster_purity'] = self.cluster_purity(true_labels, labels)
        
        # Cluster size statistics
        if n_clusters > 0:
            cluster_sizes = []
            for label in unique_labels:
                if label != -1:
                    cluster_sizes.append(np.sum(labels == label))
            
            if cluster_sizes:
                metrics_dict['mean_cluster_size'] = np.mean(cluster_sizes)
                metrics_dict['std_cluster_size'] = np.std(cluster_sizes)
                metrics_dict['min_cluster_size'] = np.min(cluster_sizes)
                metrics_dict['max_cluster_size'] = np.max(cluster_sizes)
        
        return metrics_dict
    
    def compare_algorithms(self, X, results_dict, true_labels=None):
        """
        Compare multiple clustering algorithms.
        
        Args:
            X (array): Input data.
            results_dict (dict): Dictionary mapping algorithm names to their results.
            true_labels (array, optional): True cluster labels.
            
        Returns:
            comparison_df (DataFrame): Comparison results as a DataFrame.
        """
        import pandas as pd
        
        comparison_data = []
        
        for algorithm_name, results in results_dict.items():
            if 'labels' in results:
                labels = results['labels']
                
                # Calculate metrics
                metrics = self.comprehensive_evaluation(X, labels, true_labels)
                
                # Add algorithm name and parameters
                metrics['Algorithm'] = algorithm_name
                if 'parameters' in results:
                    for param_name, param_value in results['parameters'].items():
                        metrics[f'param_{param_name}'] = param_value
                
                comparison_data.append(metrics)
        
        # Convert to DataFrame
        if comparison_data:
            comparison_df = pd.DataFrame(comparison_data)
            
            # Reorder columns to put algorithm name first
            columns = ['Algorithm'] + [col for col in comparison_df.columns if col != 'Algorithm']
            comparison_df = comparison_df[columns]
            
            return comparison_df
        else:
            return pd.DataFrame()
    
    def rank_algorithms(self, comparison_df, ranking_criteria=None):
        """
        Rank algorithms based on multiple criteria.
        
        Args:
            comparison_df (DataFrame): Comparison results.
            ranking_criteria (dict): Dictionary mapping metric names to weights.
            
        Returns:
            ranked_df (DataFrame): Algorithms ranked by composite score.
        """
        if ranking_criteria is None:
            # Default ranking criteria (higher is better for these metrics)
            ranking_criteria = {
                'silhouette_score': 0.4,
                'calinski_harabasz_score': 0.2,
                'dunn_index': 0.2,
                'davies_bouldin_score': -0.2  # Lower is better, so negative weight
            }
        
        if len(comparison_df) == 0:
            return comparison_df
        
        # Calculate composite score
        composite_scores = np.zeros(len(comparison_df))
        
        for metric, weight in ranking_criteria.items():
            if metric in comparison_df.columns:
                values = comparison_df[metric].values
                
                # Handle infinite values
                finite_mask = np.isfinite(values)
                if np.any(finite_mask):
                    # Normalize values to [0, 1]
                    finite_values = values[finite_mask]
                    if len(finite_values) > 1:
                        min_val, max_val = np.min(finite_values), np.max(finite_values)
                        if max_val != min_val:
                            normalized_values = (values - min_val) / (max_val - min_val)
                        else:
                            normalized_values = np.ones_like(values)
                    else:
                        normalized_values = np.ones_like(values)
                    
                    # Handle infinite values by setting them to worst possible score
                    if weight > 0:  # Higher is better
                        normalized_values[~finite_mask] = 0
                    else:  # Lower is better
                        normalized_values[~finite_mask] = 1
                    
                    composite_scores += weight * normalized_values
        
        # Add composite score to dataframe
        ranked_df = comparison_df.copy()
        ranked_df['Composite_Score'] = composite_scores
        
        # Sort by composite score (descending)
        ranked_df = ranked_df.sort_values('Composite_Score', ascending=False)
        ranked_df = ranked_df.reset_index(drop=True)
        
        # Add rank column
        ranked_df['Rank'] = range(1, len(ranked_df) + 1)
        
        return ranked_df
