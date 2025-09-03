import numpy as np
from sklearn.neighbors import NearestNeighbors
from sklearn.metrics.pairwise import pairwise_distances

class DBSCAN:
    """
    Traditional DBSCAN clustering algorithm implementation.
    
    Based on the paper's description of classic DBSCAN algorithm.
    """
    
    def __init__(self, eps=0.5, min_pts=5, metric='euclidean'):
        """
        Initialize DBSCAN parameters.
        
        Args:
            eps (float): The maximum distance between two samples for one to be considered
                        as in the neighborhood of the other.
            min_pts (int): The number of samples in a neighborhood for a point to be considered
                          as a core point.
            metric (str): Distance metric to use ('euclidean', 'manhattan', 'cosine').
        """
        self.eps = eps
        self.min_pts = min_pts
        self.metric = metric
        self.labels_ = None
        self.core_sample_indices_ = None
        
    def fit_predict(self, X):
        """
        Perform DBSCAN clustering and return cluster labels.
        
        Args:
            X (array-like): Input data of shape (n_samples, n_features).
            
        Returns:
            labels (array): Cluster labels for each point. -1 indicates noise.
        """
        n_samples = X.shape[0]
        
        # Initialize all points as unvisited (-2) and noise (-1)
        labels = np.full(n_samples, -2)
        
        # Compute distance matrix
        distances = pairwise_distances(X, metric=self.metric)
        
        cluster_id = 0
        core_samples = []
        
        for point_idx in range(n_samples):
            # Skip if already processed
            if labels[point_idx] != -2:
                continue
                
            # Find neighbors within eps distance
            neighbors = self._region_query(distances, point_idx)
            
            # Check if point is a core point
            if len(neighbors) < self.min_pts:
                # Mark as noise (will be changed if later found to be border point)
                labels[point_idx] = -1
            else:
                # Mark as core point and expand cluster
                core_samples.append(point_idx)
                labels = self._expand_cluster(X, distances, labels, point_idx, 
                                            neighbors, cluster_id)
                cluster_id += 1
        
        self.labels_ = labels
        self.core_sample_indices_ = np.array(core_samples)
        
        return labels
    
    def _region_query(self, distances, point_idx):
        """
        Find all points within eps distance of the given point.
        
        Args:
            distances (array): Distance matrix.
            point_idx (int): Index of the query point.
            
        Returns:
            neighbors (list): List of neighbor indices.
        """
        neighbors = np.where(distances[point_idx] <= self.eps)[0]
        return neighbors.tolist()
    
    def _expand_cluster(self, X, distances, labels, point_idx, neighbors, cluster_id):
        """
        Expand cluster from a core point.
        
        Args:
            X (array): Input data.
            distances (array): Distance matrix.
            labels (array): Current cluster labels.
            point_idx (int): Index of the core point.
            neighbors (list): Initial neighbors of the core point.
            cluster_id (int): ID of the current cluster.
            
        Returns:
            labels (array): Updated cluster labels.
        """
        # Assign core point to cluster
        labels[point_idx] = cluster_id
        
        # Process each neighbor
        i = 0
        while i < len(neighbors):
            neighbor_idx = neighbors[i]
            
            # If neighbor hasn't been processed
            if labels[neighbor_idx] == -2:
                labels[neighbor_idx] = cluster_id
                
                # Find neighbors of this neighbor
                neighbor_neighbors = self._region_query(distances, neighbor_idx)
                
                # If neighbor is also a core point, add its neighbors to the list
                if len(neighbor_neighbors) >= self.min_pts:
                    neighbors.extend([n for n in neighbor_neighbors if n not in neighbors])
            
            # If neighbor is noise, add it to the cluster (border point)
            elif labels[neighbor_idx] == -1:
                labels[neighbor_idx] = cluster_id
            
            i += 1
        
        return labels
    
    def fit(self, X):
        """
        Fit the DBSCAN algorithm to the data.
        
        Args:
            X (array-like): Input data.
            
        Returns:
            self: Returns the instance itself.
        """
        self.fit_predict(X)
        return self
    
    def predict(self, X):
        """
        Predict cluster labels for new data points.
        Note: This is a simplified implementation for demonstration.
        
        Args:
            X (array-like): New data points.
            
        Returns:
            labels (array): Predicted cluster labels.
        """
        if self.labels_ is None:
            raise ValueError("Model has not been fitted yet.")
        
        # For new points, assign them to the closest core point's cluster
        # This is a simplified approach
        core_points = self.core_sample_indices_
        if len(core_points) == 0:
            return np.full(X.shape[0], -1)
        
        # Implementation would involve finding closest core points and checking distances
        # For now, return noise for all new points
        return np.full(X.shape[0], -1)
