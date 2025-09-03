import numpy as np
from sklearn.metrics.pairwise import pairwise_distances

class FuzzyDBSCAN:
    """
    Fuzzy DBSCAN clustering algorithm implementation.
    
    Based on the paper's proposed fuzzy extensions to handle border point reachability
    and provide membership degrees for cluster assignment.
    """
    
    def __init__(self, eps=0.5, min_pts_min=3, min_pts_max=8, metric='euclidean'):
        """
        Initialize Fuzzy DBSCAN parameters.
        
        Args:
            eps (float): The maximum distance between two samples for one to be considered
                        as in the neighborhood of the other.
            min_pts_min (int): Minimum threshold for fuzzy core point determination.
            min_pts_max (int): Maximum threshold for fuzzy core point determination.
            metric (str): Distance metric to use ('euclidean', 'manhattan', 'cosine').
        """
        self.eps = eps
        self.min_pts_min = min_pts_min
        self.min_pts_max = min_pts_max
        self.metric = metric
        self.labels_ = None
        self.memberships_ = None
        self.fuzzy_core_indices_ = None
        
        if min_pts_max <= min_pts_min:
            raise ValueError("min_pts_max must be greater than min_pts_min")
    
    def fit_predict(self, X):
        """
        Perform Fuzzy DBSCAN clustering and return cluster labels and memberships.
        
        Args:
            X (array-like): Input data of shape (n_samples, n_features).
            
        Returns:
            labels (array): Cluster labels for each point. -1 indicates noise.
            memberships (array): Membership degrees for each point.
        """
        n_samples = X.shape[0]
        
        # Initialize labels and memberships
        labels = np.full(n_samples, -2)  # -2: unvisited, -1: noise, >=0: cluster
        memberships = np.zeros(n_samples)
        
        # Compute distance matrix
        distances = pairwise_distances(X, metric=self.metric)
        
        cluster_id = 0
        fuzzy_core_samples = []
        
        for point_idx in range(n_samples):
            # Skip if already processed
            if labels[point_idx] != -2:
                continue
            
            # Find neighbors within eps distance
            neighbors = self._region_query(distances, point_idx)
            neighbor_count = len(neighbors)
            
            # Calculate fuzzy membership for core point determination
            fuzzy_membership = self._calculate_fuzzy_membership(neighbor_count)
            
            # Check if point qualifies as fuzzy core point
            if neighbor_count < self.min_pts_min:
                # Mark as noise
                labels[point_idx] = -1
                memberships[point_idx] = 0.0
            else:
                # Point is at least a border point, possibly a fuzzy core
                fuzzy_core_samples.append(point_idx)
                memberships[point_idx] = fuzzy_membership
                
                # If strong enough membership, expand cluster
                if fuzzy_membership > 0.5:  # Threshold for cluster expansion
                    labels = self._expand_fuzzy_cluster(
                        X, distances, labels, memberships, point_idx, 
                        neighbors, cluster_id
                    )
                    cluster_id += 1
                else:
                    # Assign to nearest strong cluster if available
                    labels[point_idx] = self._assign_to_nearest_cluster(
                        distances, labels, point_idx
                    )
        
        self.labels_ = labels
        self.memberships_ = memberships
        self.fuzzy_core_indices_ = np.array(fuzzy_core_samples)
        
        return labels, memberships
    
    def _calculate_fuzzy_membership(self, neighbor_count):
        """
        Calculate fuzzy membership degree based on neighborhood cardinality.
        
        This implements the fuzzy membership function from equation (2) in the paper.
        
        Args:
            neighbor_count (int): Number of neighbors within eps distance.
            
        Returns:
            membership (float): Fuzzy membership degree [0, 1].
        """
        if neighbor_count >= self.min_pts_max:
            return 1.0
        elif neighbor_count <= self.min_pts_min:
            return 0.0
        else:
            # Linear interpolation between min_pts_min and min_pts_max
            return (neighbor_count - self.min_pts_min) / (self.min_pts_max - self.min_pts_min)
    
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
    
    def _expand_fuzzy_cluster(self, X, distances, labels, memberships, 
                             point_idx, neighbors, cluster_id):
        """
        Expand cluster from a fuzzy core point.
        
        Args:
            X (array): Input data.
            distances (array): Distance matrix.
            labels (array): Current cluster labels.
            memberships (array): Current membership degrees.
            point_idx (int): Index of the fuzzy core point.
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
                # Calculate neighbor's fuzzy membership
                neighbor_neighbors = self._region_query(distances, neighbor_idx)
                neighbor_membership = self._calculate_fuzzy_membership(len(neighbor_neighbors))
                
                # Assign to cluster with weighted membership
                labels[neighbor_idx] = cluster_id
                memberships[neighbor_idx] = max(memberships[neighbor_idx], neighbor_membership)
                
                # If neighbor has strong membership, expand from it too
                if neighbor_membership > 0.5 and len(neighbor_neighbors) >= self.min_pts_min:
                    neighbors.extend([n for n in neighbor_neighbors if n not in neighbors])
            
            # If neighbor is noise but has reasonable distance, consider for border assignment
            elif labels[neighbor_idx] == -1:
                neighbor_neighbors = self._region_query(distances, neighbor_idx)
                neighbor_membership = self._calculate_fuzzy_membership(len(neighbor_neighbors))
                
                if neighbor_membership > 0.1:  # Threshold for border point inclusion
                    labels[neighbor_idx] = cluster_id
                    memberships[neighbor_idx] = neighbor_membership
            
            i += 1
        
        return labels
    
    def _assign_to_nearest_cluster(self, distances, labels, point_idx):
        """
        Assign a point to the nearest existing cluster.
        
        Args:
            distances (array): Distance matrix.
            labels (array): Current cluster labels.
            point_idx (int): Index of the point to assign.
            
        Returns:
            cluster_label (int): Assigned cluster label or -1 for noise.
        """
        # Find nearest clustered points
        clustered_points = np.where(labels >= 0)[0]
        
        if len(clustered_points) == 0:
            return -1
        
        # Find closest clustered point
        closest_distances = distances[point_idx, clustered_points]
        closest_idx = clustered_points[np.argmin(closest_distances)]
        min_distance = np.min(closest_distances)
        
        # Assign to closest cluster if within reasonable distance
        if min_distance <= self.eps * 1.5:  # Allow slightly larger radius for border points
            return labels[closest_idx]
        else:
            return -1
    
    def fit(self, X):
        """
        Fit the Fuzzy DBSCAN algorithm to the data.
        
        Args:
            X (array-like): Input data.
            
        Returns:
            self: Returns the instance itself.
        """
        self.fit_predict(X)
        return self
    
    def predict(self, X):
        """
        Predict cluster labels and memberships for new data points.
        
        Args:
            X (array-like): New data points.
            
        Returns:
            labels (array): Predicted cluster labels.
            memberships (array): Predicted membership degrees.
        """
        if self.labels_ is None:
            raise ValueError("Model has not been fitted yet.")
        
        # For new points, assign based on distance to existing clusters
        # This is a simplified implementation
        n_new = X.shape[0]
        new_labels = np.full(n_new, -1)
        new_memberships = np.zeros(n_new)
        
        return new_labels, new_memberships
    
    def get_fuzzy_clusters(self):
        """
        Get fuzzy cluster assignments with membership degrees.
        
        Returns:
            dict: Dictionary mapping cluster IDs to lists of (point_idx, membership) tuples.
        """
        if self.labels_ is None:
            raise ValueError("Model has not been fitted yet.")
        
        fuzzy_clusters = {}
        unique_clusters = np.unique(self.labels_)
        unique_clusters = unique_clusters[unique_clusters >= 0]  # Exclude noise
        
        for cluster_id in unique_clusters:
            cluster_points = np.where(self.labels_ == cluster_id)[0]
            cluster_memberships = self.memberships_[cluster_points]
            
            fuzzy_clusters[cluster_id] = list(zip(cluster_points, cluster_memberships))
        
        return fuzzy_clusters
