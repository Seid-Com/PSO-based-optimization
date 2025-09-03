import numpy as np
from .dbscan import DBSCAN
from .fuzzy_dbscan import FuzzyDBSCAN
from sklearn.metrics import silhouette_score
import warnings

warnings.filterwarnings('ignore')

class PSOOptimizer:
    """
    Particle Swarm Optimization for DBSCAN parameter optimization.
    
    Based on the paper's approach to solve the parameter selection problem
    in DBSCAN clustering using PSO.
    """
    
    def __init__(self, n_particles=20, max_iterations=30, w=0.9, c1=2.0, c2=2.0,
                 eps_bounds=(0.1, 2.0), min_pts_bounds=(2, 20)):
        """
        Initialize PSO optimizer.
        
        Args:
            n_particles (int): Number of particles in the swarm.
            max_iterations (int): Maximum number of iterations.
            w (float): Inertia weight.
            c1 (float): Cognitive parameter.
            c2 (float): Social parameter.
            eps_bounds (tuple): (min, max) bounds for eps parameter.
            min_pts_bounds (tuple): (min, max) bounds for min_pts parameter.
        """
        self.n_particles = n_particles
        self.max_iterations = max_iterations
        self.w = w
        self.c1 = c1
        self.c2 = c2
        self.eps_bounds = eps_bounds
        self.min_pts_bounds = min_pts_bounds
        
        # PSO state variables
        self.particles = None
        self.velocities = None
        self.personal_best_positions = None
        self.personal_best_scores = None
        self.global_best_position = None
        self.global_best_score = None
        self.history = []
    
    def _initialize_particles(self, n_dimensions):
        """
        Initialize particle positions and velocities randomly.
        
        Args:
            n_dimensions (int): Number of dimensions (parameters to optimize).
        """
        self.particles = np.random.random((self.n_particles, n_dimensions))
        self.velocities = np.random.random((self.n_particles, n_dimensions)) * 0.1
        
        # Scale particles to parameter bounds
        if n_dimensions == 2:  # Traditional DBSCAN (eps, min_pts)
            self.particles[:, 0] = (self.particles[:, 0] * 
                                   (self.eps_bounds[1] - self.eps_bounds[0]) + 
                                   self.eps_bounds[0])
            self.particles[:, 1] = (self.particles[:, 1] * 
                                   (self.min_pts_bounds[1] - self.min_pts_bounds[0]) + 
                                   self.min_pts_bounds[0])
        elif n_dimensions == 3:  # Fuzzy DBSCAN (eps, min_pts_min, min_pts_max)
            self.particles[:, 0] = (self.particles[:, 0] * 
                                   (self.eps_bounds[1] - self.eps_bounds[0]) + 
                                   self.eps_bounds[0])
            self.particles[:, 1] = (self.particles[:, 1] * 
                                   (self.min_pts_bounds[1] - self.min_pts_bounds[0]) + 
                                   self.min_pts_bounds[0])
            self.particles[:, 2] = (self.particles[:, 2] * 
                                   (self.min_pts_bounds[1] - self.min_pts_bounds[0]) + 
                                   self.min_pts_bounds[0])
            
            # Ensure min_pts_max > min_pts_min
            for i in range(self.n_particles):
                if self.particles[i, 2] <= self.particles[i, 1]:
                    self.particles[i, 2] = self.particles[i, 1] + 1
        
        # Initialize personal best
        self.personal_best_positions = self.particles.copy()
        self.personal_best_scores = np.full(self.n_particles, -np.inf)
        
        # Initialize global best
        self.global_best_position = None
        self.global_best_score = -np.inf
    
    def _evaluate_particle(self, particle, X, algorithm_type='dbscan'):
        """
        Evaluate a particle's fitness using clustering performance.
        
        Args:
            particle (array): Particle position (parameters).
            X (array): Input data.
            algorithm_type (str): Type of algorithm ('dbscan' or 'fuzzy_dbscan').
            
        Returns:
            fitness (float): Fitness score (higher is better).
        """
        try:
            if algorithm_type == 'dbscan':
                eps, min_pts = particle[0], max(2, int(round(particle[1])))
                
                # Run DBSCAN
                dbscan = DBSCAN(eps=eps, min_pts=min_pts)
                labels = dbscan.fit_predict(X)
                
            elif algorithm_type == 'fuzzy_dbscan':
                eps = particle[0]
                min_pts_min = max(2, int(round(particle[1])))
                min_pts_max = max(min_pts_min + 1, int(round(particle[2])))
                
                # Run Fuzzy DBSCAN
                fuzzy_dbscan = FuzzyDBSCAN(
                    eps=eps, 
                    min_pts_min=min_pts_min, 
                    min_pts_max=min_pts_max
                )
                labels, _ = fuzzy_dbscan.fit_predict(X)
            
            # Calculate fitness based on clustering quality
            fitness = self._calculate_fitness(X, labels)
            
            return fitness
            
        except Exception as e:
            # Return poor fitness for invalid parameters
            return -10.0
    
    def _calculate_fitness(self, X, labels):
        """
        Calculate fitness score based on clustering quality metrics.
        
        Args:
            X (array): Input data.
            labels (array): Cluster labels.
            
        Returns:
            fitness (float): Fitness score.
        """
        # Check if clustering produced valid results
        unique_labels = np.unique(labels)
        n_clusters = len(unique_labels) - (1 if -1 in unique_labels else 0)
        n_noise = np.sum(labels == -1)
        
        # Penalty for no clusters or all noise
        if n_clusters < 2:
            return -5.0
        
        # Penalty for too many clusters (overfitting)
        if n_clusters > len(X) // 2:
            return -3.0
        
        # Penalty for too much noise
        noise_ratio = n_noise / len(X)
        if noise_ratio > 0.5:
            return -2.0 - noise_ratio
        
        try:
            # Calculate silhouette score (primary metric)
            non_noise_mask = labels != -1
            if np.sum(non_noise_mask) < 2:
                return -1.0
            
            silhouette = silhouette_score(X[non_noise_mask], labels[non_noise_mask])
            
            # Additional penalties/bonuses
            cluster_size_penalty = 0
            for cluster_id in unique_labels:
                if cluster_id != -1:
                    cluster_size = np.sum(labels == cluster_id)
                    if cluster_size < 3:  # Very small clusters penalty
                        cluster_size_penalty += 0.1
            
            # Balanced noise penalty (some noise is good, too much is bad)
            noise_penalty = abs(noise_ratio - 0.1) * 0.5  # Optimal noise around 10%
            
            fitness = silhouette - cluster_size_penalty - noise_penalty
            
            return fitness
            
        except Exception:
            return -1.0
    
    def _update_particles(self, iteration):
        """
        Update particle positions and velocities.
        
        Args:
            iteration (int): Current iteration number.
        """
        # Adaptive inertia weight
        w_adaptive = self.w * (self.max_iterations - iteration) / self.max_iterations
        
        for i in range(self.n_particles):
            # Generate random coefficients
            r1, r2 = np.random.random(2)
            
            # Update velocity
            cognitive_component = (self.c1 * r1 * 
                                 (self.personal_best_positions[i] - self.particles[i]))
            social_component = (self.c2 * r2 * 
                              (self.global_best_position - self.particles[i]))
            
            self.velocities[i] = (w_adaptive * self.velocities[i] + 
                                cognitive_component + social_component)
            
            # Update position
            self.particles[i] += self.velocities[i]
            
            # Apply bounds constraints
            self._apply_bounds(i)
    
    def _apply_bounds(self, particle_idx):
        """
        Apply parameter bounds to a particle.
        
        Args:
            particle_idx (int): Index of the particle to constrain.
        """
        particle = self.particles[particle_idx]
        
        # Eps bounds
        particle[0] = np.clip(particle[0], self.eps_bounds[0], self.eps_bounds[1])
        
        # Min_pts bounds
        particle[1] = np.clip(particle[1], self.min_pts_bounds[0], self.min_pts_bounds[1])
        
        # For fuzzy DBSCAN, ensure min_pts_max > min_pts_min
        if len(particle) == 3:
            particle[2] = np.clip(particle[2], self.min_pts_bounds[0], self.min_pts_bounds[1])
            if particle[2] <= particle[1]:
                particle[2] = particle[1] + 1
                # Ensure it doesn't exceed upper bound
                if particle[2] > self.min_pts_bounds[1]:
                    particle[1] = self.min_pts_bounds[1] - 1
                    particle[2] = self.min_pts_bounds[1]
    
    def optimize_dbscan(self, X, progress_callback=None):
        """
        Optimize DBSCAN parameters using PSO.
        
        Args:
            X (array): Input data.
            progress_callback (callable): Optional callback for progress updates.
            
        Returns:
            best_params (dict): Best parameters found.
            best_score (float): Best fitness score achieved.
            history (list): Optimization history.
        """
        # Initialize particles for 2D search space (eps, min_pts)
        self._initialize_particles(2)
        self.history = []
        
        for iteration in range(self.max_iterations):
            # Evaluate all particles
            for i in range(self.n_particles):
                fitness = self._evaluate_particle(self.particles[i], X, 'dbscan')
                
                # Update personal best
                if fitness > self.personal_best_scores[i]:
                    self.personal_best_scores[i] = fitness
                    self.personal_best_positions[i] = self.particles[i].copy()
                
                # Update global best
                if fitness > self.global_best_score:
                    self.global_best_score = fitness
                    self.global_best_position = self.particles[i].copy()
            
            # Record history
            self.history.append({
                'iteration': iteration,
                'best_score': self.global_best_score,
                'mean_score': np.mean(self.personal_best_scores),
                'best_params': {
                    'eps': self.global_best_position[0],
                    'min_pts': int(round(self.global_best_position[1]))
                }
            })
            
            # Progress callback
            if progress_callback:
                progress_callback(iteration, self.global_best_score)
            
            # Update particles
            if iteration < self.max_iterations - 1:
                self._update_particles(iteration)
        
        best_params = {
            'eps': self.global_best_position[0],
            'min_pts': int(round(self.global_best_position[1]))
        }
        
        return best_params, self.global_best_score, self.history
    
    def optimize_fuzzy_dbscan(self, X, progress_callback=None):
        """
        Optimize Fuzzy DBSCAN parameters using PSO.
        
        Args:
            X (array): Input data.
            progress_callback (callable): Optional callback for progress updates.
            
        Returns:
            best_params (dict): Best parameters found.
            best_score (float): Best fitness score achieved.
            history (list): Optimization history.
        """
        # Initialize particles for 3D search space (eps, min_pts_min, min_pts_max)
        self._initialize_particles(3)
        self.history = []
        
        for iteration in range(self.max_iterations):
            # Evaluate all particles
            for i in range(self.n_particles):
                fitness = self._evaluate_particle(self.particles[i], X, 'fuzzy_dbscan')
                
                # Update personal best
                if fitness > self.personal_best_scores[i]:
                    self.personal_best_scores[i] = fitness
                    self.personal_best_positions[i] = self.particles[i].copy()
                
                # Update global best
                if fitness > self.global_best_score:
                    self.global_best_score = fitness
                    self.global_best_position = self.particles[i].copy()
            
            # Record history
            self.history.append({
                'iteration': iteration,
                'best_score': self.global_best_score,
                'mean_score': np.mean(self.personal_best_scores),
                'best_params': {
                    'eps': self.global_best_position[0],
                    'min_pts_min': int(round(self.global_best_position[1])),
                    'min_pts_max': int(round(self.global_best_position[2]))
                }
            })
            
            # Progress callback
            if progress_callback:
                progress_callback(iteration, self.global_best_score)
            
            # Update particles
            if iteration < self.max_iterations - 1:
                self._update_particles(iteration)
        
        best_params = {
            'eps': self.global_best_position[0],
            'min_pts_min': int(round(self.global_best_position[1])),
            'min_pts_max': int(round(self.global_best_position[2]))
        }
        
        return best_params, self.global_best_score, self.history
