import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler
import warnings

warnings.filterwarnings('ignore')

class DataProcessor:
    """
    Data preprocessing utilities for clustering algorithms.
    
    Implements Z-score normalization as described in the paper and other
    data preprocessing techniques.
    """
    
    def __init__(self):
        """Initialize the data processor."""
        self.scaler = None
        self.original_columns = None
        self.is_fitted = False
    
    def z_score_normalize(self, data):
        """
        Apply Z-score normalization to the data.
        
        This implements the Z-score normalization described in the paper:
        Z = (X - μ) / σ
        
        Where:
        - X: Original data
        - μ: Mean of the data
        - σ: Standard deviation of the data
        
        Args:
            data (DataFrame or array): Input data to normalize.
            
        Returns:
            normalized_data (DataFrame): Z-score normalized data.
        """
        if isinstance(data, pd.DataFrame):
            # Store original column names
            self.original_columns = data.columns.tolist()
            
            # Create a copy to avoid modifying original data
            normalized_data = data.copy()
            
            # Apply Z-score normalization to each column
            for column in data.columns:
                if data[column].dtype in ['int64', 'float64']:
                    # Calculate mean and standard deviation
                    mean_val = data[column].mean()
                    std_val = data[column].std()
                    
                    # Avoid division by zero
                    if std_val != 0:
                        normalized_data[column] = (data[column] - mean_val) / std_val
                    else:
                        # If standard deviation is 0, all values are the same
                        normalized_data[column] = 0.0
            
            self.is_fitted = True
            return normalized_data
            
        elif isinstance(data, np.ndarray):
            # For numpy arrays
            normalized_data = np.zeros_like(data, dtype=float)
            
            for i in range(data.shape[1]):
                column_data = data[:, i]
                mean_val = np.mean(column_data)
                std_val = np.std(column_data)
                
                if std_val != 0:
                    normalized_data[:, i] = (column_data - mean_val) / std_val
                else:
                    normalized_data[:, i] = 0.0
            
            # Convert back to DataFrame if possible
            if self.original_columns and len(self.original_columns) == data.shape[1]:
                normalized_data = pd.DataFrame(
                    normalized_data, 
                    columns=self.original_columns
                )
            
            self.is_fitted = True
            return normalized_data
        
        else:
            raise ValueError("Data must be a pandas DataFrame or numpy array")
    
    def standard_normalize(self, data):
        """
        Apply standard normalization using sklearn's StandardScaler.
        
        Args:
            data (DataFrame or array): Input data to normalize.
            
        Returns:
            normalized_data (DataFrame): Standardized data.
        """
        if isinstance(data, pd.DataFrame):
            self.original_columns = data.columns.tolist()
            self.scaler = StandardScaler()
            
            # Fit and transform the data
            normalized_array = self.scaler.fit_transform(data)
            
            # Convert back to DataFrame
            normalized_data = pd.DataFrame(
                normalized_array,
                columns=data.columns,
                index=data.index
            )
            
            self.is_fitted = True
            return normalized_data
            
        elif isinstance(data, np.ndarray):
            self.scaler = StandardScaler()
            normalized_array = self.scaler.fit_transform(data)
            
            if self.original_columns and len(self.original_columns) == data.shape[1]:
                normalized_data = pd.DataFrame(
                    normalized_array,
                    columns=self.original_columns
                )
                return normalized_data
            
            self.is_fitted = True
            return normalized_array
        
        else:
            raise ValueError("Data must be a pandas DataFrame or numpy array")
    
    def min_max_normalize(self, data, feature_range=(0, 1)):
        """
        Apply Min-Max normalization to scale data to a specific range.
        
        Args:
            data (DataFrame or array): Input data to normalize.
            feature_range (tuple): Target range for normalization.
            
        Returns:
            normalized_data (DataFrame): Min-Max normalized data.
        """
        if isinstance(data, pd.DataFrame):
            self.original_columns = data.columns.tolist()
            normalized_data = data.copy()
            
            for column in data.columns:
                if data[column].dtype in ['int64', 'float64']:
                    min_val = data[column].min()
                    max_val = data[column].max()
                    
                    # Avoid division by zero
                    if max_val != min_val:
                        # Apply Min-Max normalization
                        normalized_data[column] = (
                            (data[column] - min_val) / (max_val - min_val) *
                            (feature_range[1] - feature_range[0]) + feature_range[0]
                        )
                    else:
                        # If all values are the same, set to middle of range
                        normalized_data[column] = (feature_range[0] + feature_range[1]) / 2
            
            self.is_fitted = True
            return normalized_data
            
        elif isinstance(data, np.ndarray):
            normalized_data = np.zeros_like(data, dtype=float)
            
            for i in range(data.shape[1]):
                column_data = data[:, i]
                min_val = np.min(column_data)
                max_val = np.max(column_data)
                
                if max_val != min_val:
                    normalized_data[:, i] = (
                        (column_data - min_val) / (max_val - min_val) *
                        (feature_range[1] - feature_range[0]) + feature_range[0]
                    )
                else:
                    normalized_data[:, i] = (feature_range[0] + feature_range[1]) / 2
            
            if self.original_columns and len(self.original_columns) == data.shape[1]:
                normalized_data = pd.DataFrame(
                    normalized_data,
                    columns=self.original_columns
                )
            
            self.is_fitted = True
            return normalized_data
        
        else:
            raise ValueError("Data must be a pandas DataFrame or numpy array")
    
    def handle_missing_values(self, data, strategy='mean'):
        """
        Handle missing values in the dataset.
        
        Args:
            data (DataFrame): Input data with potential missing values.
            strategy (str): Strategy for handling missing values 
                          ('mean', 'median', 'mode', 'drop').
            
        Returns:
            processed_data (DataFrame): Data with missing values handled.
        """
        if not isinstance(data, pd.DataFrame):
            raise ValueError("Data must be a pandas DataFrame for missing value handling")
        
        processed_data = data.copy()
        
        if strategy == 'drop':
            # Remove rows with any missing values
            processed_data = processed_data.dropna()
            
        elif strategy == 'mean':
            # Fill missing values with mean for numeric columns
            for column in processed_data.columns:
                if processed_data[column].dtype in ['int64', 'float64']:
                    mean_val = processed_data[column].mean()
                    processed_data[column] = processed_data[column].fillna(mean_val)
                    
        elif strategy == 'median':
            # Fill missing values with median for numeric columns
            for column in processed_data.columns:
                if processed_data[column].dtype in ['int64', 'float64']:
                    median_val = processed_data[column].median()
                    processed_data[column] = processed_data[column].fillna(median_val)
                    
        elif strategy == 'mode':
            # Fill missing values with mode for all columns
            for column in processed_data.columns:
                mode_val = processed_data[column].mode()
                if len(mode_val) > 0:
                    processed_data[column] = processed_data[column].fillna(mode_val[0])
        
        else:
            raise ValueError("Strategy must be one of: 'mean', 'median', 'mode', 'drop'")
        
        return processed_data
    
    def remove_outliers(self, data, method='iqr', threshold=1.5):
        """
        Remove outliers from the dataset.
        
        Args:
            data (DataFrame): Input data.
            method (str): Outlier detection method ('iqr', 'zscore').
            threshold (float): Threshold for outlier detection.
            
        Returns:
            clean_data (DataFrame): Data with outliers removed.
        """
        if not isinstance(data, pd.DataFrame):
            raise ValueError("Data must be a pandas DataFrame")
        
        clean_data = data.copy()
        outlier_mask = pd.Series([False] * len(data), index=data.index)
        
        for column in data.columns:
            if data[column].dtype in ['int64', 'float64']:
                
                if method == 'iqr':
                    # Interquartile Range method
                    Q1 = data[column].quantile(0.25)
                    Q3 = data[column].quantile(0.75)
                    IQR = Q3 - Q1
                    
                    lower_bound = Q1 - threshold * IQR
                    upper_bound = Q3 + threshold * IQR
                    
                    column_outliers = (data[column] < lower_bound) | (data[column] > upper_bound)
                    outlier_mask = outlier_mask | column_outliers
                    
                elif method == 'zscore':
                    # Z-score method
                    z_scores = np.abs((data[column] - data[column].mean()) / data[column].std())
                    column_outliers = z_scores > threshold
                    outlier_mask = outlier_mask | column_outliers
        
        # Remove outliers
        clean_data = clean_data[~outlier_mask]
        
        return clean_data
    
    def get_data_summary(self, data):
        """
        Get a comprehensive summary of the dataset.
        
        Args:
            data (DataFrame): Input data.
            
        Returns:
            summary (dict): Data summary statistics.
        """
        if not isinstance(data, pd.DataFrame):
            raise ValueError("Data must be a pandas DataFrame")
        
        summary = {
            'shape': data.shape,
            'columns': data.columns.tolist(),
            'dtypes': data.dtypes.to_dict(),
            'missing_values': data.isnull().sum().to_dict(),
            'numeric_columns': data.select_dtypes(include=[np.number]).columns.tolist(),
            'categorical_columns': data.select_dtypes(include=['object']).columns.tolist(),
            'memory_usage': data.memory_usage(deep=True).sum(),
            'statistics': data.describe().to_dict() if len(data.select_dtypes(include=[np.number]).columns) > 0 else {}
        }
        
        return summary
