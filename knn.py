
import numpy as np
from collections import Counter

# -----------------------------
# KNN Algorithm Implementation
# -----------------------------
class KNN:
    def __init__(self, k=3):
        self.k = k
    
    def fit(self, X_train, y_train):
        self.X_train = X_train
        self.y_train = y_train
    
    def predict(self, X_test):
        predictions = [self._predict(x) for x in X_test]
        return np.array(predictions)
    
    def _predict(self, x):
        # Compute distances between x and all training points
        distances = [np.linalg.norm(x - x_train) for x_train in self.X_train]
        
        # Get indices of k nearest neighbors
        k_indices = np.argsort(distances)[:self.k]
        
        # Get labels of k nearest neighbors
        k_nearest_labels = [self.y_train[i] for i in k_indices]
        
        # Majority vote
        most_common = Counter(k_nearest_labels).most_common(1)
        return most_common[0][0]

# -----------------------------
# Example Usage
# -----------------------------
if __name__ == "__main__":
    # Example dataset (2D points)
    X_train = np.array([
        [1, 2], [2, 3], [3, 3],   # Class 0
        [6, 5], [7, 7], [8, 6]    # Class 1
    ])
    y_train = np.array([0, 0, 0, 1, 1, 1])  # Labels
    
    # New points to classify
    X_test = np.array([
        [2, 2],   # closer to class 0
        [7, 6]    # closer to class 1
    ])
    
    # Initialize and train KNN
    knn = KNN(k=3)
    knn.fit(X_train, y_train)
    
    # Predict
    predictions = knn.predict(X_test)
    print("Predictions:", predictions)
