import numpy as np

class KMeansFromScratch:
    """
    K-means clustering with support for random and k-means++ initialization.
    """
    def __init__(self, n_clusters=3, init='k-means++', max_iter=300, tol=1e-4, random_state=None):
        self.n_clusters = n_clusters
        self.init = init
        self.max_iter = max_iter
        self.tol = tol
        self.random_state = random_state
        
        self.centroids = None
        self.labels_ = None
        self.inertia_ = None
        self.n_iter_ = 0

    def _init_centroids(self, X):
        rng = np.random.RandomState(self.random_state)
        n_samples = X.shape[0]

        if self.init == 'random':
            # Standard Forgy initialization (uniform random sampling)
            idx = rng.choice(n_samples, size=self.n_clusters, replace=False)
            return X[idx].astype(float)

        elif self.init == 'k-means++':
            # First center is chosen uniformly at random
            centroids = [X[rng.choice(n_samples)]]
            
            # Select remaining centers via D^2 sampling
            for _ in range(1, self.n_clusters):
                sq_dists = np.min([np.sum((X - c) ** 2, axis=1) for c in centroids], axis=0)
                probs = sq_dists / np.sum(sq_dists)
                next_idx = rng.choice(n_samples, p=probs)
                centroids.append(X[next_idx])
                
            return np.array(centroids, dtype=float)
        else:
            raise ValueError(f"Unknown init method: {self.init}")

    def fit(self, X):
        self.centroids = self._init_centroids(X)

        for it in range(self.max_iter):
            # Compute distances and assign clusters
            dists = np.array([np.sum((X - c) ** 2, axis=1) for c in self.centroids])
            new_labels = np.argmin(dists, axis=0)

            # Update centroids based on new assignments
            new_centroids = np.zeros_like(self.centroids)
            for k in range(self.n_clusters):
                pts = X[new_labels == k]
                if len(pts) > 0:
                    new_centroids[k] = pts.mean(axis=0)
                else:
                    # Keep previous centroid if no points are assigned to it
                    new_centroids[k] = self.centroids[k]

            # Check for convergence
            shift = np.sum((self.centroids - new_centroids) ** 2)
            self.centroids = new_centroids
            
            if shift < self.tol:
                self.n_iter_ = it + 1
                break
        else:
            self.n_iter_ = self.max_iter

        self.labels_ = new_labels
        
        # Calculate final inertia
        min_sq_dists = np.min([np.sum((X - c) ** 2, axis=1) for c in self.centroids], axis=0)
        self.inertia_ = np.sum(min_sq_dists)
        
        return self