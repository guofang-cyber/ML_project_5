import numpy as np

class KMeansFromScratch:
    """
    Assignment 5: k-means and k-means++ implemented from scratch.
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
        n_samples, _ = X.shape

        if self.init == 'random':
            # Uniform random choice without replacement (standard Forgy method)
            idx = rng.choice(n_samples, size=self.n_clusters, replace=False)
            return X[idx].astype(float)

        elif self.init == 'k-means++':
            # k-means++: sequential D^2-sampling
            centroids = [X[rng.choice(n_samples)]]
            for _ in range(1, self.n_clusters):
                # Min squared distance to the closest center picked so far: D(x)^2
                sq_dists = np.min([np.sum((X - c) ** 2, axis=1) for c in centroids], axis=0)
                # Sample next center proportionally to D(x)^2
                probs = sq_dists / np.sum(sq_dists)
                next_idx = rng.choice(n_samples, p=probs)
                centroids.append(X[next_idx])
            return np.array(centroids, dtype=float)
        else:
            raise ValueError(f"Unsupported init method: {self.init}")

    def fit(self, X):
        self.centroids = self._init_centroids(X)

        for it in range(self.max_iter):
            # Assignment step: compute squared Euclidean distances to each center
            dists = np.array([np.sum((X - c) ** 2, axis=1) for c in self.centroids]) # shape: (k, n_samples)
            new_labels = np.argmin(dists, axis=0)

            # Update step: recompute cluster means
            new_centroids = np.zeros_like(self.centroids)
            for k in range(self.n_clusters):
                pts = X[new_labels == k]
                if len(pts) > 0:
                    new_centroids[k] = pts.mean(axis=0)
                else:
                    new_centroids[k] = self.centroids[k] # keep previous center if cluster is empty

            # Check convergence via squared displacement threshold
            shift = np.sum((self.centroids - new_centroids) ** 2)
            self.centroids = new_centroids
            if shift < self.tol:
                self.n_iter_ = it + 1
                break
        else:
            self.n_iter_ = self.max_iter

        self.labels_ = new_labels
        # Compute final within-cluster sum of squared errors (inertia / SSE)
        min_sq_dists = np.min([np.sum((X - c) ** 2, axis=1) for c in self.centroids], axis=0)
        self.inertia_ = np.sum(min_sq_dists)
        return self