import os
import numpy as np
import matplotlib.pyplot as plt
from sklearn.datasets import make_blobs, load_breast_cancer, load_digits
from sklearn.preprocessing import StandardScaler
from kmeans import KMeansFromScratch

os.makedirs('figures', exist_ok=True)

# ###### Experiment 1: Synthetic Dataset (Gaussian Blobs) ###
print("Running Experiment 1: Synthetic Dataset...")
X_syn, y_syn = make_blobs(n_samples=600, centers=4, n_features=2, cluster_std=0.8, random_state=42)

n_trials = 50
syn_rand_inertia = []
syn_pp_inertia = []

for seed in range(n_trials):
    km_r = KMeansFromScratch(n_clusters=4, init='random', random_state=seed).fit(X_syn)
    km_pp = KMeansFromScratch(n_clusters=4, init='k-means++', random_state=seed).fit(X_syn)
    syn_rand_inertia.append(km_r.inertia_)
    syn_pp_inertia.append(km_pp.inertia_)

# Figure 1: Synthetic data inertia boxplot
fig, ax = plt.subplots(figsize=(6, 4.5))
ax.boxplot([syn_rand_inertia, syn_pp_inertia], patch_artist=True)
ax.set_xticks([1, 2])
ax.set_xticklabels(['Random Init', 'k-means++ Init'])
ax.set_ylabel('Inertia (Sum of Squared Errors)')
ax.set_title('Synthetic Data: Inertia over 50 Trials')
ax.grid(axis='y', linestyle='--', alpha=0.7)
plt.savefig('figures/synthetic_boxplot.png', dpi=300, bbox_inches='tight')
plt.close(fig)

# Figure 2: 2D clustering visual comparison (seed=12 isolates a bad local minimum for Random init)
km_bad = KMeansFromScratch(n_clusters=4, init='random', random_state=12).fit(X_syn)
km_good = KMeansFromScratch(n_clusters=4, init='k-means++', random_state=12).fit(X_syn)

fig, axes = plt.subplots(1, 2, figsize=(12, 5))
axes[0].scatter(X_syn[:, 0], X_syn[:, 1], c=km_bad.labels_, cmap='viridis', alpha=0.6, s=25)
axes[0].scatter(km_bad.centroids[:, 0], km_bad.centroids[:, 1], c='red', marker='X', s=150, edgecolor='black', label='Centroids')
axes[0].set_title(f'Random Init (Inertia: {km_bad.inertia_:.1f})')
axes[0].legend()

axes[1].scatter(X_syn[:, 0], X_syn[:, 1], c=km_good.labels_, cmap='viridis', alpha=0.6, s=25)
axes[1].scatter(km_good.centroids[:, 0], km_good.centroids[:, 1], c='red', marker='X', s=150, edgecolor='black', label='Centroids')
axes[1].set_title(f'k-means++ Init (Inertia: {km_good.inertia_:.1f})')
axes[1].legend()

plt.savefig('figures/clustering_visual_comparison.png', dpi=300, bbox_inches='tight')
plt.close(fig)

# #### Experiment 2: Real-World Dataset (Breast Cancer Diagnostic) ########
print("Running Experiment 2: Breast Cancer Diagnostic Dataset...")
cancer = load_breast_cancer()
X_cancer = StandardScaler().fit_transform(cancer.data)

cancer_rand_inertia = []
cancer_pp_inertia = []

for seed in range(n_trials):
    km_r = KMeansFromScratch(n_clusters=2, init='random', random_state=seed).fit(X_cancer)
    km_pp = KMeansFromScratch(n_clusters=2, init='k-means++', random_state=seed).fit(X_cancer)
    cancer_rand_inertia.append(km_r.inertia_)
    cancer_pp_inertia.append(km_pp.inertia_)

# Figure 3: Breast cancer dataset inertia boxplot
fig, ax = plt.subplots(figsize=(6, 4.5))
ax.boxplot([cancer_rand_inertia, cancer_pp_inertia], patch_artist=True)
ax.set_xticks([1, 2])
ax.set_xticklabels(['Random Init', 'k-means++ Init'])
ax.set_ylabel('Inertia (Sum of Squared Errors)')
ax.set_title('Breast Cancer Diagnostic: Inertia over 50 Trials')
ax.grid(axis='y', linestyle='--', alpha=0.7)
plt.savefig('figures/cancer_boxplot.png', dpi=300, bbox_inches='tight')
plt.close(fig)

# ----------------- Experiment 3 (Extension): High-Dimensional Digits (64D, k=10) -----------------
print("Running Experiment 3 (Extension): High-Dimensional Multiclass (Digits)...")
digits_data, _ = load_digits(return_X_y=True)
X_digits = StandardScaler().fit_transform(digits_data)

digits_rand_inertia = []
digits_pp_inertia = []

for seed in range(n_trials):
    km_r = KMeansFromScratch(n_clusters=10, init='random', random_state=seed).fit(X_digits)
    km_pp = KMeansFromScratch(n_clusters=10, init='k-means++', random_state=seed).fit(X_digits)
    digits_rand_inertia.append(km_r.inertia_)
    digits_pp_inertia.append(km_pp.inertia_)

# Figure 4: Digits dataset inertia boxplot
fig, ax = plt.subplots(figsize=(6, 4.5))
ax.boxplot([digits_rand_inertia, digits_pp_inertia], patch_artist=True)
ax.set_xticks([1, 2])
ax.set_xticklabels(['Random Init', 'k-means++ Init'])
ax.set_ylabel('Inertia (Sum of Squared Errors)')
ax.set_title('High-Dimensional Digits (k=10): Inertia over 50 Trials')
ax.grid(axis='y', linestyle='--', alpha=0.7)
plt.savefig('figures/digits_boxplot.png', dpi=300, bbox_inches='tight')
plt.close(fig)

print("\n=== Plots successfully generated and saved to 'figures/' ===")