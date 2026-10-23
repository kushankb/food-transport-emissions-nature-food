"""
Step 3 (spec Section 3): run and compare multiple clustering algorithms
across a range of k, without assuming the number of clusters in advance.

Algorithms: hierarchical agglomerative (Ward), K-means, Gaussian mixture
model -- each evaluated for k=3..8 -- plus HDBSCAN once as a robustness
check / to flag countries that don't fit neatly into any archetype (it
picks its own number of clusters and explicitly labels noise points).

Diagnostics per (algorithm, k): silhouette score, Calinski-Harabasz index,
Davies-Bouldin index, cluster sizes. Fixed random_state=42 everywhere
stochastic (K-means init, GMM init).

Preprocessing per spec Section 2.3: log1p-transform the skewed variables
flagged in Step 2, then z-score standardize (StandardScaler) -- NOT
RobustScaler, per the spec's explicit instruction (differs from the
earlier exploratory session, which used RobustScaler; log-transforming the
skewed variables first is what's meant to tame the outlier sensitivity
z-scoring alone wouldn't handle).
"""
import os

import numpy as np
import pandas as pd
from sklearn.cluster import KMeans, HDBSCAN
from sklearn.mixture import GaussianMixture
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import silhouette_score, calinski_harabasz_score, davies_bouldin_score
from scipy.cluster.hierarchy import linkage, fcluster

OUT_DIR = os.path.dirname(os.path.abspath(__file__))
RANDOM_STATE = 42
K_RANGE = range(3, 9)

with open(f'{OUT_DIR}/step2_final_clustering_vars.txt') as f:
    CLUSTER_VARS = [l.strip() for l in f if l.strip()]
with open(f'{OUT_DIR}/step2_log_transform_vars.txt') as f:
    LOG_VARS = [l.strip() for l in f if l.strip()]
LOG_VARS_IN_FINAL = [v for v in LOG_VARS if v in CLUSTER_VARS]


def build_scaled_matrix():
    df = pd.read_csv(f'{OUT_DIR}/country_indicators_complete_cases.csv').set_index('iso3')
    X_raw = df[CLUSTER_VARS].copy()
    for c in LOG_VARS_IN_FINAL:
        X_raw[c] = np.log1p(X_raw[c])
    scaler = StandardScaler()
    X = pd.DataFrame(scaler.fit_transform(X_raw), index=X_raw.index, columns=X_raw.columns)
    return df, X_raw, X


def evaluate(X: pd.DataFrame, labels: np.ndarray) -> dict:
    # metrics undefined with < 2 clusters or if any cluster has 1 member
    # for silhouette; HDBSCAN noise points (-1) excluded from metric calc
    mask = labels != -1
    n_clusters = len(set(labels[mask]))
    if n_clusters < 2:
        return {'silhouette': np.nan, 'calinski_harabasz': np.nan, 'davies_bouldin': np.nan}
    Xm, lm = X.values[mask], labels[mask]
    return {
        'silhouette': silhouette_score(Xm, lm),
        'calinski_harabasz': calinski_harabasz_score(Xm, lm),
        'davies_bouldin': davies_bouldin_score(Xm, lm),
    }


def run_all(X: pd.DataFrame):
    results = []
    label_store = {}

    # hierarchical (Ward) -- computed once, cut at each k
    Z = linkage(X.values, method='ward')
    for k in K_RANGE:
        labels = fcluster(Z, k, criterion='maxclust')
        sizes = pd.Series(labels).value_counts().sort_index().tolist()
        metrics = evaluate(X, labels)
        results.append({'algorithm': 'hierarchical_ward', 'k': k, 'sizes': sizes, **metrics})
        label_store[('hierarchical_ward', k)] = labels

    # K-means
    for k in K_RANGE:
        km = KMeans(n_clusters=k, n_init=10, random_state=RANDOM_STATE).fit(X.values)
        sizes = pd.Series(km.labels_).value_counts().sort_index().tolist()
        metrics = evaluate(X, km.labels_)
        results.append({'algorithm': 'kmeans', 'k': k, 'sizes': sizes, **metrics})
        label_store[('kmeans', k)] = km.labels_

    # Gaussian mixture model
    for k in K_RANGE:
        gmm = GaussianMixture(n_components=k, random_state=RANDOM_STATE, n_init=5).fit(X.values)
        labels = gmm.predict(X.values)
        sizes = pd.Series(labels).value_counts().sort_index().tolist()
        metrics = evaluate(X, labels)
        results.append({
            'algorithm': 'gmm', 'k': k, 'sizes': sizes,
            'bic': gmm.bic(X.values), 'aic': gmm.aic(X.values), **metrics,
        })
        label_store[('gmm', k)] = labels

    # HDBSCAN -- robustness/outlier check, chooses its own k
    for min_cluster_size in [5, 8, 10]:
        hdb = HDBSCAN(min_cluster_size=min_cluster_size).fit(X.values)
        labels = hdb.labels_
        n_clusters = len(set(labels)) - (1 if -1 in labels else 0)
        n_noise = (labels == -1).sum()
        sizes = pd.Series(labels[labels != -1]).value_counts().sort_index().tolist()
        metrics = evaluate(X, labels)
        results.append({
            'algorithm': f'hdbscan_mcs{min_cluster_size}', 'k': n_clusters, 'sizes': sizes,
            'n_noise': n_noise, **metrics,
        })
        label_store[(f'hdbscan_mcs{min_cluster_size}', n_clusters)] = labels

    return pd.DataFrame(results), label_store


if __name__ == '__main__':
    df, X_raw, X = build_scaled_matrix()
    print(f'{len(X)} countries, {len(CLUSTER_VARS)} clustering variables')
    print(f'Log-transformed: {LOG_VARS_IN_FINAL}')
    print(f'Z-score standardized (StandardScaler) all {len(CLUSTER_VARS)} variables\n')

    results, label_store = run_all(X)
    pd.set_option('display.width', 200)
    pd.set_option('display.max_rows', 200)

    print('=== Diagnostics by algorithm x k ===')
    display_cols = [c for c in ['algorithm', 'k', 'silhouette', 'calinski_harabasz',
                                 'davies_bouldin', 'n_noise', 'sizes'] if c in results.columns]
    print(results[display_cols].round(3).to_string(index=False))

    print('\n=== Best silhouette per algorithm ===')
    for algo in results['algorithm'].unique():
        sub = results[results['algorithm'] == algo].dropna(subset=['silhouette'])
        if sub.empty:
            continue
        best = sub.loc[sub['silhouette'].idxmax()]
        print(f'  {algo}: k={best["k"]}, silhouette={best["silhouette"]:.3f}, sizes={best["sizes"]}')

    X.to_csv(f'{OUT_DIR}/step3_scaled_matrix.csv')
    X_raw.to_csv(f'{OUT_DIR}/step3_raw_matrix_prelog.csv')
    results.to_csv(f'{OUT_DIR}/step3_clustering_comparison.csv', index=False)

    # save every (algorithm, k) label assignment for later stability/selection use
    label_df = pd.DataFrame(index=X.index)
    for (algo, k), labels in label_store.items():
        label_df[f'{algo}_k{k}'] = labels
    label_df.to_csv(f'{OUT_DIR}/step3_all_labels.csv')

    print(f'\nWrote step3_scaled_matrix.csv, step3_raw_matrix_prelog.csv, '
          f'step3_clustering_comparison.csv, step3_all_labels.csv')
