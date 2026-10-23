"""
Step 4 (spec Section 4): cluster stability under bootstrap resampling,
combined with sensitivity to variable-set choice -- directly answers "how
many clusters are recommended when we bootstrap with cross variable set."

Method (standard bootstrap cluster-validation approach, e.g. Hennig 2007 /
Fang & Wang 2012):
  1. Fit a reference clustering on the FULL sample at each k -> reference_labels.
  2. For b in 1..B: draw a bootstrap sample (with replacement, same size N),
     fit the SAME algorithm+preprocessing on it, then compare the
     bootstrap-fitted labels to the reference labels (restricted to the
     unique countries present in that bootstrap draw) via Adjusted Rand
     Index (ARI is permutation-invariant, so no manual label-alignment is
     needed for the whole-partition stability score).
  3. For PER-COUNTRY stability (spec: "report the proportion of countries
     whose cluster assignment remains stable" / "identify countries with
     consistently unstable cluster assignments"), each replicate's bootstrap
     labels ARE explicitly remapped to the reference label-space via the
     Hungarian algorithm on the contingency table (maximizing overlap),
     then each country's remapped bootstrap label is compared to its own
     reference label.

Repeated across a base variable set AND 8 reasonable alternative variable
sets (leave-one-out x5, plus 3 alternative-specification swaps already
identified in Step 2) -- per spec's "sensitivity to variable selection"
requirement -- to see whether the recommended k is consistent across
variable-set choices, not just across bootstrap draws of one fixed set.

Algorithm: hierarchical Ward (established as the most interpretable/best-
separated of the 3 k-selecting algorithms in Step 3). Fixed random seed for
the bootstrap draws.
"""
import os

import numpy as np
import pandas as pd
from scipy.cluster.hierarchy import linkage, fcluster
from scipy.optimize import linear_sum_assignment
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import adjusted_rand_score

OUT_DIR = os.path.dirname(os.path.abspath(__file__))
RANDOM_STATE = 42
N_BOOTSTRAP = 200
K_RANGE = range(3, 9)

with open(f'{OUT_DIR}/step2_final_clustering_vars.txt') as f:
    BASE_VARS = [l.strip() for l in f if l.strip()]
with open(f'{OUT_DIR}/step2_log_transform_vars.txt') as f:
    LOG_VARS = [l.strip() for l in f if l.strip()]

VARIANTS = {'base_5var': list(BASE_VARS)}
for v in BASE_VARS:
    VARIANTS[f'LOO_drop_{v}'] = [c for c in BASE_VARS if c != v]
VARIANTS['swap_import_dependence_emissions_weighted'] = (
    [c if c != 'import_dependence_mass_pct' else 'import_dependence_emissions_weighted_pct' for c in BASE_VARS])
VARIANTS['add_maritime_share'] = list(BASE_VARS) + ['maritime_share_emissions']
VARIANTS['add_distance_intensity'] = list(BASE_VARS) + ['distance_intensity_tkm_per_t']

ALL_LOG_CANDIDATES = set(LOG_VARS) | {'maritime_share_emissions'}  # maritime not flagged skewed in step2, harmless either way


def scaled_matrix(df: pd.DataFrame, cols: list) -> pd.DataFrame:
    X_raw = df[cols].copy()
    for c in cols:
        if c in ALL_LOG_CANDIDATES:
            X_raw[c] = np.log1p(X_raw[c])
    return pd.DataFrame(StandardScaler().fit_transform(X_raw), index=X_raw.index, columns=cols)


def fit_ward(X: pd.DataFrame, k: int) -> np.ndarray:
    Z = linkage(X.values, method='ward')
    return fcluster(Z, k, criterion='maxclust')


def bootstrap_stability(X: pd.DataFrame, k: int, rng: np.random.Generator):
    countries = X.index.to_numpy()
    n = len(countries)
    reference_labels = pd.Series(fit_ward(X, k), index=countries)

    ari_scores = []
    match_count = pd.Series(0, index=countries)
    total_count = pd.Series(0, index=countries)

    for _ in range(N_BOOTSTRAP):
        boot_idx = rng.integers(0, n, size=n)
        boot_countries_all = countries[boot_idx]
        X_boot = X.iloc[boot_idx]
        boot_labels_all = fit_ward(X_boot, k)

        # first occurrence per unique country in this draw
        boot_df = pd.DataFrame({'country': boot_countries_all, 'label': boot_labels_all})
        boot_first = boot_df.groupby('country', as_index=True)['label'].first()

        ref_sub = reference_labels.loc[boot_first.index]
        ari_scores.append(adjusted_rand_score(ref_sub.values, boot_first.values))

        # Hungarian-align bootstrap labels to reference label-space for per-country tracking
        ref_cats = sorted(ref_sub.unique())
        boot_cats = sorted(boot_first.unique())
        contingency = pd.crosstab(ref_sub, boot_first).reindex(index=ref_cats, columns=boot_cats, fill_value=0)
        row_ind, col_ind = linear_sum_assignment(-contingency.values)
        remap = {boot_cats[c]: ref_cats[r] for r, c in zip(row_ind, col_ind)}
        remapped = boot_first.map(remap)

        matched = (remapped == ref_sub)
        match_count.loc[boot_first.index] += matched.astype(int).values
        total_count.loc[boot_first.index] += 1

    per_country_stability = (match_count / total_count).rename('stability')
    return np.mean(ari_scores), np.std(ari_scores), per_country_stability, reference_labels


if __name__ == '__main__':
    df = pd.read_csv(f'{OUT_DIR}/country_indicators_complete_cases.csv').set_index('iso3')
    rng = np.random.default_rng(RANDOM_STATE)

    summary_rows = []
    per_country_base = {}
    reference_base = {}

    for variant_name, cols in VARIANTS.items():
        missing = [c for c in cols if c not in df.columns]
        if missing:
            print(f'SKIP {variant_name}: missing columns {missing}')
            continue
        df_v = df.dropna(subset=cols)
        X = scaled_matrix(df_v, cols)
        for k in K_RANGE:
            mean_ari, std_ari, per_country, ref_labels = bootstrap_stability(X, k, rng)
            summary_rows.append({
                'variant': variant_name, 'n_vars': len(cols), 'k': k,
                'mean_ari': mean_ari, 'std_ari': std_ari, 'n_countries': len(X),
            })
            if variant_name == 'base_5var':
                per_country_base[k] = per_country
                reference_base[k] = ref_labels
        print(f'done: {variant_name} ({len(cols)} vars, n={len(X)})')

    summary = pd.DataFrame(summary_rows)
    summary.to_csv(f'{OUT_DIR}/step4_bootstrap_stability_summary.csv', index=False)

    pd.set_option('display.width', 200)
    pd.set_option('display.max_rows', 300)
    print('\n=== Full stability table (mean ARI over 200 bootstrap replicates) ===')
    piv = summary.pivot(index='variant', columns='k', values='mean_ari')
    print(piv.round(3))

    print('\n=== Aggregated across ALL variable-set variants, per k ===')
    agg = summary.groupby('k')['mean_ari'].agg(['mean', 'min', 'std']).round(3)
    print(agg)
    best_k_mean = agg['mean'].idxmax()
    best_k_min = agg['min'].idxmax()
    print(f'\nBest k by MEAN stability across variable sets: k={best_k_mean} (mean ARI={agg.loc[best_k_mean, "mean"]:.3f})')
    print(f'Best k by WORST-CASE (min) stability across variable sets: k={best_k_min} (min ARI={agg.loc[best_k_min, "min"]:.3f})')

    print('\n=== base_5var only, stability by k ===')
    base_only = summary[summary['variant'] == 'base_5var'].set_index('k')[['mean_ari', 'std_ari']]
    print(base_only.round(3))

    # per-country stability + reference labels, for the aggregate-best k, base variable set
    chosen_k = int(best_k_mean)
    per_country_base[chosen_k].to_csv(f'{OUT_DIR}/step4_per_country_stability_k{chosen_k}.csv')
    reference_base[chosen_k].rename('cluster').to_csv(f'{OUT_DIR}/step4_reference_labels_k{chosen_k}.csv')

    print(f'\n=== Per-country stability at k={chosen_k} (base_5var), sorted ascending (least stable first) ===')
    pc = per_country_base[chosen_k].sort_values()
    print(pc.head(20).round(3))
    print(f'\n  {(pc < 0.5).sum()} / {len(pc)} countries with stability < 0.5 (consistently unstable)')
    print(f'  {(pc >= 0.9).sum()} / {len(pc)} countries with stability >= 0.9 (highly stable)')
    print(f'  median stability: {pc.median():.3f}')

    print(f'\nWrote step4_bootstrap_stability_summary.csv, '
          f'step4_per_country_stability_k{chosen_k}.csv, step4_reference_labels_k{chosen_k}.csv')
