"""
Step 2 (spec Section 2): variable selection.

1. Inspect distributions of all candidate variables.
2. Log-transform highly skewed variables.
3. Standardize (z-score).
4. Pairwise correlations.
5. Remove/flag redundant variables (|r| very high).
6. Avoid mechanically dependent variables together.

Starting candidate set (spec's explicit list, all 7 present in
country_indicators_raw.csv from Step 1):
  - transport_emissions_per_tonne_kgCO2   (transport emissions intensity)
  - transport_share_of_agrifood_pct       (transport importance)
  - international_share_emissions         (international transport share)
  - import_dependence_mass_pct            (import dependence, mass basis)
  - road_share_emissions                  (road-emissions share)
  - air_share_emissions                   (air-emissions share)
  - distance_intensity_tkm_per_t          (transport-distance intensity)

Explicitly excluded from clustering per spec: total national transport
emissions, population, GDP, country area (kept only for post-hoc
description).
"""
import os

import numpy as np
import pandas as pd
from scipy import stats

OUT_DIR = os.path.dirname(os.path.abspath(__file__))

CANDIDATE_VARS = [
    'transport_emissions_per_tonne_kgCO2',
    'transport_share_of_agrifood_pct',
    'international_share_emissions',
    'import_dependence_mass_pct',
    'road_share_emissions',
    'road_intensity_kgCO2_per_t',
    'distance_intensity_tkm_per_t',
]
# air_share_emissions (spec's original 7th candidate) swapped out for
# road_intensity_kgCO2_per_t per explicit instruction: air_share had the
# highest redundancy of the mode-related candidates tested (mean |r| with
# the rest = 0.57, mainly from r=-0.78 with road_share_emissions), while
# road_intensity_kgCO2_per_t -- a genuinely different concept (how
# carbon-efficient a country's road freight is, not which mode it uses) --
# had mean |r| = 0.24, the least redundant option tested (vs. maritime_share
# at 0.49). air_share_emissions is retained in the full indicator table for
# interpretation, just not as a clustering input.

# Alternative specifications to test for robustness (spec: "Test whether
# this set is robust to reasonable alternative specifications")
ALT_SPECS = {
    'swap_import_dependence_to_emissions_weighted': (
        'import_dependence_mass_pct', 'import_dependence_emissions_weighted_pct'),
    'add_maritime_share': ('__add__', 'maritime_share_emissions'),
    'swap_distance_to_domestic_only': (
        'distance_intensity_tkm_per_t', 'domestic_distance_intensity_tkm_per_t'),
}


def inspect_distributions(df: pd.DataFrame, cols: list) -> pd.DataFrame:
    rows = []
    for c in cols:
        x = df[c].dropna()
        rows.append({
            'variable': c, 'n': len(x), 'n_missing': df[c].isna().sum(),
            'mean': x.mean(), 'std': x.std(), 'min': x.min(),
            'p25': x.quantile(.25), 'median': x.median(), 'p75': x.quantile(.75), 'max': x.max(),
            'skew': stats.skew(x), 'kurtosis': stats.kurtosis(x),
        })
    return pd.DataFrame(rows).set_index('variable')


def choose_log_transform(dist_table: pd.DataFrame, skew_threshold=1.0) -> list:
    """Log1p-transform any variable with |skew| > threshold AND strictly
    non-negative support (all our candidates are shares/rates/intensities,
    so this holds)."""
    return dist_table[dist_table['skew'].abs() > skew_threshold].index.tolist()


def correlation_matrix(df: pd.DataFrame, cols: list, log_cols: list) -> pd.DataFrame:
    X = df[cols].copy()
    for c in log_cols:
        X[c] = np.log1p(X[c])
    return X.corr(method='spearman')


def flag_redundant(corr: pd.DataFrame, threshold=0.7) -> pd.DataFrame:
    pairs = corr.where(np.triu(np.ones(corr.shape), k=1).astype(bool)).stack()
    flagged = pairs[pairs.abs() > threshold].sort_values(key=abs, ascending=False)
    return flagged


def greedy_redundancy_reduction(corr: pd.DataFrame, threshold=0.7, min_vars=5) -> list:
    """
    Reproducible procedure for spec Section 2.5 ("remove redundant
    variables with very high correlations"): while any pair exceeds
    `threshold`, drop whichever of the two is more correlated with the
    REST of the currently-retained set (i.e. carries the least unique
    information), stopping early if that would take the set below
    `min_vars`. Deterministic given a fixed correlation matrix -- no
    manual/subjective picks.
    """
    retained = list(corr.columns)
    while True:
        sub = corr.loc[retained, retained]
        pairs = sub.where(np.triu(np.ones(sub.shape), k=1).astype(bool)).stack()
        offending = pairs[pairs.abs() > threshold]
        if offending.empty or len(retained) <= min_vars:
            break
        a, b = offending.abs().sort_values(ascending=False).index[0]
        # average |r| with all OTHER retained variables (excluding the pair itself's mutual r)
        others = [v for v in retained if v not in (a, b)]
        mean_r_a = sub.loc[a, others].abs().mean() if others else 0
        mean_r_b = sub.loc[b, others].abs().mean() if others else 0
        drop = a if mean_r_a >= mean_r_b else b
        print(f'  dropping {drop!r} (mean |r| with rest = {max(mean_r_a, mean_r_b):.3f}); '
              f'was redundant with {b if drop == a else a} at r={sub.loc[a, b]:.3f}')
        retained.remove(drop)
    return retained


if __name__ == '__main__':
    df = pd.read_csv(f'{OUT_DIR}/country_indicators_raw.csv').set_index('iso3')
    # drop countries missing any candidate variable (international-facing
    # ratios are undefined with zero international tonnage, etc.)
    df_complete = df.dropna(subset=CANDIDATE_VARS)
    print(f'{len(df)} countries total, {len(df_complete)} with all 7 candidate variables present')
    missing_countries = set(df.index) - set(df_complete.index)
    if missing_countries:
        print(f'  dropped: {sorted(missing_countries)}')

    print('\n=== 1. Distribution summary (candidate 7-variable set) ===')
    dist_table = inspect_distributions(df_complete, CANDIDATE_VARS)
    pd.set_option('display.width', 200)
    print(dist_table.round(3))

    print('\n=== 2. Log-transform decision (|skew| > 1.0) ===')
    log_vars = choose_log_transform(dist_table)
    print(f'  Log1p-transforming: {log_vars}')
    print(f'  Left as-is: {[c for c in CANDIDATE_VARS if c not in log_vars]}')

    print('\n=== 3/4. Spearman correlation matrix (log-transformed where flagged) ===')
    corr = correlation_matrix(df_complete, CANDIDATE_VARS, log_vars)
    print(corr.round(2))

    print('\n=== 5. Redundancy check (|Spearman r| > 0.7) ===')
    redundant = flag_redundant(corr, threshold=0.7)
    if len(redundant):
        print(redundant.round(3))
    else:
        print('  none above 0.7 -- also checking 0.5 threshold for awareness:')
        moderate = flag_redundant(corr, threshold=0.5)
        print(moderate.round(3) if len(moderate) else '  none above 0.5 either')

    print('\n=== 6. Greedy redundancy reduction (target: 5-7 final clustering variables) ===')
    final_vars = greedy_redundancy_reduction(corr, threshold=0.7, min_vars=5)
    print(f'\n  FINAL CLUSTERING SET ({len(final_vars)} variables): {final_vars}')
    dropped = [c for c in CANDIDATE_VARS if c not in final_vars]
    print(f'  Dropped from clustering (retained for interpretation): {dropped}')
    print('\n  Final set correlation matrix:')
    print(corr.loc[final_vars, final_vars].round(2))
    with open(f'{OUT_DIR}/step2_final_clustering_vars.txt', 'w') as f:
        f.write('\n'.join(final_vars))

    print('\n=== Robustness: alternative specifications ===')
    for name, spec in ALT_SPECS.items():
        alt_vars = list(CANDIDATE_VARS)
        if spec[0] == '__add__':
            alt_vars = alt_vars + [spec[1]]
            print(f'\n[{name}] added {spec[1]}:')
        else:
            alt_vars[alt_vars.index(spec[0])] = spec[1]
            print(f'\n[{name}] replaced {spec[0]} -> {spec[1]}:')
        df_alt = df.dropna(subset=alt_vars)
        dist_alt = inspect_distributions(df_alt, alt_vars)
        log_alt = choose_log_transform(dist_alt)
        corr_alt = correlation_matrix(df_alt, alt_vars, log_alt)
        r_new = corr_alt[spec[1]].drop(spec[1]).abs().sort_values(ascending=False)
        print(f'  n={len(df_alt)} countries; correlation of new/swapped variable with the rest:')
        print('  ' + r_new.round(3).to_string().replace('\n', '\n  '))

    dist_table.to_csv(f'{OUT_DIR}/step2_distribution_summary.csv')
    corr.to_csv(f'{OUT_DIR}/step2_correlation_matrix.csv')
    df_complete.to_csv(f'{OUT_DIR}/country_indicators_complete_cases.csv')
    with open(f'{OUT_DIR}/step2_log_transform_vars.txt', 'w') as f:
        f.write('\n'.join(log_vars))
    print(f'\nWrote step2_distribution_summary.csv, step2_correlation_matrix.csv, '
          f'country_indicators_complete_cases.csv, step2_log_transform_vars.txt')
