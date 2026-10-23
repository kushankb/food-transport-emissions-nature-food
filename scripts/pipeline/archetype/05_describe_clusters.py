"""
Step 5 (spec Section 5): describe each cluster, using the k=4 hierarchical
Ward solution identified in Step 4 as the most stable under bootstrap
resampling AND cross-variable-set testing (Step 3's silhouette-optimal k=3
was checked and found to be markedly LESS stable under resampling, per the
spec's own warning not to pick k by a single statistical metric).

Per explicit instruction, the 29 countries flagged in Step 4 as
consistently unstable (bootstrap stability < 0.5) are broken out into
their own separate "Unstable / Mixed-Profile" category rather than forced
into one of the 4 statistically-identified clusters -- this directly
implements the spec's "identify countries with consistently unstable
cluster assignments rather than forcing them into an interpretation."

Final grouping: Cluster 1 (60), Cluster 2 (59), Cluster 3 (17, entirely
stable -- none of the 29 unstable countries came from this cluster),
Cluster 4 (33), Unstable/Mixed (29). Descriptive labels are assigned only
AFTER inspecting the actual statistics below (spec: "These labels should
only be assigned after examining the actual cluster characteristics").
"""
import os

import numpy as np
import pandas as pd

OUT_DIR = os.path.dirname(os.path.abspath(__file__))
STABILITY_THRESHOLD = 0.5
K = 4

DESCRIPTIVE_COLS = [
    'transport_emissions_per_tonne_kgCO2', 'transport_emissions_percap_tCO2',
    'transport_share_of_agrifood_pct', 'international_share_emissions',
    'import_dependence_mass_pct', 'road_share_emissions', 'maritime_share_emissions',
    'air_share_emissions', 'railIWW_share_emissions', 'road_intensity_kgCO2_per_t',
    'distance_intensity_tkm_per_t',
]


def assign_groups():
    ref = pd.read_csv(f'{OUT_DIR}/step4_reference_labels_k{K}.csv', index_col=0)['cluster']
    stab = pd.read_csv(f'{OUT_DIR}/step4_per_country_stability_k{K}.csv', index_col=0)['stability']
    group = ref.astype(str).copy()
    unstable_mask = stab < STABILITY_THRESHOLD
    group[unstable_mask.reindex(group.index, fill_value=False)] = 'Unstable_Mixed'
    return group.rename('group'), stab


def describe_group(group_countries, df, commodity_detail, world_pop, world_emissions):
    sub = df.loc[df.index.intersection(group_countries)]
    n = len(sub)
    pop_share = sub['population'].sum() / world_pop * 100
    emissions_share = sub['TTW_total_tCO2'].sum() / world_emissions * 100

    medians = sub[DESCRIPTIVE_COLS].median()

    cd = commodity_detail[commodity_detail['to_iso3'].isin(group_countries)]
    by_group = cd.groupby('food_group')['TTW_emissions_tCO2'].sum().sort_values(ascending=False)
    top3 = by_group.head(3)
    top3_share = (top3 / by_group.sum() * 100).round(1)
    dominant_str = '; '.join(f'{g} ({s:.1f}%)' for g, s in top3_share.items())

    row = {
        'n_countries': n,
        'pop_share_pct': pop_share,
        'transport_emissions_share_pct': emissions_share,
        **{f'median_{c}': v for c, v in medians.items()},
        'dominant_food_groups': dominant_str,
    }
    return row


if __name__ == '__main__':
    group, stab = assign_groups()
    df = pd.read_csv(f'{OUT_DIR}/country_indicators_raw.csv').set_index('iso3')
    commodity_detail = pd.read_csv(f'{OUT_DIR}/country_commodity_group_detail.csv')

    df = df.join(group, how='inner')  # inner: restrict to the 198-country complete-case set used throughout
    world_pop = df['population'].sum()
    world_emissions = df['TTW_total_tCO2'].sum()

    print(f'World totals across these {len(df)} countries: '
          f'population={world_pop/1e9:.2f}B, transport TTW emissions={world_emissions/1e6:.1f} Mt CO2')

    rows = {}
    for g in sorted(df['group'].unique(), key=lambda x: (x == 'Unstable_Mixed', x)):
        members = df[df['group'] == g].index.tolist()
        rows[g] = describe_group(members, df, commodity_detail, world_pop, world_emissions)

    summary = pd.DataFrame(rows).T
    pd.set_option('display.width', 250)
    pd.set_option('display.max_columns', 30)
    print('\n=== Cluster description table (Step 5) ===')
    print(summary.round(2).T)

    summary.to_csv(f'{OUT_DIR}/step5_cluster_descriptions.csv')

    # country-level group assignment, for the final output table (Step 10)
    assignment = df[['group']].join(stab.rename('bootstrap_stability'))
    assignment.to_csv(f'{OUT_DIR}/step5_country_group_assignment.csv')

    print(f'\nWrote step5_cluster_descriptions.csv, step5_country_group_assignment.csv')

    print('\n=== Countries per group ===')
    names = pd.read_csv(f'{OUT_DIR}/../uncertainty_ensemble/country_names.csv').set_index('iso3')['label']
    for g in rows:
        members = df[df['group'] == g].index.tolist()
        named = sorted(names.reindex(members).fillna(pd.Series(members, index=members)))
        print(f'\n{g} ({len(members)}): {", ".join(named)}')
