"""
Step 6 (spec Section 6): identify dominant drivers within each cluster --
which variables most distinguish each group from the global country
average (standardized mean/median differences, ranked by magnitude), plus
which commodities and transport modes contribute most to each group's
emissions.

Uses the 5 groups from Step 5 (4 stable hierarchical-Ward clusters at k=4,
plus the Unstable/Mixed set-aside). All DESCRIPTIVE_COLS (not just the 5
clustering-input variables) are included here, since driver
identification is explicitly meant to explain clusters using a broader
lens than what was fed into the algorithm.
"""
import os

import numpy as np
import pandas as pd

OUT_DIR = os.path.dirname(os.path.abspath(__file__))

DRIVER_COLS = [
    'transport_emissions_per_tonne_kgCO2', 'transport_emissions_percap_tCO2',
    'transport_share_of_agrifood_pct', 'international_share_emissions',
    'import_dependence_mass_pct', 'road_share_emissions', 'maritime_share_emissions',
    'air_share_emissions', 'railIWW_share_emissions', 'road_intensity_kgCO2_per_t',
    'distance_intensity_tkm_per_t', 'domestic_distance_intensity_tkm_per_t',
    'international_distance_intensity_tkm_per_t',
]
MODE_COLS = ['road_share_emissions', 'maritime_share_emissions', 'air_share_emissions', 'railIWW_share_emissions']
FOODGROUP_COLS_PREFIX = 'foodgroup_share_'

FRIENDLY_NAMES = {
    'transport_emissions_per_tonne_kgCO2': 'Transport emissions intensity (kg CO2/t)',
    'transport_emissions_percap_tCO2': 'Transport emissions per capita (t CO2)',
    'transport_share_of_agrifood_pct': 'Transport share of agrifood emissions (%)',
    'international_share_emissions': 'International share of transport emissions',
    'import_dependence_mass_pct': 'Import dependence, mass basis (%)',
    'road_share_emissions': 'Road share of transport emissions',
    'maritime_share_emissions': 'Maritime share of transport emissions',
    'air_share_emissions': 'Air share of transport emissions',
    'railIWW_share_emissions': 'Rail/IWW share of transport emissions',
    'road_intensity_kgCO2_per_t': 'Road-specific emission intensity (kg CO2/t)',
    'distance_intensity_tkm_per_t': 'Transport-distance intensity (tkm/t)',
    'domestic_distance_intensity_tkm_per_t': 'Domestic distance intensity (tkm/t)',
    'international_distance_intensity_tkm_per_t': 'International distance intensity (tkm/t)',
}


def load():
    df = pd.read_csv(f'{OUT_DIR}/country_indicators_raw.csv').set_index('iso3')
    group = pd.read_csv(f'{OUT_DIR}/step5_country_group_assignment.csv', index_col=0)['group']
    df = df.join(group, how='inner')
    return df


def global_zscore_table(df: pd.DataFrame, cols: list) -> pd.DataFrame:
    global_mean = df[cols].mean()
    global_std = df[cols].std()
    rows = []
    for g in sorted(df['group'].unique()):
        sub = df[df['group'] == g]
        group_mean = sub[cols].mean()
        z = (group_mean - global_mean) / global_std
        for c in cols:
            rows.append({
                'group': g, 'variable': c, 'friendly_name': FRIENDLY_NAMES.get(c, c),
                'group_mean': group_mean[c], 'global_mean': global_mean[c], 'z_score': z[c],
            })
    return pd.DataFrame(rows)


def top_commodity_modes(df: pd.DataFrame, commodity_detail: pd.DataFrame, group_col='group'):
    rows = []
    for g in sorted(df[group_col].unique()):
        members = df[df[group_col] == g].index.tolist()
        # modes: share of THIS GROUP's total transport emissions by mode
        # (weighted by each country's own total, not a simple average of shares)
        cd_modal = pd.read_csv(f'{OUT_DIR}/../uncertainty_ensemble/country_modal_split_avg_2019_2023_distdecay.csv')
        cd_modal = cd_modal[cd_modal['to_iso3'].isin(members)]
        cd_modal = cd_modal.replace({'mode': {'local': 'road'}})
        by_mode = cd_modal.groupby('mode')['TTW_emissions_tCO2'].sum().sort_values(ascending=False)
        mode_share = (by_mode / by_mode.sum() * 100).round(1)

        cd = commodity_detail[commodity_detail['to_iso3'].isin(members)]
        by_fg = cd.groupby('food_group')['TTW_emissions_tCO2'].sum().sort_values(ascending=False)
        fg_share = (by_fg / by_fg.sum() * 100).round(1)

        rows.append({
            'group': g,
            'top_modes': '; '.join(f'{m} ({s}%)' for m, s in mode_share.head(3).items()),
            'top_commodities': '; '.join(f'{c} ({s}%)' for c, s in fg_share.head(3).items()),
        })
    return pd.DataFrame(rows).set_index('group')


if __name__ == '__main__':
    df = load()
    commodity_detail = pd.read_csv(f'{OUT_DIR}/country_commodity_group_detail.csv')

    z_table = global_zscore_table(df, DRIVER_COLS)
    z_table.to_csv(f'{OUT_DIR}/step6_driver_zscores.csv', index=False)

    top_table = top_commodity_modes(df, commodity_detail)
    top_table.to_csv(f'{OUT_DIR}/step6_top_commodities_modes.csv')

    pd.set_option('display.width', 200)
    pd.set_option('display.max_colwidth', 100)

    print('=== Top 5 distinguishing drivers per group (ranked by |z-score| vs. global mean) ===\n')
    for g in sorted(df['group'].unique()):
        sub = z_table[z_table['group'] == g].copy()
        sub['abs_z'] = sub['z_score'].abs()
        sub = sub.sort_values('abs_z', ascending=False).head(5)
        print(f'--- Group {g} (n={len(df[df["group"]==g])}) ---')
        for _, row in sub.iterrows():
            direction = 'HIGHER' if row['z_score'] > 0 else 'LOWER'
            print(f"  {row['friendly_name']}: {direction} than global "
                  f"(group={row['group_mean']:.2f}, global={row['global_mean']:.2f}, z={row['z_score']:+.2f})")
        print(f"  Top modes: {top_table.loc[g, 'top_modes']}")
        print(f"  Top commodities: {top_table.loc[g, 'top_commodities']}")
        print()

    print(f'Wrote step6_driver_zscores.csv, step6_top_commodities_modes.csv')
