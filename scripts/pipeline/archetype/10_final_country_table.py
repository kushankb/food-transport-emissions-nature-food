"""
Step 10 (spec Section 10): final country-level output table, one row per
country, saved as both CSV and Parquet for downstream analysis.

Columns per spec: country, cluster, transport emissions, transport
emissions per tonne, transport emissions per capita, transport share of
agrifood emissions, international share, import dependence, road share,
maritime share, rail/IWW share, air share, transport distance, dominant
commodity group, cluster assignment stability.
"""
import os

import pandas as pd

OUT_DIR = os.path.dirname(os.path.abspath(__file__))

if __name__ == '__main__':
    df = pd.read_csv(f'{OUT_DIR}/country_indicators_raw.csv').set_index('iso3')
    assignment = pd.read_csv(f'{OUT_DIR}/step5_country_group_assignment.csv', index_col=0)
    names = pd.read_csv(f'{OUT_DIR}/../uncertainty_ensemble/country_names.csv').set_index('iso3')['label']

    out = pd.DataFrame(index=df.index)
    out['country'] = names.reindex(out.index)
    out['country'] = out['country'].fillna(pd.Series(out.index, index=out.index))
    out['cluster'] = assignment['group']
    out['cluster_assignment_stability'] = assignment['bootstrap_stability']

    out['transport_emissions_tCO2'] = df['TTW_total_tCO2']
    out['transport_emissions_per_tonne_kgCO2'] = df['transport_emissions_per_tonne_kgCO2']
    out['transport_emissions_per_capita_tCO2'] = df['transport_emissions_percap_tCO2']
    out['transport_share_of_agrifood_emissions_pct'] = df['transport_share_of_agrifood_pct']
    out['international_share'] = df['international_share_emissions']
    out['import_dependence_mass_pct'] = df['import_dependence_mass_pct']
    out['road_share_emissions'] = df['road_share_emissions']
    out['maritime_share_emissions'] = df['maritime_share_emissions']
    out['railIWW_share_emissions'] = df['railIWW_share_emissions']
    out['air_share_emissions'] = df['air_share_emissions']
    out['road_intensity_kgCO2_per_t'] = df['road_intensity_kgCO2_per_t']
    out['transport_distance_tkm_per_t'] = df['distance_intensity_tkm_per_t']
    out['domestic_distance_tkm_per_t'] = df['domestic_distance_intensity_tkm_per_t']
    out['international_distance_tkm_per_t'] = df['international_distance_intensity_tkm_per_t']
    out['dominant_food_group'] = df['dominant_food_group']
    out['population'] = df['population']

    out = out.dropna(subset=['cluster'])  # restrict to the 198-country analysis set
    out = out.sort_values(['cluster', 'country'])

    out.to_csv(f'{OUT_DIR}/final_country_archetype_table.csv')
    out.to_parquet(f'{OUT_DIR}/final_country_archetype_table.parquet')

    print(f'Wrote final_country_archetype_table.csv / .parquet ({len(out)} countries, {len(out.columns)} columns)')
    print(f'\nColumns: {out.columns.tolist()}')
    print(f'\nCluster counts:\n{out["cluster"].value_counts()}')
    print(f'\nSample rows:')
    pd.set_option('display.width', 250)
    print(out.head(3).T)
