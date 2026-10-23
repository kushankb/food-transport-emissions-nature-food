"""
Step 1 (spec Section 1): builds the full country-level indicator table for
the transport-archetype clustering analysis, from the underlying
commodity x country x route-type x mode data wherever the spec asks for
it, rather than from pre-aggregated files where those files turned out to
be incomplete or the wrong granularity.

Model / scope: distdecay model (paper's primary/headline model), mid
scenario, 2019-2023 average, consumer (to_iso3) side -- consistent with
every other figure in this project.

Indicator groups (spec Section 1):
  A. transport_emissions_per_tonne_kgCO2, transport_emissions_percap_tCO2
  B. transport_share_of_agrifood_pct
  C. international_share_emissions, domestic_share_emissions (sum to 1;
     both retained -- spec says use one for clustering, keep other for
     interpretation, decided in step 2)
  D. import_dependence_mass_pct (tonnage basis), import_dependence_emissions_pct
     (== international_share_emissions, kept as its own named column per
     spec's explicit request for an "emissions-weighted" version)
  E. road_share_emissions, maritime_share_emissions, air_share_emissions,
     railIWW_share_emissions (residual/descriptive, per spec's suggested
     parsimonious representation) -- 'local' (self-loop, a road-cost
     construct, not a real physical mode) is folded into road_share.
  F. distance_intensity_tkm_per_t (combined + domestic/international split)
  G. per-country share of transport emissions by the 10 FoodTwin food
     groups (rebuilt fresh from raw ensemble rows, NOT from
     country_commodity_composition_avg_2019_2023_distdecay.csv -- that
     file was found to cover only 60/83 commodities, systematically
     missing nearly all fish/seafood and individual vegetable oils, so
     it's unusable for a complete commodity breakdown here).

Output: country_indicators_raw.csv, one row per country (to_iso3).
"""
import sys as _sys, os as _os
_sys.path.insert(0, _os.path.dirname(_os.path.dirname(_os.path.dirname(_os.path.abspath(__file__)))))
import config
import os
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
# parent dir holds bigio.py (parquet-or-csv resolver for the big row files)
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import bigio  # noqa: E402
import excluded_countries  # noqa: E402
from commodity_broad_group_crosswalk import COMMODITY_TO_GROUP

BASE = str(config.REPO_ROOT)
ENSEMBLE_DIR = f'{BASE}/Scripts/Self_loop_domestic_retention/uncertainty_ensemble'
OUT_DIR = os.path.dirname(os.path.abspath(__file__))
# 'distdecay_cfix' = the 2026-09-26 commodity-classification-fix run
# (see Scripts/build_kastner_item_classification.py). 'distdecay' is the
# superseded pre-fix run, kept readable for comparison.
MODEL = 'distdecay_cfix'

RAW_ENSEMBLE_PATH = f'{ENSEMBLE_DIR}/ensemble_rows_all_scenarios_{MODEL}.csv'
CONSUMER_ROUTE_PATH = f'{ENSEMBLE_DIR}/consumer_country_by_route_type_avg_2019_2023_{MODEL}.csv'
MODAL_SPLIT_PATH = f'{ENSEMBLE_DIR}/country_modal_split_avg_2019_2023_{MODEL}.csv'
FAO_AGRIFOOD_PATH = f'{ENSEMBLE_DIR}/fao_agrifood_emissions_avg_2019_2023.csv'
FAO_TRANSPORT_PATH = f'{ENSEMBLE_DIR}/fao_transport_emissions_avg_2019_2023.csv'
POPULATION_PATH = f'{ENSEMBLE_DIR}/country_population_faostat_avg_2019_2023.csv'

CHUNK_SIZE = 2_000_000


def build_commodity_group_shares():
    """
    Rebuilt from raw ensemble rows (mid scenario only, all route_types and
    modes combined) rather than the incomplete pre-aggregated file. Chunked
    read since the raw file is large (matches the pattern used elsewhere
    in this pipeline for the same file).
    """
    print('Building commodity-group shares from raw ensemble rows (chunked)...')
    acc = None
    n_chunks = 0
    for chunk in bigio.read_chunks(
            RAW_ENSEMBLE_PATH, chunksize=CHUNK_SIZE,
            usecols=['to_iso3', 'commodity', 'TTW_emissions_tCO2', 'scenario']):
        chunk = chunk[chunk['scenario'] == 'mid']
        if chunk.empty:
            continue
        g = chunk.groupby(['to_iso3', 'commodity'], as_index=False)['TTW_emissions_tCO2'].sum()
        acc = g if acc is None else pd.concat([acc, g], ignore_index=True)
        n_chunks += 1
    print(f'  ({n_chunks} chunks read)')
    acc = acc.groupby(['to_iso3', 'commodity'], as_index=False)['TTW_emissions_tCO2'].sum()

    unmapped = set(acc['commodity']) - set(COMMODITY_TO_GROUP.keys())
    if unmapped:
        raise ValueError(f'Commodities with no food-group mapping: {unmapped}')
    acc['food_group'] = acc['commodity'].map(COMMODITY_TO_GROUP)

    by_group = acc.groupby(['to_iso3', 'food_group'], as_index=False)['TTW_emissions_tCO2'].sum()
    country_total = by_group.groupby('to_iso3')['TTW_emissions_tCO2'].transform('sum')
    by_group['group_share'] = by_group['TTW_emissions_tCO2'] / country_total

    wide = by_group.pivot(index='to_iso3', columns='food_group', values='group_share').fillna(0)
    wide.columns = [f'foodgroup_share_{c.replace(" ", "_").replace("/", "_")}' for c in wide.columns]

    dominant = by_group.loc[by_group.groupby('to_iso3')['TTW_emissions_tCO2'].idxmax()]
    dominant = dominant.set_index('to_iso3')['food_group'].rename('dominant_food_group')

    return wide.join(dominant), acc


def build_route_type_indicators():
    df = pd.read_csv(CONSUMER_ROUTE_PATH)
    df = df[df['scenario'] == 'mid']
    piv = df.pivot(index='to_iso3', columns='route_type',
                    values=['Value_t', 'TTW_emissions_tCO2', 'WTW_emissions_tCO2', 'food_miles_tkm']).fillna(0)
    piv.columns = ['_'.join(c) for c in piv.columns]

    out = pd.DataFrame(index=piv.index)
    out['Value_t_total'] = piv.get('Value_t_Domestic', 0) + piv.get('Value_t_International', 0)
    out['TTW_total_tCO2'] = piv.get('TTW_emissions_tCO2_Domestic', 0) + piv.get('TTW_emissions_tCO2_International', 0)
    out['food_miles_tkm_total'] = piv.get('food_miles_tkm_Domestic', 0) + piv.get('food_miles_tkm_International', 0)

    # C: international / domestic share of TRANSPORT EMISSIONS
    out['international_share_emissions'] = piv.get('TTW_emissions_tCO2_International', 0) / out['TTW_total_tCO2']
    out['domestic_share_emissions'] = piv.get('TTW_emissions_tCO2_Domestic', 0) / out['TTW_total_tCO2']

    # D: import dependence, mass basis (tonnage) -- distinct from the
    # emissions-weighted version, which is international_share_emissions
    out['import_dependence_mass_pct'] = piv.get('Value_t_International', 0) / out['Value_t_total'] * 100
    out['import_dependence_emissions_weighted_pct'] = out['international_share_emissions'] * 100

    # A1: transport emissions per tonne of food consumed (kg CO2 / t)
    out['transport_emissions_per_tonne_kgCO2'] = out['TTW_total_tCO2'] * 1000 / out['Value_t_total']

    # F: distance intensity (tonne-km per tonne), combined + split
    out['distance_intensity_tkm_per_t'] = out['food_miles_tkm_total'] / out['Value_t_total']
    out['domestic_distance_intensity_tkm_per_t'] = np.where(
        piv.get('Value_t_Domestic', 0) > 0,
        piv.get('food_miles_tkm_Domestic', 0) / piv.get('Value_t_Domestic', np.nan), np.nan)
    out['international_distance_intensity_tkm_per_t'] = np.where(
        piv.get('Value_t_International', 0) > 0,
        piv.get('food_miles_tkm_International', 0) / piv.get('Value_t_International', np.nan), np.nan)

    return out


def build_mode_share_indicators():
    df = pd.read_csv(MODAL_SPLIT_PATH)
    country_mode = df.groupby(['to_iso3', 'mode'], as_index=False)['TTW_emissions_tCO2'].sum()
    country_total = country_mode.groupby('to_iso3')['TTW_emissions_tCO2'].transform('sum')
    country_mode['share'] = country_mode['TTW_emissions_tCO2'] / country_total
    wide = country_mode.pivot(index='to_iso3', columns='mode', values='share').fillna(0)

    out = pd.DataFrame(index=wide.index)
    # 'local' (self-loop) folded into road -- a road-cost construct, not a
    # real physical transport mode of its own
    out['road_share_emissions'] = wide.get('road', 0) + wide.get('local', 0)
    out['maritime_share_emissions'] = wide.get('maritime', 0)
    out['air_share_emissions'] = wide.get('air', 0)
    out['railIWW_share_emissions'] = wide.get('rail', 0) + wide.get('IWW', 0)  # residual/descriptive
    return out


def build_mode_intensity_indicators():
    """
    Mode-SPECIFIC emissions intensity (kg CO2 / t moved BY THAT MODE),
    distinct from mode SHARE (what fraction of a country's total transport
    emissions come from that mode). Intensity reflects how carbon-efficient
    a country's use of a given mode actually is (fleet mix/age, average
    haul distance, load factors) -- a "why is it happening" mechanism
    variable, not a "which mode" composition variable. 'local' folded into
    road, consistent with build_mode_share_indicators().
    """
    df = pd.read_csv(MODAL_SPLIT_PATH)
    df = df.replace({'mode': {'local': 'road'}})
    by_mode = df.groupby(['to_iso3', 'mode'], as_index=False)[['Value_t', 'TTW_emissions_tCO2']].sum()
    by_mode['intensity_kgCO2_per_t'] = by_mode['TTW_emissions_tCO2'] * 1000 / by_mode['Value_t']
    wide = by_mode.pivot(index='to_iso3', columns='mode', values='intensity_kgCO2_per_t')
    wide.columns = [f'{m}_intensity_kgCO2_per_t' for m in wide.columns]
    return wide


def build_agrifood_share_indicator(route_indicators: pd.DataFrame):
    """
    Transport share of total agrifood-system emissions, using the SAME
    denominator convention as the paper's own Fig F/C3/C4: swap our own
    transport estimate in for FAO's own (much coarser) transport line item,
    keeping every other agrifood-system component from FAO as-is. This
    keeps the share bounded <=100% by construction and matches "the same
    emissions denominator and accounting boundary as the main paper."
    """
    fao_agrifood = pd.read_csv(FAO_AGRIFOOD_PATH).set_index('iso3')['agrifood_emissions_tCO2eq']
    fao_transport = pd.read_csv(FAO_TRANSPORT_PATH).set_index('iso3')['fao_transport_emissions_tCO2eq']

    out = pd.DataFrame(index=route_indicators.index)
    out['fao_agrifood_total_tCO2eq'] = out.index.map(fao_agrifood)
    out['fao_transport_line_tCO2eq'] = out.index.map(fao_transport).fillna(0)
    out = out.dropna(subset=['fao_agrifood_total_tCO2eq'])
    out = out[out['fao_agrifood_total_tCO2eq'] > 0]

    our_total = route_indicators.loc[out.index, 'TTW_total_tCO2']
    denominator = (out['fao_agrifood_total_tCO2eq'] - out['fao_transport_line_tCO2eq']) + our_total
    out['transport_share_of_agrifood_pct'] = our_total / denominator * 100
    return out[['transport_share_of_agrifood_pct']]


def build_percapita_indicator(route_indicators: pd.DataFrame):
    pop = pd.read_csv(POPULATION_PATH).set_index('iso3')['population']
    out = pd.DataFrame(index=route_indicators.index)
    out['population'] = out.index.map(pop)
    out['transport_emissions_percap_tCO2'] = route_indicators['TTW_total_tCO2'] / out['population']
    return out


if __name__ == '__main__':
    route_ind = build_route_type_indicators()
    mode_ind = build_mode_share_indicators()
    mode_intensity_ind = build_mode_intensity_indicators()
    agrifood_ind = build_agrifood_share_indicator(route_ind)
    percap_ind = build_percapita_indicator(route_ind)
    foodgroup_ind, commodity_detail = build_commodity_group_shares()

    result = (route_ind
              .join(mode_ind, how='left')
              .join(mode_intensity_ind, how='left')
              .join(agrifood_ind, how='left')
              .join(percap_ind, how='left')
              .join(foodgroup_ind, how='left'))

    result.index.name = 'iso3'
    result = result.reset_index()

    # Drop Pacific SIDS whose maritime routes are missing from the transport
    # network, so that effectively all their food routes by air. Their
    # emission intensity and air share are network-coverage artifacts and
    # would otherwise drive the clustering. See excluded_countries.py.
    _before = len(result)
    result = excluded_countries.drop_excluded(result, col='iso3')
    commodity_detail = commodity_detail[
        ~commodity_detail['to_iso3'].isin(excluded_countries.EXCLUDED_ISO3)
    ].copy() if 'to_iso3' in commodity_detail.columns else commodity_detail
    print(f'\nExcluded {_before - len(result)} countries '
          f'({", ".join(excluded_countries.EXCLUDED_ISO3)}): '
          f'{excluded_countries.EXCLUSION_REASON}')

    out_path = f'{OUT_DIR}/country_indicators_raw.csv'
    result.to_csv(out_path, index=False)
    commodity_detail.to_csv(f'{OUT_DIR}/country_commodity_group_detail.csv', index=False)

    print(f'\nWrote {out_path} ({len(result)} countries, {len(result.columns)} columns)')
    print(f'Wrote {OUT_DIR}/country_commodity_group_detail.csv')

    print('\n=== Validation spot-check: USA, CHN, AFG ===')
    check_cols = ['iso3', 'transport_emissions_per_tonne_kgCO2', 'transport_emissions_percap_tCO2',
                  'transport_share_of_agrifood_pct', 'international_share_emissions',
                  'import_dependence_mass_pct', 'road_share_emissions', 'maritime_share_emissions',
                  'air_share_emissions', 'railIWW_share_emissions', 'distance_intensity_tkm_per_t',
                  'dominant_food_group']
    print(result[result['iso3'].isin(['USA', 'CHN', 'AFG'])][check_cols].to_string())

    print('\n=== Column summary ===')
    print(result.describe().T[['count', 'mean', 'std', 'min', '50%', 'max']])
