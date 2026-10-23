"""
Builds a CONSUMER-SIDE (to_iso3) x mode aggregation, Gravity (distdecay)
model, mid scenario, 2019-2023 average -- for the country-driver
clustering analysis (modal_diversity feature + per-mode shares used to
characterize resulting clusters).

Domestic rows in ensemble_rows_all_scenarios_distdecay.csv are mode-
collapsed (mode=NaN, a single blended rate) -- confirmed directly
(195,251/195,251 domestic rows have mode=NaN). Domestic per-mode data
instead comes from domestic_distdecay_ensemble_rows_by_mode_all_scenarios.csv,
which preserves the mode dimension (road/rail/IWW/local). International
rows in the main ensemble file DO carry a real mode value for every row
(confirmed: 0/1,804,749 null in a 2M-row sample) -- road/rail/IWW/maritime/air.

Output: one row per (to_iso3, mode, route_type), tonnage (Value_t) and
TTW/WTW emissions, averaged over 2019-2023.
"""

import os

import pandas as pd

BASE = os.path.dirname(os.path.abspath(__file__))
OUT_DIR = f'{BASE}/uncertainty_ensemble'
MODEL = 'distdecay'


def label(tag=''):
    """Filename suffix; --tag cfix selects the commodity-classification-fix run."""
    return f'{MODEL}_{tag}' if tag else MODEL

def domestic_rows(tag=''):
    return f'{OUT_DIR}/domestic_{label(tag)}_ensemble_rows_by_mode_all_scenarios.csv'
def full_rows(tag=''):
    return f'{OUT_DIR}/ensemble_rows_all_scenarios_{label(tag)}.csv'

AVG_YEARS = set(range(2019, 2024))
USECOLS = ['from_iso3', 'to_iso3', 'mode', 'Year', 'Value_allocated',
           'TTW_emissions_tCO2', 'WTW_emissions_tCO2', 'route_type', 'scenario']


def build_domestic(tag=''):
    print('Reading domestic mode-preserving rows...')
    df = pd.read_csv(domestic_rows(tag), usecols=USECOLS, low_memory=False)
    df = df[(df['scenario'] == 'mid') & (df['Year'].isin(AVG_YEARS))]
    # domestic: to_iso3 == from_iso3 (consumer == producer for domestic flows)
    agg = df.groupby(['to_iso3', 'mode'], as_index=False).agg(
        Value_t=('Value_allocated', 'sum'),
        TTW_emissions_tCO2=('TTW_emissions_tCO2', 'sum'),
        WTW_emissions_tCO2=('WTW_emissions_tCO2', 'sum'),
    )
    for c in ['Value_t', 'TTW_emissions_tCO2', 'WTW_emissions_tCO2']:
        agg[c] = agg[c] / len(AVG_YEARS)
    agg['route_type'] = 'Domestic'
    return agg


def build_international(tag=''):
    print('Reading international mode-preserving rows (chunked)...')
    parts = []
    reader = pd.read_csv(full_rows(tag), usecols=USECOLS, chunksize=2_000_000, low_memory=False)
    for i, chunk in enumerate(reader):
        sub = chunk[(chunk['route_type'] == 'International') & (chunk['scenario'] == 'mid')
                    & (chunk['Year'].isin(AVG_YEARS))]
        if not sub.empty:
            parts.append(sub.groupby(['to_iso3', 'mode'], as_index=False).agg(
                Value_t=('Value_allocated', 'sum'),
                TTW_emissions_tCO2=('TTW_emissions_tCO2', 'sum'),
                WTW_emissions_tCO2=('WTW_emissions_tCO2', 'sum'),
            ))
        print(f'  chunk {i} processed')
    combined = pd.concat(parts, ignore_index=True)
    agg = combined.groupby(['to_iso3', 'mode'], as_index=False).agg(
        Value_t=('Value_t', 'sum'),
        TTW_emissions_tCO2=('TTW_emissions_tCO2', 'sum'),
        WTW_emissions_tCO2=('WTW_emissions_tCO2', 'sum'),
    )
    for c in ['Value_t', 'TTW_emissions_tCO2', 'WTW_emissions_tCO2']:
        agg[c] = agg[c] / len(AVG_YEARS)
    agg['route_type'] = 'International'
    return agg


if __name__ == '__main__':
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument('--tag', default='',
                        help="variant tag, e.g. 'cfix': reads the tagged ensemble rows "
                             "and writes a tagged output, leaving originals intact")
    tag = parser.parse_args().tag

    dom = build_domestic(tag)
    intl = build_international(tag)
    combined = pd.concat([dom, intl], ignore_index=True)
    combined = combined.sort_values(['to_iso3', 'route_type', 'mode']).reset_index(drop=True)

    out_path = f'{OUT_DIR}/country_modal_split_avg_2019_2023_{label(tag)}.csv'
    combined.to_csv(out_path, index=False)
    print(f'\nWrote {out_path} ({len(combined):,} rows, {combined["to_iso3"].nunique()} countries)')

    # validation: national rollup should match the existing consumer-side national file
    natl = combined.groupby('route_type', as_index=False)['TTW_emissions_tCO2'].sum()
    natl['TTW_Mt'] = natl['TTW_emissions_tCO2'] / 1e6
    print('\nNational rollup from this file:')
    print(natl[['route_type', 'TTW_Mt']].to_string(index=False))

    ref = pd.read_csv(f'{OUT_DIR}/consumer_country_by_route_type_avg_2019_2023_{label(tag)}.csv')
    ref_mid = ref[ref['scenario'] == 'mid'].groupby('route_type', as_index=False)['TTW_emissions_tCO2'].sum()
    ref_mid['TTW_Mt'] = ref_mid['TTW_emissions_tCO2'] / 1e6
    print('\nReference (consumer_country_by_route_type, mid scenario):')
    print(ref_mid[['route_type', 'TTW_Mt']].to_string(index=False))
