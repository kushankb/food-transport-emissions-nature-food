"""
Mode-preserving domestic modal breakdown, parametrized by allocation model
(radiation/gravity/distdecay) -- generalizes build_gravity_iww_modal_2017.py
(which only covered gravity) to all three models in the SI sensitivity
showcase (Methodology doc Section 5.8), using the same IWW-based candidate
routes (local/road/rail/IWW) for every model so SI Fig 3's modal comparison
isolates the allocation-model variable alone.

model='radiation' points at merged_real_with_selfloop* (the existing
domestic pipeline output) so this script also reproduces
domestic_ensemble_rows_by_mode_all_scenarios.csv's own numbers for
cross-checking.
"""

import glob

import numpy as np
import pandas as pd

import bigio

from uncertainty_ensemble import BASE, load_all_trade_tonnage
from uncertainty_ensemble_by_mode import MODE_CV

OUT_DIR = f'{BASE}/uncertainty_ensemble'

DOMESTIC_DIR_PREFIX = {
    'radiation': 'merged_real_with_selfloop',
    'gravity': 'merged_gravity_iww_with_selfloop',
    'distdecay': 'merged_distdecay_iww_with_selfloop',
}


def label_for(model, tag=''):
    """Suffix used on every output filename (and on tagged input filenames)."""
    return f'{model}_{tag}' if tag else model


def load_rates_by_mode(model, variant, tag=''):
    suffix = '' if variant == 'point' else f'_{variant}'
    prefix = DOMESTIC_DIR_PREFIX[model] + (f'_{tag}' if tag else '')
    directory = f'{BASE}/{prefix}{suffix}'
    files = sorted(glob.glob(f'{directory}/transport_statistics_domestic_*.csv'))
    frames = []
    for f in files:
        df = pd.read_csv(f)
        df = df[df['from_iso3'] == df['to_iso3']].copy()
        if not df.empty:
            frames.append(df[['from_iso3', 'to_iso3', 'commodity', 'mode',
                               'mode_share', 'distance_km', 'WTW_kgCO2_t', 'TTW_kgCO2_t']])
    combined = pd.concat(frames, ignore_index=True, sort=False)

    group_cols = ['from_iso3', 'to_iso3', 'commodity']
    share_sum = combined.groupby(group_cols)['mode_share'].transform('sum')
    combined['mode_share_norm'] = np.where(share_sum > 0, combined['mode_share'] / share_sum, np.nan)
    combined = combined.dropna(subset=['mode_share_norm'])
    return combined


def compute_emissions_by_mode(domestic_rates, tonnage_dom, rate_sign):
    merged = domestic_rates.merge(
        tonnage_dom.rename(columns={'Transport_Commodity': 'commodity'}),
        on=['from_iso3', 'to_iso3', 'commodity'], how='inner'
    )
    merged['Value_allocated'] = merged['Value'] * merged['mode_share_norm']
    mode_cv = merged['mode'].map(MODE_CV).fillna(0.0)
    scale = 1 + rate_sign * mode_cv
    merged['WTW_emissions_tCO2'] = merged['WTW_kgCO2_t'] * scale * merged['Value_allocated'] / 1000
    merged['TTW_emissions_tCO2'] = merged['TTW_kgCO2_t'] * scale * merged['Value_allocated'] / 1000
    merged['food_miles_tkm'] = merged['distance_km'] * merged['Value_allocated']
    merged['route_type'] = 'Domestic'
    return merged[['from_iso3', 'to_iso3', 'commodity', 'mode', 'Year', 'Value_allocated',
                    'WTW_emissions_tCO2', 'TTW_emissions_tCO2', 'food_miles_tkm', 'route_type']]


def run(model, tonnage_dom=None, tag=''):
    if tonnage_dom is None:
        print('Loading full Kastner tonnage (domestic + international, 2010-2024)...')
        tonnage = load_all_trade_tonnage()
        tonnage_dom = tonnage[tonnage['route_type'] == 'Domestic']

    all_scenarios = []
    for scenario, variant, rate_sign in [('low', 'min', -1), ('mid', 'point', 0), ('high', 'max', 1)]:
        print(f'\nComputing {model} domestic-by-mode {scenario} scenario...')
        rates = load_rates_by_mode(model, variant, tag)
        result = compute_emissions_by_mode(rates, tonnage_dom, rate_sign)
        result['scenario'] = scenario
        print(f'  {len(result):,} rows, modes: {sorted(result["mode"].unique())}')
        all_scenarios.append(result)

    combined = pd.concat(all_scenarios, ignore_index=True, sort=False)
    out_path = f'{OUT_DIR}/domestic_{label_for(model, tag)}_ensemble_rows_by_mode_all_scenarios.csv'
    out_path = bigio.write_big(combined, out_path)
    print(f'\nWrote {out_path}')

    combined['Year'] = combined['Year'].astype(int)
    for scenario in ['low', 'mid', 'high']:
        s = combined[combined['scenario'] == scenario]
        d2017 = s[s['Year'] == 2017]
        total_2017 = d2017['TTW_emissions_tCO2'].sum() / 1e6
        print(f'\n{model} {scenario}: 2017 domestic TTW summed across modes = {total_2017:.1f} Mt')
        print(d2017.groupby('mode')['TTW_emissions_tCO2'].sum().sort_values(ascending=False) / 1e6)

    return combined


if __name__ == '__main__':
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument('--model', choices=['radiation', 'gravity', 'distdecay'], required=True)
    parser.add_argument('--tag', default='', help="variant tag, e.g. 'cfix': suffixes every input path and every output filename so a corrected run coexists with the original")
    args = parser.parse_args()
    run(args.model, tag=args.tag)
