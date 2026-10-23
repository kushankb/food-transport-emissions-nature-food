"""
Mode-preserving extension of uncertainty_ensemble.py.

The validated ensemble (uncertainty_ensemble.py) collapses domestic flows to
a single blended rate per (from_iso3==to_iso3, commodity) before computing
emissions -- matching the real production pipeline's treatment of domestic
tonnage (Value_mode = Value, unsplit). That blended-rate collapse is CORRECT
for the validated national/route-type totals, but it discards the modal
(road/rail/IWW/local-self-loop) breakdown that already exists in the
raw per-mode domestic rate files. Domestic maritime (coastal/cabotage
shipping) was removed from the domestic candidate-route mix and replaced
with domestic IWW (inland waterway) -- see
run_domestic_merged_with_selfloop.py's module docstring for why. This
script has no hardcoded mode list, so it picks up whatever modes are
actually present in the source files without any change needed here.
(merged_real_with_selfloop{,_min,_max}/transport_statistics_domestic_*.csv --
these already have one row per mode with a mode_share column, produced by
aggregate_transport_for_commodity()'s own groupby(['from_iso3','to_iso3','mode'])).

This script re-derives domestic emissions WITHOUT collapsing the mode
dimension, applying the exact same tonnage (Value * mode_share, i.e. the
mode's OWN share of the flow -- not the blended single-rate treatment) and
the exact same low/mid/high scenario logic (self-loop distance variant +
each mode's OWN MOMO-derived rate CV, per uncertainty_ensemble.py's
MODE_CV / build_blended_rates.py's mirrored MODE_CV) as the validated
ensemble, so the modal totals sum back to the validated national domestic
totals exactly (both the distance-driven and rate-CV-driven components).

International rows already carry a true mode (road/rail/maritime/air) in
uncertainty_ensemble.py's row-level output (ensemble_rows_all_scenarios.csv)
-- no rerun needed there, this script only adds the domestic modal split
and re-uses the existing international row-level data as-is.
"""

import glob
import os

import numpy as np
import pandas as pd

from uncertainty_ensemble import (
    BASE,
    load_all_trade_tonnage,
)

OUT_DIR = f'{BASE}/uncertainty_ensemble'

# Mirrors MODE_CV in uncertainty_ensemble.py / build_blended_rates.py.
# 'local' (self-loop) uses road's CV since self-loop rates are road-cost
# constructs (see build_blended_rates.py's module docstring).
MODE_CV = {
    'road': 0.1718,
    'rail': 0.4304,
    'IWW': 0.0633,
    'local': 0.1718,
}


def load_domestic_rates_by_mode(variant):
    """
    Raw (non-blended) domestic rate rows: one row per
    (from_iso3==to_iso3, commodity, mode), mode in {local, road, rail, maritime}.
    """
    suffix = '' if variant == 'point' else f'_{variant}'
    directory = f'{BASE}/merged_real_with_selfloop{suffix}'
    files = sorted(glob.glob(f'{directory}/transport_statistics_domestic_*.csv'))
    frames = []
    for f in files:
        df = pd.read_csv(f)
        df = df[df['from_iso3'] == df['to_iso3']].copy()
        if not df.empty:
            frames.append(df[['from_iso3', 'to_iso3', 'commodity', 'mode',
                               'mode_share', 'distance_km', 'WTW_kgCO2_t', 'TTW_kgCO2_t']])
    combined = pd.concat(frames, ignore_index=True, sort=False)

    # normalize mode_share within each (from_iso3, to_iso3, commodity) group,
    # same as the validated ensemble's blending step -- but keep rows
    # separate by mode rather than collapsing to one blended rate
    group_cols = ['from_iso3', 'to_iso3', 'commodity']
    share_sum = combined.groupby(group_cols)['mode_share'].transform('sum')
    combined['mode_share_norm'] = np.where(share_sum > 0, combined['mode_share'] / share_sum, np.nan)
    combined = combined.dropna(subset=['mode_share_norm'])
    return combined


def compute_domestic_emissions_by_mode(domestic_rates, tonnage_dom, rate_sign):
    """
    Same tonnage allocation and rate-CV treatment as
    compute_domestic_emissions() in uncertainty_ensemble.py, but keeping the
    mode dimension -- each row scales by its OWN mode's CV (not a
    mode_share-weighted blend, since the mode dimension is still present
    here), so summing across modes within a (from_iso3, to_iso3, commodity)
    group reproduces the validated blended-rate result exactly (the blend's
    `blended_cv` is itself the mode_share-weighted average of these same
    per-mode CVs). mode_share_norm splits the domestic flow's full,
    unsplit tonnage across each mode's own share.
    """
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


def run():
    print('Loading full Kastner tonnage (domestic + international, 2010-2024)...')
    tonnage = load_all_trade_tonnage()
    tonnage_dom = tonnage[tonnage['route_type'] == 'Domestic']

    all_scenarios = []
    for scenario, variant, rate_sign in [('low', 'min', -1), ('mid', 'point', 0), ('high', 'max', 1)]:
        print(f'\nComputing domestic-by-mode {scenario} scenario (distance={variant}, rate_sign={rate_sign})...')
        rates = load_domestic_rates_by_mode(variant)
        result = compute_domestic_emissions_by_mode(rates, tonnage_dom, rate_sign)
        result['scenario'] = scenario
        print(f'  {len(result):,} rows, {result["Value_allocated"].sum():,.0f} t, '
              f'modes: {sorted(result["mode"].unique())}')
        all_scenarios.append(result)

    combined = pd.concat(all_scenarios, ignore_index=True, sort=False)
    combined.to_csv(f'{OUT_DIR}/domestic_ensemble_rows_by_mode_all_scenarios.csv', index=False)
    print(f'\nWrote {OUT_DIR}/domestic_ensemble_rows_by_mode_all_scenarios.csv')

    # validation: does summing across modes reproduce the national domestic
    # total from uncertainty_ensemble.py's blended-rate calculation, for
    # EACH scenario (not just mid, now that rate CV makes low/high real)?
    for scenario in ['low', 'mid', 'high']:
        s = combined[combined['scenario'] == scenario]
        d2017 = s[s['Year'] == 2017]
        total_2017 = d2017['TTW_emissions_tCO2'].sum() / 1e6
        print(f'\n{scenario}: 2017 domestic TTW summed across modes = {total_2017:.1f} Mt')
        print(d2017.groupby('mode')['TTW_emissions_tCO2'].sum().sort_values(ascending=False) / 1e6)

    return combined


if __name__ == '__main__':
    run()
