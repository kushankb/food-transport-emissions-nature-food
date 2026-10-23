"""
Splits international maritime's TTW_emissions_tCO2 into its hinterland
(road+rail legs) and corridor (the sea leg itself, `_int` column) components,
per allocation model, for SI Fig XM-2's two-shade maritime segments.

uncertainty_ensemble.py's compute_international_emissions() already merges
each route row's leg-level TTW_kgCO2_t_road/_rail/_int columns (selected by
load_international_rates()) against Value_allocated before collapsing to a
single TTW_emissions_tCO2 -- this script reuses that same merged frame
(rather than duplicating the BACI/route-share logic) and additionally sums
the leg-level components, restricted to mode == 'maritime' rows, at the mid
scenario (rate_sign=0) and both 2017 and the 2019-2023 average.

Only maritime is split here (not air, which has the identical _road/_rail/_int
structure) since Fig XM-2 was asked for maritime specifically.
"""

import os

import pandas as pd

import uncertainty_ensemble as ue
from uncertainty_ensemble_by_model import (INTL_DIRS, intl_dir_for, label_for,
                                           load_international_rates_for_model)

BASE = ue.BASE
OUT_DIR = f'{BASE}/uncertainty_ensemble'

AVG_YEARS = set(range(2019, 2024))


def compute_maritime_split(model, international_rates, baci_shares, tonnage_intl):
    """Mirrors compute_international_emissions() but keeps the leg columns and mid-scenario (rate_sign=0) only."""
    cheapest_fallback = ue.build_cheapest_mode_fallback(international_rates)

    trade_mode = tonnage_intl.merge(baci_shares, on=['from_iso3', 'to_iso3', 'Item_Code'], how='left')
    trade_mode = trade_mode.rename(columns={'Transport_Commodity': 'commodity'})
    trade_mode = trade_mode.merge(cheapest_fallback, on=['from_iso3', 'to_iso3', 'commodity'], how='left')
    trade_mode['MODE'] = trade_mode['MODE'].fillna(trade_mode['MODE_fallback'])
    trade_mode['mode_share'] = trade_mode['mode_share'].fillna(1.0)
    trade_mode = trade_mode.dropna(subset=['MODE'])
    trade_mode['Value_mode'] = trade_mode['Value'] * trade_mode['mode_share']

    merged = international_rates.merge(
        trade_mode,
        left_on=['from_iso3', 'to_iso3', 'commodity', 'transport_mode'],
        right_on=['from_iso3', 'to_iso3', 'commodity', 'MODE'],
        how='inner'
    )
    merged = merged[merged['mode'] == 'maritime'].copy()
    merged['Value_allocated'] = merged['Value_mode'] * merged['route_share_norm']

    # mid scenario only: rate_sign=0, so scale=1 (leg_cv drops out)
    merged['TTW_hinterland_tCO2'] = (
        (merged['TTW_kgCO2_t_road'].fillna(0) + merged['TTW_kgCO2_t_rail'].fillna(0))
        * merged['Value_allocated'] / 1000
    )
    merged['TTW_corridor_tCO2'] = merged['TTW_kgCO2_t_int'].fillna(0) * merged['Value_allocated'] / 1000

    return merged[['Year', 'TTW_hinterland_tCO2', 'TTW_corridor_tCO2']]


def run(model, tonnage=None, baci_shares=None, tag=''):
    if tonnage is None:
        print('Loading full Kastner tonnage...')
        tonnage = ue.load_all_trade_tonnage()
    if baci_shares is None:
        print('Loading BACI mode shares...')
        baci_shares = ue.load_baci_mode_shares()
    tonnage_intl = tonnage[tonnage['route_type'] == 'International']

    print(f'Loading international rates for {model} ({intl_dir_for(model, tag)})...')
    international_rates = load_international_rates_for_model(model, tag)

    print(f'Computing maritime hinterland/corridor split for {model}...')
    split = compute_maritime_split(model, international_rates, baci_shares, tonnage_intl)
    split['Year'] = split['Year'].astype(int)

    d17 = split[split['Year'] == 2017][['TTW_hinterland_tCO2', 'TTW_corridor_tCO2']].sum()
    davg = split[split['Year'].isin(AVG_YEARS)][['TTW_hinterland_tCO2', 'TTW_corridor_tCO2']].sum() / len(AVG_YEARS)

    out = pd.DataFrame({
        'period': ['2017', 'avg_2019_2023'],
        'TTW_hinterland_tCO2': [d17['TTW_hinterland_tCO2'], davg['TTW_hinterland_tCO2']],
        'TTW_corridor_tCO2': [d17['TTW_corridor_tCO2'], davg['TTW_corridor_tCO2']],
    })
    out_path = f'{OUT_DIR}/maritime_hinterland_split_{label_for(model, tag)}.csv'
    out.to_csv(out_path, index=False)
    print(f'Wrote {out_path}')
    print(out)
    return out


if __name__ == '__main__':
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument('--model', choices=['radiation', 'gravity', 'distdecay'], required=True)
    parser.add_argument('--tag', default='', help="variant tag, e.g. 'cfix'")
    args = parser.parse_args()
    run(args.model, tag=args.tag)
