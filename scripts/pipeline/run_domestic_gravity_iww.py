"""
Gravity-model rerun of the domestic pipeline, using the SAME IWW-based
domestic candidate route set (load_domestic_iww_transport(), not the
removed load_domestic_maritime_transport()) as the current radiation-model
run -- built specifically to isolate the gravity-vs-radiation SI
sensitivity comparison (Methodology doc Section 5.8) to exactly one
variable: the flow-allocation function.

Without this rerun, comparing the frozen gravity-model FINAL_* baseline
(which still has domestic maritime as a candidate mode) against the current
radiation-model output (which has IWW instead) would conflate two separate
changes -- allocation model AND domestic candidate-route set -- into a
single reported "gravity vs radiation" gap, misattributing part of the IWW
swap's effect to the allocation-model choice. This script exists purely to
avoid that conflation; it is not a replacement for the original frozen
gravity-model baseline, which remains the validated benchmark against the
production pipeline (Methodology doc Section 4) and is left untouched.

Identical in every respect to run_domestic_merged_with_selfloop.py --
same commodity loop, same self-loop construction, same population-weight
fallback for self-loop rows missing production_weight -- except every call
to create_flow_propensity_radiation() is replaced with
create_flow_propensity() (the original gravity model: production-share x
population-share, no distance/cost term). Output goes to sibling
directories with a `_gravity_iww` suffix so nothing here overwrites either
the frozen gravity-model FINAL_* baseline or the current radiation-model
merged_real_with_selfloop{,_min,_max} directories.
"""
import sys as _sys, os as _os
_sys.path.insert(0, _os.path.dirname(_os.path.dirname(_os.path.abspath(__file__))))
import config

import glob
import os
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from Aggregation_emissions_merged import (  # noqa: E402
    SUPPLY_PATH,
    load_supply_weights,
    load_domestic_land_transport,
    load_domestic_iww_transport,
    apply_reefer_factors,
    create_flow_propensity,
    weighted_trade_cost,
    blend_modes_for_flow_propensity,
    expand_modes_after_flow_propensity,
)

from build_self_loop_rows import build_self_loop_rows  # noqa: E402

DEMAND_PATH = str(config.SUPPLY_DIR.parent / 'Demand_allocated' / 'Demand_subnationalFoodGroup.csv')
OUT_BASE = _os.path.dirname(_os.path.abspath(__file__))


def load_population_fallback():
    demand = pd.read_csv(DEMAND_PATH, usecols=['ID', 'foodgroup1', 'normalized_weight'])
    demand = demand.drop_duplicates(subset=['foodgroup1', 'ID'])
    return demand


def aggregate_with_selfloop_fallback_gravity(commodity_name, commodity_file, transport_data, pop_fallback_for_commodity):
    """
    Same as run_domestic_merged_with_selfloop.py's aggregate_with_selfloop_fallback(),
    with create_flow_propensity_radiation() swapped for create_flow_propensity().
    """
    weights = load_supply_weights(commodity_file)
    covered_ids = set(weights['ID'])

    pop_map = dict(zip(pop_fallback_for_commodity['ID'], pop_fallback_for_commodity['normalized_weight']))

    is_local = transport_data['mode'] == 'local'
    needs_fallback = is_local & ~transport_data['from_id'].isin(covered_ids)
    n_fallback = needs_fallback.sum()

    if n_fallback > 0:
        fallback_rows = pd.DataFrame({
            'ID': transport_data.loc[needs_fallback, 'from_id'].unique()
        })
        fallback_rows['production_weight'] = fallback_rows['ID'].map(pop_map).fillna(0.001)
        fallback_rows['population_weight'] = fallback_rows['ID'].map(pop_map).fillna(0.001)
        fallback_rows['iso3'] = np.nan
        weights = pd.concat([weights, fallback_rows], ignore_index=True, sort=False)
        weights = weights.drop_duplicates(subset='ID', keep='first')

    transport_data = apply_reefer_factors(transport_data, commodity_name)

    # Phase 1: collapse road/rail/IWW candidates per admin-pair into one
    # FAF5-weighted blended row so origin-selection sees a single,
    # mode-unbiased cost (self-loop rows pass through unchanged).
    transport_data, mode_detail = blend_modes_for_flow_propensity(transport_data, commodity_name)

    origin_weights = weights[['ID', 'production_weight']].rename(columns={'ID': 'from_id', 'production_weight': 'prod_weight'})
    dest_weights = weights[['ID', 'population_weight']].rename(columns={'ID': 'to_id', 'population_weight': 'pop_weight'})

    transport_with_weights = (transport_data
                               .merge(origin_weights, on='from_id', how='left')
                               .merge(dest_weights, on='to_id', how='left'))
    transport_with_weights['prod_weight'] = transport_with_weights['prod_weight'].fillna(0.001)
    transport_with_weights['pop_weight'] = transport_with_weights['pop_weight'].fillna(0.001)

    transport_with_utility = create_flow_propensity(transport_with_weights, metric_O='prod_weight', metric_D='pop_weight')

    # Phase 2: split each blended row's flow_utility back across the modes
    # that fed it, using the same FAF5 weights, reattaching each mode's own
    # real (unblended) rate.
    transport_with_utility = expand_modes_after_flow_propensity(transport_with_utility, mode_detail)

    bil_trade_cost = (transport_with_utility.groupby(['from_iso3', 'to_iso3', 'mode'])
                       .apply(weighted_trade_cost, include_groups=False).reset_index())
    mode_shares = (transport_with_utility.groupby(['from_iso3', 'to_iso3', 'mode'])['flow_utility']
                   .sum().reset_index().rename(columns={'flow_utility': 'mode_share'}))
    bil_trade_cost = bil_trade_cost.merge(mode_shares, on=['from_iso3', 'to_iso3', 'mode'])
    bil_trade_cost['commodity'] = commodity_name

    return bil_trade_cost, n_fallback


def aggregate_transport_for_commodity_gravity(commodity_name, commodity_file, transport_data, mode_name):
    """
    Mirrors Aggregation_emissions_merged.py's aggregate_transport_for_commodity(),
    with create_flow_propensity_radiation() swapped for create_flow_propensity().
    Used for the no-self-loop mode only (kept for parity with
    run_domestic_merged_with_selfloop.py's structure, not used by run()
    below since this SI comparison only needs the with-self-loop variants).
    """
    transport_data = apply_reefer_factors(transport_data, commodity_name)
    weights = load_supply_weights(commodity_file)

    origin_weights = weights[['ID', 'production_weight']].rename(columns={'ID': 'from_id', 'production_weight': 'prod_weight'})
    dest_weights = weights[['ID', 'population_weight']].rename(columns={'ID': 'to_id', 'population_weight': 'pop_weight'})

    transport_with_weights = (transport_data
                               .merge(origin_weights, on='from_id', how='left')
                               .merge(dest_weights, on='to_id', how='left'))
    transport_with_weights['prod_weight'] = transport_with_weights['prod_weight'].fillna(0.001)
    transport_with_weights['pop_weight'] = transport_with_weights['pop_weight'].fillna(0.001)

    transport_with_utility = create_flow_propensity(transport_with_weights, metric_O='prod_weight', metric_D='pop_weight')

    bil_trade_cost = (transport_with_utility.groupby(['from_iso3', 'to_iso3', 'mode'])
                       .apply(weighted_trade_cost, include_groups=False).reset_index())
    mode_shares = (transport_with_utility.groupby(['from_iso3', 'to_iso3', 'mode'])['flow_utility']
                   .sum().reset_index().rename(columns={'flow_utility': 'mode_share'}))
    bil_trade_cost = bil_trade_cost.merge(mode_shares, on=['from_iso3', 'to_iso3', 'mode'])
    bil_trade_cost['commodity'] = commodity_name

    return bil_trade_cost


def run(out_dir, distance_variant='point'):
    os.makedirs(out_dir, exist_ok=True)

    print('Loading real domestic land transport (Demand_connections)...')
    domestic_land = load_domestic_land_transport()
    print('Loading real domestic IWW transport (Transport_cost)...')
    domestic_iww = load_domestic_iww_transport()

    pop_fallback = load_population_fallback()
    self_loops = build_self_loop_rows()
    if distance_variant != 'point':
        for metric in ['distance_km', 'WTW_kgCO2_t', 'TTW_kgCO2_t']:
            self_loops[metric] = self_loops[f'{metric}_{distance_variant}']
    print(f'  self_loop_rows ({distance_variant}): {len(self_loops):,} admin units')

    commodity_files = sorted(glob.glob(f'{SUPPLY_PATH}/*.csv'))
    print(f'Running {len(commodity_files)} commodities (gravity model, IWW-based domestic) -> {out_dir}\n')

    fallback_log = []
    for f in commodity_files:
        commodity_name = os.path.basename(f).replace('.csv', '')

        all_domestic = pd.concat([domestic_land, domestic_iww, self_loops], ignore_index=True, sort=False)
        all_domestic = all_domestic.replace(np.nan, 0)
        all_domestic = all_domestic.sort_values('trade_USD_t').drop_duplicates(
            subset=['from_id', 'to_id', 'mode'], keep='first'
        ).reset_index(drop=True)

        pop_fallback_c = pop_fallback[pop_fallback['foodgroup1'] == commodity_name]
        result, n_fallback = aggregate_with_selfloop_fallback_gravity(commodity_name, f, all_domestic, pop_fallback_c)
        fallback_log.append({'commodity': commodity_name, 'n_selfloop_population_fallback': n_fallback})

        out_file = f'{out_dir}/transport_statistics_domestic_{commodity_name}.csv'
        result.to_csv(out_file, index=False)
        print(f'  {commodity_name}: {len(result)} rows -> {os.path.basename(out_file)}')

    pd.DataFrame(fallback_log).to_csv(f'{out_dir}/selfloop_population_fallback_log.csv', index=False)
    print(f'\nDone. Wrote {len(commodity_files)} commodity files to {out_dir}')


if __name__ == '__main__':
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument('--distance-variant', choices=['point', 'min', 'max'], default='point')
    parser.add_argument('--out-dir', default=None)
    args = parser.parse_args()

    default_dir = f'{OUT_BASE}/merged_gravity_iww_with_selfloop' + (
        '' if args.distance_variant == 'point' else f'_{args.distance_variant}'
    )
    run(out_dir=args.out_dir or default_dir, distance_variant=args.distance_variant)
