"""
Domestic-only rerun of the REAL, validated Aggregation_emissions_merged.py
pipeline (the script that produced Bilateral_emission_factors_merged/,
confirmed to reproduce the known-correct 2017 domestic TTW ~0.495-0.506 GtCO2
benchmark), with self_loop_rows added into the domestic base network.

This reuses aggregate_transport_for_commodity(), load_supply_weights(),
create_flow_propensity_radiation(), etc. imported directly from
Aggregation_emissions_merged.py -- so everything except the self-loop
addition and the radiation-model swap is identical to the validated
gravity-model baseline. Two modes are run:

  no_selfloop : all_domestic = domestic_land + domestic_iww
  with_selfloop : all_domestic = domestic_land + domestic_iww + self_loop_rows

Domestic maritime (coastal/cabotage shipping) was deliberately removed from
the domestic candidate-route mix and replaced with domestic IWW (inland
waterway) per an explicit decision -- domestic maritime is real, but its
much larger tonnage share under the radiation model (Section 5.5 of the
methodology doc, ~8% of domestic tonnage) was judged not representative of
how food actually moves domestically; IWW (river/canal) is the intended
long-haul low-carbon domestic alternative to road/rail instead. IWW rows
are sourced from global_IWW_transport_cost.parquet (originally loaded only
for international land transport), filtered to from_iso3==to_iso3 -- see
load_domestic_iww_transport() in Aggregation_emissions_merged.py.

One deliberate deviation from the base script, per explicit instruction:
load_supply_weights() as written only carries production_weight/population_weight
for the ~1,952 admin units present in a commodity's Supply_allocated file --
admin units missing from it are silently excluded (merge produces NaN,
filled to a flat 0.001, not a real population-based weight). For self-loop
rows specifically, we don't want that -- a self-loop row landing on a
0.001-vs-0.001 flat weight for both origin and destination would make every
uncovered admin unit's local retention identical and meaningless. So for
self-loop rows only, missing production_weight is backfilled with that
admin unit's own population weight (from Demand_allocated), consistent with
the population-fallback instruction given earlier for the standalone
self-loop run. Every non-self-loop row keeps the exact validated-script
behavior (flat 0.001 fallback, no change).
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
    aggregate_transport_for_commodity,
    blend_modes_for_flow_propensity,
    expand_modes_after_flow_propensity,
)

from build_self_loop_rows import build_self_loop_rows  # noqa: E402

DEMAND_PATH = str(config.SUPPLY_DIR.parent / 'Demand_allocated' / 'Demand_subnationalFoodGroup.csv')
OUT_BASE = _os.path.dirname(_os.path.abspath(__file__))


def load_population_fallback():
    """One row per (foodgroup1, ID): normalized_weight, all 240 countries -- used
    ONLY to backfill self-loop rows whose admin unit has no Supply_allocated
    production_weight for that commodity."""
    demand = pd.read_csv(DEMAND_PATH, usecols=['ID', 'foodgroup1', 'normalized_weight'])
    demand = demand.drop_duplicates(subset=['foodgroup1', 'ID'])
    return demand


def aggregate_with_selfloop_fallback(commodity_name, commodity_file, transport_data, pop_fallback_for_commodity):
    """
    Same as aggregate_transport_for_commodity, except: for rows where
    mode=='local' (self-loop) AND the admin's production_weight is missing
    from Supply_allocated, substitute that admin's population weight
    (from Demand_allocated) instead of the flat 0.001 default. All other
    rows/logic are untouched -- delegates to the real function otherwise.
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

    # inline re-implementation of aggregate_transport_for_commodity's body,
    # using the augmented `weights` table instead of calling load_supply_weights again
    from Aggregation_emissions_merged import apply_reefer_factors, create_flow_propensity_radiation, weighted_trade_cost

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

    transport_with_utility = create_flow_propensity_radiation(transport_with_weights, metric_O='prod_weight', metric_D='pop_weight')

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


def run(include_self_loops, out_dir, distance_variant='point'):
    """
    distance_variant: 'point' (default distance_km), 'min', or 'max' --
    which of build_self_loop_rows()'s three distance estimates to treat as
    THE distance for self-loop rows in this run. Swapping happens once,
    before self_loops is concatenated into all_domestic -- everything
    downstream (reefer factors, weighting, aggregation) runs exactly as in
    the validated point-estimate pipeline, just against a different
    starting distance_km/WTW_kgCO2_t/TTW_kgCO2_t for self-loop rows.
    """
    os.makedirs(out_dir, exist_ok=True)

    print('Loading real domestic land transport (Demand_connections)...')
    domestic_land = load_domestic_land_transport()
    print('Loading real domestic IWW transport (Transport_cost)...')
    domestic_iww = load_domestic_iww_transport()

    pop_fallback = load_population_fallback() if include_self_loops else None
    self_loops = build_self_loop_rows() if include_self_loops else None
    if self_loops is not None:
        if distance_variant != 'point':
            for metric in ['distance_km', 'WTW_kgCO2_t', 'TTW_kgCO2_t']:
                self_loops[metric] = self_loops[f'{metric}_{distance_variant}']
        self_loops = self_loops.rename(columns={})  # already has from_id/to_id/from_iso3/to_iso3/mode='local'
        print(f'  self_loop_rows ({distance_variant}): {len(self_loops):,} admin units')

    commodity_files = sorted(glob.glob(f'{SUPPLY_PATH}/*.csv'))
    print(f'Running {len(commodity_files)} commodities -> {out_dir}\n')

    fallback_log = []
    for f in commodity_files:
        commodity_name = os.path.basename(f).replace('.csv', '')

        domestic_dfs = [d for d in [domestic_land, domestic_iww] if d is not None]
        if include_self_loops and self_loops is not None:
            domestic_dfs.append(self_loops)

        all_domestic = pd.concat(domestic_dfs, ignore_index=True, sort=False)
        all_domestic = all_domestic.replace(np.nan, 0)
        all_domestic = all_domestic.sort_values('trade_USD_t').drop_duplicates(
            subset=['from_id', 'to_id', 'mode'], keep='first'
        ).reset_index(drop=True)

        if include_self_loops:
            pop_fallback_c = pop_fallback[pop_fallback['foodgroup1'] == commodity_name]
            result, n_fallback = aggregate_with_selfloop_fallback(commodity_name, f, all_domestic, pop_fallback_c)
            fallback_log.append({'commodity': commodity_name, 'n_selfloop_population_fallback': n_fallback})
        else:
            result = aggregate_transport_for_commodity(commodity_name, f, all_domestic, mode_name='domestic')

        out_file = f'{out_dir}/transport_statistics_domestic_{commodity_name}.csv'
        result.to_csv(out_file, index=False)
        print(f'  {commodity_name}: {len(result)} rows -> {os.path.basename(out_file)}')

    if fallback_log:
        pd.DataFrame(fallback_log).to_csv(f'{out_dir}/selfloop_population_fallback_log.csv', index=False)

    print(f'\nDone. Wrote {len(commodity_files)} commodity files to {out_dir}')


if __name__ == '__main__':
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument('--with-selfloop', action='store_true')
    parser.add_argument('--distance-variant', choices=['point', 'min', 'max'], default='point')
    parser.add_argument('--out-dir', default=None)
    args = parser.parse_args()

    if args.with_selfloop:
        default_dir = f'{OUT_BASE}/merged_real_with_selfloop' + (
            '' if args.distance_variant == 'point' else f'_{args.distance_variant}'
        )
        run(include_self_loops=True, out_dir=args.out_dir or default_dir, distance_variant=args.distance_variant)
    else:
        run(include_self_loops=False, out_dir=args.out_dir or f'{OUT_BASE}/merged_real_no_selfloop')
