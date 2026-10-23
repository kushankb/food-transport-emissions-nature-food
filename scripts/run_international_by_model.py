"""
Reruns the international portion (land/air/maritime, all 83 commodities) of
process_all_commodities() with a chosen flow-propensity allocation function
substituted in place of the shared aggregate_transport_for_commodity()'s
hardcoded create_flow_propensity_radiation() call -- without editing that
shared production function, which must stay on the radiation model for the
primary/manuscript methodology (mirrors how run_domestic_gravity_iww.py
avoided editing the shared domestic aggregation path).

Used for the 3-way gravity / distance-decay-gravity / radiation SI
sensitivity comparison (Methodology doc Section 5.8). All three models now
use load_land_transport_international(), which was just fixed to also
include global_IWW_transport_cost.parquet's international (from_iso3 !=
to_iso3) rows -- a real, previously-unused data source (Section 2.1b) --
so this rerun applies to ALL THREE models equally, not just the new one.
Radiation's own international rerun (model='radiation') regenerates the
PRIMARY manuscript output in place (Bilateral_emission_factors_merged/) --
a backup was taken first at
Bilateral_emission_factors_merged_radiation_baseline_pre_iww_fix/.
Gravity's and distance-decay's reruns write to new, clearly-named
directories and do not touch any existing output.
"""

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).parent))
from Aggregation_emissions_merged import (  # noqa: E402
    SUPPLY_PATH,
    load_supply_weights,
    load_land_transport_international,
    load_air_transport_international,
    load_maritime_transport_international,
    apply_reefer_factors,
    weighted_trade_cost,
    is_bulk_commodity,
    PERISHABLE_COMMODITIES,
    create_flow_propensity,
    create_flow_propensity_radiation,
    create_flow_propensity_distance_decay,
)

ALLOCATION_FUNCS = {
    'gravity': create_flow_propensity,
    'radiation': create_flow_propensity_radiation,
    'distdecay': create_flow_propensity_distance_decay,
}


def aggregate_transport_for_commodity_with_model(commodity_name, commodity_file, transport_data, mode_name, allocation_func):
    """
    Mirrors Aggregation_emissions_merged.py's aggregate_transport_for_commodity(),
    with the flow-propensity function swapped for the given model.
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

    transport_with_utility = allocation_func(transport_with_weights, metric_O='prod_weight', metric_D='pop_weight')

    if 'mode' in transport_with_utility.columns:
        bil_trade_cost = (transport_with_utility
                           .groupby(['from_iso3', 'to_iso3', 'mode'])
                           .apply(weighted_trade_cost, include_groups=False)
                           .reset_index())
        mode_shares = (transport_with_utility
                        .groupby(['from_iso3', 'to_iso3', 'mode'])['flow_utility']
                        .sum().reset_index().rename(columns={'flow_utility': 'mode_share'}))
        bil_trade_cost = bil_trade_cost.merge(mode_shares, on=['from_iso3', 'to_iso3', 'mode'])
    else:
        bil_trade_cost = (transport_with_utility
                           .groupby(['from_iso3', 'to_iso3'])
                           .apply(weighted_trade_cost, include_groups=False)
                           .reset_index())

    bil_trade_cost['commodity'] = commodity_name
    return bil_trade_cost


def run(model, out_dir, test_mode=False):
    allocation_func = ALLOCATION_FUNCS[model]
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    print(f'Model: {model}')
    print('Loading international land transport (road+rail+IWW)...')
    land = load_land_transport_international()
    print('Loading international air transport...')
    air = load_air_transport_international()
    print('Loading international maritime transport (both bulk variants)...')
    maritime_cache = {
        True: load_maritime_transport_international(use_bulk=True),
        False: load_maritime_transport_international(use_bulk=False),
    }

    commodity_files = sorted(SUPPLY_PATH.glob('*.csv'))
    if test_mode:
        commodity_files = commodity_files[:1]
        print(f'TEST MODE: only {commodity_files[0].name}')

    print(f'Running {len(commodity_files)} commodities -> {out_dir}\n')

    for commodity_file in commodity_files:
        commodity_name = commodity_file.stem
        use_bulk = is_bulk_commodity(commodity_name)
        print(f'{commodity_name} (bulk={use_bulk}, perishable={commodity_name in PERISHABLE_COMMODITIES})')

        if land is not None:
            transport_bilateral = land[land['from_iso3'] != land['to_iso3']].copy()
            result = aggregate_transport_for_commodity_with_model(
                commodity_name, commodity_file, transport_bilateral, 'land', allocation_func)
            result.to_csv(out_dir / f'transport_statistics_land_{commodity_name}.csv', index=False)

        if air is not None:
            transport_bilateral = air[air['from_iso3'] != air['to_iso3']].copy()
            result = aggregate_transport_for_commodity_with_model(
                commodity_name, commodity_file, transport_bilateral, 'air', allocation_func)
            result.to_csv(out_dir / f'transport_statistics_air_{commodity_name}.csv', index=False)

        maritime_data = maritime_cache[use_bulk]
        if maritime_data is not None:
            transport_bilateral = maritime_data[maritime_data['from_iso3'] != maritime_data['to_iso3']].copy()
            result = aggregate_transport_for_commodity_with_model(
                commodity_name, commodity_file, transport_bilateral, 'maritime', allocation_func)
            result.to_csv(out_dir / f'transport_statistics_maritime_{commodity_name}.csv', index=False)

        print(f'  done: {commodity_name}')

    print(f'\nDone. Wrote {len(commodity_files)} commodities x up to 3 modes to {out_dir}')


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--model', choices=list(ALLOCATION_FUNCS.keys()), required=True)
    parser.add_argument('--out-dir', required=True)
    parser.add_argument('--test', action='store_true')
    args = parser.parse_args()
    run(args.model, args.out_dir, test_mode=args.test)
