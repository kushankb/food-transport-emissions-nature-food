"""
Full domestic+international low/mid/high uncertainty ensemble, parametrized
by allocation model (radiation/gravity/distdecay) -- the 3-way SI sensitivity
showcase (Methodology doc Section 5.8). Unlike uncertainty_ensemble_gravity_iww.py
(which only reran domestic and reused radiation's international figures on the
assumption international was untouched by the IWW fix), this script reruns
BOTH domestic and international per model, since the IWW gap fix
(Aggregation_emissions_merged.py's load_land_transport_international()) means
all three models' international figures shifted, not just the new model's.

Reuses every computational function from uncertainty_ensemble.py unchanged
(load_all_trade_tonnage, load_baci_mode_shares, load_international_rates,
build_cheapest_mode_fallback, compute_international_emissions,
compute_domestic_emissions) -- only the two *source paths* are swapped per
model: the international rate directory (INTL_DIR equivalent) and the
domestic blended-rates path (BASE/merged_{model}_iww_with_selfloop{variant}_blended_rates.csv).

radiation's INTL_DIR is Bilateral_emission_factors_merged/ (the production
directory, already IWW-complete post-rerun) and its domestic variant uses
merged_real_with_selfloop{variant}_blended_rates.csv unchanged (radiation was
always the "real" pipeline's domestic output) -- so model='radiation' here
reproduces uncertainty_ensemble.py's own run() output, included for
completeness/cross-checking, not as a new computation.
"""
import sys as _sys, os as _os
_sys.path.insert(0, _os.path.dirname(_os.path.dirname(_os.path.abspath(__file__))))
import config

import os

import pandas as pd

import bigio

import uncertainty_ensemble as ue

BASE = ue.BASE
OUT_DIR = f'{BASE}/uncertainty_ensemble'

INTL_DIRS = {
    'radiation': str(config.OUTPUT_DIR / 'bilateral_emission_factors'),
    'gravity': str(config.OUTPUT_DIR / 'bilateral_emission_factors_gravity'),
    'distdecay': str(config.OUTPUT_DIR / 'bilateral_emission_factors_distdecay'),
}

DOMESTIC_DIR_PREFIX = {
    'radiation': str(config.OUTPUT_DIR / 'bilateral_emission_factors'),
    'gravity': str(config.OUTPUT_DIR / 'bilateral_emission_factors_gravity'),
    'distdecay': str(config.OUTPUT_DIR / 'bilateral_emission_factors_distdecay'),
}


def intl_dir_for(model, tag=''):
    """Model's international rate dir, with an optional variant tag appended.

    --tag cfix points every source AND every output at the parallel
    commodity-classification-fix run, so it coexists with the original
    outputs instead of overwriting them (see build_kastner_item_classification.py).
    """
    return INTL_DIRS[model] + (f'_{tag}' if tag else '')


def domestic_prefix_for(model, tag=''):
    return DOMESTIC_DIR_PREFIX[model] + (f'_{tag}' if tag else '')


def label_for(model, tag=''):
    """Suffix used on every output filename."""
    return f'{model}_{tag}' if tag else model


def load_international_rates_for_model(model, tag=''):
    """Same logic as uncertainty_ensemble.load_international_rates(), pointed at model's own INTL_DIR."""
    orig_intl_dir = ue.INTL_DIR
    ue.INTL_DIR = intl_dir_for(model, tag)
    try:
        return ue.load_international_rates()
    finally:
        ue.INTL_DIR = orig_intl_dir


def load_domestic_rates_for_model(model, variant, tag=''):
    suffix = '' if variant == 'point' else f'_{variant}'
    path = f'{BASE}/{domestic_prefix_for(model, tag)}{suffix}_blended_rates.csv'
    df = pd.read_csv(path)
    df['route_type'] = 'Domestic'
    df['mode_share'] = 1.0
    return df


def compute_scenario_for_model(model, scenario, tonnage, baci_shares, international_rates, tag=''):
    distance_variant = {'low': 'min', 'mid': 'point', 'high': 'max'}[scenario]
    rate_sign = {'low': -1, 'mid': 0, 'high': 1}[scenario]

    domestic_rates = load_domestic_rates_for_model(model, distance_variant, tag)

    tonnage_dom = tonnage[tonnage['route_type'] == 'Domestic']
    tonnage_intl = tonnage[tonnage['route_type'] == 'International']

    dom = ue.compute_domestic_emissions(domestic_rates, tonnage_dom, rate_sign)
    intl = ue.compute_international_emissions(international_rates, baci_shares, tonnage_intl, rate_sign)

    combined = pd.concat([dom, intl], ignore_index=True, sort=False)
    combined['scenario'] = scenario
    return combined


def run(model, tonnage=None, baci_shares=None, tag=''):
    os.makedirs(OUT_DIR, exist_ok=True)

    if tonnage is None:
        print('Loading full Kastner tonnage (domestic + international, 2010-2024)...')
        tonnage = ue.load_all_trade_tonnage()
    if baci_shares is None:
        print('Loading BACI mode shares (international mode split)...')
        baci_shares = ue.load_baci_mode_shares()

    label = label_for(model, tag)
    print(f'Loading international route-level rates for model={model} ({intl_dir_for(model, tag)})...')
    international_rates = load_international_rates_for_model(model, tag)
    print(f'  {len(international_rates):,} route rows')

    all_scenarios = []
    for scenario in ['low', 'mid', 'high']:
        print(f'\nComputing {model} {scenario} scenario...')
        result = compute_scenario_for_model(model, scenario, tonnage, baci_shares, international_rates, tag)
        print(f'  {len(result):,} matched rows, {result["Value_allocated"].sum():,.0f} t')
        all_scenarios.append(result)

    combined = pd.concat(all_scenarios, ignore_index=True, sort=False)
    # ~8.5 GB as CSV; snappy parquet is several times smaller and makes the
    # downstream column-subset reads faster. See bigio.py.
    _rows_path = bigio.write_big(combined, f'{OUT_DIR}/ensemble_rows_all_scenarios_{label}.csv')
    print(f'Wrote {_rows_path}')
    combined['Year'] = combined['Year'].astype(int)

    def summarize(df, group_cols):
        cols = group_cols + ['scenario'] if group_cols else ['scenario']
        return df.groupby(cols, as_index=False).agg(
            Value_t=('Value_allocated', 'sum'),
            WTW_emissions_tCO2=('WTW_emissions_tCO2', 'sum'),
            TTW_emissions_tCO2=('TTW_emissions_tCO2', 'sum'),
            food_miles_tkm=('food_miles_tkm', 'sum'),
        )

    national_by_route = summarize(combined, ['route_type'])
    national_by_route.to_csv(f'{OUT_DIR}/national_by_route_type_pooled_{label}.csv', index=False)

    national_total = summarize(combined, [])
    national_total.to_csv(f'{OUT_DIR}/national_total_pooled_{label}.csv', index=False)

    d17 = combined[combined['Year'] == 2017]
    national_2017 = summarize(d17, [])
    national_2017.to_csv(f'{OUT_DIR}/national_total_2017_{label}.csv', index=False)

    country_2017 = summarize(d17, ['from_iso3', 'route_type'])
    country_2017.to_csv(f'{OUT_DIR}/country_by_route_type_2017_{label}.csv', index=False)

    commodity_2017 = summarize(d17, ['commodity', 'route_type'])
    commodity_2017.to_csv(f'{OUT_DIR}/commodity_by_route_type_2017_{label}.csv', index=False)

    print(f'\nWrote {model} ensemble outputs to {OUT_DIR}\n')
    print(f'=== {model}: national totals by route_type, pooled 2010-2024, low/mid/high (Mt CO2) ===')
    pivot = national_by_route.pivot(index='route_type', columns='scenario', values='TTW_emissions_tCO2') / 1e6
    pivot = pivot[['low', 'mid', 'high']]
    print(pivot.round(1))

    print(f'\n=== {model}: national total 2017, TTW (Mt CO2) ===')
    pivot17 = national_2017.set_index('scenario')['TTW_emissions_tCO2'] / 1e6
    print(pivot17[['low', 'mid', 'high']].round(1))

    return combined, national_by_route, national_total


if __name__ == '__main__':
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument('--model', choices=['radiation', 'gravity', 'distdecay'], required=True)
    parser.add_argument('--tag', default='',
                        help="variant tag, e.g. 'cfix': suffixes the international "
                             "rate dir, the domestic blended-rates prefix, and every "
                             "output filename, so a corrected run does not overwrite "
                             "the original outputs")
    args = parser.parse_args()
    run(args.model, tag=args.tag)
