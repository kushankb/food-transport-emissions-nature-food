"""
Builds modal (by-mode) aggregates for the publication figures' Figure B,
parametrized by allocation model (radiation/gravity/distdecay) --
generalizes build_publication_modal_aggregates.py to all three models in
the 3-way sensitivity showcase (Methodology doc Section 5.8), on the
IWW-complete international footing (Section 2.1b).

Domestic: derived from domestic_{model}_ensemble_rows_by_mode_all_scenarios.csv
(build_domestic_modal_by_model.py's output), which already has all years
and the current mode set (local/road/rail/IWW -- no maritime), one row set
per model.

International: derived from ensemble_rows_all_scenarios_{model}.csv
(chunked read; international rows already carry `mode` in
{road, rail, maritime, air, IWW}).

model='radiation' reuses ensemble_rows_all_scenarios.csv (the production
file) and domestic_ensemble_rows_by_mode_all_scenarios.csv (the existing
domestic modal file) rather than the newer _radiation-suffixed
equivalents, since they are numerically equivalent and this avoids a
redundant ~9.5GB re-read.
"""

import os

import pandas as pd

import bigio

BASE = os.path.dirname(os.path.abspath(__file__))
OUT_DIR = f'{BASE}/uncertainty_ensemble'

ENSEMBLE_ROWS_PATH = {
    'radiation': f'{OUT_DIR}/ensemble_rows_all_scenarios.csv',
    'gravity': f'{OUT_DIR}/ensemble_rows_all_scenarios_gravity.csv',
    'distdecay': f'{OUT_DIR}/ensemble_rows_all_scenarios_distdecay.csv',
}

DOMESTIC_MODAL_PATH = {
    'radiation': f'{OUT_DIR}/domestic_ensemble_rows_by_mode_all_scenarios.csv',
    'gravity': f'{OUT_DIR}/domestic_gravity_ensemble_rows_by_mode_all_scenarios.csv',
    'distdecay': f'{OUT_DIR}/domestic_distdecay_ensemble_rows_by_mode_all_scenarios.csv',
}

AVG_YEARS = set(range(2019, 2024))
GROUP_COLS = ['route_type', 'mode', 'scenario']
SUM_COLS = ['Value_allocated', 'WTW_emissions_tCO2', 'TTW_emissions_tCO2', 'food_miles_tkm']


def label_for(model, tag=''):
    """Suffix used on every output filename (and on tagged input filenames)."""
    return f'{model}_{tag}' if tag else model


def ensemble_rows_for(model, tag=''):
    if tag:
        return f'{OUT_DIR}/ensemble_rows_all_scenarios_{label_for(model, tag)}.csv'
    return ENSEMBLE_ROWS_PATH[model]


def domestic_modal_for(model, tag=''):
    if tag:
        return f'{OUT_DIR}/domestic_{label_for(model, tag)}_ensemble_rows_by_mode_all_scenarios.csv'
    return DOMESTIC_MODAL_PATH[model]


def build_domestic(model, tag=''):
    df = bigio.read_big(domestic_modal_for(model, tag))
    df['Year'] = df['Year'].astype(int)

    d17 = df[df['Year'] == 2017].groupby(GROUP_COLS, as_index=False)[SUM_COLS].sum()
    d17 = d17.rename(columns={'Value_allocated': 'Value_t'})

    davg = df[df['Year'].isin(AVG_YEARS)].groupby(GROUP_COLS, as_index=False)[SUM_COLS].sum()
    for c in SUM_COLS:
        davg[c] = davg[c] / len(AVG_YEARS)
    davg = davg.rename(columns={'Value_allocated': 'Value_t'})

    return d17, davg


def build_international(model, tag=''):
    ensemble_rows = ensemble_rows_for(model, tag)
    usecols = ['route_type', 'mode', 'Year', 'Value_allocated',
               'WTW_emissions_tCO2', 'TTW_emissions_tCO2', 'food_miles_tkm', 'scenario']
    partials_17 = []
    partials_avg = []
    n_chunks = 0
    chunks = bigio.read_chunks(ensemble_rows, usecols=usecols, chunksize=2_000_000)
    for chunk in chunks:
        n_chunks += 1
        sub = chunk[chunk['route_type'] == 'International']
        sub17 = sub[sub['Year'] == 2017]
        if not sub17.empty:
            partials_17.append(sub17.groupby(GROUP_COLS, as_index=False)[SUM_COLS].sum())
        subavg = sub[sub['Year'].isin(AVG_YEARS)]
        if not subavg.empty:
            partials_avg.append(subavg.groupby(GROUP_COLS, as_index=False)[SUM_COLS].sum())
    print(f'  ({n_chunks} chunks read from {ensemble_rows})')

    i17 = pd.concat(partials_17, ignore_index=True).groupby(GROUP_COLS, as_index=False)[SUM_COLS].sum()
    i17 = i17.rename(columns={'Value_allocated': 'Value_t'})

    iavg = pd.concat(partials_avg, ignore_index=True).groupby(GROUP_COLS, as_index=False)[SUM_COLS].sum()
    for c in SUM_COLS:
        iavg[c] = iavg[c] / len(AVG_YEARS)
    iavg = iavg.rename(columns={'Value_allocated': 'Value_t'})

    return i17, iavg


def run(model, tag=''):
    print(f'=== {model}: building domestic modal aggregates ===')
    dom17, dom_avg = build_domestic(model, tag)
    print(f'=== {model}: building international modal aggregates (chunked read) ===')
    intl17, intl_avg = build_international(model, tag)

    by_mode_17 = pd.concat([dom17, intl17], ignore_index=True)
    by_mode_avg = pd.concat([dom_avg, intl_avg], ignore_index=True)

    out17 = f'{OUT_DIR}/by_mode_route_type_2017_{label_for(model, tag)}.csv'
    outavg = f'{OUT_DIR}/by_mode_route_type_avg_2019_2023_{label_for(model, tag)}.csv'
    by_mode_17.to_csv(out17, index=False)
    by_mode_avg.to_csv(outavg, index=False)
    print(f'Wrote {out17} ({len(by_mode_17)} rows)')
    print(f'Wrote {outavg} ({len(by_mode_avg)} rows)')

    print(f'\n=== {model}: 2017 mid scenario, by route_type/mode ===')
    print(by_mode_17[by_mode_17.scenario == 'mid'][['route_type', 'mode', 'TTW_emissions_tCO2']]
          .assign(Mt=lambda d: d['TTW_emissions_tCO2'] / 1e6)[['route_type', 'mode', 'Mt']]
          .to_string(index=False))

    print(f'\n=== {model}: validation, national rollup vs national_by_route_type_2017_{model}.csv ===')
    check17 = by_mode_17.groupby(['route_type', 'scenario'], as_index=False)['TTW_emissions_tCO2'].sum()
    check17['TTW_Mt'] = check17['TTW_emissions_tCO2'] / 1e6
    print(check17[['route_type', 'scenario', 'TTW_Mt']].to_string(index=False))

    return by_mode_17, by_mode_avg


if __name__ == '__main__':
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument('--model', choices=['radiation', 'gravity', 'distdecay'], required=True)
    parser.add_argument('--tag', default='', help="variant tag, e.g. 'cfix': suffixes every input path and every output filename so a corrected run coexists with the original")
    args = parser.parse_args()
    run(args.model, tag=args.tag)
