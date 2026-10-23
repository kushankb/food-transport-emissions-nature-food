"""
Builds country- and commodity-level aggregates for the publication figures,
parametrized by allocation model (radiation/gravity/distdecay) -- generalizes
build_publication_aggregates.py (which only covered the current radiation
model) to all three models in the 3-way sensitivity showcase (Methodology
doc Section 5.8), on the IWW-complete international footing (Section 2.1b).

Both 2017 and the 2019-2023 average are built, matching the existing
publication notebook's Figs A (2017) and B-E (2019-2023 average)
conventions, so per-model and cross-model figures are directly comparable
to the existing radiation-only publication notebook.

model='radiation' re-derives from ensemble_rows_all_scenarios.csv (the
production/current file) rather than ensemble_rows_all_scenarios_radiation.csv,
since uncertainty_ensemble_by_model.py's radiation run reproduces the same
numbers -- reusing the pre-existing file avoids a redundant ~9.5GB re-read
where the already-built current-methodology numbers are equivalent.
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

USECOLS = ['from_iso3', 'commodity', 'Year', 'Value_allocated',
           'WTW_emissions_tCO2', 'TTW_emissions_tCO2', 'food_miles_tkm',
           'route_type', 'scenario']
SUM_COLS = ['Value_allocated', 'WTW_emissions_tCO2', 'TTW_emissions_tCO2', 'food_miles_tkm']

AVG_YEARS = set(range(2019, 2024))  # 2019-2023 inclusive, matching FINAL_*_avg_2019_2023 naming


def label_for(model, tag=''):
    """Suffix used on every output filename (and on tagged input filenames)."""
    return f'{model}_{tag}' if tag else model


def ensemble_rows_for(model, tag=''):
    if tag:
        return f'{OUT_DIR}/ensemble_rows_all_scenarios_{label_for(model, tag)}.csv'
    return ENSEMBLE_ROWS_PATH[model]


def build(model, group_col, out_name_2017, out_name_avg, tag=''):
    ensemble_rows = ensemble_rows_for(model, tag)
    group_cols = [group_col, 'route_type', 'scenario']
    partials_2017 = []
    partials_avg = []
    n_chunks = 0
    chunks = bigio.read_chunks(ensemble_rows, usecols=USECOLS, chunksize=2_000_000)
    for chunk in chunks:
        n_chunks += 1
        sub17 = chunk[chunk['Year'] == 2017]
        if not sub17.empty:
            partials_2017.append(sub17.groupby(group_cols, as_index=False)[SUM_COLS].sum())

        subavg = chunk[chunk['Year'].isin(AVG_YEARS)]
        if not subavg.empty:
            partials_avg.append(subavg.groupby(group_cols, as_index=False)[SUM_COLS].sum())

    print(f'  ({n_chunks} chunks read from {ensemble_rows})')

    combined17 = pd.concat(partials_2017, ignore_index=True)
    final17 = combined17.groupby(group_cols, as_index=False)[SUM_COLS].sum()
    final17 = final17.rename(columns={'Value_allocated': 'Value_t'})
    final17.to_csv(f'{OUT_DIR}/{out_name_2017}', index=False)
    print(f'Wrote {OUT_DIR}/{out_name_2017} ({len(final17):,} rows)')

    combined_avg = pd.concat(partials_avg, ignore_index=True)
    summed_avg = combined_avg.groupby(group_cols, as_index=False)[SUM_COLS].sum()
    n_years = len(AVG_YEARS)
    for c in SUM_COLS:
        summed_avg[c] = summed_avg[c] / n_years
    summed_avg = summed_avg.rename(columns={'Value_allocated': 'Value_t'})
    summed_avg.to_csv(f'{OUT_DIR}/{out_name_avg}', index=False)
    print(f'Wrote {OUT_DIR}/{out_name_avg} ({len(summed_avg):,} rows)')

    return final17, summed_avg


def run(model, tag=''):
    print(f'=== Building country-level aggregates for {model} (2017 + 2019-2023 avg) ===')
    country17, country_avg = build(
        model, 'from_iso3',
        f'country_by_route_type_2017_{label_for(model, tag)}_v2.csv',
        f'country_by_route_type_avg_2019_2023_{label_for(model, tag)}.csv',
        tag=tag,
    )
    print(f'=== Building commodity-level aggregates for {model} (2017 + 2019-2023 avg) ===')
    commodity17, commodity_avg = build(
        model, 'commodity',
        f'commodity_by_route_type_2017_{label_for(model, tag)}_v2.csv',
        f'commodity_by_route_type_avg_2019_2023_{label_for(model, tag)}.csv',
        tag=tag,
    )

    print(f'\n=== {model}: validation, national rollup, 2019-2023 avg, country vs commodity ===')
    c1 = country_avg.groupby(['route_type', 'scenario'], as_index=False)['TTW_emissions_tCO2'].sum()
    c2 = commodity_avg.groupby(['route_type', 'scenario'], as_index=False)['TTW_emissions_tCO2'].sum()
    c1['TTW_Mt'] = c1['TTW_emissions_tCO2'] / 1e6
    c2['TTW_Mt'] = c2['TTW_emissions_tCO2'] / 1e6
    print('country-derived:')
    print(c1[['route_type', 'scenario', 'TTW_Mt']].to_string(index=False))
    print('commodity-derived:')
    print(c2[['route_type', 'scenario', 'TTW_Mt']].to_string(index=False))

    return country17, country_avg, commodity17, commodity_avg


if __name__ == '__main__':
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument('--model', choices=['radiation', 'gravity', 'distdecay'], required=True)
    parser.add_argument('--tag', default='', help="variant tag, e.g. 'cfix': suffixes every input path and every output filename so a corrected run coexists with the original")
    args = parser.parse_args()
    run(args.model, tag=args.tag)
