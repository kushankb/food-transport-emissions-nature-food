"""
Builds CONSUMER-SIDE (to_iso3) country-level aggregates for the Gravity
(distdecay) model, 2017 and 2019-2023 average, mirroring
build_publication_aggregates.py's PRODUCER-side (from_iso3) build exactly
(same chunked-read pattern, same route_type/scenario grouping, same
per-year-average semantics for the 2019-2023 file).

Needed because country_by_route_type_avg_2019_2023_distdecay.csv (used for
Figures C/C2) is grouped by from_iso3 -- the producing/origin country, NOT
the consuming country -- despite the manuscript's stated consumer
perspective ("we assign transport emissions to the... consumer country").
For domestic flows from_iso3==to_iso3 so this makes no difference, but for
international flows the two can differ enormously (e.g. China: ~9 Mt/yr as
exporter vs. ~60 Mt/yr as importer/consumer, 2019-2023 avg mid scenario).
"""

import os

import pandas as pd

import bigio

BASE = os.path.dirname(os.path.abspath(__file__))
OUT_DIR = f'{BASE}/uncertainty_ensemble'
# Default kept as distdecay (this script was written for it), but the SI
# cross-model figures need consumer-side aggregates for all three models,
# so --model now overrides it.
MODEL = 'distdecay'


def label(tag=''):
    """Filename suffix. --tag cfix selects the 2026-09-26
    commodity-classification-fix run's files instead of the originals."""
    return f'{MODEL}_{tag}' if tag else MODEL


def ensemble_rows_path(tag=''):
    return f'{OUT_DIR}/ensemble_rows_all_scenarios_{label(tag)}.csv'

USECOLS = ['from_iso3', 'to_iso3', 'Year', 'Value_allocated',
           'WTW_emissions_tCO2', 'TTW_emissions_tCO2', 'food_miles_tkm',
           'route_type', 'scenario']
SUM_COLS = ['Value_allocated', 'WTW_emissions_tCO2', 'TTW_emissions_tCO2', 'food_miles_tkm']

AVG_YEARS = set(range(2019, 2024))  # 2019-2023 inclusive


def build(tag=''):
    group_cols = ['to_iso3', 'route_type', 'scenario']
    partials_2017 = []
    partials_avg = []
    n_chunks = 0
    chunks = bigio.read_chunks(ensemble_rows_path(tag), usecols=USECOLS, chunksize=2_000_000)
    for chunk in chunks:
        n_chunks += 1
        sub17 = chunk[chunk['Year'] == 2017]
        if not sub17.empty:
            partials_2017.append(sub17.groupby(group_cols, as_index=False)[SUM_COLS].sum())

        subavg = chunk[chunk['Year'].isin(AVG_YEARS)]
        if not subavg.empty:
            partials_avg.append(subavg.groupby(group_cols, as_index=False)[SUM_COLS].sum())

    print(f'  ({n_chunks} chunks read)')

    combined17 = pd.concat(partials_2017, ignore_index=True)
    final17 = combined17.groupby(group_cols, as_index=False)[SUM_COLS].sum()
    final17 = final17.rename(columns={'Value_allocated': 'Value_t'})
    out17 = f'{OUT_DIR}/consumer_country_by_route_type_2017_{label(tag)}.csv'
    final17.to_csv(out17, index=False)
    print(f'Wrote {out17} ({len(final17):,} rows)')

    combined_avg = pd.concat(partials_avg, ignore_index=True)
    summed_avg = combined_avg.groupby(group_cols, as_index=False)[SUM_COLS].sum()
    n_years = len(AVG_YEARS)
    for c in SUM_COLS:
        summed_avg[c] = summed_avg[c] / n_years
    summed_avg = summed_avg.rename(columns={'Value_allocated': 'Value_t'})
    out_avg = f'{OUT_DIR}/consumer_country_by_route_type_avg_2019_2023_{label(tag)}.csv'
    summed_avg.to_csv(out_avg, index=False)
    print(f'Wrote {out_avg} ({len(summed_avg):,} rows)')

    return final17, summed_avg


if __name__ == '__main__':
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument('--model', choices=['radiation', 'gravity', 'distdecay'],
                        default=MODEL, help='allocation model to aggregate')
    parser.add_argument('--tag', default='',
                        help="variant tag, e.g. 'cfix': reads the tagged ensemble "
                             "rows and writes tagged outputs, leaving originals intact")
    args = parser.parse_args()
    globals()['MODEL'] = args.model  # rebind the module global used by label()

    print('Building CONSUMER-side (to_iso3) country-level aggregates (2017 + 2019-2023 avg), Gravity/distdecay model...')
    print(f'  reading {ensemble_rows_path(args.tag)}')
    country17, country_avg = build(args.tag)

    print('\n=== Validation: national rollup should match the PRODUCER-side national total (same underlying rows, just regrouped) ===')
    c_to = country_avg.groupby(['route_type', 'scenario'], as_index=False)['TTW_emissions_tCO2'].sum()
    c_to['TTW_Mt'] = c_to['TTW_emissions_tCO2'] / 1e6
    print('consumer-side (to_iso3) national rollup, 2019-2023 avg:')
    print(c_to[['route_type', 'scenario', 'TTW_Mt']].to_string(index=False))

    ref = pd.read_csv(f'{OUT_DIR}/country_by_route_type_avg_2019_2023_{label(args.tag)}.csv')
    ref_agg = ref.groupby(['route_type', 'scenario'], as_index=False)['TTW_emissions_tCO2'].sum()
    ref_agg['TTW_Mt'] = ref_agg['TTW_emissions_tCO2'] / 1e6
    print('\nproducer-side (from_iso3) national rollup, 2019-2023 avg (should match exactly -- same total tonnage, just regrouped):')
    print(ref_agg[['route_type', 'scenario', 'TTW_Mt']].to_string(index=False))
