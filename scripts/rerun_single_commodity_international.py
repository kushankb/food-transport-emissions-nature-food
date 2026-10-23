"""
Re-run the international stage for ONE named commodity, overwriting just that
commodity's three output files in an existing output directory.

Exists because a classification change discovered mid-run only affects the
commodities whose class actually changed -- re-running all 83 to fix one is
~4 h of waste. The long-running job holds its imported BULK/PERISHABLE lists
in memory, so a file edit cannot reach it; this re-runs the affected commodity
afterwards with the corrected lists.

First use (2026-09-26): 'Sugar (Raw Equivalent)' was produced as dry bulk by
the in-flight distdecay run, then reverted to general cargo. See the NOT-bulk
note in Aggregation_emissions_merged.py.

Usage:
  python3 rerun_single_commodity_international.py --model distdecay \
      --out-dir <...>/Bilateral_emission_factors_merged_distdecay_iww_cfix \
      --commodity 'Sugar (Raw Equivalent)'
"""
import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))
from Aggregation_emissions_merged import (  # noqa: E402
    SUPPLY_PATH,
    load_land_transport_international,
    load_air_transport_international,
    load_maritime_transport_international,
    is_bulk_commodity,
    PERISHABLE_COMMODITIES,
    validate_commodity_class_lists,
)
from run_international_by_model import (  # noqa: E402
    ALLOCATION_FUNCS,
    aggregate_transport_for_commodity_with_model,
)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--model', choices=list(ALLOCATION_FUNCS.keys()), required=True)
    ap.add_argument('--out-dir', required=True)
    ap.add_argument('--commodity', required=True,
                    help="commodity name without .csv, e.g. 'Sugar (Raw Equivalent)'")
    a = ap.parse_args()

    validate_commodity_class_lists()
    out_dir = Path(a.out_dir)
    if not out_dir.exists():
        sys.exit(f'output dir does not exist: {out_dir}')

    commodity_file = SUPPLY_PATH / f'{a.commodity}.csv'
    if not commodity_file.exists():
        sys.exit(f'no supply file for commodity: {commodity_file}')

    use_bulk = is_bulk_commodity(a.commodity)
    print(f'model={a.model}  commodity={a.commodity}')
    print(f'  bulk={use_bulk}  perishable={a.commodity in PERISHABLE_COMMODITIES}')
    print(f'  -> {out_dir}')

    allocation_func = ALLOCATION_FUNCS[a.model]

    print('\nLoading international land transport...')
    land = load_land_transport_international()
    print('Loading international air transport...')
    air = load_air_transport_international()
    print(f'Loading international maritime transport (bulk={use_bulk})...')
    maritime = load_maritime_transport_international(use_bulk=use_bulk)

    for mode_name, data in [('land', land), ('air', air), ('maritime', maritime)]:
        if data is None:
            print(f'  {mode_name}: no data, skipped')
            continue
        bilateral = data[data['from_iso3'] != data['to_iso3']].copy()
        result = aggregate_transport_for_commodity_with_model(
            a.commodity, commodity_file, bilateral, mode_name, allocation_func)
        out_file = out_dir / f'transport_statistics_{mode_name}_{a.commodity}.csv'
        result.to_csv(out_file, index=False)
        print(f'  wrote {out_file.name} ({len(result):,} rows)')

    print('\nDone.')


if __name__ == '__main__':
    main()
