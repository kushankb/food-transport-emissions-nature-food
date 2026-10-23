"""
Reconstructs merged_real_with_selfloop{,_min,_max}_blended_rates.csv (and
merged_real_no_selfloop_blended_rates.csv) from the raw per-commodity
transport_statistics_domestic_*.csv files that run_domestic_merged_with_selfloop.py
writes to each merged_real_with_selfloop{suffix}/ directory.

No producer script for these files existed in the repo (verified by search);
logic reverse-engineered from the existing (stale, pre-radiation-model)
merged_real_with_selfloop_blended_rates.csv, confirmed to be an exact
mode_share-weighted average of TTW_kgCO2_t / WTW_kgCO2_t / distance_km,
collapsed from one-row-per-mode to one row per (from_iso3, to_iso3, commodity)
-- matching uncertainty_ensemble.py's load_domestic_rates() docstring
("already blended to a single row per group") and its Value_mode = Value
(unsplit) treatment of domestic flows.

Also emits `blended_cv`: a mode_share-weighted average of each contributing
mode's own MOMO-derived emission-rate CV (MODE_CV in uncertainty_ensemble.py),
so domestic Thread-1 (rate) uncertainty can be applied to the blended rate
without the double-counting problem an earlier version had (that version
applied road's CV to every domestic row regardless of its true mode mix --
see uncertainty_ensemble.py's compute_domestic_emissions() docstring history).
`local` (self-loop) rows use road's CV, since self-loop rates are themselves
derived entirely from each country's own road rates (see the methodology
doc's modal-reclassification note, Section 5.4).
"""

import glob
import os

import pandas as pd

BASE = os.path.dirname(os.path.abspath(__file__))

# Mirrors MODE_CV in uncertainty_ensemble.py -- kept as a separate constant
# here (rather than imported) so this script has no dependency on the ensemble
# module. 'local' (self-loop) uses road's CV since self-loop rates are
# road-cost constructs (see module docstring above).
MODE_CV = {
    'road': 0.1718,
    'rail': 0.4304,
    'IWW': 0.0633,
    'local': 0.1718,  # self-loop rates are road-derived -- see docstring
}


def blend_directory(directory, out_path):
    files = sorted(glob.glob(f'{directory}/transport_statistics_domestic_*.csv'))
    if not files:
        print(f'  no files found in {directory}, skipping')
        return
    frames = []
    for f in files:
        df = pd.read_csv(f)
        df = df[df['from_iso3'] == df['to_iso3']].copy()
        if not df.empty:
            frames.append(df[['from_iso3', 'to_iso3', 'commodity', 'mode',
                               'distance_km', 'TTW_kgCO2_t', 'WTW_kgCO2_t', 'mode_share']])
    combined = pd.concat(frames, ignore_index=True, sort=False)
    combined['mode_cv'] = combined['mode'].map(MODE_CV).fillna(0.0)

    def weighted_avg(g):
        w = g['mode_share']
        wsum = w.sum()
        if wsum == 0:
            return pd.Series({'TTW_kgCO2_t': float('nan'), 'WTW_kgCO2_t': float('nan'),
                               'distance_km': float('nan'), 'blended_cv': float('nan')})
        return pd.Series({
            'TTW_kgCO2_t': (g['TTW_kgCO2_t'] * w).sum() / wsum,
            'WTW_kgCO2_t': (g['WTW_kgCO2_t'] * w).sum() / wsum,
            'distance_km': (g['distance_km'] * w).sum() / wsum,
            'blended_cv': (g['mode_cv'] * w).sum() / wsum,
        })

    blended = (combined.groupby(['from_iso3', 'to_iso3', 'commodity'])
                        .apply(weighted_avg, include_groups=False)
                        .reset_index())
    blended = blended[['from_iso3', 'to_iso3', 'commodity', 'TTW_kgCO2_t', 'WTW_kgCO2_t', 'distance_km', 'blended_cv']]
    blended.to_csv(out_path, index=False)
    print(f'  wrote {out_path} ({len(blended):,} rows)')


if __name__ == '__main__':
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument('--dirs', nargs='+', default=[
        'merged_real_with_selfloop',
        'merged_real_with_selfloop_min',
        'merged_real_with_selfloop_max',
    ], help='Subdirectory names (relative to this script) to blend')
    args = parser.parse_args()

    for d in args.dirs:
        directory = os.path.join(BASE, d)
        out_path = os.path.join(BASE, f'{d}_blended_rates.csv')
        print(f'Blending {d} -> {os.path.basename(out_path)}')
        blend_directory(directory, out_path)
