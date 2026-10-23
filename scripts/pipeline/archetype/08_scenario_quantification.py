"""
Step 8 (spec Section 8): quantify the theoretical emissions implications
of selected interventions, as SCENARIO ANALYSES -- not forecasts. Every
scenario states its simplifying assumption explicitly.

Three scenarios implemented, chosen because they're the ones directly
quantifiable from data already in this pipeline (mode-specific intensities,
route-type emissions) without new data collection:

  A. Mode shift (air -> maritime): most relevant to Group 4 (highest air
     share of any cluster) and Group 3. Savings = shifted tonnage x
     (air_intensity - maritime_intensity), at each mode's OWN observed
     emission intensity for that cluster.
  B. Road decarbonization: most relevant to Group 2 (56% road share, 78%
     of global transport emissions). Savings = road emissions x reduction
     fraction, at 25/50/100% (full electrification + clean grid).
  C. Sourcing-distance reduction: most relevant to Group 3 (longest
     distances, highest import dependence). Savings assumes emissions
     scale LINEARLY with distance (holding tonnage and mode mix fixed) --
     a simplifying first-order assumption stated explicitly; the true
     relationship includes fixed components (port handling, loading) that
     don't scale with distance, so this likely OVER-estimates savings at
     high reduction fractions.

A 4th scenario (regionalization / bilateral alternative-supplier
identification, spec Section 8) is NOT implemented here -- it requires a
full per-country-per-commodity nearest-alternative-supplier search across
the bilateral trade data, a substantially larger undertaking than A-C.
Flagged as a natural extension, not silently skipped.
"""
import os

import numpy as np
import pandas as pd

OUT_DIR = os.path.dirname(os.path.abspath(__file__))
ENSEMBLE_DIR = f'{OUT_DIR}/../uncertainty_ensemble'

SHIFT_FRACTIONS = [0.25, 0.50, 1.00]
ROAD_REDUCTION_FRACTIONS = [0.25, 0.50, 1.00]
DISTANCE_REDUCTION_FRACTIONS = [0.10, 0.25, 0.50]


def load_group_mode_data():
    assignment = pd.read_csv(f'{OUT_DIR}/step5_country_group_assignment.csv', index_col=0)
    modal = pd.read_csv(f'{ENSEMBLE_DIR}/country_modal_split_avg_2019_2023_distdecay.csv')
    modal = modal.replace({'mode': {'local': 'road'}})
    modal = modal.merge(assignment[['group']], left_on='to_iso3', right_index=True, how='inner')
    by_group_mode = modal.groupby(['group', 'mode'])[['Value_t', 'TTW_emissions_tCO2']].sum()
    return by_group_mode, assignment


def scenario_a_air_to_maritime(by_group_mode):
    rows = []
    for group in by_group_mode.index.get_level_values('group').unique():
        g = by_group_mode.loc[group]
        if 'air' not in g.index or 'maritime' not in g.index or g.loc['air', 'Value_t'] == 0:
            continue
        air_tonnage = g.loc['air', 'Value_t']
        air_intensity = g.loc['air', 'TTW_emissions_tCO2'] * 1000 / air_tonnage  # kg CO2/t
        maritime_intensity = g.loc['maritime', 'TTW_emissions_tCO2'] * 1000 / g.loc['maritime', 'Value_t'] \
            if 'maritime' in g.index and g.loc['maritime', 'Value_t'] > 0 else np.nan
        for frac in SHIFT_FRACTIONS:
            shifted_t = air_tonnage * frac
            old_em = shifted_t * air_intensity / 1000  # t CO2
            new_em = shifted_t * maritime_intensity / 1000
            savings_tCO2 = old_em - new_em
            rows.append({
                'group': group, 'shift_fraction': frac,
                'air_tonnage_shifted_t': shifted_t,
                'air_intensity_kgCO2_per_t': air_intensity,
                'maritime_intensity_kgCO2_per_t': maritime_intensity,
                'savings_tCO2': savings_tCO2, 'savings_MtCO2': savings_tCO2 / 1e6,
            })
    return pd.DataFrame(rows)


def scenario_b_road_decarbonization(by_group_mode):
    rows = []
    for group in by_group_mode.index.get_level_values('group').unique():
        g = by_group_mode.loc[group]
        if 'road' not in g.index:
            continue
        road_emissions_tCO2 = g.loc['road', 'TTW_emissions_tCO2']
        for frac in ROAD_REDUCTION_FRACTIONS:
            savings = road_emissions_tCO2 * frac
            rows.append({
                'group': group, 'reduction_fraction': frac,
                'road_emissions_baseline_MtCO2': road_emissions_tCO2 / 1e6,
                'savings_MtCO2': savings / 1e6,
            })
    return pd.DataFrame(rows)


def scenario_c_distance_reduction(assignment):
    df = pd.read_csv(f'{OUT_DIR}/country_indicators_raw.csv').set_index('iso3')
    df = df.join(assignment[['group']], how='inner')
    df['intl_emissions_tCO2'] = df['international_share_emissions'] * df['TTW_total_tCO2']

    rows = []
    for group in df['group'].unique():
        sub = df[df['group'] == group]
        intl_emissions = sub['intl_emissions_tCO2'].sum()
        for frac in DISTANCE_REDUCTION_FRACTIONS:
            # simplifying assumption: emissions scale linearly with distance
            # (see module docstring) -- likely an upper-bound estimate of
            # savings, since fixed handling/loading emissions don't scale
            savings = intl_emissions * frac
            rows.append({
                'group': group, 'distance_reduction_fraction': frac,
                'international_emissions_baseline_MtCO2': intl_emissions / 1e6,
                'savings_MtCO2_upper_bound': savings / 1e6,
            })
    return pd.DataFrame(rows)


if __name__ == '__main__':
    by_group_mode, assignment = load_group_mode_data()

    print('=== Scenario A: Air -> Maritime mode shift ===')
    a = scenario_a_air_to_maritime(by_group_mode)
    pd.set_option('display.width', 200)
    print(a.round(3).to_string(index=False))
    a.to_csv(f'{OUT_DIR}/step8_scenario_A_air_to_maritime.csv', index=False)

    print('\n=== Scenario B: Road decarbonization ===')
    b = scenario_b_road_decarbonization(by_group_mode)
    print(b.round(3).to_string(index=False))
    b.to_csv(f'{OUT_DIR}/step8_scenario_B_road_decarbonization.csv', index=False)

    print('\n=== Scenario C: Sourcing-distance reduction (international, linear-scaling assumption) ===')
    c = scenario_c_distance_reduction(assignment)
    print(c.round(3).to_string(index=False))
    c.to_csv(f'{OUT_DIR}/step8_scenario_C_distance_reduction.csv', index=False)

    print('\n=== Cross-scenario summary at a representative (50%) intervention level ===')
    a50 = a[a['shift_fraction'] == 0.5].set_index('group')['savings_MtCO2']
    b50 = b[b['reduction_fraction'] == 0.5].set_index('group')['savings_MtCO2']
    c25 = c[c['distance_reduction_fraction'] == 0.25].set_index('group')['savings_MtCO2_upper_bound']
    summary = pd.DataFrame({
        'A_air_to_maritime_50pct_MtCO2': a50,
        'B_road_decarb_50pct_MtCO2': b50,
        'C_distance_minus25pct_MtCO2_upper': c25,
    }).round(2)
    print(summary)
    summary.to_csv(f'{OUT_DIR}/step8_cross_scenario_summary.csv')

    print('\nNOTE: Scenario D (regionalization / alternative closer suppliers) not implemented -- '
          'requires a full bilateral nearest-supplier search, out of scope for this pass.')
    print('\nWrote step8_scenario_A/B/C csvs, step8_cross_scenario_summary.csv')
