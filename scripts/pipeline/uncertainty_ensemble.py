"""
Joint low/mid/high uncertainty ensemble combining:
  Thread 1 -- emission-rate uncertainty (mode-specific CV, applies to every
              row, domestic and international)
  Thread 2 -- self-loop distance uncertainty (min/point/max geodesic
              distance, applies ONLY to domestic self-loop rows)

Per Methodology_Transport_Uncertainty_Bounds.md Section 4: three scenarios
(low/mid/high) are run, each fully correlated within itself (every row moves
to its bound together, not independently) -- a plausible-range method, not a
per-row Monte Carlo confidence interval.

  low:  self-loop distance = min (domestic self-loop rows only);
        every row's WTW/TTW_kgCO2_t scaled by (1 - mode_cv)
  mid:  self-loop distance = point; rate = point (unscaled)
  high: self-loop distance = max (domestic self-loop rows only);
        every row's WTW/TTW_kgCO2_t scaled by (1 + mode_cv)

Covers BOTH domestic (from_iso3==to_iso3) and international (from_iso3!=to_iso3)
flows, using the same real Aggregation_emissions_merged.py-derived domestic
rates (Section 3 of the methodology note) and the existing real international
Bilateral_emission_factors_merged/ land/air/maritime files.

Mode CVs (Thread 1), per Methodology_Transport_Uncertainty_Bounds.md:
  road:      0.1718 (between-country, MOMO)
  rail:      0.4304 (diesel; electric is unmeasured, diesel used as the
             conservative non-zero CV for all rail rows -- see caveat below)
  maritime:  container 0.0180, dry bulk 0.0080, general cargo 0.0108
             (author-supplied, vessel fuel-consumption regression) --
             transport_statistics files don't carry a vessel-type column, so
             the mean of the three (0.0123) is used as a single maritime CV
  air:       0.0537 (author-supplied, between-country MOMO)

CAVEAT: rail's electric-powertrain uncertainty is unmeasured (flagged
`uncertainty_understated` in the source tables) due to a MOMO data gap
(Energy_use=0 for all BEV rows). Using diesel's CV for every rail row is a
conservative stand-in, not a true rail uncertainty -- countries with
significant electrified rail will have their TRUE uncertainty understated by
this ensemble. This matches the caveat already documented in
Methodology_Transport_Uncertainty_Bounds.md Section 5, item 1.
"""
import sys as _sys, os as _os
_sys.path.insert(0, _os.path.dirname(_os.path.dirname(_os.path.abspath(__file__))))
import config

import glob
import os
import sys

import numpy as np
import pandas as pd

import bigio

BASE = _os.path.dirname(_os.path.abspath(__file__))
INTL_DIR = str(config.OUTPUT_DIR / 'bilateral_emission_factors')
KASTNER_PATH = str(config.KASTNER_RDS)
ITEM_CODE_XLSX = str(config.KASTNER_METADATA)
LOOKUP_PATH = str(config.TRADE_TRANSPORT_LOOKUP)

OUT_DIR = f'{BASE}/uncertainty_ensemble'

MODE_CV = {
    'road': 0.1718,
    'rail': 0.4304,  # diesel CV used as conservative stand-in; see module docstring
    'maritime': (0.0180 + 0.0080 + 0.0108) / 3,  # mean of container/dry bulk/general cargo
    'air': 0.0537,
    'IWW': 0.0633,  # same MOMO between-country CV used for domestic IWW (build_blended_rates.py)
}


def load_all_trade_tonnage():
    """
    Full Kastner tonnage (domestic + international), same join chain as the
    main consumption notebook and as comparison_isolated's domestic-only
    version, but WITHOUT the from_iso3==to_iso3 filter -- covers all flows.
    """
    import pyreadr

    trade = pyreadr.read_r(KASTNER_PATH)[None]
    trade = pd.DataFrame(trade)
    trade = trade.rename(columns={
        'Consumer.Country': 'Consumer_Country_Code',
        'Producer.Country': 'Producer_Country_Code',
        'primary.equivalents': 'Value',
        'Item.Code': 'Item_Code',
    })
    trade['Consumer_Country_Code'] = trade['Consumer_Country_Code'].astype(str)
    trade['Producer_Country_Code'] = trade['Producer_Country_Code'].astype(str)
    trade['Item_Code'] = trade['Item_Code'].round(0).astype('Int64').astype(str)

    country_code = pd.read_excel(ITEM_CODE_XLSX, sheet_name='Country Codes', skiprows=2)[['Country Code', 'ISO3 Code']]
    country_code['Country Code'] = country_code['Country Code'].astype(str)

    trade = trade.merge(country_code, left_on='Consumer_Country_Code', right_on='Country Code', how='left')
    trade = trade.rename(columns={'ISO3 Code': 'to_iso3'}).drop(columns=['Country Code'])
    trade = trade.merge(country_code, left_on='Producer_Country_Code', right_on='Country Code', how='left')
    trade = trade.rename(columns={'ISO3 Code': 'from_iso3'}).drop(columns=['Country Code'])
    trade = trade.dropna(subset=['to_iso3', 'from_iso3'])

    item_code = pd.read_excel(ITEM_CODE_XLSX, sheet_name='Item Codes', skiprows=2)
    item_code['Item Code'] = item_code['Item Code'].astype(str)
    trade = trade.merge(item_code[['Item Code', 'Item']], left_on='Item_Code', right_on='Item Code', how='left')
    trade = trade.rename(columns={'Item': 'commodity_name'}).drop(columns=['Item Code'])
    trade = trade[trade['commodity_name'].notna()].copy()

    lookup = pd.read_csv(LOOKUP_PATH)
    lookup['Item_Code'] = lookup['Item_Code'].round(0).astype('Int64').astype(str)
    trade = trade.merge(lookup[['Item_Code', 'Transport_Commodity']], on='Item_Code', how='left')

    trade = trade[trade['Transport_Commodity'].notna()].copy()
    # keep Item_Code (needed for the BACI mode-split join, which keys on
    # Item_Code, not the coarser Transport_Commodity) alongside the
    # Transport_Commodity aggregation used for the rate-table join
    trade = trade.groupby(['from_iso3', 'to_iso3', 'Transport_Commodity', 'Item_Code', 'Year'], as_index=False)['Value'].sum()
    trade['route_type'] = np.where(trade['from_iso3'] == trade['to_iso3'], 'Domestic', 'International')
    return trade


BACI_PATHS = [
    str(config.BACI_DIR / 'baci_mode_prediction_2015_HS6.csv'),
    str(config.BACI_DIR / 'baci_mode_prediction_2020_HS6.csv'),
    str(config.BACI_DIR / 'baci_mode_prediction_2022_HS6.csv'),
]
FAO_HS_KEY_PATH = str(config.BACI_DIR / 'FAO_Item_Code_HS12_key.csv')
TRADE_TO_FAO_CONCORDANCE_PATH = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def load_baci_mode_shares():
    """
    Replicates the REAL production pipeline's BACI mode-split logic from
    Consumption_based_emission_clean_modified_baci_modes_final.ipynb, which
    achieves 82.2% BACI coverage (baci_coverage_summary.csv) -- far higher
    than a naive single-level HS6 join (an earlier version of this function
    reached only ~24% after fixing two parsing bugs, still well short of the
    real pipeline). Two things the real notebook does that a naive HS6-only
    join does not:

      1. CASCADING match: HS6 -> HS4 -> HS2 fallback. BACI trade rows that
         don't match any FAO item at the HS6 level are retried at HS4, then
         HS2, before being left unmatched -- catching many more items at a
         coarser (but still meaningful) commodity resolution.
      2. HAND-CURATED Trade-Item-Code -> FAO-Item-Code concordance
         (TRADE_TO_FAO_CONCORDANCE.py, TRADE_TO_FAO_MAPPING dict): 208
         entries (189 automatic exact Item_Code matches + 19 manually
         researched), used to bridge Kastner's own Item_Code space to the
         FAO_Item_Code_HS12_key.csv Item_Code space where they don't already
         align 1:1. A pure HS6-parsing approach has no equivalent of this
         manual layer and cannot reach the same coverage.

    Also uses THREE BACI years (2015/2020/2022), not just 2020 --
    concatenated and deduplicated on (iso3_O, iso3_D, hs6, hs4, hs2) keeping
    the LATEST year's value where multiple years have the same key.
    """
    # --- Load and dedupe BACI across all three years, latest wins ---
    dfs = []
    for path in BACI_PATHS:
        d = pd.read_csv(path)
        d['_source_year'] = path.split('_')[-2]
        dfs.append(d)
    df_baci = pd.concat(dfs, ignore_index=True)
    key_cols = ['iso3_O', 'iso3_D', 'hs6', 'hs4', 'hs2']
    df_baci = df_baci.sort_values('_source_year').drop_duplicates(subset=key_cols, keep='last')
    df_baci = df_baci.drop(columns=['_source_year'])
    df_baci = df_baci.rename(columns={'iso3_O': 'from_iso3', 'iso3_D': 'to_iso3', 'hs6': 'HS6'})
    df_baci = df_baci.rename(columns={'hs4': 'HS4', 'hs2': 'HS2'})
    df_baci['HS6'] = df_baci['HS6'].astype(str)
    df_baci = df_baci.drop_duplicates(subset=['from_iso3', 'to_iso3', 'HS6', 'HS4', 'HS2'])

    # --- Build the FAO-side HS6/HS4/HS2 -> Item_Code table ---
    df_concordance = pd.read_csv(FAO_HS_KEY_PATH)
    df_concordance['Item Code'] = df_concordance['Item Code'].astype('int64')
    df_concordance['HS12 Code'] = df_concordance['HS12 Code'].astype('string')

    df_fao = df_concordance[['Item Code', 'HS12 Code']].dropna(subset=['HS12 Code'])
    df_fao = df_fao.assign(HS12_Code=df_fao['HS12 Code'].str.split(',')).explode('HS12_Code')
    df_fao['HS12_Code'] = df_fao['HS12_Code'].str.replace('.', '', regex=False).str.replace(' ', '', regex=False).str.strip()
    df_fao = df_fao[df_fao['HS12_Code'].str.isdigit()]

    df_fao['HS2'] = df_fao['HS12_Code'].str[:2].astype(int)
    df_fao['HS4'] = df_fao['HS12_Code'].str[:4].astype(int)
    df_fao['HS6'] = df_fao['HS12_Code'].str[:6].astype(int)
    df_fao = df_fao[df_fao['HS2'] > 0]

    df_hs6_fao = df_fao[['Item Code', 'HS6', 'HS4', 'HS2']].drop_duplicates().reset_index(drop=True)
    df_hs6_fao = df_hs6_fao.rename(columns={'Item Code': 'Item_Code'})
    df_hs6_fao['Item_Code'] = df_hs6_fao['Item_Code'].astype('string')
    df_hs6_fao['HS6'] = df_hs6_fao['HS6'].astype(str)
    df_hs6_fao['HS4'] = df_hs6_fao['HS4'].astype(str)
    df_hs6_fao['HS2'] = df_hs6_fao['HS2'].astype(str)

    # --- Cascading match: HS6 -> HS4 -> HS2 ---
    matched_hs6 = df_baci[df_baci['HS6'].isin(df_hs6_fao['HS6'])].copy()
    unmatched_hs6 = df_baci[~df_baci['HS6'].isin(df_hs6_fao['HS6'])].copy()

    hs4_lookup = df_hs6_fao.drop_duplicates(subset='HS4')[['HS4', 'Item_Code']]
    matched_hs4 = unmatched_hs6[unmatched_hs6['HS4'].isin(hs4_lookup['HS4'])].copy()
    unmatched_hs4 = unmatched_hs6[~unmatched_hs6['HS4'].isin(hs4_lookup['HS4'])].copy()

    hs2_lookup = df_hs6_fao.drop_duplicates(subset='HS2')[['HS2', 'Item_Code']]
    matched_hs2 = unmatched_hs4[unmatched_hs4['HS2'].isin(hs2_lookup['HS2'])].copy()

    df_merged_hs6 = matched_hs6.merge(df_hs6_fao.drop_duplicates(subset='HS6')[['HS6', 'Item_Code']], on='HS6', how='left')
    df_merged_hs4 = matched_hs4.merge(hs4_lookup, on='HS4', how='left')
    df_merged_hs2 = matched_hs2.merge(hs2_lookup, on='HS2', how='left')

    df_baci_fao = pd.concat([df_merged_hs6, df_merged_hs4, df_merged_hs2], ignore_index=True)
    # keep highest-quantity match per (from_iso3, to_iso3, Item_Code) where a
    # BACI row's HS6/HS4/HS2 matched multiple FAO items
    df_baci_fao = df_baci_fao.sort_values('q', ascending=False)
    df_baci_fao = df_baci_fao.groupby(['from_iso3', 'to_iso3', 'Item_Code']).first().reset_index()

    # --- Bridge FAO_Item_Code -> Kastner Trade_Item_Code via the hand-curated concordance ---
    sys.path.insert(0, TRADE_TO_FAO_CONCORDANCE_PATH)
    from TRADE_TO_FAO_CONCORDANCE import TRADE_TO_FAO_MAPPING

    fao_to_trade = {}
    for trade_code, fao_code in TRADE_TO_FAO_MAPPING.items():
        fao_to_trade.setdefault(str(int(fao_code)), []).append(str(int(trade_code)))

    rows = []
    for fao_code, trade_codes in fao_to_trade.items():
        subset = df_baci_fao[df_baci_fao['Item_Code'] == fao_code]
        if subset.empty:
            continue
        for trade_code in trade_codes:
            r = subset.copy()
            r['Item_Code'] = trade_code
            rows.append(r)
    df_baci_trade = pd.concat(rows, ignore_index=True) if rows else pd.DataFrame(columns=df_baci_fao.columns)

    share_cols = ['share_air_predict', 'share_sea_predict', 'share_land_predict']
    for col in share_cols:
        df_baci_trade[col] = pd.to_numeric(df_baci_trade[col], errors='coerce').fillna(0)
    df_baci_trade['share_sum'] = df_baci_trade[share_cols].sum(axis=1)
    mask = df_baci_trade['share_sum'] > 0
    df_baci_trade.loc[mask, share_cols] = df_baci_trade.loc[mask, share_cols].div(df_baci_trade.loc[mask, 'share_sum'], axis=0)

    df_baci_long = df_baci_trade.melt(
        id_vars=['from_iso3', 'to_iso3', 'Item_Code', 'v'],
        value_vars=share_cols, var_name='MODE', value_name='mode_share'
    )
    df_baci_long['MODE'] = df_baci_long['MODE'].map({
        'share_air_predict': 'air', 'share_sea_predict': 'maritime', 'share_land_predict': 'land'
    })
    df_baci_long['mode_value'] = df_baci_long['v'] * df_baci_long['mode_share']

    baci_total = df_baci_trade.groupby(['from_iso3', 'to_iso3', 'Item_Code'], as_index=False)['v'].sum().rename(columns={'v': 'total_value'})
    baci_mode = df_baci_long.groupby(['from_iso3', 'to_iso3', 'Item_Code', 'MODE'], as_index=False)['mode_value'].sum()
    baci_mode = baci_mode.merge(baci_total, on=['from_iso3', 'to_iso3', 'Item_Code'], how='left')
    baci_mode['mode_share'] = baci_mode['mode_value'] / baci_mode['total_value']
    return baci_mode[['from_iso3', 'to_iso3', 'Item_Code', 'MODE', 'mode_share']]


def load_international_rates():
    """
    Real route-level Bilateral_emission_factors_merged/ land+air+maritime
    files, bilateral (from_iso3 != to_iso3) rows only -- loaded exactly as
    the main consumption notebook's df_transport_master (raw, undeduplicated
    route rows; 'transport_mode' = the filename prefix: land/air/maritime;
    'land' files contain BOTH road and rail as separate rows internally).

    Correction vs. an earlier version of this function: the three
    mode-category files' own `mode_share` columns are NOT jointly
    normalized across files (each file's mode_share sums to 1 on its own,
    independent of the other two) -- naively combining and renormalizing
    across all three files produces nonsensical splits (e.g. a
    maritime-only ocean crossing getting 50% air / 50% maritime once
    forced to renormalize against an air file that also had a row for that
    pair). The REAL mode split across land/air/maritime is BACI-based
    (load_baci_mode_shares(), applied in compute_scenario), keyed on
    Item_Code. What THIS function computes is route_share_norm: the
    within-transport_mode-group split across multiple route options (e.g.
    road vs rail within 'land'; multiple vessel-type routes within
    'maritime') -- replicating the main notebook's
    "Normalize route shares within each (from, to, commodity, mode)" step
    exactly (group_cols = from_iso3, to_iso3, commodity, transport_mode).
    """
    frames = []
    for transport_mode in ['land', 'air', 'maritime']:
        files = sorted(glob.glob(f'{INTL_DIR}/transport_statistics_{transport_mode}_*.csv'))
        for f in files:
            df = pd.read_csv(f)
            df = df[df['from_iso3'] != df['to_iso3']].copy()
            if df.empty:
                continue
            df['transport_mode'] = transport_mode  # BACI-level route category (land/air/maritime)
            # NOTE: this category label is a route category, not a pure
            # physical mode -- a "maritime" (or "air") categorized route's
            # WTW/TTW/distance totals already include real ground hinterland
            # on both ends (see Methodology doc, Section on hinterland
            # treatment). Reported/labeled as such in results and figures
            # rather than split into a separate true-modal breakdown.
            # _IWW columns only exist in land files (IWW is a land-adjacent
            # mode; air/maritime files never carry IWW rows or columns) --
            # add as 0 when absent rather than assuming every file has them.
            if 'TTW_kgCO2_t_IWW' not in df.columns:
                df['TTW_kgCO2_t_IWW'] = 0.0
            frames.append(df[['from_iso3', 'to_iso3', 'mode', 'transport_mode', 'distance_km',
                               'WTW_kgCO2_t', 'TTW_kgCO2_t', 'mode_share', 'transport_USD_t', 'commodity',
                               'TTW_kgCO2_t_road', 'TTW_kgCO2_t_rail', 'TTW_kgCO2_t_int', 'TTW_kgCO2_t_IWW']])
    combined = pd.concat(frames, ignore_index=True, sort=False)

    group_cols = ['from_iso3', 'to_iso3', 'commodity', 'transport_mode']
    combined['mode_share'] = pd.to_numeric(combined['mode_share'], errors='coerce').fillna(0)
    share_sum = combined.groupby(group_cols)['mode_share'].transform('sum')
    route_counts = combined.groupby(group_cols)['mode_share'].transform('count')
    combined['route_share_norm'] = np.where(share_sum > 0, combined['mode_share'] / share_sum, 1 / route_counts)

    # Hinterland-aware, leg-weighted rate CV: a "maritime"/"air"/"rail"/"IWW"
    # -categorized row's TTW_kgCO2_t bundles a real road-access leg
    # (TTW_kgCO2_t_road) and, for rail/IWW land-routes, a rail leg
    # (TTW_kgCO2_t_rail) together with the row's own core corridor leg
    # (TTW_kgCO2_t_int for maritime/air/rail rows, TTW_kgCO2_t_IWW for IWW
    # rows -- the sea/air/rail/river-corridor emissions; _int is always 0
    # for IWW rows and _IWW is always 0 for non-IWW rows, confirmed exactly
    # via the leg-sum identity check, see Methodology doc Section 2.1b/3.2b).
    # Applying a single mode's CV (e.g. maritime's ~1.2%) to the WHOLE
    # bundled rate understates uncertainty for rows where hinterland
    # trucking is a large share of the total (confirmed empirically: ~34%
    # of a typical maritime row's emissions come from its road+rail legs,
    # not the sea leg). Fixed by computing a leg-weighted CV per row: each
    # leg's own emissions share (of the row's total TTW_kgCO2_t) is
    # weighted by that leg's own MOMO-derived CV -- road legs always use
    # road's CV, rail legs always use rail's CV, and the row's own core
    # corridor leg (`_int` for maritime/air/rail rows, `_IWW` for IWW rows)
    # uses the row's OWN `mode` CV.
    total = combined['TTW_kgCO2_t'].replace(0, np.nan)
    road_share = (combined['TTW_kgCO2_t_road'] / total).fillna(0.0)
    rail_share = (combined['TTW_kgCO2_t_rail'] / total).fillna(0.0)
    int_share = (combined['TTW_kgCO2_t_int'] / total).fillna(0.0)
    iww_share = (combined['TTW_kgCO2_t_IWW'] / total).fillna(0.0)
    own_mode_cv = combined['mode'].map(MODE_CV).fillna(0.0)
    combined['leg_cv'] = (road_share * MODE_CV['road']
                           + rail_share * MODE_CV['rail']
                           + int_share * own_mode_cv
                           + iww_share * own_mode_cv)

    combined['route_type'] = 'International'
    return combined


def load_domestic_rates(variant):
    """
    Blended domestic rate (one row per from_iso3==to_iso3 x commodity),
    matching the real pipeline's Value_mode=Value (unsplit) treatment for
    domestic flows. variant in {'point','min','max'} selects which
    merged_real_with_selfloop_{variant} rerun to use.
    """
    suffix = '' if variant == 'point' else f'_{variant}'
    path = f'{BASE}/merged_real_with_selfloop{suffix}_blended_rates.csv'
    df = pd.read_csv(path)
    df['route_type'] = 'Domestic'
    df['mode_share'] = 1.0  # already blended to a single row per group
    return df


def build_cheapest_mode_fallback(international_rates):
    """
    Replicates df_cheapest_mode from the main notebook EXACTLY (two-step
    min, not a single idxmin on raw rows -- an earlier version of this
    function used idxmin on WTW_kgCO2_t as a proxy, which can pick a
    different mode than ranking by cost since cost and emissions don't
    always agree on which mode is cheapest):
      1. min transport_USD_t per (from_iso3, to_iso3, commodity,
         transport_mode) -- collapses road/rail route options within 'land'
         to land's own minimum cost.
      2. the transport_mode with the lowest of those per-mode minimums is
         the fallback MODE for that (from_iso3, to_iso3, commodity).
    Used only when BACI has no coverage for a given
    (from_iso3, to_iso3, Item_Code).
    """
    mode_min_cost = (
        international_rates.groupby(['from_iso3', 'to_iso3', 'commodity', 'transport_mode'])['transport_USD_t']
        .min().reset_index()
    )
    cheapest = (
        mode_min_cost.sort_values('transport_USD_t')
        .drop_duplicates(subset=['from_iso3', 'to_iso3', 'commodity'], keep='first')
        [['from_iso3', 'to_iso3', 'commodity', 'transport_mode']]
    )
    return cheapest.rename(columns={'transport_mode': 'MODE_fallback'})


def compute_international_emissions(international_rates, baci_shares, tonnage_intl, rate_sign):
    """
    Two-tier split, matching the main notebook exactly:
      1. BACI mode_share by (from_iso3, to_iso3, Item_Code) -> MODE in
         {air, maritime, land}; cheapest-mode fallback (by commodity) where
         BACI has no coverage. Value_mode1 = Value * mode_share (or Value*1.0
         on fallback).
      2. route_share_norm within (from_iso3, to_iso3, commodity,
         transport_mode) splits Value_mode1 further across individual
         route rows (e.g. road vs rail within 'land').

    Rate-CV uses `leg_cv` (computed in load_international_rates()), a
    per-row hinterland-aware CV -- NOT a single mode's CV applied to the
    whole bundled rate. A "maritime"/"air" row's TTW_kgCO2_t includes real
    road/rail hinterland legs (see Methodology doc); applying maritime's
    ~1.2% CV to that whole rate previously understated uncertainty for the
    ~34%-of-rate share that's actually road-based trucking, which should
    carry road's much larger 17.2% CV instead.
    """
    cheapest_fallback = build_cheapest_mode_fallback(international_rates)

    trade_mode = tonnage_intl.merge(
        baci_shares, on=['from_iso3', 'to_iso3', 'Item_Code'], how='left'
    )
    trade_mode = trade_mode.rename(columns={'Transport_Commodity': 'commodity'})

    baci_coverage = trade_mode['mode_share'].notna().mean() * 100
    print(f'  BACI mode-share coverage (pre-fallback): {baci_coverage:.1f}%')

    trade_mode = trade_mode.merge(
        cheapest_fallback, on=['from_iso3', 'to_iso3', 'commodity'], how='left'
    )
    trade_mode['MODE'] = trade_mode['MODE'].fillna(trade_mode['MODE_fallback'])
    trade_mode['mode_share'] = trade_mode['mode_share'].fillna(1.0)
    trade_mode = trade_mode.dropna(subset=['MODE'])
    trade_mode['Value_mode'] = trade_mode['Value'] * trade_mode['mode_share']

    merged = international_rates.merge(
        trade_mode,
        left_on=['from_iso3', 'to_iso3', 'commodity', 'transport_mode'],
        right_on=['from_iso3', 'to_iso3', 'commodity', 'MODE'],
        how='inner'
    )
    merged['Value_allocated'] = merged['Value_mode'] * merged['route_share_norm']

    scale = 1 + rate_sign * merged['leg_cv'].fillna(0.0)
    merged['WTW_emissions_tCO2'] = merged['WTW_kgCO2_t'] * scale * merged['Value_allocated'] / 1000
    merged['TTW_emissions_tCO2'] = merged['TTW_kgCO2_t'] * scale * merged['Value_allocated'] / 1000
    merged['food_miles_tkm'] = merged['distance_km'] * merged['Value_allocated']
    merged['route_type'] = 'International'
    return merged[['from_iso3', 'to_iso3', 'commodity', 'mode', 'Year', 'Value_allocated',
                    'WTW_emissions_tCO2', 'TTW_emissions_tCO2', 'food_miles_tkm', 'route_type']]


def compute_domestic_emissions(domestic_rates, tonnage_dom, rate_sign):
    """
    Domestic rows carry BOTH Thread 2 (self-loop distance min/point/max,
    already baked into domestic_rates via load_domestic_rates(distance_variant)
    -- see run()) AND Thread 1 (mode-CV), applied via `blended_cv` -- a
    mode_share-weighted average of each contributing mode's own MOMO-derived
    CV, computed in build_blended_rates.py from the unblended per-mode rows
    before they were collapsed to this single blended rate.

    An earlier version applied road's CV (17.18%) to every domestic row
    regardless of its true mode mix, which double-counted uncertainty for
    countries whose domestic tonnage was mostly rail/IWW/self-loop, not
    road, and widened the domestic band far beyond a defensible result. The
    fix here avoids that: `blended_cv` is computed BEFORE the mode
    dimension is collapsed (each mode's own CV weighted by its own
    mode_share), so a country whose domestic mix is mostly low-CV IWW gets
    a low blended CV, and one whose mix is mostly high-CV rail gets a high
    one -- no single mode's CV is force-applied to a blend it doesn't
    represent.
    """
    merged = domestic_rates.merge(
        tonnage_dom.rename(columns={'Transport_Commodity': 'commodity'}),
        on=['from_iso3', 'to_iso3', 'commodity'], how='inner'
    )
    merged['Value_allocated'] = merged['Value']
    blended_cv = merged['blended_cv'].fillna(0.0) if 'blended_cv' in merged.columns else 0.0
    scale = 1 + rate_sign * blended_cv
    merged['WTW_emissions_tCO2'] = merged['WTW_kgCO2_t'] * scale * merged['Value_allocated'] / 1000
    merged['TTW_emissions_tCO2'] = merged['TTW_kgCO2_t'] * scale * merged['Value_allocated'] / 1000
    merged['food_miles_tkm'] = merged['distance_km'] * merged['Value_allocated']
    merged['route_type'] = 'Domestic'
    return merged[['from_iso3', 'to_iso3', 'commodity', 'Year', 'Value_allocated',
                    'WTW_emissions_tCO2', 'TTW_emissions_tCO2', 'food_miles_tkm', 'route_type']]


def compute_scenario(scenario, tonnage, baci_shares, international_rates):
    """
    scenario in {'low','mid','high'}. Returns a long dataframe of emissions
    rows (domestic + international) for this scenario, ready to aggregate.
    """
    distance_variant = {'low': 'min', 'mid': 'point', 'high': 'max'}[scenario]
    rate_sign = {'low': -1, 'mid': 0, 'high': 1}[scenario]

    domestic_rates = load_domestic_rates(distance_variant)

    tonnage_dom = tonnage[tonnage['route_type'] == 'Domestic']
    tonnage_intl = tonnage[tonnage['route_type'] == 'International']

    dom = compute_domestic_emissions(domestic_rates, tonnage_dom, rate_sign)
    intl = compute_international_emissions(international_rates, baci_shares, tonnage_intl, rate_sign)

    combined = pd.concat([dom, intl], ignore_index=True, sort=False)
    combined['scenario'] = scenario
    return combined


def run():
    os.makedirs(OUT_DIR, exist_ok=True)

    print('Loading full Kastner tonnage (domestic + international, 2010-2024)...')
    tonnage = load_all_trade_tonnage()
    bigio.write_big(tonnage, f'{OUT_DIR}/all_trade_tonnage_by_commodity_country_year.csv')
    print(f'  {len(tonnage):,} rows, {tonnage["Value"].sum():,.0f} t total '
          f'({tonnage[tonnage.route_type=="Domestic"]["Value"].sum():,.0f} domestic, '
          f'{tonnage[tonnage.route_type=="International"]["Value"].sum():,.0f} international)')

    print('\nLoading BACI mode shares (international mode split)...')
    baci_shares = load_baci_mode_shares()
    print(f'  {len(baci_shares):,} (from_iso3, to_iso3, Item_Code, MODE) rows')

    print('Loading international route-level rates (land/air/maritime)...')
    international_rates = load_international_rates()
    print(f'  {len(international_rates):,} route rows')

    all_scenarios = []
    for scenario in ['low', 'mid', 'high']:
        print(f'\nComputing {scenario} scenario...')
        result = compute_scenario(scenario, tonnage, baci_shares, international_rates)
        print(f'  {len(result):,} matched rows, {result["Value_allocated"].sum():,.0f} t')
        all_scenarios.append(result)

    combined = pd.concat(all_scenarios, ignore_index=True, sort=False)
    combined.to_csv(f'{OUT_DIR}/ensemble_rows_all_scenarios.csv', index=False)

    def summarize(df, group_cols):
        cols = group_cols + ['scenario'] if group_cols else ['scenario']
        return df.groupby(cols, as_index=False).agg(
            Value_t=('Value_allocated', 'sum'),
            WTW_emissions_tCO2=('WTW_emissions_tCO2', 'sum'),
            TTW_emissions_tCO2=('TTW_emissions_tCO2', 'sum'),
            food_miles_tkm=('food_miles_tkm', 'sum'),
        )

    # national, by route_type, pooled across years
    national_by_route = summarize(combined, ['route_type'])
    national_by_route.to_csv(f'{OUT_DIR}/national_by_route_type_pooled.csv', index=False)

    national_total = summarize(combined, [])
    national_total.to_csv(f'{OUT_DIR}/national_total_pooled.csv', index=False)

    national_by_route_year = summarize(combined, ['route_type', 'Year'])
    national_by_route_year.to_csv(f'{OUT_DIR}/national_by_route_type_by_year.csv', index=False)

    country = summarize(combined, ['from_iso3', 'route_type'])
    country.to_csv(f'{OUT_DIR}/country_by_route_type_pooled.csv', index=False)

    commodity = summarize(combined, ['commodity', 'route_type'])
    commodity.to_csv(f'{OUT_DIR}/commodity_by_route_type_pooled.csv', index=False)

    print(f'\nWrote ensemble outputs to {OUT_DIR}\n')
    print('=== National totals by route_type, pooled 2010-2024, low/mid/high (Mt CO2) ===')
    pivot = national_by_route.pivot(index='route_type', columns='scenario', values='TTW_emissions_tCO2') / 1e6
    pivot = pivot[['low', 'mid', 'high']]
    print(pivot.round(1))

    print('\n=== National total (domestic + international), TTW (Gt CO2) ===')
    pivot_total = national_total.set_index('scenario')['TTW_emissions_tCO2'] / 1e9
    print(pivot_total[['low', 'mid', 'high']])

    return combined, national_by_route, national_total, country, commodity


if __name__ == '__main__':
    run()
