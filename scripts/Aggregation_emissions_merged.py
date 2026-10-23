"""
Merged Aggregation Script
=========================
This script combines:
- Transport cost file structure from Aggregation_emissions.ipynb
  (including proper domestic maritime and hinterland transport files)
- Supply-allocated weights, population shares, and commodity names from Aggregation_emissions_modified.py

Author: Merged version
Date: 2026-02-03
"""
import sys as _sys, os as _os
_sys.path.insert(0, _os.path.dirname(_os.path.abspath(__file__)))
import config

import pandas as pd
import numpy as np
import dask.dataframe as dd
import glob
from pathlib import Path
import warnings
warnings.filterwarnings('ignore')

# ============================================================================
# CONFIGURATION
# ============================================================================

# Paths - Using structure from notebook
SUPPLY_PATH = config.SUPPLY_DIR
TRANSPORT_COST_PATH = config.TRANSPORT_COST_DIR
HINTERLAND_PATH = config.TRANSPORT_COST_DIR.parent / 'Demand_connections'
OUTPUT_PATH = config.OUTPUT_DIR / 'bilateral_emission_factors'

# ---------------------------------------------------------------------------
# Vessel-class and refrigeration assignment, keyed on transport-commodity name.
#
# These names MUST match the supply-file stems in SUPPLY_PATH exactly: both
# lists are tested with plain `in` membership (is_bulk_commodity /
# apply_reefer_factors), so a misspelled entry silently evaluates False with no
# error. A 2026-09-26 audit found 3 of 12 bulk entries and 5 of 14 perishable
# entries were dead this way -- 'Soybeans' (real name 'Soyabeans', 360 Mt/yr)
# was costed as container rather than dry bulk, and 'Fruits - Excluding Wine' /
# 'Vegetables' matched nothing, so every fruit and vegetable shipped
# unrefrigerated. validate_commodity_class_lists() below now fails loudly
# instead. Do not edit these lists without re-running it.
# ---------------------------------------------------------------------------

# Dry-bulk-capable commodities (grains, oilseeds, roots, raw sugar).
BULK_COMMODITIES = [
    'Wheat and products', 'Maize and products', 'Rice and products',
    'Barley and products', 'Sorghum and products', 'Soyabeans',
    'Oilcrops, Other', 'Pulses, Other and products', 'Roots, Other',
    'Sugar cane', 'Sugar beet', 'Cassava and products',
]
# NOT bulk, deliberately: 'Sugar (Raw Equivalent)'. Raw VHP sugar is a real
# minor bulk (~60-65% of world sugar trade moves in bulk carriers), and it was
# briefly added here on 2026-09-26 when the item-2545 fix moved ~402 Mt/yr into
# this commodity. Reverted the same day, because (a) the Kastner item is
# "Sugar aggregate (REFINED sugar equivalents)" and refined sugar is
# predominantly bagged/containerized, (b) sugar was never in this list
# originally, so bulk would have been a new modelling assumption rather than a
# bug fix, and (c) it contradicts the deliberate decision to leave oats, rye,
# millet and the bulk oilseeds as general cargo. Dry bulk carries a ~26% lower
# maritime intensity (measured on Oilcrops, Other), so this is not a cosmetic
# choice -- it would have been the single largest downward push on the headline.

# Commodities requiring refrigerated transport. Scope: animal products plus
# genuinely chilled produce. Ambient-shipped staples are deliberately EXCLUDED
# (potatoes, sweet potatoes, yams, roots, cassava, onions, dry pulses, dates,
# preserved olives, cereals, oilseeds, sugar, nuts, coffee/tea/cocoa, spices).
PERISHABLE_COMMODITIES = [
    # meat, offal and raw animal fat
    'Bovine Meat', 'Mutton & Goat Meat', 'Pigmeat', 'Poultry Meat',
    'Offals, Edible', 'Fats, Animals, Raw',
    # dairy and eggs
    'Milk - Excluding Butter', 'Butter, Ghee', 'Cream', 'Eggs',
    # fish and other aquatic products. Kastner carries no fish items, so these
    # hold ~no tonnage today; listed so the classification stays correct if a
    # fisheries source is added later.
    'Demersal Fish', 'Pelagic Fish', 'Marine Fish, Other', 'Freshwater Fish',
    'Crustaceans', 'Cephalopods', 'Molluscs, Other', 'Aquatic Animals, Others',
    # chilled fruit
    'Bananas', 'Plantains', 'Apples and products', 'Oranges, Mandarines',
    'Citrus, Other', 'Lemons, Limes and products', 'Grapefruit and products',
    'Grapes and products (excl wine)', 'Pineapples and products',
    'Fruits, other',
    # chilled vegetables
    'Tomatoes and products', 'Vegetables, other',
]


def validate_commodity_class_lists(supply_path=None):
    """Fail loudly if any BULK/PERISHABLE entry does not name a real supply
    file. Both lists are matched by exact string membership, so an unmatched
    entry is a silent no-op -- exactly the bug this guard exists to prevent."""
    supply_path = Path(supply_path) if supply_path else SUPPLY_PATH
    valid = {f.stem for f in supply_path.glob('*.csv')}
    if not valid:
        raise FileNotFoundError(f'no supply files found under {supply_path}')
    problems = {
        'BULK_COMMODITIES': sorted(set(BULK_COMMODITIES) - valid),
        'PERISHABLE_COMMODITIES': sorted(set(PERISHABLE_COMMODITIES) - valid),
    }
    bad = {k: v for k, v in problems.items() if v}
    if bad:
        raise ValueError(
            'commodity class list entries match no supply file (they would be '
            f'silently ignored): {bad}')
    return True


# Reefer emission factors (multiplicative)
REEFER_FACTOR_LAND = 1.15  # 15% increase for refrigerated land transport
REEFER_FACTOR_SEA = 1.7    # 70% increase for refrigerated maritime transport (reefer containers)

# Create output directory if it doesn't exist
OUTPUT_PATH.mkdir(parents=True, exist_ok=True)

# ============================================================================
# HELPER FUNCTIONS (from modified script)
# ============================================================================

def create_flow_propensity(df, metric_O, metric_D):
    """
    Create flow propensity (utility) weights based on origin and destination metrics.
    
    Parameters:
    -----------
    df : pd.DataFrame
        DataFrame with flow data
    metric_O : str
        Column name for origin metric (production weight)
    metric_D : str
        Column name for destination metric (population weight)
    
    Returns:
    --------
    pd.DataFrame
        DataFrame with added flow_utility column
    """
    # Calculate total production and population per country pair
    D_metric_total = (df.groupby(['from_iso3', 'to_iso3', 'to_id'])[metric_D]
                       .mean()
                       .reset_index()
                       .groupby(['from_iso3', 'to_iso3'])[metric_D]
                       .sum()
                       .reset_index()
                       .rename(columns={metric_D: metric_D + '_total'}))
    
    O_metric_total = (df.groupby(['from_iso3', 'to_iso3', 'from_id'])[metric_O]
                       .mean()
                       .reset_index()
                       .groupby(['from_iso3', 'to_iso3'])[metric_O]
                       .sum()
                       .reset_index()
                       .rename(columns={metric_O: metric_O + '_total'}))
    
    # Merge totals
    df = df.merge(D_metric_total, on=['from_iso3', 'to_iso3']).merge(O_metric_total, on=['from_iso3', 'to_iso3'])
    
    # Handle zero values (replace with 1 to avoid division by zero)
    df[metric_O] = np.where(df[metric_O + '_total'] == 0, 1, df[metric_O])
    df[metric_D] = np.where(df[metric_D + '_total'] == 0, 1, df[metric_D])
    df[metric_O + '_total'] = np.where(df[metric_O + '_total'] == 0, 1, df[metric_O + '_total'])
    df[metric_D + '_total'] = np.where(df[metric_D + '_total'] == 0, 1, df[metric_D + '_total'])
    
    # Calculate flow utility: (Origin_share) * (Destination_share)
    df['flow_utility'] = (df[metric_O] / df[metric_O + '_total']) * (df[metric_D] / df[metric_D + '_total'])
    
    # Normalize flow utility to sum to 1 per country pair
    df = df.merge(
        df.groupby(['from_iso3', 'to_iso3'])['flow_utility'].sum().reset_index()
          .rename(columns={'flow_utility': 'flow_utility_total'}),
        on=['from_iso3', 'to_iso3']
    )
    df['flow_utility'] = df['flow_utility'] * (1 / df['flow_utility_total'])

    return df


def create_flow_propensity_radiation(df, metric_O, metric_D, cost_col='trade_USD_t'):
    """
    Radiation-model flow propensity (Verschuur et al. 2025, Nature Food,
    https://doi.org/10.1038/s43016-024-01087-7 -- "Trade flow allocation
    component"), replacing the pure production-share x population-share
    gravity weighting in create_flow_propensity().

    T(er,ir) = [C_bar(ir) * P_bar(er)] / [(C_bar(ir) + s) * (C_bar(ir) + P_bar(er) + s)]

    where s (the friction / intervening-opportunity term, P_bar(er,ir) in the
    paper) is the normalized PRODUCTION mass of all other candidate ORIGIN
    admin units competing to reach the SAME destination, within the same
    (from_iso3, to_iso3) group, whose `cost_col` to that destination is lower
    than this candidate's -- i.e. "closer" in landed-cost terms. This mirrors
    the paper's own framing ("importers try to minimize the landed costs of
    their imports from the possible exporting administrative regions") and
    the reference implementation (Radiation_model_dummy.ipynb's
    radiation_model()): ranking is done PER DESTINATION (to_id), over
    competing origins, summing only origin-side production mass (not
    destination-side demand mass) for the friction term. Ranking uses
    transport cost as a proxy for the paper's full landed cost (production +
    storage + transport + border + tariffs), since production-cost and
    tariff data are not available in this pipeline -- see Methodology doc
    for this simplification.

    Candidate universe = whatever admin-pair rows already exist in df (the
    sparse routed edge list), not a dense admin-unit cross join.

    Vectorized: a single global sort by (from_iso3, to_iso3, to_id, cost_col)
    plus a pandas groupby().cumsum() gives the per-destination cumulative
    "closer" production mass for every row in one pass -- equivalent to, but
    much faster than, looping in Python over each (from_iso3, to_iso3) group
    and then each to_id within it (the per-destination ranking is local to
    that destination regardless of how the intervening rows are visited, so
    a single sort covering all groups at once is safe).

    Parameters mirror create_flow_propensity() so this is a drop-in
    replacement at call sites; output still carries a `flow_utility` column
    normalized to sum to 1 per (from_iso3, to_iso3) group -- this final
    renormalization guarantees the full bilateral trade quantity for that
    country pair is always allocated across its candidate admin pairs (no
    flow is dropped), regardless of the per-destination ranking above.
    """
    if cost_col not in df.columns:
        raise ValueError(f"cost_col '{cost_col}' not found in df columns")

    df = df.copy()
    df[metric_O] = df[metric_O].fillna(0.001)
    df[metric_D] = df[metric_D].fillna(0.001)

    pair_cols = ['from_iso3', 'to_iso3']

    # Normalization must be over each UNIQUE admin unit's weight, not summed
    # once per candidate row -- an origin/destination admin unit can appear
    # in many rows (one per candidate partner), and naively summing metric_O/
    # metric_D over all rows double/triple/N-counts it by however many
    # candidate routes it happens to have. Matches create_flow_propensity()'s
    # own dedup-by-admin-unit-then-sum pattern (lines above) and the
    # reference implementation's `drop_duplicates()` before summing.
    O_totals = (df.drop_duplicates(subset=pair_cols + ['from_id'])
                  .groupby(pair_cols)[metric_O].sum()
                  .rename('_O_total').reset_index())
    D_totals = (df.drop_duplicates(subset=pair_cols + ['to_id'])
                  .groupby(pair_cols)[metric_D].sum()
                  .rename('_D_total').reset_index())
    df = df.merge(O_totals, on=pair_cols, how='left').merge(D_totals, on=pair_cols, how='left')
    df['_O_total'] = df['_O_total'].replace(0, 1)
    df['_D_total'] = df['_D_total'].replace(0, 1)
    df['_P_bar'] = df[metric_O] / df['_O_total']
    df['_C_bar'] = df[metric_D] / df['_D_total']
    df = df.drop(columns=['_O_total', '_D_total'])

    # Friction term s: sum of P_bar over candidate origins STRICTLY cheaper
    # (lower cost_col) than this row's origin, for the same destination --
    # ties must NOT count against each other (two origins at the identical
    # cost are equally "close", neither is closer than the other), matching
    # the reference implementation's strict `<` comparison on the actual
    # cost value. A rank-based cumsum (cumsum() then subtract own row) is
    # WRONG under ties: it arbitrarily orders tied rows by sort position and
    # lets an earlier-sorted tied row count against a later-sorted one.
    # Fix: cumsum over DISTINCT cost values (one entry per unique cost per
    # destination), then map each row to the cumulative total strictly
    # below its own cost value.
    per_dest_cost_mass = (df.groupby(pair_cols + ['to_id', cost_col])['_P_bar']
                            .sum().rename('_mass_at_cost').reset_index())
    per_dest_cost_mass = per_dest_cost_mass.sort_values(pair_cols + ['to_id', cost_col], kind='mergesort')
    cum = per_dest_cost_mass.groupby(pair_cols + ['to_id'])['_mass_at_cost'].cumsum()
    per_dest_cost_mass['_s'] = cum - per_dest_cost_mass['_mass_at_cost']  # strictly-below cumulative, ties excluded
    df = df.merge(per_dest_cost_mass[pair_cols + ['to_id', cost_col, '_s']],
                   on=pair_cols + ['to_id', cost_col], how='left')
    s = df['_s']

    P_bar = df['_P_bar']
    C_bar = df['_C_bar']
    denom = (C_bar + s) * (C_bar + P_bar + s)
    # a candidate with zero own mass and nothing cheaper ranked before it
    # (C_bar==0 or P_bar==0, s==0, so denom==0 too) has zero demand/production
    # weight, i.e. genuinely zero flow -- not an undefined 0/0 -- matching how
    # the gravity model treats a zero metric (flow_utility=0), see
    # create_flow_propensity()'s np.where(metric_total==0, ...) zero-guard
    df['flow_utility'] = np.where(denom == 0, 0.0, (P_bar * C_bar) / denom.replace(0, 1))
    df = df.drop(columns=['_P_bar', '_C_bar', '_s'])

    # Normalize to sum to 1 per country pair (same convention as the gravity model)
    flow_utility_total = df.groupby(pair_cols)['flow_utility'].transform('sum')
    df['flow_utility'] = df['flow_utility'] / flow_utility_total

    return df


def create_flow_propensity_distance_decay(df, metric_O, metric_D, cost_col='trade_USD_t', beta=1.0):
    """
    Gravity model with a standard inverse-cost decay term added
    (flow ~ production_share * population_share / cost^beta, beta=1 by
    default -- the common textbook form of a "gravity model with friction").

    This is NOT a mechanism investigation into why the radiation model
    shifted results so much relative to the plain gravity model
    (create_flow_propensity(), no cost term at all). It exists purely as a
    THIRD data point in a sensitivity showcase (Methodology doc Section
    5.8): how much do reported transport emissions and food-miles vary
    depending on which of several credible, fully-implemented allocation
    models is used. beta=1 is used as-is, cited as a standard literature
    form -- no calibration or sweep was performed (a deliberate
    simplification, flagged the same way the radiation model's
    transport-cost-only friction term is flagged in Section 2.4).

    Normalization follows create_flow_propensity_radiation()'s pattern
    exactly (dedup-by-admin-unit before summing metric_O/metric_D per
    country pair -- an admin unit appears once per candidate partner row,
    so a naive per-row sum double/triple/N-counts it), not
    create_flow_propensity()'s own (equivalent, but this one is reused
    verbatim rather than re-derived to reduce risk of reintroducing that
    bug).

    Parameters mirror the other two flow-propensity functions so this is a
    drop-in replacement at call sites; output carries a `flow_utility`
    column normalized to sum to 1 per (from_iso3, to_iso3) group.
    """
    if cost_col not in df.columns:
        raise ValueError(f"cost_col '{cost_col}' not found in df columns")

    df = df.copy()
    df[metric_O] = df[metric_O].fillna(0.001)
    df[metric_D] = df[metric_D].fillna(0.001)

    pair_cols = ['from_iso3', 'to_iso3']

    O_totals = (df.drop_duplicates(subset=pair_cols + ['from_id'])
                  .groupby(pair_cols)[metric_O].sum()
                  .rename('_O_total').reset_index())
    D_totals = (df.drop_duplicates(subset=pair_cols + ['to_id'])
                  .groupby(pair_cols)[metric_D].sum()
                  .rename('_D_total').reset_index())
    df = df.merge(O_totals, on=pair_cols, how='left').merge(D_totals, on=pair_cols, how='left')
    df['_O_total'] = df['_O_total'].replace(0, 1)
    df['_D_total'] = df['_D_total'].replace(0, 1)
    P_bar = df[metric_O] / df['_O_total']
    C_bar = df[metric_D] / df['_D_total']
    df = df.drop(columns=['_O_total', '_D_total'])

    # Cost guard: a zero/missing/negative cost would blow up cost^-beta to
    # inf. Real routed edges should always carry a positive trade_USD_t; a
    # non-positive value here is a data anomaly, not a genuinely free route
    # -- fall back to the smallest positive cost observed in the group
    # (same spirit as create_flow_propensity()'s zero-guard: substitute a
    # neutral stand-in rather than let a degenerate value dominate or
    # blow up the result).
    cost = df[cost_col].astype(float)
    positive_min = cost[cost > 0].min() if (cost > 0).any() else 1.0
    cost = cost.where(cost > 0, positive_min)

    flow_utility_raw = (P_bar * C_bar) / (cost ** beta)
    df['flow_utility'] = flow_utility_raw

    # Normalize to sum to 1 per country pair (same convention as the other two models)
    flow_utility_total = df.groupby(pair_cols)['flow_utility'].transform('sum')
    df['flow_utility'] = df['flow_utility'] / flow_utility_total.replace(0, 1)

    return df


# ============================================================================
# DOMESTIC MODAL SPLIT -- FAF5-derived, commodity-specific, fixed across
# countries (replaces cost-based "keep cheapest mode" mode selection).
#
# Background: load_domestic_land_transport()'s old cost-based collapse
# ("keep whichever of road/rail is cheapest per admin-pair") let a shared
# mode-labeling bug go unnoticed for a long time (rail was silently
# mislabeled 'road' whenever a country's rail file left distance_km_rail at
# 0), and once fixed, revealed that pure per-route unit-cost minimization
# pushes >80% of GLOBAL domestic tonnage onto rail -- not physically
# plausible (no representation of rail capacity, minimum shipment size, or
# siding availability). Rather than revert to the buggy label or accept an
# unconstrained cost-minimized split, domestic road/rail/IWW modal split is
# now set directly from real US Freight Analysis Framework (FAF5) domestic
# tonnage-by-commodity-by-mode data (Data/FAF5_US_DomesticShare_byCommodity_ByModality/),
# applied identically to every country (not US-specific behavior -- a
# deliberate simplification, the same one BACI's international mode-share
# already makes by being exogenous/fixed rather than cost-competed).
#
# Design (two-phase, see blend_modes_for_flow_propensity /
# expand_modes_after_flow_propensity below): origin selection (which admin
# unit supplies which destination) must not be distorted by mode-specific
# cost variation, so candidates are FAF5-blended into one row per admin-pair
# *before* flow-propensity runs (using a single, mode-unbiased blended cost
# and rate). *After* flow-propensity computes each pair's flow_utility, that
# same value is split back across whichever modes are genuinely available
# for that pair using the identical FAF5 weights, each carrying its own real
# (unblended) rate -- so the reported modal split and the emissions actually
# computed from it are the same number, never two disconnected claims about
# the same flow.
FAF5_MODAL_SHARE_PATH = str(config.PROCESSED_DIR / 'reference' / 'commodity_domestic_modal_share_faf5.csv')
_faf5_shares_df = pd.read_csv(FAF5_MODAL_SHARE_PATH).set_index('commodity')
FAF5_MODAL_SHARES = {
    commodity: {'road': row['road_share'], 'rail': row['rail_share'], 'IWW': row['IWW_share']}
    for commodity, row in _faf5_shares_df.iterrows()
}
# fallback for any commodity not in the FAF5 crosswalk (shouldn't occur for
# the 83 domestic-pipeline commodities, all of which are mapped -- guards
# against a future new commodity file with no crosswalk entry yet)
_FAF5_DEFAULT_SHARE = {'road': _faf5_shares_df['road_share'].mean(),
                        'rail': _faf5_shares_df['rail_share'].mean(),
                        'IWW': _faf5_shares_df['IWW_share'].mean()}

_BLEND_RATE_COLS = ['trade_USD_t', 'transport_USD_t', 'border_USD_t',
                     'WTW_kgCO2_t', 'TTW_kgCO2_t', 'WTT_kgCO2_t', 'distance_km', 'time_h']


def blend_modes_for_flow_propensity(transport_data, commodity_name):
    """
    Phase 1 (before flow-propensity runs). Collapses whichever of road/rail/
    IWW are genuinely available as candidates for a given (from_id, to_id)
    admin-pair into ONE row, using the commodity's FAF5 modal share
    RENORMALIZED to just the modes actually present for that specific pair
    (e.g. a pair with no rail candidate has its FAF5 rail share redistributed
    to road/IWW, not silently dropped). The blended row's cost and rate
    columns are the FAF5-weighted average across available modes -- this is
    what flow-propensity's origin-competition sees, so a mode's real cost
    advantage never biases WHICH origin gets selected.

    Self-loop ('local') rows pass through completely unchanged: self-loop is
    a road-cost construct representing within-admin-unit retention, not a
    choice between physical modes serving two different places, so no modal
    blending applies to it.

    Returns (data_for_flow_propensity, mode_detail) -- mode_detail retains
    each pair's original per-mode rows plus their renormalized FAF5 weight,
    for re-expansion in Phase 2 after flow_utility is computed.
    """
    is_local = transport_data['mode'] == 'local'
    local_rows = transport_data[is_local].copy()
    inter_admin = transport_data[~is_local].copy()

    if inter_admin.empty:
        return local_rows, inter_admin.assign(faf5_weight_norm=pd.Series(dtype=float))

    shares = FAF5_MODAL_SHARES.get(commodity_name, _FAF5_DEFAULT_SHARE)
    inter_admin['faf5_raw_weight'] = inter_admin['mode'].map(shares).fillna(0.0)

    pair_cols = ['from_id', 'to_id']
    weight_sum = inter_admin.groupby(pair_cols)['faf5_raw_weight'].transform('sum')
    n_modes = inter_admin.groupby(pair_cols)['mode'].transform('count')
    # guard: if the available modes for a pair happen to have zero combined
    # FAF5 weight (shouldn't occur -- every commodity's share is nonzero on
    # road/rail/IWW), fall back to equal weighting across available modes
    inter_admin['faf5_weight_norm'] = np.where(
        weight_sum > 0, inter_admin['faf5_raw_weight'] / weight_sum.replace(0, 1), 1.0 / n_modes)

    rate_cols = [c for c in _BLEND_RATE_COLS if c in inter_admin.columns]
    mode_detail = inter_admin[pair_cols + ['mode', 'faf5_weight_norm'] + rate_cols].copy()

    weighted = inter_admin.copy()
    for c in rate_cols:
        weighted[c] = weighted[c] * weighted['faf5_weight_norm']
    agg_dict = {c: 'sum' for c in rate_cols}
    other_cols = [c for c in inter_admin.columns
                  if c not in rate_cols + ['mode', 'faf5_raw_weight', 'faf5_weight_norm'] + pair_cols]
    for c in other_cols:
        agg_dict[c] = 'first'  # from_iso3/to_iso3/etc. -- identical within a pair
    blended = weighted.groupby(pair_cols, as_index=False).agg(agg_dict)
    blended['mode'] = 'blended_land'  # placeholder tag; real per-mode split reattached in Phase 2

    data_for_fp = pd.concat([blended, local_rows], ignore_index=True, sort=False)
    return data_for_fp, mode_detail


def expand_modes_after_flow_propensity(transport_with_utility, mode_detail):
    """
    Phase 2 (after flow-propensity has computed flow_utility per admin-pair).
    Splits each 'blended_land' row's flow_utility across the modes actually
    available for that pair, using the SAME FAF5-renormalized weights from
    Phase 1, and reattaches each mode's own real (unblended) rate/distance --
    so downstream aggregation (weighted_trade_cost, mode_share computation)
    sees genuine per-mode rows whose flow_utility and rate both derive from
    the identical FAF5 split, guaranteeing the reported modal breakdown and
    the emissions computed from it are consistent.

    Self-loop ('local') rows pass through unchanged -- already single-mode,
    nothing to expand.
    """
    is_blended = transport_with_utility['mode'] == 'blended_land'
    blended_rows = transport_with_utility[is_blended]
    other_rows = transport_with_utility[~is_blended]

    if blended_rows.empty:
        return other_rows

    rate_cols = [c for c in _BLEND_RATE_COLS if c in mode_detail.columns]
    carry_cols = [c for c in blended_rows.columns if c not in rate_cols + ['mode']]
    expanded = blended_rows[carry_cols].merge(
        mode_detail, on=['from_id', 'to_id'], how='left')
    expanded['flow_utility'] = expanded['flow_utility'] * expanded['faf5_weight_norm']
    expanded = expanded.drop(columns=['faf5_weight_norm'])

    return pd.concat([other_rows, expanded], ignore_index=True, sort=False)


def weighted_trade_cost(x):
    """
    Calculate weighted average of transport costs and emissions using flow utility weights.
    """
    metrics = {}
    
    # Core transport metrics
    for col in ['transport_USD_t', 'border_USD_t', 'trade_USD_t']:
        if col in x.columns:
            metrics[col] = (x['flow_utility'] * x[col]).sum() / x['flow_utility'].sum()
    
    # Emissions metrics
    for col in ['WTW_kgCO2_t', 'TTW_kgCO2_t', 'WTT_kgCO2_t']:
        if col in x.columns:
            metrics[col] = (x['flow_utility'] * x[col]).sum() / x['flow_utility'].sum()
    
    # Mode-specific emissions (road, rail, int, IWW). IWW added because
    # global_IWW_transport_cost.parquet's international rows carry their
    # own _IWW sub-leg columns (the river-corridor leg, playing the same
    # role _int plays in land/maritime/air files -- _int is always 0 in the
    # IWW file) alongside real _road/_rail hinterland legs; without this,
    # IWW's hinterland/corridor split was silently dropped from the
    # aggregated output (see Methodology doc Section 2.1b).
    for col in ['WTW_kgCO2_t_road', 'TTW_kgCO2_t_road', 'WTW_kgCO2_t_rail', 'TTW_kgCO2_t_rail',
                'WTW_kgCO2_t_int', 'TTW_kgCO2_t_int', 'WTW_kgCO2_t_IWW', 'TTW_kgCO2_t_IWW']:
        if col in x.columns:
            metrics[col] = (x['flow_utility'] * x[col]).sum() / x['flow_utility'].sum()

    # Distance per mode
    for col in ['distance_km_road', 'distance_km_rail', 'distance_km_int', 'distance_km_IWW', 'distance_km', 'time_h']:
        if col in x.columns:
            metrics[col] = (x['flow_utility'] * x[col]).sum() / x['flow_utility'].sum()
    
    return pd.Series(metrics)


def load_supply_weights(commodity_file):
    """
    Load supply-allocated weights for a specific commodity.
    Uses production_weight (Weight_ForExportAllocation) and population_weight (pop_weight_all)
    from the Supply_allocated files.
    """
    df = pd.read_csv(commodity_file)
    
    # Rename columns for clarity
    df = df.rename(columns={
        'Weight_ForExportAllocation': 'production_weight',
        'pop_weight_all': 'population_weight',
        'reporter_ISO3': 'iso3'
    })
    
    # Keep only necessary columns
    df = df[['ID', 'iso3', 'production_weight', 'population_weight']].copy()
    
    # Replace NaN with small value
    df['production_weight'] = df['production_weight'].fillna(0.001)
    df['population_weight'] = df['population_weight'].fillna(0.001)
    
    return df


def is_bulk_commodity(commodity_name):
    """Check if commodity can use bulk shipping."""
    return commodity_name in BULK_COMMODITIES


def apply_reefer_factors(df, commodity_name, factor_land=REEFER_FACTOR_LAND, factor_sea=REEFER_FACTOR_SEA):
    """
    Apply reefer (refrigeration) emission factors for perishable commodities.
    """
    if commodity_name not in PERISHABLE_COMMODITIES:
        return df
    
    print(f"    Applying reefer factors (land: {factor_land}x, sea: {factor_sea}x)")
    df = df.copy()
    
    # Apply land transport reefer factor (road, rail and inland waterway).
    # IWW is a land-side barge leg, so it takes factor_land, not factor_sea.
    for col in ['TTW_kgCO2_t_road', 'WTW_kgCO2_t_road', 'TTW_kgCO2_t_rail',
                'WTW_kgCO2_t_rail', 'TTW_kgCO2_t_IWW', 'WTW_kgCO2_t_IWW']:
        if col in df.columns:
            df[col] = df[col] * factor_land
    
    # Apply sea transport reefer factor (international maritime/air)
    for col in ['TTW_kgCO2_t_int', 'WTW_kgCO2_t_int']:
        if col in df.columns:
            df[col] = df[col] * factor_sea
    
    # Recalculate total emissions.
    # _IWW MUST be in these sums. It was missing until 2026-09-26: this
    # function predates global_IWW_transport_cost.parquet and was never
    # updated when that source was added, so for every perishable commodity
    # the recompute below silently DISCARDED the inland-waterway leg --
    # 22.4% of TTW on IWW routes (2.65 of 11.81 Gg in that file). Any leg
    # column present in the input must appear here, or its emissions are
    # dropped rather than merely left un-refrigerated.
    mode_cols_wtw = [col for col in ['WTW_kgCO2_t_road', 'WTW_kgCO2_t_rail', 'WTW_kgCO2_t_IWW', 'WTW_kgCO2_t_int'] if col in df.columns]
    mode_cols_ttw = [col for col in ['TTW_kgCO2_t_road', 'TTW_kgCO2_t_rail', 'TTW_kgCO2_t_IWW', 'TTW_kgCO2_t_int'] if col in df.columns]
    
    # Self-loop ("local") rows are built by build_self_loop_rows() with the
    # per-leg columns all present but ZERO -- their emissions live only in the
    # aggregate TTW/WTW columns. Recomputing the total from legs therefore
    # ZEROES them. That silently deleted every perishable commodity's
    # within-admin-unit emissions until 2026-09-26 (verified: milk/meat/egg
    # local rows read 0.000 in the pre-fix outputs). So recompute from legs
    # only where the legs actually carry the value, and scale the aggregate
    # directly otherwise.
    leg_ttw = df[mode_cols_ttw].sum(axis=1) if mode_cols_ttw else None
    leg_wtw = df[mode_cols_wtw].sum(axis=1) if mode_cols_wtw else None
    has_legs = (leg_ttw > 0) if leg_ttw is not None else None

    if has_legs is not None and not has_legs.all():
        # factor for aggregate-only rows, by mode: local/road/rail/IWW are
        # land-side, maritime/air take the sea factor.
        if 'mode' in df.columns:
            agg_factor = np.where(
                df['mode'].isin(['maritime', 'air']), factor_sea, factor_land)
        else:
            agg_factor = factor_land  # domestic frames carry land modes only
        for col, leg in [('TTW_kgCO2_t', leg_ttw), ('WTW_kgCO2_t', leg_wtw)]:
            if col not in df.columns or leg is None:
                continue
            df[col] = np.where(has_legs, leg, df[col] * agg_factor)
    else:
        if leg_wtw is not None and 'WTW_kgCO2_t' in df.columns:
            df['WTW_kgCO2_t'] = leg_wtw
        if leg_ttw is not None and 'TTW_kgCO2_t' in df.columns:
            df['TTW_kgCO2_t'] = leg_ttw

    if 'WTW_kgCO2_t' in df.columns and 'TTW_kgCO2_t' in df.columns:
        df['WTT_kgCO2_t'] = df['WTW_kgCO2_t'] - df['TTW_kgCO2_t']
    
    return df


# ============================================================================
# TRANSPORT DATA LOADING (structure from notebook)
# ============================================================================

def load_land_transport_international():
    """
    Load international land transport (road + rail + IWW).

    IWW added: global_IWW_transport_cost.parquet is 75% international rows
    (from_iso3 != to_iso3, real river-basin cross-border routes, e.g.
    Paraguay<->Argentina, Angola<->Central African Republic) that were
    never loaded anywhere in the international pipeline before -- only the
    file's domestic (from_iso3==to_iso3) rows were used, by
    load_domestic_iww_transport() for the Section 2.1a maritime->IWW swap.
    Schema is identical to the road/rail files column-for-column, so this
    is a straightforward third source in the same cheapest-per-route
    combine pattern already used for road+rail. See Methodology doc
    Section 2.1b.
    """
    print("  Loading international land transport...")

    rail_file = TRANSPORT_COST_PATH / 'Land_transport/global_rail_transport_cost.parquet'
    road_file = TRANSPORT_COST_PATH / 'Land_transport/global_road_transport_cost.parquet'
    iww_file = TRANSPORT_COST_PATH / 'Land_transport/global_IWW_transport_cost.parquet'

    if not rail_file.exists() or not road_file.exists():
        print(f"    Warning: Land transport files not found")
        return None

    # Load with dask for large files (as in notebook)
    rail_transport = dd.read_parquet(rail_file, engine='pyarrow').compute()
    if 'paths' in rail_transport.columns:
        rail_transport = rail_transport.drop(columns=['paths', 'num_paths'], errors='ignore')
    if 'cost_USD_t' in rail_transport.columns:
        rail_transport = rail_transport.rename(columns={'cost_USD_t': 'freight_USD_t'})
    rail_transport['trade_USD_t'] = rail_transport['transport_USD_t'] + rail_transport['border_USD_t']

    road_transport = dd.read_parquet(road_file, engine='pyarrow').compute()
    if 'paths' in road_transport.columns:
        road_transport = road_transport.drop(columns=['paths', 'num_paths'], errors='ignore')
    if 'cost_USD_t' in road_transport.columns:
        road_transport = road_transport.rename(columns={'cost_USD_t': 'freight_USD_t'})
    road_transport['trade_USD_t'] = road_transport['transport_USD_t'] + road_transport['border_USD_t']

    frames = [rail_transport, road_transport]
    n_iww = 0
    if iww_file.exists():
        iww_transport = dd.read_parquet(iww_file, engine='pyarrow').compute()
        iww_transport = iww_transport[iww_transport['from_iso3'] != iww_transport['to_iso3']].reset_index(drop=True)
        if 'paths' in iww_transport.columns:
            iww_transport = iww_transport.drop(columns=['paths', 'num_paths'], errors='ignore')
        if 'cost_USD_t' in iww_transport.columns:
            iww_transport = iww_transport.rename(columns={'cost_USD_t': 'freight_USD_t'})
        iww_transport['trade_USD_t'] = iww_transport['transport_USD_t'] + iww_transport['border_USD_t']
        frames.append(iww_transport)
        n_iww = len(iww_transport)
    else:
        print(f"    Warning: IWW transport file not found, proceeding without it")

    # Combine and keep cheapest per route
    combined = pd.concat(frames, ignore_index=True, sort=False)
    combined = combined.sort_values('trade_USD_t').drop_duplicates(subset=['from_id', 'to_id'], keep='first')

    print(f"    Loaded {len(rail_transport):,} rail + {len(road_transport):,} road + {n_iww:,} IWW (international) → {len(combined):,} combined")
    return combined


def load_air_transport_international():
    """
    Load international air transport - from notebook structure.
    """
    print("  Loading international air transport...")
    
    air_file = TRANSPORT_COST_PATH / 'Air_transport/global_air_transport_cost.parquet'
    
    if not air_file.exists():
        print(f"    Warning: Air transport file not found")
        return None
    
    air_transport = pd.read_parquet(air_file, engine='pyarrow')
    if 'paths' in air_transport.columns:
        air_transport = air_transport.drop(columns=['paths', 'num_paths'], errors='ignore')
    if 'cost_USD_t' in air_transport.columns:
        air_transport = air_transport.rename(columns={'cost_USD_t': 'freight_USD_t'})
    air_transport['trade_USD_t'] = air_transport['transport_USD_t'] + air_transport['border_USD_t']
    air_transport = air_transport.sort_values('trade_USD_t').drop_duplicates(subset=['from_id', 'to_id'], keep='first')
    
    print(f"    Loaded {len(air_transport):,} air routes")
    return air_transport


def load_maritime_transport_international(use_bulk=True):
    """
    Load international maritime transport - from notebook structure.
    Includes dry bulk, container, and general cargo.
    
    Parameters:
    -----------
    use_bulk : bool
        If True, include dry bulk shipping (for bulk commodities)
        If False, only use container and general cargo (for non-bulk commodities)
    """
    print(f"  Loading international maritime transport (bulk={'yes' if use_bulk else 'no'})...")
    
    dry_bulk_file = TRANSPORT_COST_PATH / 'Maritime_transport_forTransportEmissions/global_maritime_transport_cost_dry_bulk.parquet'
    container_file = TRANSPORT_COST_PATH / 'Maritime_transport_forTransportEmissions/global_maritime_transport_cost_container.parquet'
    general_file = TRANSPORT_COST_PATH / 'Maritime_transport_forTransportEmissions/global_maritime_transport_cost_general_cargo.parquet'
    
    maritime_dfs = []
    
    # Load dry bulk only if use_bulk=True
    if use_bulk and dry_bulk_file.exists():
        dry_bulk = dd.read_parquet(dry_bulk_file, engine='pyarrow').compute()
        if 'paths' in dry_bulk.columns:
            dry_bulk = dry_bulk.drop(columns=['paths', 'num_paths'], errors='ignore')
        if 'cost_USD_t' in dry_bulk.columns:
            dry_bulk = dry_bulk.rename(columns={'cost_USD_t': 'freight_USD_t'})
        dry_bulk['trade_USD_t'] = dry_bulk['transport_USD_t'] + dry_bulk['border_USD_t']
        maritime_dfs.append(dry_bulk)
        print(f"    Loaded {len(dry_bulk):,} dry bulk routes")
    
    # Always load container
    if container_file.exists():
        container = dd.read_parquet(container_file, engine='pyarrow').compute()
        if 'paths' in container.columns:
            container = container.drop(columns=['paths', 'num_paths'], errors='ignore')
        if 'cost_USD_t' in container.columns:
            container = container.rename(columns={'cost_USD_t': 'freight_USD_t'})
        container['trade_USD_t'] = container['transport_USD_t'] + container['border_USD_t']
        maritime_dfs.append(container)
        print(f"    Loaded {len(container):,} container routes")
    
    # Always load general cargo
    if general_file.exists():
        general = dd.read_parquet(general_file, engine='pyarrow').compute()
        if 'paths' in general.columns:
            general = general.drop(columns=['paths', 'num_paths'], errors='ignore')
        if 'cost_USD_t' in general.columns:
            general = general.rename(columns={'cost_USD_t': 'freight_USD_t'})
        general['trade_USD_t'] = general['transport_USD_t'] + general['border_USD_t']
        maritime_dfs.append(general)
        print(f"    Loaded {len(general):,} general cargo routes")
    
    if not maritime_dfs:
        print(f"    Warning: No maritime files found")
        return None
    
    # Combine and keep cheapest per route
    combined = pd.concat(maritime_dfs, ignore_index=True, sort=False)
    combined = combined.sort_values('trade_USD_t').drop_duplicates(subset=['from_id', 'to_id'], keep='first')
    print(f"    Combined to {len(combined):,} maritime routes (cheapest per route)")
    
    return combined


def load_domestic_land_transport():
    """
    Load domestic land transport from hinterland files - FROM NOTEBOOK.
    This is a key difference from the modified script.
    """
    print("  Loading domestic land transport (hinterland files)...")
    
    files_hinterland = glob.glob(str(HINTERLAND_PATH / '*demand_demand*'))
    
    if not files_hinterland:
        print(f"    Warning: No hinterland files found at {HINTERLAND_PATH}")
        return None
    
    domestic_land = pd.DataFrame()
    for file in files_hinterland:
        data = dd.read_parquet(file).compute()
        domestic_land = pd.concat([domestic_land, data], ignore_index=True, sort=False)
    
    # Process columns as in notebook
    domestic_land['to_id'] = domestic_land['to_id_edge'].str.split('-', expand=True)[0]
    domestic_land['to_iso3'] = domestic_land['from_iso3']

    # Mode: use each raw file's own 'mode' column directly (already correctly
    # 'road'/'rail' per source file) -- NOT re-derived from distance_km_rail,
    # which is a sub-leg decomposition field (for bundled multi-mode routes)
    # that is not populated the same way in a standalone single-mode file.
    # The old `np.where(distance_km_rail > 0, 'rail', 'road')` logic silently
    # mislabeled every genuinely-rail row as 'road' whenever a country's rail
    # file happened to leave distance_km_rail at 0 (confirmed: 100% of US
    # domestic rail rows, all 2,352 of them, were mislabeled this way -- the
    # cost-based route selection itself was correct and already favored rail
    # on ~92% of US admin pairs, since rail is genuinely cheaper there; only
    # the mode TAG was wrong). This is a shared loader (gravity/distdecay/
    # radiation all call it), so the bug affected every model's domestic
    # modal-split reporting, with severity varying by country depending on
    # how completely that country's own rail file populates distance_km_rail.

    # Calculate trade cost
    domestic_land['trade_USD_t'] = domestic_land['transport_USD_t'] + domestic_land['border_USD_t']
    # Dedup WITHIN each mode only (from_id, to_id, mode) -- NOT across modes.
    # The old cross-mode dedup ('from_id','to_id' only) kept whichever of
    # road/rail was cheapest and discarded the other entirely, which is what
    # let domestic modal split be driven by pure cost-minimization (see the
    # FAF5-based fix in blend_modes_for_flow_propensity/
    # expand_modes_after_flow_propensity, which needs BOTH road and rail
    # candidates present per pair to blend correctly). Keeping this dedup
    # within-mode still protects against genuine duplicate rows for the same
    # mode (e.g. from overlapping source files), just no longer collapses
    # across modes.
    domestic_land = domestic_land.sort_values('trade_USD_t').drop_duplicates(subset=['from_id', 'to_id', 'mode']).reset_index(drop=True)

    print(f"    Loaded {len(domestic_land):,} domestic land routes from {len(files_hinterland)} files")
    return domestic_land


def load_domestic_maritime_transport(use_bulk=True):
    """
    Load domestic maritime transport - FROM NOTEBOOK.
    This includes dry bulk, container, and general cargo for domestic routes.
    """
    print(f"  Loading domestic maritime transport (bulk={'yes' if use_bulk else 'no'})...")
    
    dry_bulk_file = TRANSPORT_COST_PATH / 'Maritime_transport_forTransportEmissions/domestic_transport_cost_dry_bulk.parquet'
    container_file = TRANSPORT_COST_PATH / 'Maritime_transport_forTransportEmissions/domestic_transport_cost_container.parquet'
    general_file = TRANSPORT_COST_PATH / 'Maritime_transport_forTransportEmissions/domestic_transport_cost_general_cargo.parquet'
    
    maritime_dfs = []
    
    # Load dry bulk only if use_bulk=True
    if use_bulk and dry_bulk_file.exists():
        dry_bulk = dd.read_parquet(dry_bulk_file, engine='pyarrow').compute()
        if 'cost_USD_t' in dry_bulk.columns:
            dry_bulk = dry_bulk.rename(columns={'cost_USD_t': 'freight_USD_t'})
        # Filter for minimum distance (as in notebook)
        dry_bulk = dry_bulk[dry_bulk['distance_km_int'] > 5].reset_index(drop=True)
        dry_bulk['trade_USD_t'] = dry_bulk['transport_USD_t'] + dry_bulk['border_USD_t']
        maritime_dfs.append(dry_bulk)
        print(f"    Loaded {len(dry_bulk):,} domestic dry bulk routes")
    
    # Always load container
    if container_file.exists():
        container = dd.read_parquet(container_file, engine='pyarrow').compute()
        if 'cost_USD_t' in container.columns:
            container = container.rename(columns={'cost_USD_t': 'freight_USD_t'})
        container = container[container['distance_km_int'] > 5].reset_index(drop=True)
        container['trade_USD_t'] = container['transport_USD_t'] + container['border_USD_t']
        maritime_dfs.append(container)
        print(f"    Loaded {len(container):,} domestic container routes")
    
    # Always load general cargo
    if general_file.exists():
        general = dd.read_parquet(general_file, engine='pyarrow').compute()
        if 'cost_USD_t' in general.columns:
            general = general.rename(columns={'cost_USD_t': 'freight_USD_t'})
        general = general[general['distance_km_int'] > 5].reset_index(drop=True)
        general['trade_USD_t'] = general['transport_USD_t'] + general['border_USD_t']
        maritime_dfs.append(general)
        print(f"    Loaded {len(general):,} domestic general cargo routes")
    
    if not maritime_dfs:
        print(f"    Warning: No domestic maritime files found")
        return None
    
    combined = pd.concat(maritime_dfs, ignore_index=True, sort=False)
    print(f"    Combined to {len(combined):,} domestic maritime routes")

    return combined


def load_domestic_iww_transport():
    """
    Load domestic inland-waterway (IWW) transport. The global IWW cost file
    (built for international land transport) already contains same-country
    (from_iso3 == to_iso3) rows for the ~37 countries with a modeled river/
    canal network -- this filters to those rows, the same way
    load_domestic_maritime_transport() filters its own source files to
    domestic-only routes.
    """
    print("  Loading domestic IWW transport...")

    iww_file = TRANSPORT_COST_PATH / 'Land_transport/global_IWW_transport_cost.parquet'

    if not iww_file.exists():
        print(f"    Warning: IWW transport file not found")
        return None

    iww = dd.read_parquet(iww_file, engine='pyarrow').compute()
    if 'paths' in iww.columns:
        iww = iww.drop(columns=['paths', 'num_paths'], errors='ignore')
    if 'cost_USD_t' in iww.columns:
        iww = iww.rename(columns={'cost_USD_t': 'freight_USD_t'})

    iww = iww[iww['from_iso3'] == iww['to_iso3']].reset_index(drop=True)
    # Filter for minimum distance (same >5km sanity filter used for domestic
    # maritime's distance_km_int, applied here to the IWW leg distance)
    iww = iww[iww['distance_km_IWW'] > 5].reset_index(drop=True)
    iww['trade_USD_t'] = iww['transport_USD_t'] + iww['border_USD_t']

    print(f"    Loaded {len(iww):,} domestic IWW routes")
    return iww


# ============================================================================
# AGGREGATION FUNCTION
# ============================================================================

def aggregate_transport_for_commodity(commodity_name, commodity_file, transport_data, mode_name):
    """
    Aggregate transport statistics for a single commodity and mode.
    Uses supply-allocated weights (production_weight, population_weight).
    """
    print(f"    Processing {commodity_name} - {mode_name}...")
    
    # Apply reefer factors BEFORE aggregation (for perishable commodities)
    transport_data = apply_reefer_factors(transport_data, commodity_name)
    
    # Load supply weights
    weights = load_supply_weights(commodity_file)
    
    # Prepare origin and destination weights
    origin_weights = weights[['ID', 'production_weight']].rename(columns={
        'ID': 'from_id',
        'production_weight': 'prod_weight'
    })
    
    dest_weights = weights[['ID', 'population_weight']].rename(columns={
        'ID': 'to_id',
        'population_weight': 'pop_weight'
    })
    
    # Merge weights with transport data
    transport_with_weights = (transport_data
                              .merge(origin_weights, on='from_id', how='left')
                              .merge(dest_weights, on='to_id', how='left'))
    
    # Fill missing weights
    transport_with_weights['prod_weight'] = transport_with_weights['prod_weight'].fillna(0.001)
    transport_with_weights['pop_weight'] = transport_with_weights['pop_weight'].fillna(0.001)
    
    # Calculate flow propensity (radiation model -- see Verschuur et al. 2025)
    transport_with_utility = create_flow_propensity_radiation(
        df=transport_with_weights,
        metric_O='prod_weight',
        metric_D='pop_weight'
    )
    
    # Aggregate to country-to-country level with weighted averages
    if 'mode' in transport_with_utility.columns:
        bil_trade_cost = (transport_with_utility
                          .groupby(['from_iso3', 'to_iso3', 'mode'])
                          .apply(weighted_trade_cost, include_groups=False)
                          .reset_index())
        
        # Calculate mode share
        mode_shares = (transport_with_utility
                       .groupby(['from_iso3', 'to_iso3', 'mode'])['flow_utility']
                       .sum()
                       .reset_index()
                       .rename(columns={'flow_utility': 'mode_share'}))
        
        bil_trade_cost = bil_trade_cost.merge(mode_shares, on=['from_iso3', 'to_iso3', 'mode'])
    else:
        bil_trade_cost = (transport_with_utility
                          .groupby(['from_iso3', 'to_iso3'])
                          .apply(weighted_trade_cost, include_groups=False)
                          .reset_index())
    
    # Add commodity name
    bil_trade_cost['commodity'] = commodity_name
    
    return bil_trade_cost


# ============================================================================
# MAIN PROCESSING FUNCTION
# ============================================================================

def process_all_commodities(test_mode=False, test_commodity=None, modes_to_process=None):
    """
    Process all commodities with appropriate transport modes.
    
    Parameters:
    -----------
    test_mode : bool
        If True, only process one commodity for testing
    test_commodity : str
        Name of commodity to test (e.g., 'Bovine Meat.csv')
    modes_to_process : list
        List of modes to process: ['land', 'air', 'maritime', 'domestic']
        If None, process all modes
    """
    # Guard against silently-dead BULK/PERISHABLE entries before doing any
    # work -- a misspelled name there costs a full pipeline rerun to discover.
    validate_commodity_class_lists()

    # Get all commodity files
    commodity_files = list(SUPPLY_PATH.glob('*.csv'))
    print(f"Found {len(commodity_files)} commodity files")
    
    if test_mode:
        if test_commodity:
            test_file = [f for f in commodity_files if f.name == test_commodity]
            if test_file:
                commodity_files = test_file
            else:
                print(f"Warning: {test_commodity} not found. Using first commodity.")
                commodity_files = [commodity_files[0]]
        else:
            commodity_files = [commodity_files[0]]
        print(f"\n⚠️  TEST MODE: Processing only {commodity_files[0].name}\n")
    
    if modes_to_process is None:
        modes_to_process = ['land', 'air', 'maritime', 'domestic']
    
    print(f"Modes to process: {modes_to_process}")
    
    # Pre-load transport data that doesn't depend on commodity
    transport_data_cache = {}
    
    if 'land' in modes_to_process:
        transport_data_cache['land'] = load_land_transport_international()

    if 'air' in modes_to_process:
        transport_data_cache['air'] = load_air_transport_international()

    # Maritime only depends on the use_bulk boolean, so there are exactly 2
    # possible datasets -- cache both once instead of reloading (~25M rows)
    # from parquet on every single commodity, which was the dominant runtime
    # cost once the flow-allocation step itself became fast (radiation model).
    maritime_cache = {}
    if 'maritime' in modes_to_process:
        maritime_cache[True] = load_maritime_transport_international(use_bulk=True)
        maritime_cache[False] = load_maritime_transport_international(use_bulk=False)

    # Domestic land (340 per-country parquet files) and domestic IWW don't
    # depend on the commodity either -- cache both once, same rationale as
    # the maritime cache above.
    domestic_land_cache = None
    domestic_iww_cache = None
    if 'domestic' in modes_to_process:
        domestic_land_cache = load_domestic_land_transport()
        domestic_iww_cache = load_domestic_iww_transport()

    # Process each commodity
    results = []
    all_output_files = []
    
    for commodity_file in commodity_files:
        commodity_name = commodity_file.stem
        use_bulk = is_bulk_commodity(commodity_name)
        
        try:
            print(f"\n{'='*70}")
            print(f"Processing: {commodity_name}")
            print(f"  Bulk commodity: {use_bulk}")
            print(f"  Perishable: {commodity_name in PERISHABLE_COMMODITIES}")
            print(f"{'='*70}")
            
            # Load supply weights for info
            weights = load_supply_weights(commodity_file)
            print(f"  Loaded weights for {len(weights)} admin regions ({weights['iso3'].nunique()} countries)")
            
            # === INTERNATIONAL TRANSPORT ===
            
            # Land transport (bilateral)
            if 'land' in modes_to_process and transport_data_cache.get('land') is not None:
                print(f"\n  --- Land (bilateral) ---")
                transport_bilateral = transport_data_cache['land'][
                    transport_data_cache['land']['from_iso3'] != transport_data_cache['land']['to_iso3']
                ].copy()
                
                result = aggregate_transport_for_commodity(
                    commodity_name=commodity_name,
                    commodity_file=commodity_file,
                    transport_data=transport_bilateral,
                    mode_name='land'
                )
                
                output_file = OUTPUT_PATH / f'transport_statistics_land_{commodity_name}.csv'
                result.to_csv(output_file, index=False)
                all_output_files.append(output_file)
                results.append(result)
                print(f"    ✓ Saved: {output_file.name}")
            
            # Air transport (bilateral)
            if 'air' in modes_to_process and transport_data_cache.get('air') is not None:
                print(f"\n  --- Air (bilateral) ---")
                transport_bilateral = transport_data_cache['air'][
                    transport_data_cache['air']['from_iso3'] != transport_data_cache['air']['to_iso3']
                ].copy()
                
                result = aggregate_transport_for_commodity(
                    commodity_name=commodity_name,
                    commodity_file=commodity_file,
                    transport_data=transport_bilateral,
                    mode_name='air'
                )
                
                output_file = OUTPUT_PATH / f'transport_statistics_air_{commodity_name}.csv'
                result.to_csv(output_file, index=False)
                all_output_files.append(output_file)
                results.append(result)
                print(f"    ✓ Saved: {output_file.name}")
            
            # Maritime transport (bilateral) - commodity-specific bulk selection
            if 'maritime' in modes_to_process:
                print(f"\n  --- Maritime (bilateral, bulk={use_bulk}) ---")
                maritime_data = maritime_cache[use_bulk]

                if maritime_data is not None:
                    transport_bilateral = maritime_data[
                        maritime_data['from_iso3'] != maritime_data['to_iso3']
                    ].copy()
                    
                    result = aggregate_transport_for_commodity(
                        commodity_name=commodity_name,
                        commodity_file=commodity_file,
                        transport_data=transport_bilateral,
                        mode_name='maritime'
                    )
                    
                    output_file = OUTPUT_PATH / f'transport_statistics_maritime_{commodity_name}.csv'
                    result.to_csv(output_file, index=False)
                    all_output_files.append(output_file)
                    results.append(result)
                    print(f"    ✓ Saved: {output_file.name}")
            
            # === DOMESTIC TRANSPORT ===
            if 'domestic' in modes_to_process:
                print(f"\n  --- Domestic (within-country) ---")

                domestic_land = domestic_land_cache
                domestic_iww = domestic_iww_cache

                # Combine all domestic modes (maritime deliberately excluded
                # per Sept 2026 decision -- domestic maritime, while real
                # coastal shipping, is replaced with domestic IWW as the
                # long-haul low-carbon domestic alternative to road/rail)
                domestic_dfs = []
                if domestic_land is not None:
                    domestic_dfs.append(domestic_land)
                if domestic_iww is not None:
                    domestic_dfs.append(domestic_iww)
                
                if domestic_dfs:
                    all_domestic = pd.concat(domestic_dfs, ignore_index=True, sort=False)
                    all_domestic = all_domestic.replace(np.nan, 0)
                    all_domestic = all_domestic.sort_values('trade_USD_t').drop_duplicates(
                        subset=['from_id', 'to_id'], keep='first'
                    ).reset_index(drop=True)
                    
                    print(f"    Combined {len(all_domestic):,} domestic routes")
                    
                    result = aggregate_transport_for_commodity(
                        commodity_name=commodity_name,
                        commodity_file=commodity_file,
                        transport_data=all_domestic,
                        mode_name='domestic'
                    )
                    
                    output_file = OUTPUT_PATH / f'transport_statistics_domestic_{commodity_name}.csv'
                    result.to_csv(output_file, index=False)
                    all_output_files.append(output_file)
                    results.append(result)
                    print(f"    ✓ Saved: {output_file.name}")
                else:
                    print(f"    ⚠️  No domestic transport data available")
        
        except Exception as e:
            print(f"  ❌ Error processing {commodity_name}: {str(e)}")
            import traceback
            traceback.print_exc()
            continue
    
    print(f"\n{'='*70}")
    print(f"Processing complete!")
    print(f"{'='*70}")
    print(f"\nGenerated {len(all_output_files)} output files:")
    for f in all_output_files:
        print(f"  - {f.name}")
    
    return results


# ============================================================================
# EXECUTION
# ============================================================================

if __name__ == "__main__":
    # CONFIGURATION
    TEST_MODE = False           # Set to True for single commodity testing
    TEST_COMMODITY = None       # e.g., 'Bovine Meat.csv'
    
    # Choose which modes to process (comment out to process all)
    # MODES = ['domestic']      # Only domestic
    # MODES = ['land', 'air', 'maritime']  # Only international
    MODES = None                # All modes
    
    print("\n" + "="*70)
    print("MERGED AGGREGATION SCRIPT")
    print("  - Transport files: Notebook structure (incl. domestic maritime & hinterland)")
    print("  - Weights: Supply_allocated (production_weight, population_weight)")
    print("  - Commodities: Full names from modified script")
    print("="*70 + "\n")
    print(f"Output directory: {OUTPUT_PATH}")
    
    results = process_all_commodities(
        test_mode=TEST_MODE,
        test_commodity=TEST_COMMODITY,
        modes_to_process=MODES
    )
    
    print("\n" + "="*70)
    print("PROCESSING COMPLETE")
    print("="*70)
