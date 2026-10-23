"""
Build the authoritative Kastner item -> transport commodity classification.

Replaces the hand-built Scripts/trade_to_transport_lookup.csv, which a
2026-09-26 audit found to contain 10 genuine mislabels (items with no natural
food bucket had been parked in arbitrary buckets that happened to have no
legitimate occupant -- most consequentially the 2 Gt sugar aggregate, which
had been parked in 'Marine Fish, Other' because Kastner contains no fish
items at all, leaving that bucket free).

Writes two files:

  kastner_item_classification.csv  -- all 208 Kastner item codes with item
      name, corrected transport commodity, is_food flag and 2019-2023
      tonnage. This is the audit trail and the basis for item-level (208)
      reporting.

  trade_to_transport_lookup.csv    -- the 2-column lookup the pipeline joins
      on, regenerated with corrections applied and non-food items REMOVED.
      Excluding non-food items by simply leaving them out of the join key is
      deliberate: the pipeline already drops unmapped codes, so no downstream
      code has to change.

Totals are unaffected by how finely items are grouped -- the allocation is
algebraically identity-preserving:
    sum_c rate_c * (sum_{i in c} tonnage_i) == sum_c sum_{i in c} rate_c * tonnage_i
so what changes here is which RATE each tonne is assigned, not the tonnage.
"""
import sys as _sys, os as _os
_sys.path.insert(0, _os.path.dirname(_os.path.abspath(__file__)))
import config
import sys
from pathlib import Path

import pandas as pd
import pyreadr

BASE = config.REPO_ROOT
SUPPLY_PATH = config.SUPPLY_DIR
META = BASE / 'Data/Kastner_2010_2020/metadata_level1_tracing.xlsx'
RDS = BASE / 'Data/Kastner_2010_2020/production_consumption_data_2010-2024.rds'
LOOKUP_OUT = BASE / 'Scripts/trade_to_transport_lookup.csv'
CLASS_OUT = BASE / 'Scripts/kastner_item_classification.csv'
YEARS = [2019, 2020, 2021, 2022, 2023]

# ---------------------------------------------------------------------------
# Corrections: item_code -> correct transport commodity.
# Each was verified against the FAOSTAT item name in metadata_level1_tracing.
# ---------------------------------------------------------------------------
CORRECTIONS = {
    2545: 'Sugar (Raw Equivalent)',      # was Marine Fish, Other  (401.7 Mt/yr)
     260: 'Olives (including preserved)',# was Rape and Mustardseed (22.1)
    1037: 'Fats, Animals, Raw',          # was Offals, Edible       (9.2)
     947: 'Bovine Meat',                 # was Offals, Edible       (6.8) buffalo MEAT
    1130: 'Milk - Excluding Butter',     # was Poultry Meat         (4.0) camel MILK
    1182: 'Sugar (Raw Equivalent)',      # was Spices, Other        (1.9) honey
     671: 'Tea (including mate)',        # was Pepper               (1.6) mate
     948: 'Offals, Edible',              # was Milk - Excluding Butter (1.2)
     949: 'Fats, Animals, Raw',          # was Milk - Excluding Butter (0.4)
    1129: 'Fats, Animals, Raw',          # was Poultry Meat         (0.0) camel fat
    1176: 'Marine Fish, Other',          # was Spices, Other        (0.0) snails
     692: 'Spices, Other',               # was Cloves               (0.0) vanilla
    # Dedicated rate files existed but sat empty while the actual commodity
    # was pooled into the 'Spices, Other' grab-bag. Use the specific file.
     687: 'Pepper',                       # was Spices, Other        (0.9) pepper
     698: 'Cloves',                       # was Spices, Other        (0.2) cloves
     689: 'Pimento',                      # was Spices, Other        (4.6) dried
                                          #   chillies/peppers incl. Pimenta spp.
}

# Non-food agricultural items: fibres, hides/skins, wool, rubber, tobacco,
# silk, beeswax, pyrethrum. Kastner tracks these because it traces
# agricultural biomass, but they are not food and must not carry food
# transport rates (rubber and tobacco were inheriting spice rates; cattle
# hides were inheriting dairy rates including the reefer uplift).
# NOTE the fibre/food pairs are distinct item codes and only the fibre half
# is excluded: 771 flax fibre (excluded) vs 333 linseed (kept);
# 777 hemp fibre (excluded) vs 336 hempseed (kept).
NON_FOOD = {
    780: 'jute fibre',        782: 'kenaf/bast fibre',  789: 'sisal fibre',
    788: 'ramie fibre',       777: 'hemp fibre',        771: 'flax fibre',
    800: 'agave fibre',       809: 'abaca fibre',       813: 'coir fibre',
    821: 'other fibre crops', 836: 'natural rubber',    826: 'tobacco',
    919: 'cattle hides',      957: 'buffalo hides',     995: 'sheep skins',
   1025: 'goat skins',        987: 'wool',             1185: 'silk cocoons',
   1183: 'beeswax',           754: 'pyrethrum',
}


def main():
    valid = {p.stem for p in SUPPLY_PATH.glob('*.csv')}
    if not valid:
        sys.exit(f'ERROR: no supply files found under {SUPPLY_PATH}')
    print(f'{len(valid)} transport commodities available as rate files')

    m = pd.read_excel(META, sheet_name='Item Codes', header=None,
                      names=['code', 'name'])
    m['code'] = pd.to_numeric(m['code'], errors='coerce')
    names = dict(zip(m.dropna(subset=['code'])['code'].astype(int),
                     m.dropna(subset=['code'])['name'].astype(str)))

    lk = pd.read_csv(BASE / 'Scripts/trade_to_transport_lookup.csv.bak_20260926')
    lk['Item_Code'] = pd.to_numeric(lk['Item_Code']).astype(int)
    lk['Item_Name'] = lk['Item_Code'].map(names)

    lk['Transport_Commodity_orig'] = lk['Transport_Commodity']
    lk['Transport_Commodity'] = lk.apply(
        lambda r: CORRECTIONS.get(r['Item_Code'], r['Transport_Commodity']), axis=1)
    lk['corrected'] = lk['Item_Code'].isin(CORRECTIONS)
    lk['is_food'] = ~lk['Item_Code'].isin(NON_FOOD)
    lk['non_food_reason'] = lk['Item_Code'].map(NON_FOOD).fillna('')

    # ---- every target must be a real rate file, or the join silently drops it
    bad = sorted(set(lk['Transport_Commodity']) - valid)
    if bad:
        sys.exit(f'ERROR: mapping targets with no rate file: {bad}')
    print('all mapping targets resolve to a real rate file')

    print('Loading Kastner tonnage...')
    res = pyreadr.read_r(str(RDS))
    df = res[list(res.keys())[0]]
    for c in ['Item.Code', 'Year', 'primary.equivalents']:
        df[c] = pd.to_numeric(df[c], errors='coerce')
    d = df[df['Year'].isin(YEARS)]
    ton = d.groupby(d['Item.Code'].astype('Int64'))['primary.equivalents'].sum()
    lk['tonnage_t_2019_2023'] = lk['Item_Code'].map(ton).fillna(0.0)
    lk['Mt_per_year'] = lk['tonnage_t_2019_2023'] / 1e6 / len(YEARS)

    # ---- coverage check: every Kastner code must still be accounted for
    all_codes = set(d['Item.Code'].dropna().astype(int))
    missing = all_codes - set(lk['Item_Code'])
    if missing:
        sys.exit(f'ERROR: {len(missing)} Kastner codes absent from table: '
                 f'{sorted(missing)[:20]}')
    print(f'all {len(all_codes)} Kastner item codes present in the table')

    cols = ['Item_Code', 'Item_Name', 'Transport_Commodity', 'is_food',
            'non_food_reason', 'corrected', 'Transport_Commodity_orig',
            'tonnage_t_2019_2023', 'Mt_per_year']
    lk.sort_values('Item_Code')[cols].to_csv(CLASS_OUT, index=False)

    food = lk[lk['is_food']].sort_values('Item_Code')
    food[['Item_Code', 'Transport_Commodity']].to_csv(LOOKUP_OUT, index=False)

    tot = lk['Mt_per_year'].sum()
    exc = lk.loc[~lk['is_food'], 'Mt_per_year'].sum()
    print(f'\nwrote {CLASS_OUT.name}: {len(lk)} items')
    print(f'wrote {LOOKUP_OUT.name}: {len(food)} food items '
          f'-> {food["Transport_Commodity"].nunique()} commodities')
    print(f'\ntonnage: {tot:,.0f} Mt/yr total, '
          f'{exc:,.1f} Mt/yr excluded as non-food ({exc/tot*100:.2f}%), '
          f'{tot-exc:,.0f} Mt/yr retained as food')
    print(f'reassigned by correction: '
          f'{lk.loc[lk["corrected"], "Mt_per_year"].sum():,.1f} Mt/yr')


if __name__ == '__main__':
    main()
