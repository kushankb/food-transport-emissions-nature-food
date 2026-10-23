"""
Maps all 83 domestic-pipeline commodities to the 10 FoodTwin food groups,
sourced directly from the project's own authoritative lookup table:
data/processed/reference/fg1_fg2_fg3_lookup.csv
(foodgroup1 = our 83 detailed commodities; foodgroup3 = the 10 broad
groups). Covers all 83 commodities exactly, with no manual judgment calls
-- the source file's own commodity names just needed non-breaking-space
(\\xa0) normalization to regular spaces to match our commodity strings.

Note some assignments are non-obvious but are the FoodTwin project's own
established classification, not a choice made here: e.g. "Butter, Ghee"
and "Cream" are classified under Meat and Fish rather than Dairy and Eggs
in this source (Dairy and Eggs there covers only Eggs and Milk).
"""
import sys as _sys, os as _os
_sys.path.insert(0, _os.path.dirname(_os.path.dirname(_os.path.dirname(_os.path.abspath(__file__)))))
import config
import pandas as pd

LOOKUP_PATH = str(config.PROCESSED_DIR / 'reference' / 'fg1_fg2_fg3_lookup.csv')


def _load_lookup():
    df = pd.read_csv(LOOKUP_PATH)
    df['foodgroup1'] = df['foodgroup1'].str.replace('\xa0', ' ', regex=False)
    return df


_lookup = _load_lookup()
COMMODITY_TO_GROUP = dict(zip(_lookup['foodgroup1'], _lookup['foodgroup3']))
GROUPS = {g: sorted(_lookup.loc[_lookup['foodgroup3'] == g, 'foodgroup1']) for g in _lookup['foodgroup3'].unique()}

if __name__ == '__main__':
    faf5 = pd.read_csv(
        str(config.PROCESSED_DIR / 'reference' / 'commodity_domestic_modal_share_faf5.csv')
    )
    all_commodities = set(faf5['commodity'])
    mapped = set(COMMODITY_TO_GROUP.keys())
    print(f'{len(mapped)} / {len(all_commodities)} commodities mapped')
    missing = all_commodities - mapped
    extra = mapped - all_commodities
    if missing:
        print('MISSING (in 83-commodity list but not mapped):', sorted(missing))
    if extra:
        print('EXTRA (mapped but not in 83-commodity list):', sorted(extra))
    for g, items in sorted(GROUPS.items(), key=lambda kv: -len(kv[1])):
        print(f'  {g}: {len(items)} commodities')
