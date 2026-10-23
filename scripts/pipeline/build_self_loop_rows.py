"""
Build self-loop (from_id == to_id) rows for domestic within-admin food flow.

Distance: geodesic centroid-to-vertex distance per admin polygon (dateline-aware).
  mean = point estimate; min/max = uncertainty bounds.
Cost/emissions: road USD/t/km and kgCO2/t/km rates, computed per-country (median
  across that country's own pure-road bilateral routes). Countries absent from the
  bilateral road table (island states, no land routes) fall back to their UN M49
  sub-region median rate; a few non-ISO admin codes (Kosovo, N. Cyprus, Akrotiri/
  Dhekelia) are manually mapped to the nearest sub-region.
"""
import sys as _sys, os as _os
_sys.path.insert(0, _os.path.dirname(_os.path.dirname(_os.path.abspath(__file__))))
import config
import geopandas as gpd
import numpy as np
import pandas as pd
from pyproj import Geod
from shapely.affinity import translate
from shapely.geometry import MultiPolygon

ADMIN_POLY_PATH = str(config.TRANSPORT_COST_DIR.parent.parent / 'Admin_regions' / 'admin_polygons.gpkg')
ROAD_COST_PATH = str(config.TRANSPORT_COST_DIR / 'Land_transport' / 'global_road_transport_cost.parquet')
REGION_PATH = str(config.TRANSPORT_COST_DIR.parent.parent / 'region_data.xlsx')

MANUAL_SUBREGION = {
    'XKO': 'Southern Europe',   # Kosovo
    'XNC': 'Western Asia',      # Northern Cyprus
    'XAD': 'Southern Europe',   # Akrotiri and Dhekelia
}

geod = Geod(ellps="WGS84")

def _fix_dateline(geom):
    minx, _, maxx, _ = geom.bounds
    if maxx - minx < 180:
        return geom
    parts = [geom] if geom.geom_type == 'Polygon' else list(geom.geoms)
    shifted = []
    for p in parts:
        px_min, _, px_max, _ = p.bounds
        if px_min < 0 and px_max < 90:
            shifted.append(translate(p, xoff=360))
        else:
            shifted.append(p)
    return MultiPolygon(shifted) if len(shifted) > 1 else shifted[0]

def _centroid_vertex_stats(geom):
    geom = _fix_dateline(geom)
    centroid = geom.centroid
    clon, clat = centroid.x, centroid.y
    if clon > 180:
        clon -= 360
    parts = [geom] if geom.geom_type == 'Polygon' else list(geom.geoms)
    all_d = []
    for p in parts:
        coords = np.array(p.exterior.coords)
        lons, lats = coords[:, 0], coords[:, 1]
        lons_wrapped = np.where(lons > 180, lons - 360, lons)
        _, _, dist = geod.inv(np.full(len(lons_wrapped), clon), np.full(len(lats), clat), lons_wrapped, lats)
        all_d.append(dist)
    d = np.concatenate(all_d)
    return pd.Series({
        'distance_km': d.mean() / 1000,
        'distance_km_min': d.min() / 1000,
        'distance_km_max': d.max() / 1000,
    })

def _build_country_rates():
    road = pd.read_parquet(
        ROAD_COST_PATH,
        columns=['from_iso3', 'distance_km', 'distance_km_road',
                 'transport_USD_t_road', 'WTW_kgCO2_t_road', 'TTW_kgCO2_t_road']
    )
    road_only = road[(road['distance_km_road'] > 0) & (road['distance_km_road'] == road['distance_km'])].copy()
    road_only['cost_per_km'] = road_only['transport_USD_t_road'] / road_only['distance_km_road']
    road_only['wtw_per_km'] = road_only['WTW_kgCO2_t_road'] / road_only['distance_km_road']
    road_only['ttw_per_km'] = road_only['TTW_kgCO2_t_road'] / road_only['distance_km_road']
    country_rates = road_only.groupby('from_iso3')[['cost_per_km', 'wtw_per_km', 'ttw_per_km']].median()

    region = pd.read_excel(REGION_PATH)[['iso3', 'sub-region']].dropna()
    iso3_to_subregion = dict(zip(region['iso3'], region['sub-region']))
    iso3_to_subregion.update(MANUAL_SUBREGION)

    region_full = pd.read_excel(REGION_PATH)[['iso3', 'region']].dropna()
    iso3_to_region = dict(zip(region_full['iso3'], region_full['region']))

    rates_with_region = country_rates.join(
        pd.Series(iso3_to_subregion, name='sub-region'), how='left'
    ).join(
        pd.Series(iso3_to_region, name='region'), how='left'
    )
    subregion_rates = rates_with_region.groupby('sub-region')[['cost_per_km', 'wtw_per_km', 'ttw_per_km']].median()
    # Oceania sub-regions (Micronesia, Polynesia, Australia & New Zealand) have zero
    # countries with road bilateral data - fall back to the Asia region median as the
    # nearest continental proxy with substantial road-cost coverage.
    asia_rates = rates_with_region.loc[rates_with_region['region'] == 'Asia', ['cost_per_km', 'wtw_per_km', 'ttw_per_km']].median()

    return country_rates, subregion_rates, iso3_to_subregion, asia_rates

def build_self_loop_rows():
    gdf = gpd.read_file(ADMIN_POLY_PATH)
    stats = gdf.geometry.apply(_centroid_vertex_stats)
    admin_dist = pd.concat([gdf[['ID', 'iso3']], stats], axis=1)

    country_rates, subregion_rates, iso3_to_subregion, asia_rates = _build_country_rates()

    df = admin_dist.rename(columns={'ID': 'from_id', 'iso3': 'from_iso3'}).copy()
    df['to_id'] = df['from_id']
    df['to_iso3'] = df['from_iso3']
    df['mode'] = 'local'

    df = df.merge(country_rates, left_on='from_iso3', right_index=True, how='left')
    df['sub-region'] = df['from_iso3'].map(iso3_to_subregion)

    missing_country = df['cost_per_km'].isna()
    subregion_fill = df.loc[missing_country, 'sub-region'].map(
        lambda r: subregion_rates.loc[r] if r in subregion_rates.index else pd.Series({'cost_per_km': np.nan, 'wtw_per_km': np.nan, 'ttw_per_km': np.nan})
    ).apply(pd.Series)
    df.loc[missing_country, ['cost_per_km', 'wtw_per_km', 'ttw_per_km']] = subregion_fill.values

    missing_subregion = df['cost_per_km'].isna()
    df.loc[missing_subregion, ['cost_per_km', 'wtw_per_km', 'ttw_per_km']] = asia_rates.values

    rate_source = np.select(
        [~missing_country, missing_country & ~missing_subregion, missing_subregion],
        ['country_specific', 'subregion_fallback', 'asia_region_fallback'],
    )
    df['rate_source'] = rate_source

    df['border_USD_t'] = 0.0
    df['transport_USD_t'] = df['distance_km'] * df['cost_per_km']
    df['trade_USD_t'] = df['transport_USD_t'] + df['border_USD_t']
    df['WTW_kgCO2_t'] = df['distance_km'] * df['wtw_per_km']
    df['TTW_kgCO2_t'] = df['distance_km'] * df['ttw_per_km']

    for bound in ['min', 'max']:
        df[f'transport_USD_t_{bound}'] = df[f'distance_km_{bound}'] * df['cost_per_km']
        df[f'WTW_kgCO2_t_{bound}'] = df[f'distance_km_{bound}'] * df['wtw_per_km']
        df[f'TTW_kgCO2_t_{bound}'] = df[f'distance_km_{bound}'] * df['ttw_per_km']

    return df

if __name__ == '__main__':
    df = build_self_loop_rows()
    print('total admin self-loop rows:', len(df))
    print('missing rate after fallback:', df['cost_per_km'].isna().sum())
    print(df[df['cost_per_km'].isna()][['from_id','from_iso3']].drop_duplicates('from_iso3'))
    print(df['rate_source'].value_counts())
    print(df[['distance_km','transport_USD_t','WTW_kgCO2_t','cost_per_km']].describe())
    df.to_csv('self_loop_rows_v2.csv', index=False)
