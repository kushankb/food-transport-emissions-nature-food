"""
Dissolves the official FAO GAUL 2024 Level-1 (sub-national) boundaries down
to country level (by iso3_code), cached as a GeoJSON for reuse across every
map figure in this analysis -- avoids re-reading/re-dissolving the 451MB
source shapefile on every figure build.

GAUL (Global Administrative Unit Layers) is FAO's own official
administrative boundary product -- the appropriate source for a paper
produced within FAO, per explicit instruction, replacing the earlier,
provenance-unconfirmed internal boundary file used in the prior
exploratory session.
"""
import sys as _sys, os as _os
_sys.path.insert(0, _os.path.join(_os.path.dirname(_os.path.dirname(_os.path.abspath(__file__))), 'scripts'))
import config
import os

import antimeridian
import geopandas as gpd
import shapely

GAUL_PATH = str(config.REPO_ROOT / 'data' / 'raw' / 'GAUL_2024_L1')
OUT_DIR = str(config.PROCESSED_DIR / 'archetype')
# cached locally (NOT under the OneDrive-synced project directory) -- the
# unsimplified dissolve produced a ~1GB GeoJSON that OneDrive's file-
# provider virtualization couldn't read back reliably even right after
# writing it; simplified geometry + a local cache avoids both problems
CACHE_PATH = '/tmp/gaul_country_boundaries_simplified.gpkg'
SIMPLIFY_TOLERANCE_DEG = 0.02  # ~2km at the equator -- plenty for a world map


def build_or_load():
    if os.path.exists(CACHE_PATH):
        return gpd.read_file(CACHE_PATH)

    print('Reading GAUL 2024 L1 (this is a 451MB shapefile, may take a minute)...')
    gdf = gpd.read_file(GAUL_PATH)
    print(f'  {len(gdf)} sub-national units, {gdf["iso3_code"].nunique()} countries')

    print('Dissolving to country level...')
    country = gdf.dissolve(by='iso3_code', as_index=False)[['iso3_code', 'gaul0_name', 'geometry']]
    country = country.rename(columns={'iso3_code': 'iso3', 'gaul0_name': 'name'})
    country = country[country['iso3'].notna() & (country['iso3'] != '')]

    print('Repairing geometry validity (dissolve can produce invalid/NaN geometry)...')
    country['geometry'] = gpd.GeoSeries(country['geometry'].make_valid(), crs=country.crs)

    print('Dropping degenerate sub-polygon slivers (dissolve artifacts, not real geography -- '
          'these were the root cause of the antimeridian fixer failing on FJI/NZL below)...')
    deslivered = []
    for geom in country['geometry']:
        if geom.geom_type == 'MultiPolygon' and len(geom.geoms) > 1:
            parts = [p for p in geom.geoms if p.area > 1e-6]
            if parts and len(parts) < len(geom.geoms):
                geom = shapely.geometry.MultiPolygon(parts) if len(parts) > 1 else parts[0]
        deslivered.append(geom)
    country['geometry'] = gpd.GeoSeries(deslivered, index=country.index, crs=country.crs)

    print('Fixing antimeridian-crossing countries (Russia, Fiji, USA/Aleutians, etc. -- '
          'without this, these render as spurious horizontal bands across the whole map '
          'after reprojection)...')
    fixed = []
    n_am_fixed = 0
    for geom in country['geometry']:
        minx, _, maxx, _ = geom.bounds
        if maxx - minx > 180:
            try:
                geom = shapely.geometry.shape(antimeridian.fix_shape(geom))  # fix_shape returns a GeoJSON dict, not a shapely geometry
                n_am_fixed += 1
            except Exception as e:
                print(f'  antimeridian fix failed for a geometry (bounds {geom.bounds}): {e}')
        fixed.append(geom)
    country['geometry'] = gpd.GeoSeries(fixed, index=country.index, crs=country.crs)
    print(f'  fixed {n_am_fixed} antimeridian-crossing countries')

    print(f'Simplifying geometry (tolerance={SIMPLIFY_TOLERANCE_DEG} deg)...')
    # A handful of complex multipolygons (many closely-spaced small
    # islands/coastal detail -- seen for ARG, CHL, FIN, FJI, FRA, GBR, GRC,
    # SAU, THA, VNM) trip a known GEOS numerical-robustness bug in
    # topology-preserving simplification (CGAlgorithmsDD::orientationIndex
    # NaN/Inf), unrelated to any actual invalidity in the geometry (bounds
    # and is_valid both check out fine for all of them). Fall back to the
    # unsimplified geometry for just those countries rather than fail the
    # whole build.
    simplified = []
    n_fallback = 0
    for geom in country['geometry']:
        try:
            simplified.append(geom.simplify(SIMPLIFY_TOLERANCE_DEG, preserve_topology=True))
        except Exception:
            simplified.append(geom)
            n_fallback += 1
    country['geometry'] = gpd.GeoSeries(simplified, index=country.index, crs=country.crs)
    if n_fallback:
        print(f'  {n_fallback} countries kept at full (unsimplified) resolution due to a GEOS simplify error')

    country = gpd.GeoDataFrame(country, geometry='geometry', crs=country.crs)
    assert isinstance(country, gpd.GeoDataFrame) and country.geometry.dtype.name == 'geometry'
    country.to_file(CACHE_PATH, driver='GPKG')
    print(f'Wrote {CACHE_PATH} ({len(country)} countries, '
          f'{os.path.getsize(CACHE_PATH) / 1e6:.1f} MB)')
    return country


if __name__ == '__main__':
    country = build_or_load()
    print(country.head())
    print(f'\n{len(country)} countries, CRS={country.geometry.crs}')
