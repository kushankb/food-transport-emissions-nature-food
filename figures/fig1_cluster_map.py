"""
Figure 1 (spec Section 9): global map showing countries colored by
cluster. Equal Earth projection, FAO's own GAUL 2024 L1 boundaries
(dissolved to country level by build_gaul_country_boundaries.py).
"""
import sys as _sys, os as _os
_sys.path.insert(0, _os.path.join(_os.path.dirname(_os.path.dirname(
    _os.path.abspath(__file__))), 'scripts'))
import config
import os

import geopandas as gpd
import matplotlib.patches as mpatches
import matplotlib.pyplot as plt
import pandas as pd

from build_gaul_country_boundaries import build_or_load

OUT_DIR = str(config.PROCESSED_DIR / 'archetype')
FIG_DIR = str(config.FIGURE_DIR)
os.makedirs(FIG_DIR, exist_ok=True)

plt.rcParams['font.family'] = 'Arial'
plt.rcParams['font.size'] = 10
plt.rcParams['figure.dpi'] = 300
plt.rcParams['savefig.dpi'] = 300
plt.rcParams['savefig.bbox'] = 'tight'

# Okabe-Ito colorblind-safe palette, consistent with the map/radar figures
# built earlier in this project
PALETTE = {
    '1': '#E69F00',
    '2': '#0072B2',
    '3': '#D55E00',
    '4': '#009E73',
    'Unstable_Mixed': '#999999',
}
LABELS = {
    '1': 'Low-intensity systems',
    '2': 'Large, domestic road-dominant',
    '3': 'Import-dependent, high-intensity hubs',
    '4': 'Small islands & entrepots (import-dependent)',
    'Unstable_Mixed': 'Unstable / mixed profile',
}
GROUP_ORDER = ['2', '1', '3', '4', 'Unstable_Mixed']

if __name__ == '__main__':
    assignment = pd.read_csv(f'{OUT_DIR}/step5_country_group_assignment.csv', index_col=0)
    world = build_or_load()
    world = world.merge(assignment[['group']], left_on='iso3', right_index=True, how='left')
    world_eq = world.to_crs('+proj=eqearth')

    fig, ax = plt.subplots(figsize=(14, 7.5))
    world_eq[world_eq['group'].isna()].plot(ax=ax, color='#e5e5e5', edgecolor='white', linewidth=0.3)

    legend_handles = []
    for g in GROUP_ORDER:
        color = PALETTE[g]
        sub = world_eq[world_eq['group'] == g]
        sub.plot(ax=ax, color=color, edgecolor='white', linewidth=0.3)
        n = (assignment['group'] == g).sum()
        legend_handles.append(mpatches.Patch(color=color, label=f'{LABELS[g]} (n={n})'))

    ax.set_axis_off()
    ax.set_title('Food-transport system archetypes by country\n'
                  '(hierarchical Ward clustering, k=4, bootstrap-validated; distdecay model, 2019-2023 avg)',
                  fontsize=13, fontweight='bold')
    ax.legend(handles=legend_handles, loc='lower left', fontsize=9.5, frameon=False)

    out_path = f'{FIG_DIR}/Fig1_Cluster_Map'
    fig.savefig(f'{out_path}.png')
    fig.savefig(f'{out_path}.pdf')
    plt.close(fig)
    print(f'Wrote {out_path}.png / .pdf')

    n_unmatched = world['group'].isna().sum()
    print(f'{n_unmatched} GAUL countries with no cluster assignment (not in the 198-country analysis set)')
