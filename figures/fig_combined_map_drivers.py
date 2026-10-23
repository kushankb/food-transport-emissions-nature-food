"""
Manuscript-ready combined panel figure(s): map(s) on top, key-driver bar
panels (one per cluster) on the bottom. Antarctica is dropped from every
map (not part of the country-level analysis, just wastes vertical map
space). No figure-number text and no titles/subtitles that belong in a
caption rather than on the figure itself -- only the labels actually
needed to read the figure.

Builds TWO versions:
  - Fig_Combined_Map_Drivers: total transport emissions map (left) +
    cluster archetype map (right) + driver bars
  - Fig_Combined_ClusterMap_Drivers: cluster archetype map only + driver
    bars (no emissions map)
"""
import sys as _sys, os as _os
_sys.path.insert(0, _os.path.join(_os.path.dirname(_os.path.dirname(
    _os.path.abspath(__file__))), 'scripts'))
import config
import os

import geopandas as gpd
import matplotlib.gridspec as gridspec
import matplotlib.patches as mpatches
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.colors import LogNorm

from build_gaul_country_boundaries import build_or_load

OUT_DIR = str(config.PROCESSED_DIR / 'archetype')
FIG_DIR = str(config.FIGURE_DIR)
os.makedirs(FIG_DIR, exist_ok=True)

plt.rcParams['font.family'] = 'Arial'
plt.rcParams['font.size'] = 10
plt.rcParams['figure.dpi'] = 300
plt.rcParams['savefig.dpi'] = 300
plt.rcParams['savefig.bbox'] = 'tight'

CLUSTER_COLORS = {'1': '#E69F00', '2': '#0072B2', '3': '#D55E00', '4': '#009E73', 'Unstable_Mixed': '#999999'}
GROUP_ORDER = ['2', '1', '3', '4', 'Unstable_Mixed']
MAP_LEGEND_LABELS = {
    '1': 'Low-intensity systems',
    '2': 'Large, domestic road-dominant',
    '3': 'Import-dependent, high-intensity hubs',
    '4': 'Small islands & entrepots (import-dependent)',
    'Unstable_Mixed': 'Unstable / mixed profile',
}
BAR_PANEL_LABELS = {
    '1': 'Low-intensity\nsystems',
    '2': 'Large, domestic\nroad-dominant',
    '3': 'Import-dependent,\nhigh-intensity hubs',
    '4': 'Small islands &\nentrepots (import-dep.)',
    'Unstable_Mixed': 'Unstable /\nmixed',
}

AXES = [
    ('transport_emissions_per_tonne_kgCO2', 'Emissions\nintensity'),
    ('transport_share_of_agrifood_pct', 'Agrifood\nshare'),
    ('import_dependence_mass_pct', 'Import\ndependence'),
    ('road_share_emissions', 'Road\nshare'),
    ('road_intensity_kgCO2_per_t', 'Road\nintensity'),
]
VARS = [a[0] for a in AXES]
VAR_LABELS = [a[1] for a in AXES]

EM_CMAP = 'Oranges'  # off-white to bright orange, single-hue sequential


def load_data():
    assignment = pd.read_csv(f'{OUT_DIR}/step5_country_group_assignment.csv', index_col=0)
    indicators = pd.read_csv(f'{OUT_DIR}/country_indicators_raw.csv').set_index('iso3')

    world = build_or_load()
    world = world[world['iso3'] != 'ATA']  # drop Antarctica from every map
    world = world.merge(assignment[['group']], left_on='iso3', right_index=True, how='left')
    world = world.merge(indicators[['TTW_total_tCO2']], left_on='iso3', right_index=True, how='left')
    world_eq = world.to_crs('+proj=eqearth')

    z = pd.read_csv(f'{OUT_DIR}/step6_driver_zscores.csv')
    z = z[z['variable'].isin(VARS)]
    # z-scores (cluster mean vs. full 198-country mean/std), not min-max
    # across the 5 cluster means -- min-max let one extreme cluster
    # compress the visible differences among the rest and discarded actual
    # magnitude; z-scores are robust to that and 0 has a real meaning
    # (global average)
    zmat = z.pivot(index='group', columns='variable', values='z_score').reindex(index=GROUP_ORDER, columns=VARS)
    ylim = (np.floor(zmat.values.min() * 2) / 2 - 0.2, np.ceil(zmat.values.max() * 2) / 2 + 0.2)
    counts = assignment['group'].value_counts()
    return world_eq, zmat, ylim, counts


def plot_emissions_map(fig, gs_cell, world_eq):
    ax_em = fig.add_subplot(gs_cell[0])
    world_eq[world_eq['TTW_total_tCO2'].isna()].plot(ax=ax_em, color='#e5e5e5', edgecolor='white', linewidth=0.3)
    has_em = world_eq[world_eq['TTW_total_tCO2'].notna()]
    em_norm = LogNorm(vmin=has_em['TTW_total_tCO2'].min(), vmax=has_em['TTW_total_tCO2'].max())
    has_em.plot(ax=ax_em, column='TTW_total_tCO2', cmap=EM_CMAP, norm=em_norm, edgecolor='white', linewidth=0.3)
    ax_em.set_axis_off()

    cax = fig.add_subplot(gs_cell[1])
    cax_inset = cax.inset_axes([0.25, 0.55, 0.5, 0.3])
    cax.axis('off')
    sm = plt.cm.ScalarMappable(cmap=EM_CMAP, norm=em_norm)
    cbar = fig.colorbar(sm, cax=cax_inset, orientation='horizontal')
    cbar.set_label('Total transport emissions (t CO2)', fontsize=9.5)
    cbar.ax.tick_params(labelsize=8)


def plot_cluster_map(fig, gs_cell, world_eq, counts, legend_ncol=2, legend_fontsize=8.5):
    ax_map = fig.add_subplot(gs_cell[0])
    world_eq[world_eq['group'].isna()].plot(ax=ax_map, color='#e5e5e5', edgecolor='white', linewidth=0.3)
    legend_handles = []
    for g in GROUP_ORDER:
        sub = world_eq[world_eq['group'] == g]
        sub.plot(ax=ax_map, color=CLUSTER_COLORS[g], edgecolor='white', linewidth=0.3)
        legend_handles.append(mpatches.Patch(color=CLUSTER_COLORS[g],
                                              label=f'{MAP_LEGEND_LABELS[g]} (n={counts[g]})'))
    ax_map.set_axis_off()

    ax_map_legend = fig.add_subplot(gs_cell[1])
    ax_map_legend.axis('off')
    ax_map_legend.legend(handles=legend_handles, loc='upper center', bbox_to_anchor=(0.5, 1.05),
                          ncol=legend_ncol, fontsize=legend_fontsize,
                          frameon=False, handlelength=1.2, columnspacing=1.0)


def plot_bars(fig, gs_bars, zmat, ylim, counts):
    x = np.arange(len(VARS))
    bar_axes = []
    for i, g in enumerate(GROUP_ORDER):
        ax = fig.add_subplot(gs_bars[0, i], sharey=bar_axes[0] if bar_axes else None)
        bar_axes.append(ax)
        vals = zmat.loc[g, VARS].values
        ax.bar(x, vals, color=CLUSTER_COLORS[g], edgecolor='white', linewidth=0.8, width=0.7, zorder=3)
        ax.axhline(0, color='#666666', linewidth=0.9, zorder=2)
        for xi, v in zip(x, vals):
            offset = 0.06 if v >= 0 else -0.06
            va = 'bottom' if v >= 0 else 'top'
            ax.text(xi, v + offset, f'{v:+.2f}', ha='center', va=va, fontsize=7.5, color='#333333', zorder=4)
        ax.set_xticks(x)
        ax.set_xticklabels(VAR_LABELS, fontsize=9, rotation=45, ha='right')
        ax.set_ylim(*ylim)
        ax.set_title(f'{BAR_PANEL_LABELS[g]} (n={counts[g]})', fontsize=11.5, fontweight='bold',
                     color=CLUSTER_COLORS[g])
        ax.tick_params(axis='y', labelsize=9.5)
        for spine in ['top', 'right']:
            ax.spines[spine].set_visible(False)
        if i > 0:
            plt.setp(ax.get_yticklabels(), visible=False)
    bar_axes[0].set_ylabel('Standardized value (z-score)', fontsize=11)


def build_both_maps(world_eq, zmat, ylim, counts):
    # total height increased and ratio rebalanced vs. the map row so the
    # bar row gets more absolute room (was feeling squeezed) while keeping
    # the maps row's own absolute height -- and therefore the maps'
    # aspect-correct sizing -- unchanged
    fig = plt.figure(figsize=(22, 10.9))
    gs = gridspec.GridSpec(2, 1, height_ratios=[1.6, 1], hspace=0.2, figure=fig)
    # maps row is split into its OWN 2x2 sub-grid: map axes on top, a
    # same-width, same-height legend/colorbar strip below each map -- both
    # map axes are then the exact same GridSpec cell size, so neither the
    # colorbar nor the patch legend can shrink one map relative to the
    # other (a plain `fig.colorbar(ax=...)` call steals space from its
    # target axes and was the actual cause of the two maps rendering at
    # different sizes in an earlier version, not just a visual-footprint
    # mismatch). height_ratios [5,1] closely matches each map's actual
    # rendered height, closing the gap between map and legend/colorbar.
    gs_maps = gridspec.GridSpecFromSubplotSpec(2, 2, subplot_spec=gs[0], height_ratios=[5, 1],
                                                hspace=0.03, wspace=0.06)
    gs_bars = gridspec.GridSpecFromSubplotSpec(1, len(GROUP_ORDER), subplot_spec=gs[1], wspace=0.22)

    plot_emissions_map(fig, (gs_maps[0, 0], gs_maps[1, 0]), world_eq)
    plot_cluster_map(fig, (gs_maps[0, 1], gs_maps[1, 1]), world_eq, counts)
    plot_bars(fig, gs_bars, zmat, ylim, counts)

    out_path = f'{FIG_DIR}/Fig_Combined_Map_Drivers'
    fig.savefig(f'{out_path}.png', bbox_inches='tight')
    fig.savefig(f'{out_path}.pdf', bbox_inches='tight')
    plt.close(fig)
    print(f'Wrote {out_path}.png / .pdf')


def build_cluster_map_only(world_eq, zmat, ylim, counts):
    # map row sized so a full 16-in-wide map (Equal Earth aspect ~2.04)
    # actually fills that width instead of being height-constrained and
    # letterboxed -- the previous [2.3,1]/10.5in combination left the map
    # box shorter than its natural aspect needed, shrinking the rendered
    # map and wasting the freed width as blank side margins.
    # total height increased and ratio rebalanced vs. the map row so the
    # bar row gets more absolute room (was feeling squeezed) while keeping
    # the map row's own absolute height -- and therefore the map's
    # aspect-correct sizing -- unchanged
    fig = plt.figure(figsize=(16, 13.8))
    gs = gridspec.GridSpec(2, 1, height_ratios=[2.3, 1], hspace=0.12, figure=fig)
    # legend now wraps to 2 rows (ncol=3 -> 3+2), so it gets a bit more of
    # the row's height than a single-line legend needed, and the extra
    # room lets the text run larger
    gs_map = gridspec.GridSpecFromSubplotSpec(2, 1, subplot_spec=gs[0], height_ratios=[8.3, 1.4], hspace=0.02)
    gs_bars = gridspec.GridSpecFromSubplotSpec(1, len(GROUP_ORDER), subplot_spec=gs[1], wspace=0.22)

    plot_cluster_map(fig, (gs_map[0], gs_map[1]), world_eq, counts, legend_ncol=3, legend_fontsize=13)
    plot_bars(fig, gs_bars, zmat, ylim, counts)

    out_path = f'{FIG_DIR}/Fig_Combined_ClusterMap_Drivers'
    fig.savefig(f'{out_path}.png', bbox_inches='tight')
    fig.savefig(f'{out_path}.pdf', bbox_inches='tight')
    plt.close(fig)
    print(f'Wrote {out_path}.png / .pdf')


if __name__ == '__main__':
    world_eq, zmat, ylim, counts = load_data()
    build_both_maps(world_eq, zmat, ylim, counts)
    build_cluster_map_only(world_eq, zmat, ylim, counts)
