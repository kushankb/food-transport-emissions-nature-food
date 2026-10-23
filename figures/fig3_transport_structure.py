"""
Figure 3 (spec Section 9): for each cluster, show (a) domestic vs
international share of emissions, (b) road vs maritime vs rail/IWW vs air
mode shares. Stacked horizontal bars, one row per cluster.
"""
import sys as _sys, os as _os
_sys.path.insert(0, _os.path.join(_os.path.dirname(_os.path.dirname(
    _os.path.abspath(__file__))), 'scripts'))
import config
import os
import re

import matplotlib.pyplot as plt
import pandas as pd

OUT_DIR = str(config.PROCESSED_DIR / 'archetype')
FIG_DIR = str(config.FIGURE_DIR)
os.makedirs(FIG_DIR, exist_ok=True)

plt.rcParams['font.family'] = 'Arial'
plt.rcParams['font.size'] = 10
plt.rcParams['figure.dpi'] = 300
plt.rcParams['savefig.dpi'] = 300
plt.rcParams['savefig.bbox'] = 'tight'

ROUTE_COLORS = {'Domestic': '#803930', 'International': '#0E76A8'}
MODE_COLORS = {'road': '#803930', 'maritime': '#0E76A8', 'air': '#BF5B04', 'railIWW': '#6B4C93'}

GROUP_ORDER = ['2', '1', '3', '4', 'Unstable_Mixed']
GROUP_LABELS = {
    '1': 'Low-intensity\nsystems (n=60)',
    '2': 'Large, domestic\nroad-dominant (n=59)',
    '3': 'Import-dependent,\nhigh-intensity hubs (n=17)',
    '4': 'Small islands & entrepots\n(import-dependent) (n=33)',
    'Unstable_Mixed': 'Unstable / mixed\n(n=29)',
}

# Cluster sizes are read from the assignment table rather than written into the
# labels above, so they cannot drift out of date when the pipeline is re-run on
# corrected data (they did: the pre-2026-09-26 counts 60/59/17/33/29 became
# 53/68/17/32/28). Only the "(n=...)" token is rewritten; the wording stays.
_counts = pd.read_csv(f'{OUT_DIR}/step5_country_group_assignment.csv',
                      index_col=0)['group'].value_counts()
GROUP_LABELS = {g: re.sub(r'\(n=\d+\)', f'(n={_counts.get(g, 0)})', lbl)
                for g, lbl in GROUP_LABELS.items()}

if __name__ == '__main__':
    summary = pd.read_csv(f'{OUT_DIR}/step5_cluster_descriptions.csv', index_col=0)

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13, 6))

    # Panel 1: domestic vs international (median international share)
    y = range(len(GROUP_ORDER))
    intl = [summary.loc[g, 'median_international_share_emissions'] * 100 for g in GROUP_ORDER]
    dom = [100 - v for v in intl]
    ax1.barh(y, dom, color=ROUTE_COLORS['Domestic'], edgecolor='white', linewidth=1.2, label='Domestic')
    ax1.barh(y, intl, left=dom, color=ROUTE_COLORS['International'], edgecolor='white', linewidth=1.2, label='International')
    ax1.set_yticks(y)
    ax1.set_yticklabels([GROUP_LABELS[g] for g in GROUP_ORDER], fontsize=9.5)
    ax1.set_xlabel('Median share of transport emissions (%)', fontsize=10)
    ax1.set_title('Domestic vs. International', fontsize=12, fontweight='bold')
    ax1.set_xlim(0, 100)
    ax1.legend(loc='lower right', frameon=False, fontsize=9)
    for spine in ['top', 'right']:
        ax1.spines[spine].set_visible(False)

    # Panel 2: mode shares (road / maritime / air / rail+IWW)
    modes = ['road', 'maritime', 'air', 'railIWW']
    mode_col_map = {'road': 'median_road_share_emissions', 'maritime': 'median_maritime_share_emissions',
                     'air': 'median_air_share_emissions', 'railIWW': 'median_railIWW_share_emissions'}
    left = [0] * len(GROUP_ORDER)
    for m in modes:
        vals = [summary.loc[g, mode_col_map[m]] * 100 for g in GROUP_ORDER]
        ax2.barh(y, vals, left=left, color=MODE_COLORS[m], edgecolor='white', linewidth=1.2,
                 label={'railIWW': 'Rail / IWW'}.get(m, m.capitalize()))
        left = [l + v for l, v in zip(left, vals)]
    ax2.set_yticks(y)
    ax2.set_yticklabels([])
    ax2.set_xlabel('Median share of transport emissions (%)', fontsize=10)
    ax2.set_title('Transport Mode Mix', fontsize=12, fontweight='bold')
    ax2.set_xlim(0, 100)
    ax2.legend(loc='lower right', frameon=False, fontsize=9, ncol=2)
    for spine in ['top', 'right']:
        ax2.spines[spine].set_visible(False)

    fig.suptitle('Transport structure by cluster (median country in each group)', fontsize=13.5, fontweight='bold', y=1.02)
    fig.tight_layout()
    out_path = f'{FIG_DIR}/Fig3_Transport_Structure'
    fig.savefig(f'{out_path}.png', bbox_inches='tight')
    fig.savefig(f'{out_path}.pdf', bbox_inches='tight')
    plt.close(fig)
    print(f'Wrote {out_path}.png / .pdf')
