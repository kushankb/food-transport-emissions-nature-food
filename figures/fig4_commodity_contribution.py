"""
Figure 4 (spec Section 9): commodity groups contributing to food-transport
emissions in each cluster. Stacked horizontal bars, one row per cluster,
using the 10 FoodTwin food groups.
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

GROUP_ORDER = ['2', '1', '3', '4', 'Unstable_Mixed']
GROUP_LABELS = {
    '1': 'Low-intensity systems (n=60)',
    '2': 'Large, domestic road-dominant (n=59)',
    '3': 'Import-dependent, high-intensity hubs (n=17)',
    '4': 'Small islands & entrepots (import-dependent) (n=33)',
    'Unstable_Mixed': 'Unstable / mixed (n=29)',
}

# Cluster sizes are read from the assignment table rather than written into the
# labels above, so they cannot drift out of date when the pipeline is re-run on
# corrected data (they did: the pre-2026-09-26 counts 60/59/17/33/29 became
# 53/68/17/32/28). Only the "(n=...)" token is rewritten; the wording stays.
_counts = pd.read_csv(f'{OUT_DIR}/step5_country_group_assignment.csv',
                      index_col=0)['group'].value_counts()
GROUP_LABELS = {g: re.sub(r'\(n=\d+\)', f'(n={_counts.get(g, 0)})', lbl)
                for g, lbl in GROUP_LABELS.items()}

# fixed categorical order + Okabe-Ito-extended palette (10 groups) --
# consistent hue assignment across every figure that shows food groups
FOODGROUP_ORDER = ['Meat and Fish', 'Oils and Oilseed', 'Grains', 'Fruits', 'Starchy Roots',
                    'Vegetables', 'Dairy and Eggs', 'Pulses', 'Treenuts', 'Other']
FOODGROUP_COLORS = {
    'Meat and Fish': '#E69F00', 'Oils and Oilseed': '#0072B2', 'Grains': '#009E73',
    'Fruits': '#D55E00', 'Starchy Roots': '#CC79A7', 'Vegetables': '#56B4E9',
    'Dairy and Eggs': '#F0E442', 'Pulses': '#8B4513', 'Treenuts': '#999999', 'Other': '#4D4D4D',
}

if __name__ == '__main__':
    assignment = pd.read_csv(f'{OUT_DIR}/step5_country_group_assignment.csv', index_col=0)
    commodity_detail = pd.read_csv(f'{OUT_DIR}/country_commodity_group_detail.csv')
    commodity_detail = commodity_detail.merge(assignment[['group']], left_on='to_iso3', right_index=True, how='inner')

    by_group_fg = commodity_detail.groupby(['group', 'food_group'])['TTW_emissions_tCO2'].sum().unstack(fill_value=0)
    by_group_fg = by_group_fg.reindex(index=GROUP_ORDER, columns=FOODGROUP_ORDER)
    shares = by_group_fg.div(by_group_fg.sum(axis=1), axis=0) * 100

    fig, ax = plt.subplots(figsize=(11, 6))
    y = range(len(GROUP_ORDER))
    left = [0] * len(GROUP_ORDER)
    for fg in FOODGROUP_ORDER:
        vals = shares[fg].values
        ax.barh(y, vals, left=left, color=FOODGROUP_COLORS[fg], edgecolor='white', linewidth=1, label=fg)
        left = [l + v for l, v in zip(left, vals)]

    ax.set_yticks(y)
    ax.set_yticklabels([GROUP_LABELS[g] for g in GROUP_ORDER], fontsize=10)
    ax.set_xlabel('Share of cluster transport emissions (%)', fontsize=11)
    ax.set_xlim(0, 100)
    ax.set_title('Commodity contribution to transport emissions by cluster', fontsize=13, fontweight='bold')
    ax.legend(loc='upper center', bbox_to_anchor=(0.5, -0.12), ncol=5, frameon=False, fontsize=9)
    for spine in ['top', 'right']:
        ax.spines[spine].set_visible(False)

    fig.tight_layout()
    out_path = f'{FIG_DIR}/Fig4_Commodity_Contribution'
    fig.savefig(f'{out_path}.png', bbox_inches='tight')
    fig.savefig(f'{out_path}.pdf', bbox_inches='tight')
    plt.close(fig)
    print(f'Wrote {out_path}.png / .pdf')
