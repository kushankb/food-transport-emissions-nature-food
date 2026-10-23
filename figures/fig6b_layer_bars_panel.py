"""
Figure 6b (alternative to the Fig6 radar, same underlying data): small-
multiples bar-panel version -- one panel per cluster, each showing the
same 5 key driver variables as bars. Bars are z-scores (cluster mean vs.
the full 198-country mean/std, from step6_driver_zscores.csv) rather than
min-max normalized across the 5 cluster means -- min-max used only 5
reference points, so one extreme cluster compressed the visible
differences among the rest and discarded actual magnitude (0 meant
"lowest of the five clusters," not "zero"). Z-scores are standardized
against the full country distribution, so they're robust to any single
cluster being an outlier, and 0 has a real meaning (global average).

Each panel uses a single color (that cluster's own identity color,
matching Fig1/Fig6) rather than a distinct hue per variable -- variables
are instead identified by short x-tick labels, shared/consistent across
every panel.
"""
import sys as _sys, os as _os
_sys.path.insert(0, _os.path.join(_os.path.dirname(_os.path.dirname(
    _os.path.abspath(__file__))), 'scripts'))
import config
import os
import re

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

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

AXES = [
    ('transport_emissions_per_tonne_kgCO2', 'Emissions\nintensity'),
    ('transport_share_of_agrifood_pct', 'Agrifood\nshare'),
    ('import_dependence_mass_pct', 'Import\ndependence'),
    ('road_share_emissions', 'Road\nshare'),
    ('road_intensity_kgCO2_per_t', 'Road\nintensity'),
]
VARS = [a[0] for a in AXES]
VAR_LABELS = [a[1] for a in AXES]

if __name__ == '__main__':
    z = pd.read_csv(f'{OUT_DIR}/step6_driver_zscores.csv')
    z = z[z['variable'].isin(VARS)]

    zmat = z.pivot(index='group', columns='variable', values='z_score').reindex(index=GROUP_ORDER, columns=VARS)
    ylim = (np.floor(zmat.values.min() * 2) / 2 - 0.2, np.ceil(zmat.values.max() * 2) / 2 + 0.2)

    fig, axes = plt.subplots(1, len(GROUP_ORDER), figsize=(16, 4.5), sharey=True)

    x = np.arange(len(VARS))
    for ax, g in zip(axes, GROUP_ORDER):
        vals = zmat.loc[g, VARS].values
        ax.bar(x, vals, color=CLUSTER_COLORS[g], edgecolor='white', linewidth=0.8, width=0.7)
        ax.axhline(0, color='#666666', linewidth=0.8)
        ax.set_xticks(x)
        ax.set_xticklabels(VAR_LABELS, fontsize=8, rotation=45, ha='right')
        ax.set_ylim(*ylim)
        ax.set_title(GROUP_LABELS[g], fontsize=9.5, fontweight='bold', color=CLUSTER_COLORS[g], pad=8)
        for spine in ['top', 'right']:
            ax.spines[spine].set_visible(False)

    axes[0].set_ylabel('Standardized value\n(z-score vs. 198-country mean)', fontsize=10)

    fig.suptitle('Figure 6b: Key drivers by cluster', fontsize=13.5, fontweight='bold', y=1.05)

    out_path = f'{FIG_DIR}/Fig6b_Cluster_Driver_Bars'
    fig.savefig(f'{out_path}.png', bbox_inches='tight')
    fig.savefig(f'{out_path}.pdf', bbox_inches='tight')
    plt.close(fig)
    print(f'Wrote {out_path}.png / .pdf')
