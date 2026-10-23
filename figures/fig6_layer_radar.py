"""
Figure 6 (added on request, extends spec Section 9): radar chart showing
how the two clustering layers -- Layer 1 ("how big is the problem":
transport emissions intensity, share of agrifood emissions) and Layer 2
("why is it happening": import dependence, road share, road intensity) --
vary across the 4 statistically-identified clusters plus Unstable/Mixed.

One polygon per cluster, same construction as the archetype radar charts
built earlier in this project: each axis min-max normalized ACROSS
CLUSTERS (not across countries) so all 5 axes are comparably scaled.
Colors match Fig1's cluster map exactly, for cross-figure consistency.
"""
import sys as _sys, os as _os
_sys.path.insert(0, _os.path.join(_os.path.dirname(_os.path.dirname(
    _os.path.abspath(__file__))), 'scripts'))
import config
import os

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

# same palette/order as fig1_cluster_map.py, for consistency across the figure set
PALETTE = {'1': '#E69F00', '2': '#0072B2', '3': '#D55E00', '4': '#009E73', 'Unstable_Mixed': '#999999'}
GROUP_ORDER = ['2', '1', '3', '4', 'Unstable_Mixed']
GROUP_LABELS = {
    '1': 'Low-intensity systems',
    '2': 'Large, domestic road-dominant',
    '3': 'Import-dependent, high-intensity hubs',
    '4': 'Small islands & entrepots (import-dependent)',
    'Unstable_Mixed': 'Unstable / mixed profile',
}

AXES = [
    ('transport_emissions_per_tonne_kgCO2', 'Transport emissions\nintensity'),
    ('transport_share_of_agrifood_pct', 'Share of agrifood\nemissions'),
    ('import_dependence_mass_pct', 'Import\ndependence'),
    ('road_share_emissions', 'Road share of\nemissions'),
    ('road_intensity_kgCO2_per_t', 'Road emission\nintensity'),
]
VARS = [a[0] for a in AXES]
LABELS = [a[1] for a in AXES]

if __name__ == '__main__':
    z = pd.read_csv(f'{OUT_DIR}/step6_driver_zscores.csv')
    z = z[z['variable'].isin(VARS)]
    counts = pd.read_csv(f'{OUT_DIR}/step5_country_group_assignment.csv', index_col=0)['group'].value_counts()

    profile = z.pivot(index='group', columns='variable', values='group_mean').reindex(index=GROUP_ORDER, columns=VARS)
    norm = (profile - profile.min()) / (profile.max() - profile.min())

    n_axes = len(VARS)
    angles = np.linspace(0, 2 * np.pi, n_axes, endpoint=False).tolist()
    angles += angles[:1]

    fig, ax = plt.subplots(figsize=(9, 9), subplot_kw=dict(polar=True))
    ax.set_theta_offset(np.pi / 2)
    ax.set_theta_direction(-1)
    ax.set_xticks(angles[:-1])
    ax.set_xticklabels(LABELS, fontsize=10)
    ax.set_yticks([0.25, 0.5, 0.75, 1.0])
    ax.set_yticklabels(['0.25', '0.50', '0.75', '1.00'], fontsize=7, color='grey')
    ax.set_ylim(0, 1.05)
    ax.grid(color='#cccccc', linewidth=0.6)
    ax.spines['polar'].set_color('#cccccc')

    for g in GROUP_ORDER:
        vals = norm.loc[g, VARS].tolist()
        vals += vals[:1]
        color = PALETTE[g]
        n = counts.get(g, 0)
        ax.plot(angles, vals, color=color, linewidth=2, label=f'{GROUP_LABELS[g]} (n={n})')
        ax.fill(angles, vals, color=color, alpha=0.10)

    ax.set_title('Figure 6: Key drivers by cluster',
                  fontsize=13, fontweight='bold', pad=32)
    ax.legend(loc='upper right', bbox_to_anchor=(1.45, 1.12), fontsize=9, frameon=False)

    out_path = f'{FIG_DIR}/Fig6_Layer_Radar'
    fig.savefig(f'{out_path}.png', bbox_inches='tight')
    fig.savefig(f'{out_path}.pdf', bbox_inches='tight')
    plt.close(fig)
    print(f'Wrote {out_path}.png / .pdf')

    print('\nRaw group means feeding the radar:')
    pd.set_option('display.width', 200)
    print(profile.round(2))
