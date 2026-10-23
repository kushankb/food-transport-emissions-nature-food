"""
Figure 2 (spec Section 9): standardized heatmap of cluster means for the
main clustering variables. Rows = clusters, columns = indicators.
Diverging colormap (RdBu_r) since values are z-scores relative to the
global country mean -- centered at 0, blue=below global average,
red=above.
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

# the 5 clustering-input variables (spec: "main clustering variables"),
# in a fixed, readable order
MAIN_VARS = [
    'transport_emissions_per_tonne_kgCO2',
    'transport_share_of_agrifood_pct',
    'import_dependence_mass_pct',
    'road_share_emissions',
    'road_intensity_kgCO2_per_t',
]
SHORT_LABELS = {
    'transport_emissions_per_tonne_kgCO2': 'Transport emissions\nintensity (kg CO2/t)',
    'transport_share_of_agrifood_pct': 'Share of agrifood\nemissions (%)',
    'import_dependence_mass_pct': 'Import dependence\n(mass basis)',
    'road_share_emissions': 'Road share of\ntransport emissions',
    'road_intensity_kgCO2_per_t': 'Road emission\nintensity (kg CO2/t)',
}
GROUP_ORDER = ['1', '2', '3', '4', 'Unstable_Mixed']
GROUP_LABELS = {
    '1': 'Low-intensity systems\n(n=60)',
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
    z = pd.read_csv(f'{OUT_DIR}/step6_driver_zscores.csv')
    z = z[z['variable'].isin(MAIN_VARS)]
    piv = z.pivot(index='group', columns='variable', values='z_score')
    piv = piv.reindex(index=GROUP_ORDER, columns=MAIN_VARS)

    fig, ax = plt.subplots(figsize=(9, 6))
    vmax = np.abs(piv.values).max()
    im = ax.imshow(piv.values, cmap='RdBu_r', vmin=-vmax, vmax=vmax, aspect='auto')

    ax.set_xticks(range(len(MAIN_VARS)))
    ax.set_xticklabels([SHORT_LABELS[v] for v in MAIN_VARS], fontsize=9)
    ax.set_yticks(range(len(GROUP_ORDER)))
    ax.set_yticklabels([GROUP_LABELS[g] for g in GROUP_ORDER], fontsize=9)

    for i in range(piv.shape[0]):
        for j in range(piv.shape[1]):
            val = piv.values[i, j]
            color = 'white' if abs(val) > vmax * 0.6 else 'black'
            ax.text(j, i, f'{val:+.2f}', ha='center', va='center', fontsize=9, color=color)

    ax.set_xticks(np.arange(-0.5, len(MAIN_VARS), 1), minor=True)
    ax.set_yticks(np.arange(-0.5, len(GROUP_ORDER), 1), minor=True)
    ax.grid(which='minor', color='white', linewidth=2)
    ax.tick_params(which='minor', bottom=False, left=False)

    cbar = fig.colorbar(im, ax=ax, fraction=0.04, pad=0.03)
    cbar.set_label('Standardized difference from global mean (z-score)', fontsize=9)

    ax.set_title('Cluster profiles: standardized deviation from global mean\n(distdecay model, mid scenario, 2019-2023 avg)',
                  fontsize=12, fontweight='bold')

    fig.tight_layout()
    out_path = f'{FIG_DIR}/Fig2_Cluster_Profile_Heatmap'
    fig.savefig(f'{out_path}.png')
    fig.savefig(f'{out_path}.pdf')
    plt.close(fig)
    print(f'Wrote {out_path}.png / .pdf')
