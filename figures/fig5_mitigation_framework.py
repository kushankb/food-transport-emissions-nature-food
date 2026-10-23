"""
Figure 5 (spec Section 9): conceptual figure connecting
Country archetype -> dominant transport mechanism -> relevant mitigation
strategies. Box-and-arrow diagram, one row per cluster, built from the
Step 7 mapping (grounded in Step 6's driver evidence, not a generic
checklist).
"""
import sys as _sys, os as _os
_sys.path.insert(0, _os.path.join(_os.path.dirname(_os.path.dirname(
    _os.path.abspath(__file__))), 'scripts'))
import config
import os
import re

import pandas as pd
import textwrap

import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch

OUT_DIR = str(config.PROCESSED_DIR / 'archetype')
FIG_DIR = str(config.FIGURE_DIR)
os.makedirs(FIG_DIR, exist_ok=True)

plt.rcParams['font.family'] = 'Arial'
plt.rcParams['savefig.dpi'] = 300
plt.rcParams['savefig.bbox'] = 'tight'

ROWS = [
    {
        'archetype': 'Large, domestic\nroad-dominant (n=59)\n76% of world population',
        'mechanism': 'Scale, not rate --\ndomestic road freight over\nlong hauls',
        'strategy': 'DECARBONIZE + OPTIMIZE:\nfleet electrification, rail/\nintermodal shift, load factors',
        'color': '#0072B2',
    },
    {
        'archetype': 'Import-dependent,\nhigh-intensity hubs (n=17)\nGulf states + E. Asia',
        'mechanism': 'Compounding: long distance +\nhighest import dependence +\nleast efficient road logistics',
        'strategy': 'OPTIMIZE + DECARBONIZE:\nport/hinterland efficiency,\nlow-carbon maritime',
        'color': '#D55E00',
    },
    {
        'archetype': 'Low-intensity\nsystems (n=60)\nEurope + N.Africa/S.Asia',
        'mechanism': 'Already efficient --\nlowest intensity of\nany group',
        'strategy': 'OPTIMIZE (marginal):\nlimited structural\nupside remaining',
        'color': '#E69F00',
    },
    {
        'archetype': 'Small islands & entrepots\n(import-dependent) (n=33)',
        'mechanism': 'No domestic network --\nhighest air share of\nany group',
        'strategy': 'DECARBONIZE:\nair-to-sea mode shift,\ncold-chain, consolidation',
        'color': '#009E73',
    },
    {
        'archetype': 'Unstable / mixed (n=29)\nno consistent archetype',
        'mechanism': 'No standout driver --\nmoderate on every axis',
        'strategy': 'CASE-BY-CASE:\ncountry-level diagnostic,\nno shared package',
        'color': '#999999',
    },
]

# Same rule as the other figures: cluster sizes come from the assignment table,
# never from text typed here. Rows are keyed by their color, which is unique
# per cluster and matches CLUSTER_COLORS elsewhere in this directory.
_OUT = str(config.PROCESSED_DIR / 'archetype')
_counts = pd.read_csv(f'{_OUT}/step5_country_group_assignment.csv',
                      index_col=0)['group'].value_counts()
_COLOR_TO_GROUP = {'#E69F00': '1', '#0072B2': '2', '#D55E00': '3',
                   '#009E73': '4', '#999999': 'Unstable_Mixed'}
for _r in ROWS:
    _g = _COLOR_TO_GROUP.get(_r['color'])
    if _g is not None:
        _r['archetype'] = re.sub(r'\(n=\d+\)', f'(n={_counts.get(_g, 0)})',
                                 _r['archetype'])

# The "NN% of world population" line is a data claim too, so derive it as well
# (it read 76% from the pre-fix run and is 78.5% after; cluster 2 gained
# 9 countries). Any row carrying that phrase gets its own cluster's share.
_ind = pd.read_csv(f'{_OUT}/country_indicators_raw.csv')
_asg = pd.read_csv(f'{_OUT}/step5_country_group_assignment.csv', index_col=0)
_j = _ind.set_index('iso3')[['population']].join(_asg[['group']], how='inner').dropna()
_popshare = _j.groupby('group')['population'].sum() / _j['population'].sum() * 100
for _r in ROWS:
    _g = _COLOR_TO_GROUP.get(_r['color'])
    if _g is not None and 'of world population' in _r['archetype']:
        _r['archetype'] = re.sub(r'\d+(?:\.\d+)?% of world population',
                                 f'{_popshare.get(_g, 0):.0f}% of world population',
                                 _r['archetype'])

COL_X = [0.06, 0.40, 0.72]
COL_W = 0.26
BOX_H = 0.12
ROW_Y0 = 0.85
ROW_DY = 0.165

if __name__ == '__main__':
    fig, ax = plt.subplots(figsize=(13, 9))
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.axis('off')

    headers = ['Country Archetype', 'Dominant Mechanism', 'Mitigation Strategy']
    for x, h in zip(COL_X, headers):
        ax.text(x + COL_W / 2, 0.95, h, ha='center', va='center', fontsize=13, fontweight='bold')

    for i, row in enumerate(ROWS):
        y = ROW_Y0 - i * ROW_DY
        texts = [row['archetype'], row['mechanism'], row['strategy']]
        for j, (x, txt) in enumerate(zip(COL_X, texts)):
            face = row['color'] if j == 0 else '#f2f2f2'
            edge = row['color']
            textcolor = 'white' if j == 0 else '#222222'
            box = FancyBboxPatch((x, y - BOX_H / 2), COL_W, BOX_H,
                                  boxstyle='round,pad=0.01,rounding_size=0.02',
                                  facecolor=face, edgecolor=edge, linewidth=1.5)
            ax.add_patch(box)
            ax.text(x + COL_W / 2, y, txt, ha='center', va='center', fontsize=9.5, color=textcolor)
            if j < 2:
                arrow = FancyArrowPatch((x + COL_W, y), (COL_X[j + 1], y),
                                         arrowstyle='-|>', mutation_scale=15,
                                         color=row['color'], linewidth=1.5)
                ax.add_patch(arrow)

    ax.set_title('Figure 5: Cluster $\\rightarrow$ Mechanism $\\rightarrow$ Mitigation Strategy Framework',
                  fontsize=14, fontweight='bold', pad=10)

    out_path = f'{FIG_DIR}/Fig5_Mitigation_Framework'
    fig.savefig(f'{out_path}.png')
    fig.savefig(f'{out_path}.pdf')
    plt.close(fig)
    print(f'Wrote {out_path}.png / .pdf')
