"""
Supplementary figure: sensitivity of country-level estimates to the
flow-allocation model.

Reads data/processed/SD10_model_sensitivity.csv, which carries all three
allocation models for the global totals and the 15 largest consuming
countries -- the scope reported in the paper. Bars show the mid scenario,
whiskers the low-high plausible range. Countries are attributed on a CONSUMER
basis (country of final use) and ranked by Gravity, the primary specification.
"""
import os
import sys

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(
    os.path.abspath(__file__))), 'scripts'))
import config  # noqa: E402

plt.rcParams.update({'font.family': 'Arial', 'font.size': 10,
                     'figure.dpi': 300, 'savefig.dpi': 300})
MODEL_COLORS = {'Proportional': '#5B8C3E', 'Gravity': '#C97A2B', 'Radiation': '#8B5FA8'}
MODEL_ORDER = ['Proportional', 'Gravity', 'Radiation']


def main():
    d = pd.read_csv(config.PROCESSED_DIR / 'SD10_model_sensitivity.csv')
    c = d[d['scope'] == 'Country']
    piv = (c.pivot_table(index=['rank_primary_model', 'to_iso3'],
                         columns=['model', 'scenario'],
                         values='TTW_emissions_tCO2') / 1e6).sort_index(level='rank_primary_model')
    iso = [i[1] for i in piv.index][::-1]
    y, bar_h = np.arange(len(iso)), 0.26
    offs = {'Proportional': bar_h, 'Gravity': 0.0, 'Radiation': -bar_h}

    fig, ax = plt.subplots(figsize=(10, 8), facecolor='white')
    for m in MODEL_ORDER:
        mid, lo, hi = (piv[(m, s)].values[::-1] for s in ('mid', 'low', 'high'))
        ax.barh(y + offs[m], mid, height=bar_h, color=MODEL_COLORS[m], label=m,
                xerr=np.vstack([np.maximum(mid - lo, 0), np.maximum(hi - mid, 0)]),
                error_kw=dict(ecolor='#444444', elinewidth=0.9, capsize=2.0, capthick=0.9))
    ax.set_yticks(y); ax.set_yticklabels(iso, fontsize=11)
    ax.set_xlabel('TTW emissions, 2019–2023 average, mid scenario with '
                  'low–high range (Mt CO$_2$)', fontsize=12)
    ax.set_xlim(0, float(np.nanmax(piv.xs('high', level='scenario', axis=1).values)) * 1.08)
    ax.set_title('Top 15 consuming countries by total transport emissions,\n'
                 'across flow-allocation models', fontsize=12, fontweight='bold', loc='left')
    ax.xaxis.grid(True, lw=0.5, color='#DDDDDD'); ax.set_axisbelow(True)
    for sp in ('top', 'right', 'left'):
        ax.spines[sp].set_visible(False)
    ax.tick_params(left=False); ax.legend(loc='lower right', frameon=False, fontsize=10)

    out = os.path.join(config.FIGURE_DIR, 'Fig_Model_Sensitivity_Top15')
    fig.savefig(f'{out}.png', bbox_inches='tight', facecolor='white')
    fig.savefig(f'{out}.pdf', bbox_inches='tight', facecolor='white')
    plt.close(fig)
    print(f'Wrote {out}.png / .pdf')
    g = d[(d['scope'] == 'Global total') & (d['scenario'] == 'mid')]
    print('\nGlobal 2017 totals (mid), GtCO2:')
    for _, r in g.iterrows():
        print(f"  {r['model']:<14}{r['TTW_emissions_tCO2'] / 1e9:.3f}")


if __name__ == '__main__':
    main()
