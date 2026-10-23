"""
Stacked bar chart of transport emissions as a share of national agrifood
emissions, with bar WIDTH proportional to log10 of each country's absolute
food-transport emissions.

height = transport share of national agrifood emissions, split domestic /
         international (additive, so the stack is legitimate)
width  = log10(absolute emissions), so that countries spanning five orders of
         magnitude (0.001 to 164 Mt CO2) are all visible

IMPORTANT INTERPRETATION NOTE: because the widths are logarithmic, bar AREA is
NOT proportional to emissions and the horizontal axis is NOT cumulative share
of the global total. Width encodes order of magnitude only. A linear-width
version, in which the x-axis does read as cumulative share, is produced by
fig_share_width_weighted.py; a panel version with no width encoding at all is
produced by fig_share_stacked.py.
"""
import sys as _sys, os as _os
_sys.path.insert(0, _os.path.join(_os.path.dirname(_os.path.dirname(
    _os.path.abspath(__file__))), 'scripts'))
import config
import os
import sys

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.lines import Line2D

sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(
    os.path.abspath(__file__))), 'scripts', 'pipeline'))
import excluded_countries as exc

BASE = str(config.PROCESSED_DIR)
E = str(config.PROCESSED_DIR / 'reference')
FIG_DIR = str(config.FIGURE_DIR)
MODEL = 'distdecay_cfix'

plt.rcParams['font.family'] = 'Arial'
plt.rcParams['font.size'] = 10
plt.rcParams['figure.dpi'] = 300
plt.rcParams['savefig.dpi'] = 300

COL = {'Domestic': '#803930', 'International': '#0E76A8'}


def load():
    c = pd.read_csv(f'{E}/consumer_country_by_route_type_avg_2019_2023_{MODEL}.csv')
    c = c[(c.scenario == 'mid') & (~c.to_iso3.isin(exc.EXCLUDED_ISO3))]
    p = c.pivot_table(index='to_iso3', columns='route_type',
                      values='TTW_emissions_tCO2', aggfunc='sum').fillna(0)
    p['Total'] = p['Domestic'] + p['International']
    ag = pd.read_csv(f'{E}/fao_agrifood_emissions_avg_2019_2023.csv').set_index('iso3')['agrifood_emissions_tCO2eq']
    p['agri'] = p.index.map(ag).values
    p = p[p['agri'].notna() & (p['agri'] > 0) & (p['Total'] > 0)].copy()
    for k in ('Domestic', 'International'):
        p[f'{k}_pct'] = p[k] / p['agri'] * 100
    p['share'] = p['Total'] / p['agri'] * 100
    return p.sort_values('share', ascending=False)


if __name__ == '__main__':
    p = load()
    # log widths, floored one decade below the smallest emitter so no bar is zero-width
    lg = np.log10(p['Total'].values)
    w = lg - (lg.min() - 1.0)
    w = w / w.sum() * 100
    x = np.concatenate([[0], np.cumsum(w)])[:-1]
    dom, intl = p['Domestic_pct'].values, p['International_pct'].values
    med = np.average(p['share'], weights=p['Total'])

    BREAK_LO, BREAK_HI = 12.0, 24.0
    fig, (hi, lo) = plt.subplots(
        2, 1, sharex=True, figsize=(14, 6.8), facecolor='white',
        gridspec_kw={'height_ratios': [1, 2.8], 'hspace': 0.07})

    for ax in (hi, lo):
        ax.bar(x, intl, width=w, bottom=dom, align='edge',
               color=COL['International'], edgecolor='white', linewidth=0.25)
        ax.bar(x, dom, width=w, align='edge',
               color=COL['Domestic'], edgecolor='white', linewidth=0.25)
        ax.grid(axis='y', color='#dddddd', lw=0.6)
        ax.set_axisbelow(True)
        ax.spines['right'].set_visible(False)

    hi.set_ylim(BREAK_HI, p['share'].max() * 1.10)
    lo.set_ylim(0, BREAK_LO)
    hi.spines['bottom'].set_visible(False)
    lo.spines['top'].set_visible(False)
    hi.tick_params(bottom=False)
    kw = dict(marker=[(-1, -0.6), (1, 0.6)], markersize=7, linestyle='none',
              color='#333333', mec='#333333', mew=1, clip_on=False)
    hi.plot([0, 1], [0, 0], transform=hi.transAxes, **kw)
    lo.plot([0, 1], [1, 1], transform=lo.transAxes, **kw)

    lo.axhline(med, color='#333333', lw=1.1, ls='--', zorder=6)
    lo.text(99.6, med + 0.3, f'emissions-weighted mean {med:.1f}%',
            ha='right', va='bottom', fontsize=9, color='#333333')

    # Labels are placed with leader lines and alternating offsets; without this
    # neighbouring large emitters (BRA/IDN, JPN/CHN) overprint each other.
    big = list(p['Total'].nlargest(8).index)
    for k, iso in enumerate(sorted(big, key=lambda c: -p.loc[c, 'share'])):
        i = list(p.index).index(iso)
        cx, tot = x[i] + w[i] / 2, p['share'].iloc[i]
        dy = 1.25 + (k % 3) * 1.15
        lo.annotate(iso, xy=(cx, tot), xytext=(cx, tot + dy),
                    ha='center', va='bottom', fontsize=8.5, color='#222222',
                    arrowprops=dict(arrowstyle='-', lw=0.5, color='#999999',
                                    shrinkA=0, shrinkB=0.5))
    for k, iso in enumerate(p.index[:4]):
        i = list(p.index).index(iso)
        cx, tot = x[i] + w[i] / 2, p['share'].iloc[i]
        hi.annotate(f'{iso} {tot:.0f}%', xy=(cx, tot),
                    xytext=(3 + k * 9, tot), fontsize=8.5, color='#222222',
                    va='center', ha='left',
                    arrowprops=dict(arrowstyle='-', lw=0.6, color='#999999',
                                    shrinkA=0, shrinkB=1))

    lo.set_xlim(0, 100)
    lo.set_xticks([])
    lo.set_xlabel('190 countries, ordered by share; bar width scaled by log$_{10}$ '
                  'of absolute food-transport emissions', fontsize=10.5)
    fig.supylabel('Transport emissions as share of\nnational agrifood emissions (%)',
                  fontsize=11, x=0.06)
    hi.legend(handles=[plt.Rectangle((0, 0), 1, 1, color=COL[k]) for k in COL]
              + [Line2D([0], [0], color='#333333', lw=1.1, ls='--')],
              labels=list(COL) + ['Emissions-weighted mean'],
              loc='upper right', frameon=False, fontsize=9.5)

    out = f'{FIG_DIR}/Fig_Share_LogWidth_{MODEL}_20260928'
    fig.savefig(f'{out}.png', bbox_inches='tight', facecolor='white')
    fig.savefig(f'{out}.pdf', bbox_inches='tight', facecolor='white')
    plt.close(fig)
    print(f'Wrote {out}.png / .pdf')
    print(f'width range: smallest {w.min():.3f}%, largest {w.max():.3f}% '
          f'(ratio {w.max()/w.min():.1f}x for an emissions ratio of '
          f'{p["Total"].max()/p["Total"].min():,.0f}x)')
