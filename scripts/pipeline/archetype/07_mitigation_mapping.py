"""
Step 7 (spec Section 7): map the 4 empirically-identified clusters (+ the
Unstable/Mixed set-aside) to mitigation strategies, using Step 6's actual
driver evidence to select which of the spec's candidate strategy
categories apply to which cluster -- NOT a generic checklist applied
uniformly.

Each mapping states which of the three intervention types (spec Section
11) is structurally dominant for that cluster:
  - AVOID:       reduce/regionalize transport demand
  - OPTIMIZE:    routing, consolidation, load factors, logistics, cold chain
  - DECARBONIZE: mode shift, lower-emission-intensity transport

This is deliberately NOT "shorter food miles for everyone" -- the whole
point of Step 6 was to show that the dominant mechanism differs sharply
by cluster (see docstring below each mapping for the evidence it's based
on).
"""
import pandas as pd

MAPPING = {
    'Group 2 (large, domestic road-dominant)': {
        'countries_example': 'Argentina, Australia, Brazil, Canada, China, India, Indonesia, Mexico, Russia, USA',
        'scale': '59 countries, 76% of world population, 78% of global food-transport emissions',
        'mechanism': (
            'Dominated by SCALE, not rate: per-tonne intensity is close to the global median. '
            'Road carries 61% of transport emissions, domestic distances are 2x the global median, '
            'and international share / import dependence are the lowest of any cluster -- '
            'this is a domestic road-logistics story, almost entirely within national jurisdiction.'
        ),
        'dominant_intervention_type': 'DECARBONIZE (mode shift + fleet) and OPTIMIZE',
        'strategies': [
            'Heavy-duty road freight electrification / low-carbon fuels for hard-to-electrify segments',
            'Rail/intermodal substitution where infrastructure allows -- road share (61%) vs. rail/IWW '
            '(8%) suggests real headroom, unlike clusters where rail/IWW is already near zero for '
            'geographic reasons',
            'Load-factor improvement, backhaul reduction, route optimization -- highest absolute payoff '
            'here simply because this cluster carries 78% of all transport emissions',
            'AVOID (regionalization) has limited relevance -- this cluster is already overwhelmingly '
            'domestic; the lever is decarbonizing existing domestic movement, not avoiding trade',
        ],
    },
    'Group 3 (import-dependent trade hubs, Gulf + East Asia)': {
        'countries_example': 'Bahrain, Kuwait, Qatar, Saudi Arabia, UAE, Israel, Hong Kong, Singapore, South Korea, Yemen',
        'scale': '17 countries, 2.8% of population, 4.5% of global emissions',
        'mechanism': (
            'The most extreme cluster on nearly every axis: road-specific emission intensity is 4.5x '
            'the global average (the single largest effect in the whole analysis), overall distance '
            'intensity is 2.3x global, import dependence is 81%, international share is 98%. This is '
            'NOT simply "far from suppliers" -- the road-intensity finding points to inefficient '
            'last-mile/hinterland logistics compounding the distance problem, not distance alone.'
        ),
        'dominant_intervention_type': 'OPTIMIZE (port/hinterland logistics) and DECARBONIZE (maritime); AVOID only marginally',
        'strategies': [
            'Port and hinterland logistics efficiency -- the road-intensity finding is the clearest '
            'signal in this analysis that last-mile freight movement from ports is unusually '
            'carbon-inefficient here, a fixable logistics/fleet problem distinct from the distance itself',
            'Lower-carbon maritime transport (alternative fuels, route/consolidation efficiency) -- '
            'maritime carries 60% of this cluster\'s emissions',
            'Shipment consolidation and strategic food storage to enable larger, less frequent shipments',
            'Regional sourcing (AVOID) is geographically constrained for several members (arid/desert '
            'states with limited nearby agricultural suppliers) -- flagged as feasible only for a '
            'subset, not a blanket recommendation',
        ],
    },
    'Group 1 (low-intensity systems, mostly Europe + N. Africa/S. Asia)': {
        'countries_example': 'France, Germany, Italy, Spain, Poland, Sweden, Egypt, Morocco, Bangladesh, Philippines',
        'scale': '60 countries, 15% of population, 10% of global emissions',
        'mechanism': (
            'Lowest per-tonne AND per-capita transport-emissions intensity of any cluster; road-specific '
            'intensity well below global average. This cluster is not a mitigation priority in the same '
            'sense as the others -- it is closer to what an efficient system already looks like.'
        ),
        'dominant_intervention_type': 'OPTIMIZE (marginal) -- limited structural upside',
        'strategies': [
            'Continued route optimization and consolidation -- marginal gains only, since the baseline '
            'is already efficient',
            'Not a priority for large-scale decarbonization investment relative to Groups 2-4; '
            'resources likely better targeted elsewhere',
        ],
    },
    'Group 4 (small islands + entrepot economies, maritime/air-dependent)': {
        'countries_example': 'Bahamas, Fiji, Malta, Samoa, Tonga, Tuvalu, plus Belgium/Netherlands/Luxembourg '
                              '(large apparent international trade relative to domestic production)',
        'scale': '33 countries, 0.9% of population, 1.6% of global emissions',
        'mechanism': (
            'Road share is essentially zero (0.4%) -- there is close to no domestic transport network '
            'to decarbonize. Maritime + air together carry 95% of this cluster\'s emissions, with the '
            'highest air share (20.5%) of any cluster. International share is 99%, the highest of any '
            'cluster. This is a "no domestic lever available" profile.'
        ),
        'dominant_intervention_type': 'DECARBONIZE (air-to-sea mode shift) and OPTIMIZE (consolidation/storage)',
        'strategies': [
            'Shift air freight toward maritime where product characteristics and food safety allow -- '
            'air share here (20.5%) is the highest of any cluster, and air is the highest-emission-'
            'intensity mode by a wide margin, so this is likely the single highest-leverage strategy '
            'for this group',
            'Improve cold-chain reliability specifically to enable that shift (slower transport requires '
            'better preservation, not faster shipping)',
            'Shipment consolidation, port efficiency, strategic storage -- same logic as Group 3 but for '
            'much smaller absolute volumes',
            'AVOID (regionalization) is largely infeasible -- small islands structurally cannot produce '
            'most of their food domestically; this is the clearest case in the whole analysis where '
            '"local food" is not the answer',
        ],
    },
    'Unstable/Mixed (no consistent archetype)': {
        'countries_example': 'Chile, Ireland, Japan, New Zealand, Norway, Vietnam, Papua New Guinea, Zimbabwe, and others',
        'scale': '29 countries, 5.3% of population, 5.9% of global emissions',
        'mechanism': (
            'No standout driver in Step 6 -- moderate on nearly every axis, which is precisely why '
            'bootstrap resampling could not consistently place these countries in one cluster. Applying '
            'any single cluster\'s strategy package here risks being wrong for a given country.'
        ),
        'dominant_intervention_type': 'CASE-BY-CASE -- no single dominant mechanism',
        'strategies': [
            'Recommend country-level diagnostic using the same 5-indicator framework individually, '
            'rather than a group-level policy package',
            'Directionally: several members (Japan, Ireland, New Zealand, Norway) resemble Group 1\'s '
            'efficient-maritime profile; others (Papua New Guinea, Zimbabwe, Burkina Faso) resemble '
            'Group 2/3 boundary cases -- but this is descriptive, not a basis for a shared strategy',
        ],
    },
}

# The `scale` strings above were written by hand and went stale the moment the
# pipeline was re-run (they still said "59 countries, 76% of world population,
# 78% of global emissions" after the commodity-classification fix and the
# small-island exclusions changed them to 55 / 74.7% / 77.0%). Rebuild them from
# the assignment table instead, so they cannot drift again.
import os as _os

_DIR = _os.path.dirname(_os.path.abspath(__file__))
_GROUP_OF_LABEL = {
    'Group 2 (large, domestic road-dominant)': '2',
    'Group 3 (import-dependent trade hubs, Gulf + East Asia)': '3',
    'Group 1 (low-intensity systems, mostly Europe + N. Africa/S. Asia)': '1',
    'Group 4 (small islands + entrepot economies, maritime/air-dependent)': '4',
    'Unstable/Mixed (no consistent archetype)': 'Unstable_Mixed',
}


def _scale_strings():
    a = pd.read_csv(f'{_DIR}/step5_country_group_assignment.csv', index_col=0)
    i = pd.read_csv(f'{_DIR}/country_indicators_raw.csv').set_index('iso3')
    j = i.join(a[['group']], how='inner')
    out = {}
    for label, g in _GROUP_OF_LABEL.items():
        sub = j[j['group'] == g]
        pop = sub['population'].sum() / j['population'].sum() * 100
        em = sub['TTW_total_tCO2'].sum() / j['TTW_total_tCO2'].sum() * 100
        out[label] = (f'{len(sub)} countries, {pop:.1f}% of world population, '
                      f'{em:.1f}% of global food-transport emissions')
    return out


_SCALE = _scale_strings()
for _label, _v in MAPPING.items():
    if _label in _SCALE:
        _v['scale'] = _SCALE[_label]

INTERVENTION_TYPE_SUMMARY = pd.DataFrame([
    {'group': g, 'dominant_intervention_type': v['dominant_intervention_type'], 'scale': v['scale']}
    for g, v in MAPPING.items()
])

if __name__ == '__main__':
    import os
    OUT_DIR = os.path.dirname(os.path.abspath(__file__))

    print('=== Step 7: Cluster -> Mitigation Strategy Mapping ===\n')
    for group, info in MAPPING.items():
        print(f'--- {group} ---')
        print(f'  Scale: {info["scale"]}')
        print(f'  Example countries: {info["countries_example"]}')
        print(f'  Mechanism: {info["mechanism"]}')
        print(f'  Dominant intervention type: {info["dominant_intervention_type"]}')
        print('  Strategies:')
        for s in info['strategies']:
            print(f'    - {s}')
        print()

    rows = []
    for group, info in MAPPING.items():
        for s in info['strategies']:
            rows.append({'group': group, 'dominant_intervention_type': info['dominant_intervention_type'],
                          'strategy': s})
    pd.DataFrame(rows).to_csv(f'{OUT_DIR}/step7_mitigation_mapping.csv', index=False)
    INTERVENTION_TYPE_SUMMARY.to_csv(f'{OUT_DIR}/step7_intervention_type_summary.csv', index=False)
    print('Wrote step7_mitigation_mapping.csv, step7_intervention_type_summary.csv')
