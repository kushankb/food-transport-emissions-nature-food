"""
Countries excluded from final figures and from the cluster analysis.

These small-island / remote-archipelago states have missing or near-missing MARITIME routes
in the underlying transport network, so effectively all of their imported food
is routed by air. Their emission intensities are therefore a network-coverage
artifact, not a real observation, and they distort both the country-level
figures and any clustering that uses air share or emissions intensity.

Verified in country_modal_split_avg_2019_2023_distdecay_cfix.csv
(international routes, 2019-2023 mid):

    MHL  100.0% air,  0.0% maritime
    COK  100.0% air,  0.0% maritime
    TON  100.0% air,  0.0% maritime
    NIU  100.0% air,  0.0% maritime
    NRU   96.2% air,  3.8% maritime
    VUT  100.0% air,  0.0% maritime
    FRO  100.0% air,  0.0% maritime
    KIR   no international routes at all (zero emissions)
    PLW   no international routes at all (zero emissions)

For context the global median international air share is 15.6%.

Combined they are 0.183 Mt CO2 of a 654.2 Mt global total = 0.0280%, so
removing them is invisible in national totals but material for per-country
and per-capita figures, where they appear as extreme outliers.

VUT and FRO were added on 2026-09-27 after the same >99%-air test surfaced them
alongside the originally specified seven. FRO is North Atlantic rather than
Pacific, but the data defect is identical.
"""

EXCLUDED_ISO3 = ['MHL', 'COK', 'TON', 'NIU', 'KIR', 'PLW', 'NRU', 'VUT', 'FRO']

EXCLUSION_REASON = (
    'Small-island and remote-archipelago states with missing or near-missing '
    'maritime routes in the transport '
    'network; effectively all imported food routes via air, which is a '
    'data-coverage artifact rather than a real routing outcome.'
)


def drop_excluded(df, col='iso3'):
    """Remove excluded countries from a dataframe keyed on an ISO3 column."""
    if col in df.columns:
        return df[~df[col].isin(EXCLUDED_ISO3)].copy()
    if df.index.name == col or df.index.name in ('iso3', 'to_iso3', 'from_iso3'):
        return df[~df.index.isin(EXCLUDED_ISO3)].copy()
    raise KeyError(f'no {col!r} column or index to filter on')
