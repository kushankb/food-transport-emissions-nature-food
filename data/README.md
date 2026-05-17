# Data

This directory contains metadata and small lookup files committed to the repository. Large raw data files must be downloaded separately (see below).

## Committed files

| File | Description |
|------|-------------|
| `Kastner_2010_2020/metadata_level1_tracing.xlsx` | Item code and country code metadata from the Kastner trade dataset |

## Required external data (not committed — too large)

All large raw data files must be obtained from their original sources and placed at paths matching your `EXTERNAL_DATA_ROOT` setting in the configuration cell of each notebook.

### Source links and citations

- **Transport costs / route modeling context:** [Nature Food (2024)](https://www.nature.com/articles/s43016-024-01087-7)
- **Kastner trade-data basis:**
  Kastner, T. *Tracing distant environmental impacts of agricultural products from a consumer perspective.* Ecological Economics 9 (2011).
- **Transport emission factor framework:** [IEA MoMo (Mobility Model)](https://www.iea.org/data-and-statistics/data-tools/mobility-model)
- **BACI reference source:** [CEPII BACI database](https://www.cepii.fr/CEPII/en/bdd_modele/bdd_modele_item.asp?id=37)

### 1. GlobalDigitalTwin transport emission factors

**Source:** GlobalDigitalTwin project (contact data custodian for access)

**Required files:**
```
<EXTERNAL_DATA_ROOT>/GlobalDigitalTwin/Transport_emissions_data/Bilateral_emission_factors_merged/
    transport_statistics_air_<commodity>.csv        (one file per commodity)
    transport_statistics_maritime_<commodity>.csv
    transport_statistics_land_<commodity>.csv
    transport_statistics_domestic_<commodity>.csv
    ...  (~332 files total, covering 83 commodities × 4 modes)
```

**Key columns in each file:**
- `from_iso3`, `to_iso3` — ISO3 country codes
- `commodity_name` — transport commodity name
- `mode` — transport mode (`air`, `maritime`, `land`, `domestic`)
- `WTW_kgCO2_t` — well-to-wheel emission factor (kg CO₂ per tonne shipped)
- `TTW_kgCO2_t` — tank-to-wheel emission factor
- `WTT_kgCO2_t` — well-to-tank emission factor
- `distance_km` — route distance
- `transport_USD_t` — transport cost per tonne

### 2. BACI mode-split predictions

**Source:** Machine-learning predictions of transport mode shares from BACI bilateral trade flows (contact data custodian)

**Required files:**
```
<EXTERNAL_DATA_ROOT>/GlobalDigitalTwin/Transport_emissions_data/Modal_split_bilateral/
    baci_mode_prediction_2015_HS6.csv
    baci_mode_prediction_2020_HS6.csv
    baci_mode_prediction_2022_HS6.csv
```

**Key columns:**
- `iso3_O`, `iso3_D` — origin and destination ISO3
- `hs6` — 6-digit HS product code
- `share_air_predict`, `share_sea_predict`, `share_land_predict` — predicted mode shares (sum to 1)
- `q` — trade quantity (used to select dominant HS6 per FAO item)

### 3. HS6 → FAO Item Code concordance

**Source:** FAO (freely available)

**Required file:**
```
<EXTERNAL_DATA_ROOT>/FAO_concordance/FAO_Item_Code_HS12_key.csv
```

**Key columns:**
- `Item Code` — FAO item code (integer)
- `Item Name` — commodity name
- `HS12` — comma-separated list of HS12 codes that map to this FAO item

### 4. Kastner trade data (2010–2024)

**Source:** Kastner et al. bilateral food trade dataset

**Required file:**
```
data/Kastner_2010_2020/production_consumption_data_2010-2024.rds
```

**Key columns:**
- `Consumer_Country_Code`, `Producer_Country_Code` — numeric country codes
- `Item_Code` — FAO/Kastner item code
- `Year` — year (2010–2024)
- `Value` — trade flow in tonnes

## Data structure diagram

```
BACI predictions          HS6–FAO concordance
  (HS6 level)    ──────►  (HS6 → FAO Item Code)
       │                          │
       └──────────────────────────►  df_baci_fao
                                      (mode shares at FAO item level)
                                              │
Trade data                                    │
  (Kastner 2010–2024)  ───────────────────────►  df_trade_with_splits
                                                     │
Transport EFs                                        │
  (bilateral, by mode)  ─────────────────────────────►  df_emissions_ts
                                                              │
                                                     OUTPUTS (CSV)
```
