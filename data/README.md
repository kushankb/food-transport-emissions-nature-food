# Data

## `processed/` — derived results, shipped with this repository

These are pipeline outputs, sufficient to regenerate every figure **without**
the restricted raw inputs below.

All tables report the **Gravity** specification (inverse-cost distance decay),
the primary model behind every main-text result, for both reporting periods
(`2017`, `2019-2023 average`) and all three scenarios (`low`, `mid`, `high`).
`SD10` is the one exception.

| file | contents |
|---|---|
| `SD1_national_totals.csv` | global totals by scenario |
| `SD2_national_by_route_type.csv` | domestic vs international |
| `SD3_country_emissions.csv` | per country, consumer basis (country of final use) |
| `SD4_commodity_emissions.csv` | the 59 transport commodities |
| `SD5_modal_split.csv` | by route type and mode |
| `SD6_country_modal_split.csv` | per country per mode, 2019–2023 mid |
| `SD7_commodity_classification.csv` | 208 source item codes → 59 commodities |
| `SD8_country_archetypes.csv` | cluster assignment and indicators, 190 countries |
| `SD9_excluded_countries.csv` | the nine excluded states, with the reason |
| `SD10_model_sensitivity.csv` | **all three allocation models**, for the global totals and the 15 largest consuming countries — the scope of the supplementary sensitivity figure |

`processed/archetype/` holds the clustering step outputs the archetype figures
read. `processed/reference/` holds small reference tables (country names,
population, FAO agrifood and transport emissions) and the primary-model files
the publication notebook reads.

### Units and conventions

| column | unit |
|---|---|
| `Value_t` | tonnes of food, primary-crop equivalent mass |
| `TTW_emissions_tCO2`, `WTW_emissions_tCO2` | tonnes CO₂ |
| `food_miles_tkm` | tonne-kilometres |
| `*_kgCO2_per_t` | kg CO₂ per tonne |

`to_iso3` is the country of final use (consumer basis), `from_iso3` the country
of production. Main-text country results use the consumer basis.

Routes labelled `maritime` or `air` bundle the road/rail hinterland legs at
both ends into their totals — read them as "sea route including hinterland",
not pure sea transport.

`low`/`mid`/`high` bound a plausible range combining transport emission-factor
uncertainty with within-region distance uncertainty. It is a
correlated-scenario range, not a statistical confidence interval.

---

## Raw inputs — **not redistributable**

Required only to re-run the pipeline from scratch. Set locations in
`scripts/config.py` once obtained.

**1. Physical trade flows (Kastner)** — `KASTNER_RDS`
Country-to-country physical food flows in primary-crop equivalents, 2010–2024,
following the physical-trade-flow approach of Kastner et al. Request from the
dataset authors. The accompanying item-code metadata
(`Kastner_2010_2020/metadata_level1_tracing.xlsx`) *is* included here, since it
is needed to interpret `kastner_item_classification.csv`.

**2. Routed multimodal transport surfaces** — `TRANSPORT_COST_DIR`, `SUPPLY_DIR`
Per-origin–destination road, rail, inland-waterway, maritime and air routing
with distance, cost and emission factors, plus the subnational
supply-allocation weights. Produced by the multimodal food transport model of
Verschuur et al.; request from those authors.

**3. BACI bilateral mode-share predictions** — `BACI_DIR`
HS6-level predicted modal shares used to split international flows across land,
maritime and air. Request from the dataset authors.

**For the two map figures only:** GAUL 2024 level-1 administrative boundaries,
freely available from FAO (https://data.apps.fao.org/catalog/). Place at
`data/raw/GAUL_2024_L1`, or point `config.py` elsewhere. Unlike the three
datasets above this one is openly downloadable; the other eight figure scripts
do not need it.

---

## `kastner_item_classification.csv` and `trade_to_transport_lookup.csv`

The classification table carries all 208 source item codes with the transport
commodity each maps to, an `is_food` flag, and the tonnage each carries. The
lookup is the 188 food items actually used, generated from the classification
by `scripts/build_kastner_item_classification.py` — do not edit it by hand.

The mapping is mass-preserving: items sharing a transport commodity share a
per-tonne emission rate, but no tonnage is created, lost or duplicated.
