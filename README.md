# Global food-transport emissions — methods and code

Code and derived data for the bilateral, mode-specific estimation of food
transport emissions described in the accompanying manuscript.

The pipeline routes each country's food consumption back to its production
origins over real multimodal transport networks (road, rail, inland waterway,
maritime, air), allocates flows to subnational origin–destination pairs,
applies mode- and route-specific emission factors, and propagates a
low–mid–high uncertainty range through to national, country and commodity
totals.

---

## Reproducing the figures (no restricted data needed)

Every figure regenerates from the derived results in `data/processed/`. You do
**not** need the raw input datasets for this.

```bash
pip install -r requirements.txt

# publication figures (A–F)
jupyter nbconvert --to notebook --execute --inplace notebooks/01_publication_figures.ipynb

# archetype and supplementary figures
cd figures && for f in fig*.py; do python3 "$f"; done
```

Output goes to `figures/output/`, alongside the published versions for
comparison.

Two of the ten figure scripts (`fig1_cluster_map.py`,
`fig_combined_map_drivers.py`) additionally need the GAUL 2024 boundary file —
see `data/README.md`. The other eight run as shipped.

## Re-running the full pipeline (requires the raw inputs)

Three input datasets are not redistributable and must be obtained from their
custodians; `data/README.md` says what each is. Set their locations in
**`scripts/config.py`**, the only file containing paths.

```bash
python3 scripts/build_kastner_item_classification.py
python3 scripts/run_international_by_model.py --model distdecay --out-dir <dir>
bash    scripts/pipeline/run_commodity_fix_chain.sh distdecay <tag>
cd scripts/pipeline/archetype && for f in 0*.py 10_*.py; do python3 "$f"; done
```

---

## Layout

```
scripts/
  config.py                        all paths live here, and nowhere else
  Aggregation_emissions_merged.py  transport loading, emission factors,
                                   refrigeration and vessel-class assignment,
                                   the three flow-allocation functions
  run_international_by_model.py    international allocation
  build_kastner_item_classification.py
  TRADE_TO_*.py                    trade-code concordance and matching
  pipeline/
    run_domestic_*.py              domestic allocation
    build_blended_rates.py         collapse per-mode rows to a blended rate
    uncertainty_ensemble*.py       low/mid/high ensemble
    build_*aggregates*.py          national / country / commodity rollups
    bigio.py                       parquet-or-csv IO for the large tables
    excluded_countries.py          countries omitted, with the reason
    archetype/                     country clustering, steps 01–10
figures/                           one script per figure; output/ holds results
data/
  processed/                       derived results — enough to rebuild figures
  kastner_item_classification.csv  all 208 source item codes, mapped
  trade_to_transport_lookup.csv    the 188 food items actually used
notebooks/01_publication_figures.ipynb
```

## Scope

- **190 countries.** Nine small-island and remote-archipelago states are
  excluded because their maritime connections are missing from the transport
  network, which routes effectively all their imported food by air
  (`data/processed/SD9_excluded_countries.csv`).
- **188 food items** mapped to **59 transport commodities**. Twenty non-food
  agricultural items (fibres, hides, wool, rubber, tobacco) are excluded —
  0.5% of traced mass.
- **Fisheries are out of scope**: the source trade data contains no fish or
  aquatic items.
- Emissions are CO₂ only, reported tank-to-wheel (TTW) and well-to-wheel (WTW).
- All results use the **Gravity** (inverse-cost distance decay) specification.
  `data/processed/SD10_model_sensitivity.csv` additionally carries the
  Proportional and Radiation specifications for the global totals and the 15
  largest consuming countries, reproducing the supplementary sensitivity
  figure.

## Citation

See the accompanying manuscript, and cite the underlying data sources listed
in `data/README.md` alongside this repository.
