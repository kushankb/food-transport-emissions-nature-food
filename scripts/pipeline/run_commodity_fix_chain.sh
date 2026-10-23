#!/usr/bin/env bash
# Runs the post-international half of the pipeline for one allocation model
# under a variant tag, for the 2026-09-26 commodity-classification fix
# (see Scripts/build_kastner_item_classification.py).
#
# Stage 1 (international) is NOT run here -- it is long-running and launched
# separately:
#   python3 ../run_international_by_model.py --model <m> \
#       --out-dir <...>/Bilateral_emission_factors_merged_<m>_iww_<TAG>
#
# Every stage writes to <TAG>-suffixed paths, so the original outputs are
# left intact and the two runs are directly diffable.
#
# Usage:  ./run_commodity_fix_chain.sh distdecay cfix
set -euo pipefail

MODEL="${1:?usage: $0 <radiation|gravity|distdecay> <tag>}"
TAG="${2:?usage: $0 <radiation|gravity|distdecay> <tag>}"

BASE="$(cd "$(dirname "$0")" && pwd)"
# geopandas may need PROJ's data dir; set PROJ_DATA if your install requires it
: "${PROJ_DATA:=}"
cd "$BASE"

case "$MODEL" in
  distdecay) DOM_SCRIPT=run_domestic_distdecay_iww.py;   PREFIX=merged_distdecay_iww_with_selfloop; EXTRA="" ;;
  gravity)   DOM_SCRIPT=run_domestic_gravity_iww.py;     PREFIX=merged_gravity_iww_with_selfloop;   EXTRA="" ;;
  radiation) DOM_SCRIPT=run_domestic_merged_with_selfloop.py; PREFIX=merged_real_with_selfloop;     EXTRA="--with-selfloop" ;;
  *) echo "unknown model: $MODEL" >&2; exit 2 ;;
esac

say() { printf '\n========== %s ==========\n' "$1"; }

# --- stage 2: domestic, all three distance variants (low/mid/high bounds) ---
for V in point min max; do
  SUF=""; [ "$V" = point ] || SUF="_$V"
  OUT="$BASE/${PREFIX}_${TAG}${SUF}"
  say "domestic $MODEL variant=$V -> $(basename "$OUT")"
  python3 -u "$DOM_SCRIPT" $EXTRA --distance-variant "$V" --out-dir "$OUT"
done

# --- stage 3: blend per-mode rows to one row per (from,to,commodity) ---
say "blended rates"
python3 -u build_blended_rates.py --dirs \
  "${PREFIX}_${TAG}" "${PREFIX}_${TAG}_min" "${PREFIX}_${TAG}_max"

# --- stage 4: domestic modal breakdown (Fig B domestic bars) ---
say "domestic modal"
python3 -u build_domestic_modal_by_model.py --model "$MODEL" --tag "$TAG"

# --- stage 5: the full low/mid/high ensemble (headline number) ---
say "uncertainty ensemble"
python3 -u uncertainty_ensemble_by_model.py --model "$MODEL" --tag "$TAG"

# --- stage 6/7: publication aggregates ---
say "publication aggregates (country + commodity)"
python3 -u build_publication_aggregates_by_model.py --model "$MODEL" --tag "$TAG"

say "publication modal aggregates"
python3 -u build_publication_modal_aggregates_by_model.py --model "$MODEL" --tag "$TAG"

# --- stage 8: consumer-side (to_iso3) aggregates -- Figures C/C2 use these,
# and they are the manuscript's stated consumer perspective. distdecay only.
if [ "$MODEL" = distdecay ]; then
  say "consumer-side country aggregates"
  python3 -u build_consumer_country_aggregates_distdecay.py --tag "$TAG"
fi

say "CHAIN COMPLETE for model=$MODEL tag=$TAG"
