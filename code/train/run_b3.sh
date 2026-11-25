#!/usr/bin/env bash
# B3: B2 + activity classification on the shared feature (ABNet-inspired joint activity-identity learning).
#   bash code/train/run_b3.sh            # MM-Fi + mm-ADL
#   bash code/train/run_b3.sh mmfi       # one dataset
# Activity weight via B3_ACT_WEIGHT (default 0.01 as in ABNet). Extra train_id.py flags can be passed via B3_ARGS, e.g. B3_ARGS="--epochs 100 --workers 8".
set -euo pipefail
cd "$(dirname "$0")/../.."
export PYTHONPATH=code
# D2R front end. v2 (2026-11-19) default: zero-free output at 64 points/frame, the same N = T x 64 as B0/B1.
# The DAP-Net original (1024 points, zero rows) gave 99.7 % identical-copy kNN groups and did not train.
# Reproduce the old run with D2R_ARGS="--d2r-fill zeros --d2r-points 1024".
D2R_ARGS=${D2R_ARGS:---d2r-fill sample --d2r-points 64}
ARGS="--triplet-weight 1 --sampler pk --d2r $D2R_ARGS --activity-weight ${B3_ACT_WEIGHT:-0.01} ${B3_ARGS:-}"
OUT=${B3_OUT:-runs/b3_activity_v2}

folds() {  # split names present on disk, e.g. folds mmadl_unseen -> mmadl_unseen_f0 ... (fold count varies)
  local d=${SPLITS_DIR:-Data/processed/dap_bionet/splits} f out=()
  for f in "$d"/"$1"_f*.json; do [[ -e $f ]] && out+=("$(basename "$f" .json)"); done
  (( ${#out[@]} )) || { echo "no $1 folds in $d (run benchmark.splits)" >&2; exit 1; }
  echo "${out[@]}"
}

run() {  # name, dataset, splits...
  local name=$1 ds=$2; shift 2
  python3 -m train.train_id --dataset "$ds" --splits "$@" --out "$OUT/$name" $ARGS
}

if [[ "${1:-all}" != "mmadl" ]]; then
  run mmfi_unseen  mmfi  $(folds mmfi_unseen) # P6 unseen identity; P2 (main) / P1 rules
  run mmfi_heldout mmfi  $(folds mmfi_heldout) # P3 held-out activity
  run mmfi_closed  mmfi  mmfi_closed              # closed-set
fi
if [[ "${1:-all}" != "mmfi" ]]; then
  run mmadl_unseen  mmadl $(folds mmadl_unseen)
  run mmadl_heldout mmadl $(folds mmadl_heldout)
  run mmadl_closed  mmadl mmadl_closed
  run mmadl_crossday mmadl mmadl_crossday         # P4 cross-day pilot
fi
echo "summaries: $OUT/*/summary.md"
