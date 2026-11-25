#!/usr/bin/env bash
# B4: B2 + DisenQ-style identity/motion query sets on the radar tokens (activity loss on the motion branch).
#   bash code/train/run_b4.sh            # MM-Fi + mm-ADL
#   bash code/train/run_b4.sh mmfi       # one dataset
# Activity weight via B4_ACT_WEIGHT (default 0.01 as in DisenQ; 0 = capacity control). Extra train_id.py flags can be passed via B4_ARGS, e.g. B4_ARGS="--epochs 100 --workers 8".
set -euo pipefail
cd "$(dirname "$0")/../.."
export PYTHONPATH=code
ARGS="--triplet-weight 1 --sampler pk --d2r --queries --activity-weight ${B4_ACT_WEIGHT:-0.01} ${B4_ARGS:-}"
OUT=${B4_OUT:-runs/b4_queries}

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
