#!/usr/bin/env bash
# B0 baseline: PointMLP + identity cross-entropy, all benchmark protocols.
#   bash code/train/run_b0.sh            # MM-Fi + mm-ADL
#   bash code/train/run_b0.sh mmfi       # one dataset
# Extra train_id.py flags can be passed via B0_ARGS, e.g. B0_ARGS="--epochs 100 --workers 8".
set -euo pipefail
cd "$(dirname "$0")/../.."
export PYTHONPATH=code
ARGS=${B0_ARGS:-}
OUT=${B0_OUT:-runs/b0_pointmlp}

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
