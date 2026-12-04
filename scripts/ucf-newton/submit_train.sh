#!/usr/bin/env bash
# Submit one train_id run over several benchmark groups on UCF Newton: one array per group (one task
# per fold, via submit.sh so only allowed H100 nodes are used), then a CPU job that rebuilds every
# group's summary.md / summary.json once all arrays have finished (each task writes its group summary
# from its own split only).
#
#   scripts/ucf-newton/submit_train.sh <OUT_ROOT> <DATASET> "<GROUPS>" [train_id flags...]
#
# Examples (from the repo root):
#   # B0 + query head, MM-Fi (experimentals.md 3g step 3)
#   scripts/ucf-newton/submit_train.sh runs/b0_queries mmfi "mmfi_unseen mmfi_heldout mmfi_closed" --queries
#   # B3 on B1 without D2R, weight 1 (3g step 2)
#   scripts/ucf-newton/submit_train.sh runs/b3_nod2r_w1 mmfi "mmfi_unseen mmfi_heldout" \
#     --triplet-weight 1 --sampler pk --activity-weight 1
#   # a repeat seed (3g step 4)
#   scripts/ucf-newton/submit_train.sh runs/b0_pointmlp_s1 mmfi "mmfi_unseen mmfi_heldout" --seed 1
#
# Environment: TRAIN_MODULE (default train.train_id; train.train_full for the full ABNet / DisenQ
# baselines), CONDA_ENV (default dap-bionet), TIME (default 24:00:00), JOB_NAME (default: OUT_ROOT's
# basename), DEPEND (sbatch dependency for the arrays, e.g. afterok:123), DRY_RUN=1 (print the sbatch
# commands only).
set -euo pipefail
if (( $# < 3 )); then
  sed -n '2,20p' "$0" >&2
  exit 1
fi
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
# shellcheck disable=SC1091
source "${SCRIPT_DIR}/common.sh"
resolve_paths
cd "${DAP_NET_ROOT}"
mkdir -p "${LOG_DIR}"

OUT_ROOT="$1"; DATASET="$2"; GROUPS_LIST="$3"; shift 3
TRAIN_ARGS="$*"
JOB_NAME="${JOB_NAME:-$(basename "${OUT_ROOT}")}"
TIME="${TIME:-24:00:00}"
export DAP_NET_ROOT DATASET OUT_ROOT TRAIN_ARGS TRAIN_MODULE="${TRAIN_MODULE:-train.train_id}" CONDA_ENV="${CONDA_ENV:-dap-bionet}"

# --- pre-flight: is the code on this machine the code these flags were written for? ------------
# (Catches a stale sync before any GPU time is spent: every --flag must be defined in the module, and
#  the values of choice flags such as --backbone / --method must appear in it.)
MODULE_SRC="code/${TRAIN_MODULE//.//}.py"
[[ -f "${MODULE_SRC}" ]] || { echo "ERROR: ${MODULE_SRC} not found (TRAIN_MODULE=${TRAIN_MODULE})" >&2; exit 1; }
prev=""
for tok in ${TRAIN_ARGS}; do
  if [[ "${tok}" == --* ]]; then
    grep -q -- "\"${tok}\"" "${MODULE_SRC}" || {
      echo "ERROR: ${MODULE_SRC} has no ${tok}: sync code/ from the workstation first." >&2; exit 1; }
  elif [[ "${prev}" == "--backbone" || "${prev}" == "--method" || "${prev}" == "--recipe" ]]; then
    grep -- "\"${prev}\"" "${MODULE_SRC}" | grep -q -- "\"${tok}\"" || {
      echo "ERROR: ${MODULE_SRC} does not accept ${prev} ${tok}: sync code/ first." >&2; exit 1; }
  fi
  prev="${tok}"
done
if [[ " ${TRAIN_ARGS} " == *" --backbone "* ]]; then
  bb=$(sed -E 's/.*--backbone ([^ ]+).*/\1/' <<<"${TRAIN_ARGS}")
  [[ "${bb}" == pointmlp || -f "code/models/${bb/p4t/p4transformer}.py" ]] || {
    echo "ERROR: code/models/${bb/p4t/p4transformer}.py missing: sync code/models/ first." >&2; exit 1; }
fi
if [[ " ${TRAIN_ARGS} " == *" --method abnet "* && " ${TRAIN_ARGS} " != *" --no-teacher "* ]]; then
  require_file references/Activity-Biometrics/abnet/models/gaitgl.py \
    "ABNet GaitGL teacher (rsync references/Activity-Biometrics/ from the workstation)" || exit 1
fi

ids=()
for GROUP in ${GROUPS_LIST}; do
  splits=(); while IFS= read -r s; do splits+=("$s"); done < <(group_splits "${GROUP}")
  if (( ${#splits[@]} == 0 )); then
    echo "ERROR: no splits for ${GROUP} in ${SPLITS_DIR}; nothing submitted for it." >&2
    exit 1
  fi
  export GROUP
  id=$("${SCRIPT_DIR}/submit.sh" --parsable --export=ALL --job-name="${JOB_NAME}" --time="${TIME}" \
       ${DEPEND:+--dependency="${DEPEND}"} \
       --array=0-$(( ${#splits[@]} - 1 )) "${SCRIPT_DIR}/train_id.slurm")
  echo "${GROUP}: array ${id} (${#splits[@]} task(s): ${splits[*]})"
  ids+=("${id}")
done

summary_dirs=""
for GROUP in ${GROUPS_LIST}; do summary_dirs+=" ${OUT_ROOT}/${GROUP}"; done
dep="afterany:$(IFS=:; echo "${ids[*]}")"
if [[ "${DRY_RUN:-0}" == "1" ]]; then
  echo "summary job (dry run): --dependency=${dep} resummarise${summary_dirs}"
  exit 0
fi
sum=$(sbatch --parsable --partition=normal --job-name="${JOB_NAME}_sum" --dependency="${dep}" \
  --cpus-per-task=1 --mem=8G --time=00:30:00 --output="${LOG_DIR}/%x_%j.out" --export=ALL \
  --wrap "set -e; source '${SCRIPT_DIR}/common.sh'; resolve_paths; load_hpc_modules; activate_python_env;
          cd '${DAP_NET_ROOT}'; python3 -m train.resummarise${summary_dirs}")
echo "summary job: ${sum} (after all arrays, even if some tasks fail)"
echo "watch: squeue -u \$USER ; logs: ${LOG_DIR}/${JOB_NAME}_<array>_<task>.out"
