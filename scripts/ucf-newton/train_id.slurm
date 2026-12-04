#!/usr/bin/env bash
#SBATCH --job-name=dapnet-train
#SBATCH --partition=normal
#SBATCH --gres=gpu:nvidia_h100_pcie:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=128G
#SBATCH --time=24:00:00
#SBATCH --output=runs/logs/slurm/%x_%A_%a.out
#SBATCH --error=runs/logs/slurm/%x_%A_%a.out
#SBATCH --exclude=evc22,evc24,evc26,evc27,evc29,evc31,evc34,evc38,evc43,evc44,evc45,evc48
#
# UCF Newton launcher for one split of a benchmark group: python3 -m train.train_id.
# Run as an array, one task per fold (task i = i-th split of GROUP, see group_splits in common.sh).
# Submit through scripts/ucf-newton/submit_train.sh, which sizes the array per group, restricts it
# to the allowed nodes (submit.sh) and rebuilds the group summaries afterwards.
#
# Node placement: the --exclude line above is only the known-bad nodes (BAD_NODES in common.sh;
# #SBATCH cannot read variables, so keep the two in step). submit.sh adds an --exclude of every node
# outside ALLOWED_NODES; require_usable_gpu stops a job that still lands elsewhere.
#
# Knobs (exported by submit_train.sh, or --export=ALL,... with a bare sbatch):
#   DATASET     mmfi | mmadl
#   GROUP       mmfi_unseen | mmfi_heldout | mmfi_closed | mmadl_unseen | ... (benchmark group)
#   OUT_ROOT    run folder, e.g. runs/b0_queries; the split goes to OUT_ROOT/GROUP/<split>/
#   TRAIN_ARGS  extra train_id.py flags, e.g. "--queries" or "--triplet-weight 1 --sampler pk --seed 1"
#   TRAIN_MODULE  train.train_id (default) or train.train_full (full ABNet / DisenQ baselines)
#   CONDA_ENV   conda env (default dap-bionet; created on first use), INSTALL_DEPS=0 skips pip

set -euo pipefail
# sbatch runs a copy of this file from /var/spool/slurmd/job<id>/, so its own location says nothing
# about the repo: find common.sh through DAP_NET_ROOT or the submit directory (submit from the repo root).
if [[ -n "${SLURM_JOB_ID:-}" ]]; then
  SCRIPT_DIR="${DAP_NET_ROOT:-${SLURM_SUBMIT_DIR}}/scripts/ucf-newton"
else
  SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
fi
if [[ ! -f "${SCRIPT_DIR}/common.sh" ]]; then
  echo "ERROR: ${SCRIPT_DIR}/common.sh not found. Submit from the repo root or set DAP_NET_ROOT." >&2
  exit 1
fi
# shellcheck disable=SC1091
source "${SCRIPT_DIR}/common.sh"

load_env_file
resolve_paths
load_hpc_modules
activate_python_env
install_dap_net_deps
require_usable_gpu
print_gpu_info

DATASET="${DATASET:?set DATASET (mmfi or mmadl)}"
GROUP="${GROUP:?set GROUP (e.g. mmfi_unseen)}"
OUT_ROOT="${OUT_ROOT:?set OUT_ROOT (e.g. runs/b0_queries)}"
TRAIN_ARGS="${TRAIN_ARGS:-}"
cd "${DAP_NET_ROOT}"

SPLITS=(); while IFS= read -r s; do SPLITS+=("$s"); done < <(group_splits "${GROUP}")
TASK="${SLURM_ARRAY_TASK_ID:-0}"
if (( ${#SPLITS[@]} == 0 )); then
  echo "ERROR: no splits for ${GROUP} in ${SPLITS_DIR} (run benchmark.splits, or copy the splits over)." >&2
  exit 1
fi
if (( TASK >= ${#SPLITS[@]} )); then
  echo "ERROR: array task ${TASK} but ${GROUP} has only ${#SPLITS[@]} split(s): ${SPLITS[*]}" >&2
  exit 1
fi
SPLIT="${SPLITS[$TASK]}"
require_file "${DATA_ROOT}/${DATASET}/T32P64.npz" "${DATASET} tensors"
require_file "${DATA_ROOT}/${DATASET}/manifest.csv" "${DATASET} manifest"

echo "=== train_id (UCF Newton) ==="
echo "  Job          : ${SLURM_ARRAY_JOB_ID:-${SLURM_JOB_ID:-local}}_${TASK}"
echo "  Node         : $(hostname -s)"
echo "  Split        : ${SPLIT}  (${GROUP}, task ${TASK} of ${#SPLITS[@]})"
echo "  Output       : ${OUT_ROOT}/${GROUP}/${SPLIT}"
echo "  Train args   : ${TRAIN_ARGS:-<none>}"
echo "  Git commit   : $(git -C "${DAP_NET_ROOT}" rev-parse --short HEAD 2>/dev/null || echo unknown)"
echo "  Date         : $(date)"
echo "============================="

# shellcheck disable=SC2086
python3 -m "${TRAIN_MODULE:-train.train_id}" --dataset "${DATASET}" --splits "${SPLIT}" --out "${OUT_ROOT}/${GROUP}" \
  --workers "${SLURM_CPUS_PER_TASK:-8}" ${TRAIN_ARGS}
echo "=== train_id done: ${SPLIT} $(date) ==="
