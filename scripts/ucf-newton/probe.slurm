#!/usr/bin/env bash
#SBATCH --job-name=dapnet-probe
#SBATCH --partition=normal
#SBATCH --gres=gpu:nvidia_h100_pcie:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=64G
#SBATCH --time=04:00:00
#SBATCH --output=runs/logs/slurm/%x_%j.out
#SBATCH --error=runs/logs/slurm/%x_%j.out
#SBATCH --exclude=evc22,evc24,evc26,evc27,evc29,evc31,evc34,evc38,evc43,evc44,evc45,evc48
#
# Linear activity / identity probes (python3 -m train.probe_activity) on finished runs: rebuilds each
# split's model from config.json + best.pt and writes probe.json next to it, plus one CSV per run.
# Submit through submit.sh so only allowed nodes are used:
#   RUNS="runs/b0_queries runs/b0q_act_w1" PROBE_GROUPS="mmfi_unseen mmfi_heldout" \
#     scripts/ucf-newton/submit.sh --export=ALL scripts/ucf-newton/probe.slurm
#   RUNS     run folders (runs/<name>), space separated
#   PROBE_GROUPS benchmark groups to probe (default mmfi_unseen)
set -euo pipefail
SCRIPT_DIR="${DAP_NET_ROOT:-${SLURM_SUBMIT_DIR:-$(pwd)}}/scripts/ucf-newton"
# shellcheck disable=SC1091
source "${SCRIPT_DIR}/common.sh"
load_env_file
resolve_paths
load_hpc_modules
activate_python_env
INSTALL_DEPS="${INSTALL_DEPS:-0}" install_dap_net_deps
require_usable_gpu
cd "${DAP_NET_ROOT}"

RUNS="${RUNS:?set RUNS (e.g. \"runs/b0_queries runs/b0q_act_w1\")}"
GROUPS_LIST="${PROBE_GROUPS:-mmfi_unseen}"
for run in ${RUNS}; do
  for g in ${GROUPS_LIST}; do
    dirs=( "${run}/${g}/${g}"* )
    if [[ ! -d "${dirs[0]}" ]]; then echo "skip ${run}/${g}: no split folders"; continue; fi
    echo "=== probe ${run}/${g} ($(date)) ==="
    python3 -m train.probe_activity --out "${run}/${g}/probe.csv" "${dirs[@]}"
  done
done
echo "=== probe done $(date) ==="
