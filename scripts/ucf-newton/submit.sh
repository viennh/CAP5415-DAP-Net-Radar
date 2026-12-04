#!/usr/bin/env bash
# Submit a UCF Newton job restricted to the allowed GPU nodes: adds --partition=normal, one H100 and an
# --exclude of every node that is not in ALLOWED_NODES or is in BAD_NODES (both in common.sh).
# Same as scripts/reference/submit.sh. Run from the repo root; every argument is passed to sbatch, e.g.
#   scripts/ucf-newton/submit.sh --time=08:00:00 --export=ALL,DATASET=mmfi,GROUP=mmfi_closed,... \
#     scripts/ucf-newton/train_id.slurm
# DRY_RUN=1 prints the sbatch command instead of submitting. Messages go to stderr, so
# `submit.sh --parsable ...` prints only the job ID on stdout.
set -euo pipefail
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
# shellcheck disable=SC1091
source "${SCRIPT_DIR}/common.sh"
resolve_paths
mkdir -p "${LOG_DIR}"

all_nodes="$(sinfo -N -h -o "%N" | sort -u)"
usable="$(comm -23 <(tr ' ' '\n' <<<"${ALLOWED_NODES}" | sort -u) <(tr ' ' '\n' <<<"${BAD_NODES}" | sort -u))"
exclude="$(comm -23 <(echo "${all_nodes}") <(echo "${usable}") | paste -sd, -)"
if [[ -z "${usable}" ]]; then
  echo "ERROR: no usable node left (ALLOWED_NODES minus BAD_NODES is empty)." >&2
  exit 1
fi
if [[ ",${exclude}," != *",evc22,"* ]] && grep -qx evc22 <<<"${all_nodes}"; then
  echo "ERROR: evc22 (no visible GPU) is not excluded; check ALLOWED_NODES / BAD_NODES." >&2
  exit 1
fi
echo "Usable nodes: $(echo ${usable})" >&2
cmd=(sbatch --partition=normal --gres=gpu:nvidia_h100_pcie:1 --exclude="${exclude}" "$@")
if [[ "${DRY_RUN:-0}" == "1" ]]; then
  printf '%q ' "${cmd[@]}" >&2; echo >&2
  echo "DRYRUN"
else
  "${cmd[@]}"
fi
