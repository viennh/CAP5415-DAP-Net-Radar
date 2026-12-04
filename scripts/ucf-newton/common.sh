# Shared helpers for the DAP-NET-Radar UCF Newton (SLURM) launchers.
#
# Modeled on scripts/reference/common.sh (the PediatricCardiac Newton launchers), which were run on
# Newton: partition "normal", 2 x H100 PCIe 80 GB nodes, conda from a module looked up by name
# ("anaconda3" and "cuda/12.4" do not exist there), torch from the pip cu126 wheels (CUDA bundled,
# no CUDA module needed). Same function names, so the two stay easy to compare.
# Not confirmed for this account: --account / --qos (add them via sbatch options if Newton asks).

set -euo pipefail

load_env_file() {
  ENV_FILE="${ENV_FILE:-${HOME}/.env}"
  if [[ -f "${ENV_FILE}" ]]; then
    set -a
    # shellcheck disable=SC1090
    source "${ENV_FILE}"
    set +a
  fi
}

resolve_paths() {
  # Under SLURM the job script runs from a spool copy, so the repo comes from DAP_NET_ROOT or the
  # submit directory (submit from the repo root), never from the script's own location.
  if [[ -z "${DAP_NET_ROOT:-}" ]]; then
    if [[ -n "${SLURM_SUBMIT_DIR:-}" && -d "${SLURM_SUBMIT_DIR}/code/train" ]]; then
      DAP_NET_ROOT="${SLURM_SUBMIT_DIR}"
    elif [[ -d "${HOME}/DAP-NET-Radar" ]]; then
      DAP_NET_ROOT="${HOME}/DAP-NET-Radar"
    else
      DAP_NET_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
    fi
  fi
  DATA_ROOT="${DATA_ROOT:-${DAP_NET_ROOT}/Data/processed/dap_bionet}"
  SPLITS_DIR="${SPLITS_DIR:-${DATA_ROOT}/splits}"
  LOG_DIR="${LOG_DIR:-${DAP_NET_ROOT}/runs/logs/slurm}"
  RUN_ID="${RUN_ID:-${SLURM_JOB_ID:-$(date +%Y%m%d_%H%M%S)}}"
  export DAP_NET_ROOT DATA_ROOT SPLITS_DIR LOG_DIR RUN_ID
}

_newest_module() {
  # The newest module whose name matches the extended regex $1, e.g.
  # "anaconda/anaconda-2023.09"; empty if none. `module -t avail` prints to
  # stderr, one name per line, with "<path>:" directory headers.
  module -t avail 2>&1 | grep -iE "$1" | grep -v ':$' | sort -V | tail -1
}

load_hpc_modules() {
  # The conda module is looked up rather than guessed; CONDA_MODULE=<name> overrides.
  # A CUDA module is optional (the pip torch wheels bundle CUDA); CUDA_MODULE=<name> loads one.
  if ! command -v module >/dev/null 2>&1; then
    echo "WARNING: no 'module' command found; assuming conda is already on PATH." >&2
    return
  fi
  module purge 2>/dev/null || true
  local conda_module="${CONDA_MODULE:-$(_newest_module '^(anaconda|miniconda|miniforge|mambaforge|conda)')}"
  if [[ -n "${conda_module}" ]]; then
    if module load "${conda_module}" 2>/dev/null; then
      echo "Loaded conda module: ${conda_module}"
    else
      echo "WARNING: 'module load ${conda_module}' failed." >&2
    fi
  else
    echo "No conda module found on this cluster; will look for a conda install in \$HOME." >&2
  fi
  if [[ -n "${CUDA_MODULE:-}" ]]; then
    module load "${CUDA_MODULE}" 2>/dev/null && echo "Loaded CUDA module: ${CUDA_MODULE}" \
      || echo "WARNING: 'module load ${CUDA_MODULE}' failed; continuing (torch wheels bundle CUDA)." >&2
  fi
}

_with_env_lock() {
  # Array tasks start together; serialise env creation / pip installs so they don't corrupt the env.
  local lock="${HOME}/.dap_net_${CONDA_ENV}.lock"
  if command -v flock >/dev/null 2>&1; then
    flock "${lock}" "$@"
  else
    "$@"
  fi
}

activate_python_env() {
  CONDA_ENV="${CONDA_ENV:-dap-bionet}"
  if ! command -v conda >/dev/null 2>&1; then
    # no conda module: fall back to a conda the user installed in $HOME
    local root
    for root in "${CONDA_ROOT:-}" "${HOME}/miniforge3" "${HOME}/miniconda3" "${HOME}/anaconda3" "${HOME}/mambaforge"; do
      if [[ -n "${root}" && -f "${root}/etc/profile.d/conda.sh" ]]; then
        # shellcheck disable=SC1091
        source "${root}/etc/profile.d/conda.sh"
        echo "Using conda from ${root}"
        break
      fi
    done
  fi
  if ! command -v conda >/dev/null 2>&1; then
    echo "ERROR: no conda found (no conda module, nothing in \$HOME/miniforge3, miniconda3 or anaconda3)." >&2
    if command -v module >/dev/null 2>&1; then
      echo "  Python-related modules on this cluster:" >&2
      module -t avail 2>&1 | grep -iE 'conda|python|forge' | grep -v ':$' | sed 's/^/    /' >&2 || true
      echo "  If one is a conda, resubmit with CONDA_MODULE=<that name> exported." >&2
    fi
    echo "  Or install Miniforge once in your home directory (no admin rights needed):" >&2
    echo "    wget https://github.com/conda-forge/miniforge/releases/latest/download/Miniforge3-Linux-x86_64.sh" >&2
    echo "    bash Miniforge3-Linux-x86_64.sh -b -p \$HOME/miniforge3" >&2
    exit 2
  fi
  eval "$(conda shell.bash hook)"
  if ! conda env list | awk '{print $1}' | grep -qx "${CONDA_ENV}"; then
    _with_env_lock bash -c "conda env list | awk '{print \$1}' | grep -qx '${CONDA_ENV}' || conda create -n '${CONDA_ENV}' python=3.11 pip -y"
  fi
  conda activate "${CONDA_ENV}"
  export PYTHONNOUSERSITE=1
  export PYTHONPATH="${DAP_NET_ROOT}/code"
}

install_dap_net_deps() {
  INSTALL_DEPS="${INSTALL_DEPS:-1}"
  if [[ "${INSTALL_DEPS}" != "1" ]]; then
    return
  fi
  # torch from the CUDA 12.6 wheels (runs on any CUDA 12 driver), only if missing; then requirements.txt.
  TORCH_INDEX_URL="${TORCH_INDEX_URL:-https://download.pytorch.org/whl/cu126}"
  _with_env_lock bash -c "
    python3 -c 'import torch' 2>/dev/null || python3 -m pip install torch --index-url '${TORCH_INDEX_URL}' --quiet
    python3 -m pip install -r '${DAP_NET_ROOT}/requirements.txt' --quiet"
}

# Node policy (one place, used by submit.sh and require_usable_gpu), as in scripts/reference/common.sh:
# jobs may run only on ALLOWED_NODES (2 x H100 PCIe 80 GB, partition normal), minus BAD_NODES (GPU not
# visible, or "busy or unavailable"). The #SBATCH --exclude line in the .slurm files repeats BAD_NODES
# as a fallback for a bare `sbatch`, since #SBATCH lines cannot read variables.
ALLOWED_NODES="${ALLOWED_NODES:-evc23 evc28 evc30 evc31 evc32 evc33 evc35 evc36 evc37 evc39 evc40 evc41 evc42}"
# evc26 evc29 evc45 evc43 evc31: bad GPUs 9/13/26 and 10/4/26; evc34 evc22 evc24 evc27 evc38: 10/4/26; evc44 evc48
BAD_NODES="${BAD_NODES:-evc22 evc24 evc26 evc27 evc29 evc31 evc34 evc38 evc43 evc44 evc45 evc48}"

# Fail in seconds, not after loading the dataset, when the job landed on a node outside the policy or
# its GPU cannot take a tensor.
require_usable_gpu() {
  local node
  node="$(hostname -s)"
  if [[ -n "${SLURM_JOB_ID:-}" ]]; then
    if [[ " ${ALLOWED_NODES} " != *" ${node} "* || " ${BAD_NODES} " == *" ${node} "* ]]; then
      echo "ERROR: node ${node} is outside the allowed set (ALLOWED_NODES minus BAD_NODES)." >&2
      echo "  Submit with scripts/ucf-newton/submit.sh (or submit_train.sh), which excludes every other node." >&2
      exit 3
    fi
  fi
  if ! python3 -c "import torch; assert torch.cuda.is_available(), 'no CUDA device'; torch.zeros(1, device='cuda'); print('GPU OK:', torch.cuda.get_device_name(0), '| torch', torch.__version__, '| cuda', torch.version.cuda)"; then
    echo "ERROR: no usable GPU on ${node} (CUDA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES:-<unset>})." >&2
    echo "  Add ${node} to BAD_NODES in scripts/ucf-newton/common.sh (and the #SBATCH --exclude line) and resubmit." >&2
    exit 3
  fi
}

print_gpu_info() {
  export OMP_NUM_THREADS="${OMP_NUM_THREADS:-${SLURM_CPUS_PER_TASK:-8}}"
  echo "  SLURM_JOB_ID        : ${SLURM_JOB_ID:-<not under slurm>}"
  echo "  SLURM_JOB_PARTITION : ${SLURM_JOB_PARTITION:-<unset>}"
  echo "  CUDA_VISIBLE_DEVICES: ${CUDA_VISIBLE_DEVICES:-<unset>}"
  if command -v nvidia-smi >/dev/null 2>&1; then
    echo "--- nvidia-smi ---"
    nvidia-smi || true
    echo "------------------"
  fi
}

require_dir() {
  local path="$1"
  local label="${2:-directory}"
  if [[ ! -d "${path}" ]]; then
    echo "ERROR: ${label} not found: ${path}" >&2
    return 1
  fi
}

require_file() {
  local path="$1"
  local label="${2:-file}"
  if [[ ! -f "${path}" ]]; then
    echo "ERROR: ${label} not found: ${path}" >&2
    return 1
  fi
}

# Split names of a benchmark group, one per line, in fold order: mmfi_unseen -> mmfi_unseen_f0 ...;
# a group without folds (mmfi_closed, mmadl_closed, mmadl_crossday) -> itself.
group_splits() {
  local group="$1" f found=0
  for f in $(ls "${SPLITS_DIR}/${group}"_f*.json 2>/dev/null | sort -V); do
    basename "${f}" .json; found=1
  done
  if [[ "${found}" == "0" && -f "${SPLITS_DIR}/${group}.json" ]]; then
    echo "${group}"
  fi
}
