# UCF Newton (SLURM) launchers

Modeled on `scripts/reference/` (the PediatricCardiac Newton launchers, which ran on Newton). Same structure and function names:

| File | Role |
|---|---|
| `common.sh` | Helpers: find conda (a module looked up by name, else `$HOME/miniforge3`/`miniconda3`/`anaconda3`), create and activate the env, install deps, node policy (`ALLOWED_NODES`, `BAD_NODES`), GPU check. |
| `submit.sh` | `sbatch` wrapper. Adds `--partition=normal --gres=gpu:nvidia_h100_pcie:1` and excludes every node outside `ALLOWED_NODES` or in `BAD_NODES`. |
| `train_id.slurm` | One split of one benchmark group: `python3 -m train.train_id`. Runs as an array, with one task per fold. |
| `submit_train.sh` | Submits a whole run: one array per group, plus a CPU job that rebuilds each group's `summary.md` afterwards. |
| `probe.slurm` | Linear activity / identity probes (`train.probe_activity`) on finished runs. Writes `probe.json` per split and `probe.csv` per group. |

## First use

```bash
cd /home/ha813608/DAP-NET-Radar          # submit from the repo root
ls Data/processed/dap_bionet/{mmfi,mmadl}/T32P64.npz Data/processed/dap_bionet/splits/   # data must be here
DRY_RUN=1 scripts/ucf-newton/submit_train.sh runs/b0_queries mmfi "mmfi_closed" --queries   # check the commands
```

- **Conda env.** The first job creates `dap-bionet` (Python 3.11) and installs torch (cu126 wheels) plus `requirements.txt`. Concurrent array tasks wait on a lock (`~/.dap_net_<env>.lock`) instead of racing. To use an existing env, export `CONDA_ENV=<name>` first. `INSTALL_DEPS=0` skips the pip step.
- **Data.** `Data/processed/dap_bionet/` (tensors, manifests, splits) is not rebuilt by these scripts. Build it with `benchmark.build` / `benchmark.splits` (experimentals.md §1), or rsync it over.
- **Account / QOS.** Not set, and not confirmed for this account. If Newton asks for them, add `--account=...` / `--qos=...` to the `#SBATCH` lines in `train_id.slurm`.

## Runs

```bash
# B0 + query head (experimentals.md 3g step 3)
scripts/ucf-newton/submit_train.sh runs/b0_queries mmfi "mmfi_unseen mmfi_heldout mmfi_closed" --queries

# B3 on B1 without D2R (3g step 2)
for w in 0.01 1; do
  scripts/ucf-newton/submit_train.sh runs/b3_nod2r_w$w mmfi "mmfi_unseen mmfi_heldout" \
    --triplet-weight 1 --sampler pk --activity-weight $w
done

# repeat seeds (3g step 4), e.g. B0 and B4
for s in 1 2; do
  scripts/ucf-newton/submit_train.sh runs/b0_pointmlp_s$s mmfi "mmfi_unseen mmfi_heldout" --seed $s
  scripts/ucf-newton/submit_train.sh runs/b4_queries_s$s mmfi "mmfi_unseen mmfi_heldout" \
    --triplet-weight 1 --sampler pk --d2r --queries --activity-weight 0.01 --seed $s
done

# closed set with a longer schedule (3g step 5)
TIME=36:00:00 scripts/ucf-newton/submit_train.sh runs/b0_pointmlp_e120 mmfi "mmfi_closed" --epochs 120
```

```bash
# Next batch (2026-11-27), on the query-head base
# 1. seeds for activity on the motion branch, weight 1 (closed split too), and closed-split seeds for the base
for s in 1 2; do
  scripts/ucf-newton/submit_train.sh runs/b0q_act_w1_s$s mmfi "mmfi_unseen mmfi_heldout mmfi_closed" \
    --queries --activity-weight 1 --seed $s
  scripts/ucf-newton/submit_train.sh runs/b0_queries_s$s mmfi "mmfi_closed" --queries --seed $s
done
# 2. B3 on the query head: activity on the identity set (shared embedding)
for w in 0.1 1; do
  scripts/ucf-newton/submit_train.sh runs/b0q_shared_act_w$w mmfi "mmfi_unseen mmfi_heldout mmfi_closed" \
    --queries --activity-weight $w --activity-on identity
done
# 3. probes on the finished runs (no training; ~minutes per run)
RUNS="runs/b0_queries runs/b0q_act_w0.1 runs/b0q_act_w1 runs/b1_queries" PROBE_GROUPS="mmfi_unseen mmfi_heldout" \
  scripts/ucf-newton/submit.sh --export=ALL scripts/ucf-newton/probe.slurm
```

`runs/b0_queries_s$s` already holds the unseen and held-out results for seeds 1 and 2. Submitting `mmfi_closed` adds a group folder next to them, and the summary job rebuilds only that group.

```bash
# Batch 4 (2026-11-27): D2R controls, closed-set fill-ins, mm-ADL seeds
D2R="--d2r --d2r-fill sample --d2r-points 64"
for s in 0 1 2; do
  # D2R controls on query head + D2R (compare with runs/b0q_d2r, _s1, _s2)
  scripts/ucf-newton/submit_train.sh runs/b0q_d2r_shuffle_s$s mmfi "mmfi_unseen mmfi_heldout" --queries $D2R --d2r-gate shuffle --seed $s
  scripts/ucf-newton/submit_train.sh runs/b0q_d2r_frozenq_s$s mmfi "mmfi_unseen mmfi_heldout" --queries $D2R --d2r-freeze-q --seed $s
  # full model on mm-ADL known-identity groups
  scripts/ucf-newton/submit_train.sh runs/b0q_d2r_act_w1_mmadl_s$s mmadl "mmadl_closed mmadl_crossday" --queries $D2R --activity-weight 1 --seed $s
done
# closed split for query head + D2R (adds a group folder to the existing runs)
D2R="--d2r --d2r-fill sample --d2r-points 64"
scripts/ucf-newton/submit_train.sh runs/b0q_d2r mmfi "mmfi_closed" --queries $D2R
for s in 1 2; do
  scripts/ucf-newton/submit_train.sh runs/b0q_d2r_s$s mmfi "mmfi_closed" --queries $D2R --seed $s
  scripts/ucf-newton/submit_train.sh runs/b0_pointmlp_newton_s$s mmfi "mmfi_closed" --seed $s
  scripts/ucf-newton/submit_train.sh runs/b0_queries_mmadl_s$s mmadl "mmadl_closed mmadl_crossday" --queries --seed $s
done
```

```bash
# Batch 5 (2026-11-28): split the D2R gain (shuffle ~ D2R in batch 4), mm-ADL activity seeds
# Sync code/models/d2r.py and code/train/ first: train_id.py must list --d2r-no-film.
PYTHONPATH=code python3 -m train.train_id --help | grep -q -- --d2r-no-film || echo "SYNC CODE FIRST"
D2R="--d2r --d2r-fill sample --d2r-points 64"
for s in 0 1 2; do
  # resampling only (no fast-point FiLM) / FiLM only (original points); compare with runs/b0q_d2r*, b0_queries*
  scripts/ucf-newton/submit_train.sh runs/b0q_d2r_nofilm_s$s mmfi "mmfi_unseen mmfi_heldout" --queries $D2R --d2r-no-film --seed $s
  scripts/ucf-newton/submit_train.sh runs/b0q_d2r_noresample_s$s mmfi "mmfi_unseen mmfi_heldout" --queries $D2R --d2r-no-resample --seed $s
done
for s in 1 2; do  # query head + motion activity on mm-ADL (seed 0 = runs/b0q_act_w1_mmadl)
  scripts/ucf-newton/submit_train.sh runs/b0q_act_w1_mmadl_s$s mmadl "mmadl_closed mmadl_crossday" --queries --activity-weight 1 --seed $s
done
```

The B-stage flags match `code/train/run_b*.sh`:

| Stage | Flags |
|---|---|
| B1 | `--triplet-weight 1 --sampler pk` |
| B2 v2 | B1 + `--d2r --d2r-fill sample --d2r-points 64` |
| B3 | B2 + `--activity-weight <w>` |
| B4 | B1 + `--d2r --queries --activity-weight 0.01` |
| new base | `--queries` (no triplet, no D²R) |
| new B4 | `--queries --activity-weight 1` (activity on the motion set) |
| new B3 | `--queries --activity-weight 1 --activity-on identity` (activity on the identity set) |
| **final** | `--queries --d2r --d2r-fill sample --d2r-points 64 --activity-weight 1` |
| D²R controls | add `--d2r-gate shuffle` (random fast points) or `--d2r-freeze-q` (q fixed at 0.3) |
| D²R ablations | add `--d2r-no-film` (re-sampling only) or `--d2r-no-resample` (FiLM only, original points) |

## Monitoring

```bash
squeue -u $USER
tail -f runs/logs/slurm/<job-name>_<array>_<task>.out      # expect "GPU OK: NVIDIA H100 PCIe", then epoch lines
sacct -j <array> --format=JobID%16,State,ExitCode,Elapsed,NodeList
```

- **A task fails the GPU check** (`ERROR: no usable GPU on evcNN`): add the node to `BAD_NODES` in `common.sh` and to the `#SBATCH --exclude` line in `train_id.slurm`, then resubmit that group.
- **Re-running a single fold:** submit with `--array=<i>` through `submit.sh`, exporting `DATASET`, `GROUP`, `OUT_ROOT` and `TRAIN_ARGS`. Then run `python3 -m train.resummarise <OUT_ROOT>/<GROUP>`.

## ICCV 2027 baselines (`submit_baselines.sh`)

All baselines from `docs/iccv2027/experiments-iccv2027.md` in one command: P4Transformer (E3.1), HDNet (E3.2), LidarGait++ (E3.3), full ABNet (E3.4), full DisenQ (E3.5) and the Beyond Gait reproduction (E1.1). It holds the same 58 group jobs as `scripts/bv-ai-server/run_full_baselines.sh`, plus the Beyond Gait arrays. Each run goes through `submit_train.sh` with the right `TRAIN_MODULE` (`train.train_id` or `train.train_full`) and wall time. Groups that already have every `results.json` are skipped, so re-running only resubmits what is missing.

```bash
cd /home/ha813608/DAP-NET-Radar
DRY_RUN=1 scripts/ucf-newton/submit_baselines.sh           # list what would be submitted
scripts/ucf-newton/submit_baselines.sh                     # everything
scripts/ucf-newton/submit_baselines.sh p4t hdnet           # or some sets: p4t hdnet lidargait abnet disenq beyondgait
SEEDS=0 scripts/ucf-newton/submit_baselines.sh abnet       # seed 0 only
```

**Before the first submission, sync the following:**

* **The code:** `code/models/{p4transformer,hdnet,lidargait,abnet_radar,disenq_radar}.py`, `code/train/{train_full,prompts_radar}.py`, `code/beyondgait/`, and these scripts.
* **`references/Activity-Biometrics/`:** the ABNet runs import the GaitGL teacher from there. They are checked for and refused if it is missing.
* **`Data/processed/beyondgait/`:** 29 MB, from `beyondgait.build`.
* **MM-Fi `ground_truth.npy` files** (optional, about 65 MB for all 1,080 recordings). DisenQ's biometrics prompts are built from the 3D skeleton. Copy only these files, keeping MM-Fi's own layout, into the Newton repo:

  ```bash
  # from the machine that holds the full raw MM-Fi (the one that built the 40-subject benchmark)
  rsync -avm --include='*/' --include='ground_truth.npy' --exclude='*' \
      <src repo>/Data/Datasets/MMFi_dataset/data/  \
      <newton>:/home/ha813608/DAP-NET-Radar/Data/Datasets/MMFi_dataset/data/
  ```

  The result is `/home/ha813608/DAP-NET-Radar/Data/Datasets/MMFi_dataset/data/E01/S01/A01/ground_truth.npy` and so on, which is `prompts.slurm`'s default. Another location works with `MMFI_RAW=<dir holding E01..E04>`. Subjects without a file get a radar-height prompt and a warning, so a partial copy still runs. This Mac holds only E01 (9 subjects), so copy from the full source.

**DisenQ prompt banks.** If `Data/processed/dap_bionet/prompts/*_bert-base-uncased.npz` are missing, a CPU job (`prompts.slurm`) builds them first. It installs `transformers` into the env if needed. The DisenQ arrays wait for it (`afterok`), except `--no-text`. If compute nodes have no internet, the script prints a one-liner that fills the Hugging Face cache on the login node; run it before submitting.

**Wall times per fold** are estimated from B1 on an H100, which takes about 90 s per epoch and 1.5 h per fold:

| Method | Wall time |
|---|---|
| ABNet (150 epochs, distorted second pass, teacher) | 36 h |
| P4Transformer (44M parameters) | 24 h |
| DisenQ | 12 h |
| HDNet | 8 h |
| Beyond Gait | 24 h (`beyondgait.slurm`) |

If a log shows `DUE TO TIME LIMIT`, resubmit with a larger `TIME` in the job list. `submit_train.sh` also accepts `DEPEND=afterok:<id>` for any run.

**Beyond Gait.** Concurrent fold tasks each rewrite `runs/beyondgait/summary.md`. After the last one finishes, rebuild it with `PYTHONPATH=code python3 -m beyondgait.run --summarise --out runs/beyondgait`.
