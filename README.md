# DAP-BioNet: Cross-Activity Radar Person Identification

**CAP 5415 Final Project, University of Central Florida, Fall 2026.** Hai Nguyen and Unzeela Tauqir.

Can a person be recognized from mmWave radar point clouds while doing a *different* activity from the one they were enrolled with? Activity dominates a radar clip, so a model can easily learn *what* is being done instead of *who* is doing it. This repository contains:

1. **A leakage-safe benchmark** on MM-Fi and mm-ADL. It fixes a Doppler/intensity channel swap in the public UniMM-HAR preprocessing, splits by recording instead of by window, removes the clip-length (tempo) cue, and scores within rooms to remove the room shortcut.
2. **DAP-BioNet**, a model that puts two sets of learnable queries on PointMLP tokens. The identity set is used for matching; only the motion set receives activity supervision.

## Main results

MM-Fi, unseen test subjects, cross-activity matching (the gallery holds only activities other than the probe's). Means over 5 folds × 3 seeds, in %. Chance Rank-1 is 12.5% overall and about 50% within a room.

| Model | Rank-1 | mAP | EER ↓ | Same-activity Rank-1 | Within-room Rank-1 |
|---|---|---|---|---|---|
| B0: PointMLP | 42.1 | 21.3 | 43.9 | 63.4 | 68.0 |
| + query head | 52.8 | 31.1 | 34.7 | 75.3 | 75.3 |
| + query head + motion activity | 53.1 | 31.9 | 34.3 | 78.7 | 75.8 |
| + query head + D²R | 55.3 | 32.2 | 34.0 | 79.1 | 77.3 |
| **Full model** | **54.8** | **32.7** | **33.9** | **81.4** | **77.1** |

Findings:

- **The query head is the largest gain** (+10.7 Rank-1 over B0, 5/5 folds), and the gain holds within rooms.
- **Where activity supervision goes matters more than whether it is used.** On the motion query set it adds 3.4 points of same-activity Rank-1 at no cross-activity cost. The same loss on the identity set costs 14.8 points of cross-activity Rank-1. Linear probes attribute the cost to identity information displaced from the identity embedding.
- **D²R (DAP-Net's Doppler-aware front end) helps, but not because of Doppler.** Randomly chosen "fast" points do as well, because MM-Fi Doppler is coarsely quantized. Ablating its two parts shows that randomly re-drawing each frame's points carries the whole gain; the FiLM branch adds nothing.
- **Open problems:** no component helps on activities never seen in training, on unseen identities in the 11-subject mm-ADL, or with verification (TAR at 1% FAR stays below 9%).

## Repository layout

```text
code/benchmark/        data pipeline, protocol splits, metrics, torch Dataset (README inside)
code/models/           PointMLP, D²R front end, identity/motion query head, fusion, heads
code/train/            training (train_id.py), linear probes, re-summarising, run scripts (README inside)
```

## 1. Environment

Python 3.10–3.14 (3.11 recommended). Dependencies: numpy, pandas, matplotlib, torch (`requirements.txt`).

```bash
conda env create -f environment.yml && conda activate dap-bionet
# or
python3.11 -m venv .venv && source .venv/bin/activate && pip install -r requirements.txt
```

**GPU server (Linux):** the PyPI torch wheel bundles CUDA 12 and needs a recent NVIDIA driver. If `torch.cuda.is_available()` is False, reinstall torch for your driver's CUDA version, e.g. `pip install torch --index-url https://download.pytorch.org/whl/cu118`.

All commands below run from the repository root with `PYTHONPATH=code`. The package directory is named `code`, which would shadow Python's standard-library `code` module if imported directly.

## 2. Data

Download MM-Fi (40 subjects, 4 rooms, 27 activities) and mm-ADL (11 subjects, 10 posture and transition classes) from their official sources; they are not redistributed here. Then build the tensors and the protocol splits:

```bash
PYTHONPATH=code python3 -m benchmark.build  --dataset mmfi  --root <path-to-MMFi>/data
PYTHONPATH=code python3 -m benchmark.build  --dataset mmadl --root <path-to-mm-ADL>/mm-ADL-v1.0
PYTHONPATH=code python3 -m benchmark.splits --dataset mmfi
PYTHONPATH=code python3 -m benchmark.splits --dataset mmadl
```

Each dataset gets `T32P64.npz` (clips of 32 frames × 64 points × `[lateral, range, up, doppler, intensity]`) and `manifest.csv`, and each split a JSON file. The split builder fails on any leakage violation. Output locations and details are in [`code/benchmark/README.md`](code/benchmark/README.md).

| Protocol | Splits | Description |
|---|---|---|
| Unseen identities (main) | `mmfi_unseen_f0`–`f4` | 8 test subjects per fold (2 per room), 4 validation, 28 training |
| Held-out activities | `mmfi_heldout_f0`–`f4` | as above, with activities A22–A27 removed from training and used as probes |
| Closed set | `mmfi_closed`, `mmadl_closed` | each recording split into two temporal blocks: block 0 trains and forms the gallery, block 1 is the probe |
| Cross-day | `mmadl_crossday` | gallery on day 1, probe on a later day, for the 3 multi-day mm-ADL subjects |

## 3. Train and evaluate

The full model on all five unseen-identity folds:

```bash
PYTHONPATH=code python3 -m train.train_id --dataset mmfi \
    --splits mmfi_unseen_f0 mmfi_unseen_f1 mmfi_unseen_f2 mmfi_unseen_f3 mmfi_unseen_f4 \
    --queries --d2r --d2r-fill sample --d2r-points 64 --activity-weight 1 --seed 0 \
    --out runs/full_s0/mmfi_unseen
```

Each split writes `config.json`, `log.csv` (per-epoch loss, accuracy, validation scores), `best.pt`, `embeddings.npz` and `results.json` to `runs/<name>/<group>/<split>/`. The group folder also gets `per_split.csv`, `summary.json` and `summary.md` (mean ± std over folds). Results cover every gallery rule (cross-activity, same-activity, all), over all rooms and within room, with a per-activity breakdown.

Training uses SGD (lr 0.01, momentum 0.9, cosine decay, weight decay 1e-4), batch 64, 60 epochs. The checkpoint with the best validation mAP is kept; splits without validation identities keep the last epoch. One MM-Fi fold takes a few hours on one NVIDIA H100.

Other tools:

```bash
# re-score saved embeddings without retraining
PYTHONPATH=code python3 -m benchmark.evaluate --split <splits-dir>/mmfi_unseen_f0.json \
    --embeddings runs/full_s0/mmfi_unseen/mmfi_unseen_f0/embeddings.npz [--within-env] [--per-action]
# shortcut baselines (random, clip length only)
PYTHONPATH=code python3 -m benchmark.evaluate --split ... --baseline random|length
# linear activity / identity probes on finished runs
PYTHONPATH=code python3 -m train.probe_activity runs/full_s0/mmfi_unseen/mmfi_unseen_f* --out probe.csv
# rebuild a group's summary
PYTHONPATH=code python3 -m train.resummarise runs/full_s0/mmfi_unseen
```

## 4. Model variants

Every model in the report is `train.train_id` with the flags below, run with `--seed 0`, `1` and `2`. Let `D2R="--d2r --d2r-fill sample --d2r-points 64"`.

| Report row | Flags |
|---|---|
| B0: PointMLP | *(none)* |
| + query head | `--queries` |
| + motion activity | `--queries --activity-weight 1` |
| + D²R | `--queries $D2R` |
| **Full model** | `--queries $D2R --activity-weight 1` |
| Activity on motion set, λ = 0.1 | `--queries --activity-weight 0.1` |
| Activity on identity set | `--queries --activity-weight {0.1,1} --activity-on identity` |
| + triplet loss, P×K | `--queries --triplet-weight 1 --sampler pk` |
| D²R: shuffled gate | `--queries $D2R --d2r-gate shuffle` |
| D²R: frozen q = 0.3 | `--queries $D2R --d2r-freeze-q` |
| D²R: no FiLM | `--queries $D2R --d2r-no-film` |
| D²R: no re-sampling | `--queries $D2R --d2r-no-resample` |

Protocol groups: `mmfi_unseen`, `mmfi_heldout`, `mmfi_closed` on MM-Fi; `mmadl_closed`, `mmadl_crossday` on mm-ADL. The earlier B0–B5 ablation ladder and its run scripts are described in [`code/train/README.md`](code/train/README.md).

## 5. Tests

```bash
PYTHONPATH=code python3 -m unittest discover -s code/benchmark/tests -t code   # benchmark (synthetic data)
PYTHONPATH=code python3 -m unittest discover -s code/train/tests -t code       # models, D²R, query sets, fusion
```

The model tests check the D²R port against DAP-Net's original `DopplerUpsampler` and check that the identity and motion query sets never exchange information through self-attention.

## Notes and limitations

- **D²R as published fails on sparse radar.** MM-Fi frames hold a median of 24 points, so filling 1,024 slots per frame produces mostly duplicates and zero rows. We use `--d2r-fill sample --d2r-points 64`, which draws slots only from real points. The draw is random at every forward pass, including at test time, so D²R test scores carry a small amount of evaluation noise.
- **MM-Fi has one session per subject**, so cross-activity matching on MM-Fi is still within a session. The only cross-session test is mm-ADL cross-day, with 3 subjects.
- **mm-ADL unseen-identity folds have only 6–8 training subjects**, and every model stays near chance there; the report uses mm-ADL only in known-identity settings.

## Acknowledgements

This work builds on MM-Fi, mm-ADL, PointMLP, DAP-Net, ABNet and DisenQ; full citations are in the report. As stated in the report, a generative AI tool (Claude Code) helped write code, analyse results and draft the report; all code was reviewed and tested by the authors, and every reported number comes from our own experiment logs.
