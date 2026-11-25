# DAP-BioNet benchmark protocol

Leakage-safe radar activity-biometrics benchmark: raw radar recordings → tensors + manifest → recording-level protocol splits → identification/verification metrics. Implements milestone 2 of `docs/DAP_BioNet_Research_Proposal.md`, following the spec in `docs/data/UniMM-HAR_data_structure.md` §6.

Run everything from the repository root with `PYTHONPATH=code` (the package is named `benchmark`; `code` is not importable because it shadows Python's stdlib `code` module).

```bash
# 1. build tensors + manifest
PYTHONPATH=code python3 -m benchmark.build --dataset mmfi  --root Data/Datasets/MMFi_dataset/data
PYTHONPATH=code python3 -m benchmark.build --dataset mmadl --root Data/Datasets/mm-ADL/data/mm-ADL-v1.0
# 2. protocol splits (with leakage checks)
PYTHONPATH=code python3 -m benchmark.splits --dataset mmfi
PYTHONPATH=code python3 -m benchmark.splits --dataset mmadl
# 3. evaluate embeddings (npz with sample_id [N], emb [N, D]) or a sanity baseline
PYTHONPATH=code python3 -m benchmark.evaluate --split Data/processed/dap_bionet/splits/mmfi_unseen_f0.json --embeddings emb.npz
PYTHONPATH=code python3 -m benchmark.evaluate --split ... --baseline random|length [--within-env] [--per-action]
# tests (synthetic data, no dataset needed)
PYTHONPATH=code python3 -m unittest discover -s code/benchmark/tests -t code
```

## Modules

| File | Role |
|---|---|
| `sources/mmfi.py` | MM-Fi raw (or `--source filtered`) frames → canonical channels; one sample per annotated repetition; temporal blocks per recording |
| `sources/mmadl.py` | mm-ADL runs: columns read by name (handles the 11-column schema and truncated rows), tracked points only, camera→radar label projection by timestamp, `DELETE`/kneeling labels dropped, label typos fixed; 32-frame windows centred on short episodes or tiled inside long ones |
| `common.py` | body isolation, seeded FPS / resampling, `pad` vs `resample` tensorisation, block assignment |
| `build.py` | builds `T32P64.npz`, `manifest.csv`, `build_info.json` |
| `splits.py` | protocol splits + `check_split` leakage checks (build fails on any violation) |
| `evaluate.py` | Rank-1/5, mAP, EER, TAR@FAR (tie-aware) under gallery rules; random and clip-length baselines |
| `dataset.py` | torch `RadarClips` (normalisation `biometric` / `dapnet` / `raw`, biometric-safe augmentation) and the cross-activity `PKSampler` |

## Outputs (`Data/processed/dap_bionet/`)

```text
<dataset>/T32P64.npz      points_{pad,resample} [N,32,64,5] float32 (metric, unnormalised)
                          valid_{pad,resample} [N,32] bool, npts_{pad,resample} [N,32] int32
<dataset>/manifest.csv    row i <-> array i: sample_id, subject, env, session, recording_id,
                          action, rep/window index, frame range, length, block, flag, ...
<dataset>/build_info.json parameters, counts, flags, channel order, global Doppler/intensity scales
splits/<name>.json        train / val / gallery / probe sample_ids + gallery rules
splits/<dataset>_summary.csv
```

Channels: `[lateral, range, up, doppler (m/s), intensity]`. MM-Fi's raw `[x, y, z, I, D]` is reordered, which fixes the Doppler/intensity swap in UniMM-HAR. Tensors: `pad` follows DAP-Net (downsample, or zero-pad short clips, so clip length is visible); `resample` always resamples to 32 frames (tempo control).

## Protocols

A gallery clip is **admissible** for a probe if it comes from a different recording, or from the same recording but a different temporal block. Blocks are separated by a guard repetition. Gallery **rules** then select by activity: `same_activity` (P1), `cross_activity` (P2), `all`. `--within-env` restricts the gallery to the probe's room / campaign. Every gallery must contain ≥ 2 identities, and flagged samples are excluded.

| Split | Train | Gallery / probe | Protocol |
|---|---|---|---|
| `<ds>_closed` | block 0 of every recording | gallery = block 0, probe = block 1 | closed-set; P1 proxy (same activity) and closed-set P2 |
| `<ds>_unseen_f{k}` | subjects outside fold k (val: 1 per env) | fold-k subjects, all clips | P6 unseen identity, evaluated with P2 (main) and P1 rules |
| `<ds>_heldout_f{k}` | as above, minus held-out activities | probe = held-out activities, gallery = the rest | P3 held-out activity (MM-Fi A22–A27; mm-ADL Falling, Floor-to-Stand) |
| `mmadl_crossday` | everything except later-day clips of multi-day subjects | gallery = first day, probe = later day (sub-01–03) | P4 cross-session pilot |

Fold construction (`--fold-mode`):

* **MM-Fi: `stratified` (default).** Subjects are spread round-robin over folds by room, at most ⌊subjects / 2⌋ folds. Each of the 5 folds holds 8 test IDs, 2 per room.
* **mm-ADL: `env` (default).** Every fold's test subjects share one campaign. With env-stratified folds, each campaign held a single test identity, so the campaign alone (e.g. October's ~2.5× sparser point clouds) identified the person; B0 cross-activity Rank-1 68.9 % was not interpretable as identity. Campaigns with ≥ 4 subjects are cut into 2–3-subject folds, keeping ≥ 2 subjects of that campaign in training. This gives 4 folds: January {01, 03} and {02, 04}; October {07, 08} and {09, 10, 11}. July (2 subjects) is always in training.
* **Leakage check:** a fold is rejected if any env in it holds exactly one test identity (env shortcut).
* **Stale files:** re-running `benchmark.splits` deletes that dataset's old `unseen_f*` / `heldout_f*` files, because the fold count can change. The `run_b*.sh` scripts pick up whichever folds exist.

## Current build (2026-11-02)

| | MM-Fi | mm-ADL |
|---|---|---|
| Data | raw, all 4 environments (server build) | complete |
| Samples (usable) | 16,448 (16,432; 15 `empty_after_isolation`, 1 inverted segment) | 15,479 (15,479) |
| Subjects / recordings | 40 / 1,080 | 11 / 55 (3 campaigns, 6 days) |
| Body isolation, median points kept | 86 % | 99.9 % (tracked points already) |
| Splits | closed + 5 unseen-identity folds (28 train / 4 val / 8 test IDs) + 5 held-out-activity folds | closed + 4 same-campaign unseen folds (2–3 test IDs) + 4 held-out + cross-day (10 splits) |

**Sanity baselines** (Rank-1, unseen-identity fold 0; all EERs ≈ 0.50 except where noted):

| Split | Rule | Random | Clip length only |
|---|---|---|---|
| mmfi_unseen_f0 (3 test IDs) | cross_activity | 0.31 | 0.38 |
| mmfi_unseen_f0 | same_activity | 0.19 | **0.55** (EER 0.30) |
| mmadl_unseen_f0 (old stratified folds, 3 test IDs) | cross_activity | 0.32 | 0.30 (windows have fixed length) |

On MM-Fi, repetition duration alone identifies people within an activity. Always report P1 next to the length baseline, and compare `pad` against `resample` tensors.

Builds are deterministic across environments: the same data gives byte-identical manifests and tensors under Python 3.14 / pandas 3.0.5 / numpy 2.5 and Python 3.11 / pandas 3.1.1 / numpy 2.4.

## Known limitations

* mm-ADL radar frame numbers are not unique within a run. 89 frames are logged twice about one frame later (identical points; the repeat is dropped), and `sub-07/fall/run-02` splices two recordings about 25 min apart (frames kept apart and ordered by timestamp). Rows shifted by truncated writes are dropped by range checks.
* The sanity-baseline numbers above come from the earlier 9-subject MM-Fi build; rerun them on the full build.
* `--source filtered` covers all 40 MM-Fi subjects, but about 600 repetitions lose all their frames (see `docs/audit/MMFi_audit.md`).
* mm-ADL windows centred on short transitions (~0.6 s) include neighbouring motion. Stationary classes (sitting, lying) have frequent radar frame gaps (`gap` column).
* MM-Fi has no cross-session data, and mm-ADL's cross-day pilot has 3 identities.
