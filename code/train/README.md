# Training: B0–B5 baselines

Stage **B0** of the ablation ladder (`docs/DAP_BioNet_Research_Proposal.md` §7): *is radar identity learnable?* A PointMLP backbone (DAP-Net's `pointMLP_DAP` configuration, without D²R) is trained with identity cross-entropy on the benchmark splits from `code/benchmark`. Its 1024-d global feature is then evaluated as a retrieval embedding.

```bash
# all protocols, both datasets (GPU recommended)
bash code/train/run_b0.sh                 # or: bash code/train/run_b0.sh mmfi
B0_ARGS="--epochs 100 --workers 8" bash code/train/run_b0.sh mmfi

# one run
PYTHONPATH=code python3 -m train.train_id --dataset mmfi \
    --splits mmfi_unseen_f0 mmfi_unseen_f1 mmfi_unseen_f2 mmfi_unseen_f3 mmfi_unseen_f4 \
    --out runs/b0_pointmlp/mmfi_unseen

# tests
PYTHONPATH=code python3 -m unittest discover -s code/train/tests -t code
```

## B1: + identity metric learning

B1 adds a **batch-hard triplet loss** (Hermans et al. 2017) to B0. It runs on the L2-normalised 1024-d embedding with margin 0.3 (as in ABNet / DisenQ), alongside the identity cross-entropy:

* **Cross-activity positives** (`--positives cross`, default): each anchor's hardest positive is taken from the same person's clips of a *different activity*, falling back to any same-person clip if none is in the batch. The loss directly rewards matching a person across activities (P2).
* **P × K batches** (`--sampler pk`, forced when the triplet is on): P identities × K clips spanning ≥ 2 activities. With fewer identities than P (mm-ADL folds: 6–7), P is capped and K raised to keep ~64 clips per batch.
* Everything else matches B0, so B1 vs B0 isolates the effect of metric learning. `--triplet-weight 0` reproduces B0.

```bash
bash code/train/run_b1.sh            # = run_b0.sh with --triplet-weight 1 --sampler pk -> runs/b1_pointmlp_triplet
B1_ARGS="--positives any" B1_OUT=runs/b1_any_pos bash code/train/run_b1.sh mmfi   # ablation: any positive
```

Logged per epoch: `ce`, `triplet`, `tri_active` (fraction of anchors with a positive loss).

## B2: + DAP-Net D²R (Doppler-aware processing)

B2 = B1 + DAP-Net's D²R front end (`code/models/d2r.py`), with the same identity objective (cross-entropy + cross-activity triplet). B2 vs B1 therefore answers *does Doppler-aware processing help identity?*

* **DGR:** a soft rank threshold at a learnable |Doppler| quantile q (init 0.3) splits each frame into fast and slow points, with a straight-through mask so q is trained. Fast points are duplicated ×5, slow points kept, and the frame is filled to 1,024 points by sampling proportional to fast probability.
* **MFR:** the fast points are embedded, mean-pooled, and recalibrate the backbone's point features through FiLM (γ initialised to 1, β to 0).
* **A vectorised port of DAP-Net's code**, with its hyper-parameters. Unit tests check it against the original `DopplerUpsampler` in `references/DAP-Net`: the fast-point sets match exactly, the upsampled frame structure matches, and gradients reach q.
* **Difference from DAP-Net:** it reads the **true** Doppler channel. DAP-Net's UniMM-HAR preprocessing feeds MM-Fi *intensity* there.
* **Cost:** 32 × 1,024 = 32,768 points per clip enter PointMLP, but stage-1 anchors stay at 512. A training step costs about 1.4× B1 (MPS, batch 16: 0.69 s vs 0.48 s), and parameters grow by only 0.07M (matched capacity). k-NN is chunked to bound memory. `--d2r-points 256` is a lighter option.

```bash
bash code/train/run_b2.sh            # = run_b1.sh + --d2r -> runs/b2_d2r
```

Logged per epoch: the learned quantile `q` and `fast_frac`, the share of points marked fast.

## B3: + activity multitask (ABNet-inspired)

B3 = B2 + an activity classifier (`code/models/heads.py`) on the **same** 1024-d clip feature that carries identity. This is ABNet's joint activity–identity learning. B3 vs B2 answers *does activity supervision help identity?*

* Loss: CE_id + triplet + λ_act · CE_activity, with λ_act = 0.01 by default (ABNet's weight). The activity classes are the training split's activities, so held-out-activity folds never see their probe activities.
* Explicit identity/motion branches are left to B4 (DisenQ-style), so B3 changes one thing only.
* At test time results are computed twice: with the identity embedding (`all`, `within_env`), and with **ABNet's activity prior** `[L2(identity emb) ; L2(activity feature)]` (`activity_prior`). The prior helps when gallery and probe share activities; for cross-activity matching it may hurt, which is itself a finding.

```bash
bash code/train/run_b3.sh                                   # λ_act = 0.01 -> runs/b3_activity
for w in 0.1 1; do B3_ACT_WEIGHT=$w B3_OUT=runs/b3_activity_w$w bash code/train/run_b3.sh mmfi; done   # weight sweep
```

Logged per epoch: `act_ce`, `act_acc` (training activity accuracy).

## B4: + identity/motion query disentanglement (DisenQ-inspired)

B4 = B2 + DisenQ-style query sets (`code/models/disenq.py`) on the radar tokens. The tokens are PointMLP's 64 last-stage anchors, projected to 256-d with an xyz positional encoding. DisenQ's text supervision has no radar counterpart and is dropped.

* **Query sets:** 8 learnable **identity** and 8 **motion** queries, 2 layers. Each layer runs self-attention within each set (shared weights, so the sets never mix; a unit test checks this), cross-attention to the tokens, then a feed-forward block. Pooling each set gives f_id and f_mot.
* **Losses:** identity cross-entropy + cross-activity triplet on f_id; activity cross-entropy (λ_act, default 0.01 as in DisenQ) on f_mot. Unlike B3, activity supervision no longer touches the identity feature.
* **Retrieval** uses f_id. The `id_motion` scope also scores [L2(f_id) ; L2(f_mot)] with equal weights, DisenQ's best ablation setting. Learned, activity-dependent weighting is B5.
* **Capacity:** the query head adds 2.46M parameters (13.3M → 15.8M). The run script therefore also trains a **capacity control** (same query sets, no motion supervision, `--activity-weight 0`). B4 beating the control means the gain comes from disentanglement, not size.
* **Nuisance set (B6, off by default):** `--nuisance-weight` adds DisenQ's third set, which predicts the room/campaign. `--orth-weight` adds DisenQ's L_orth between f_id and f_nui.

```bash
bash code/train/run_b4.sh                                                                # -> runs/b4_queries
B4_ACT_WEIGHT=0 B4_OUT=runs/b4_capacity_ctrl bash code/train/run_b4.sh mmfi              # capacity control
```

## B5: + adaptive identity/motion similarity fusion (DisenQ)

B5 = B4 + DisenQ's adaptive fusion (`code/models/fusion.py`): s = α_id · cos(f_id) + α_mot · cos(f_mot). The weights come from an MLP (2 → 16 → 2, ReLU, softmax) on the pair's two cosine similarities, initialised to equal weights.

* **Training:** jointly with B4, with its own Adam optimiser (`--fusion-lr`, default 1e-3), using a balanced same/different-person BCE over all pairs in each batch (learnable scale and bias). **Features are detached**, so only the fusion MLP learns. f_id and f_mot behave as in B4, and B5 vs B4 measures the fusion alone.
* **Tests** check that s is a convex combination and starts at equal weights, that features receive no gradient, and that with informative identity and noisy motion the MLP learns α_id → 1 on same-person pairs.
* **Results:** a `fused` scope (learned similarity) next to `all` (identity only) and `id_motion` (equal weights). `fusion_alpha_id` in `results.json` gives the mean α_id on same-activity vs cross-activity pairs, showing when the matcher leans on identity.
* Per epoch: `fusion` loss and `alpha_id`.

```bash
bash code/train/run_b5.sh            # -> runs/b5_fusion
```

## Setup (B0, shared by B1–B5)

| Item | B0 default | Notes |
|---|---|---|
| Input | `[32, 64, 5]` clip flattened to 2,048 points (as DAP-Net) | xyz for grouping; features = all 5 channels (`--in-ch 3`: xyz only, as DAP-Net) |
| Tensor mode | `resample` | Every slot is a real frame, so there is no zero padding at the body centre and no padding-length tempo cue. `--mode pad` reproduces DAP-Net |
| Normalisation | `biometric` | Floor-plane centring; height, metric scale and speed kept. `--norm dapnet` for parity |
| Model | PointMLP, embed 64, 4 stages (512→256→128→64 anchors, k = 24), 13.2M parameters | `pointnet2_ops` CUDA FPS if installed, else batched torch FPS (≈ 0.04 s per batch on MPS) |
| Loss | identity cross-entropy, label smoothing 0.1 | B1 adds the triplet loss to this script |
| Optimiser | SGD 0.01, momentum 0.9, wd 1e-4, cosine, 60 epochs, batch 64 | `--sampler pk` for P×K cross-activity batches |
| Augmentation | ±10° yaw, ±5 cm floor jitter, 10 % point dropout | no scaling (height and speed carry identity) |
| Model selection | validation identities, cross-activity mAP every 5 epochs | test identities never used; with < 2 val identities or no val set, the last epoch is kept |
| Embedding | 1024-d global max-pooled feature, cosine similarity | |

## Outputs

`runs/b0_pointmlp/<group>/<split>/`: `config.json`, `log.csv`, `best.pt`, `embeddings.npz`, `results.json`. Results cover every gallery rule over all rooms and within room, with per-activity cross-activity breakdowns. Each `<group>/` also gets `per_split.csv`, `summary.json` and `summary.md` (mean ± std over folds).

Re-evaluate saved embeddings without retraining:
`PYTHONPATH=code python3 -m benchmark.evaluate --split Data/processed/dap_bionet/splits/mmfi_unseen_f0.json --embeddings runs/b0_pointmlp/mmfi_unseen/mmfi_unseen_f0/embeddings.npz`

## What to compare against

* **Chance:** MM-Fi unseen folds have 8 test identities (Rank-1 ≈ 12.5 %); mm-ADL folds have 2–3.
* **Shortcut baselines:** `python3 -m benchmark.evaluate --split ... --baseline random|length`.
* **Expected ranges** (priors, not results) are in the protocol discussion. On mm-ADL, Beyond Gait reports 62–70 % closed-set ID with same-activity matching.

## Compute

On an Apple M-series GPU (MPS), one training step at batch 16 takes ~0.6 s, so a full MM-Fi fold (~11k clips × 60 epochs) takes several hours. Run the full protocol on a CUDA GPU.
