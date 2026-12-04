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

## Full ABNet and DisenQ baselines (`train_full.py`)

B3 and B4 borrow one idea each from ABNet and DisenQ. `train_full.py` instead runs **each method in full**, adapted to radar, as a baseline (`docs/iccv2027/experiments-iccv2027.md` E3.4, E3.5).

* **Backbone and benchmark are fixed.** Both methods use our PointMLP backbone and the same data, normalisation, augmentation, P × K sampler, validation-based selection and evaluation as `train_id.py`, so only the method changes.
* **Official code.** It is in `references/Activity-Biometrics` and `references/DisenQ`, both CC BY-NC-SA 4.0, with UCF patents on ABNet. Our code reimplements both methods. The only official code used is ABNet's GaitGL teacher, which is imported from the reference copy at run time.

| ABNet part (CVPR 2024) | Radar version (`models/abnet_radar.py`) |
|---|---|
| ResNet3D-50 → F_AB, split by channel between the heads | PointMLP's 64 tokens × 1024, split by channel |
| actor / activity query decoders → f_bb, f_ba (256), F_Ac (512) | same (16 queries, 2 pre-LN layers, d = 512); xyz encoding instead of token index |
| BNNeck: CE + batch-hard triplet (m = 0.3) on f_bb | same |
| **bias-less teacher**: frozen GaitGL on 64×44 silhouettes, L_KD = τ²·KL (τ = 4) | GaitGL on **radar silhouettes**: each frame's points projected to (lateral, up), cropped to the frame's height, scaled to 64 rows, centred on the mean lateral position, dilated ±2 px. Trained per split first (`teacher.pt`; Adam 1e-4, 60 epochs) |
| **distortion branch**: elastic warp (one field per clip) changes morphology, keeps appearance; L_Dis = [D(f_ba, f_ba^D) − D(f_bb, f_bb^D) + m]₊ | smooth random 3D warp of xyz (one field per clip, 5 cm per-axis RMS); Doppler and intensity, the radar "appearance", are kept |
| L = L_Bio + 0.01 (L_Ac + L_KD + L_Dis); Adam 3.5e-4, wd 5e-4, 150 epochs, ×0.1 every 40, P8 × K4 | same |
| retrieval [L2 F_Ac ; L2 BN(f_bb)] | same (`all`); also `abnet_biometrics`, `abnet_appearance` (should be poor) |

| DisenQ part (ICCV 2025) | Radar version (`models/disenq_radar.py`) |
|---|---|
| 3 query sets (biometrics, motion, non-biometrics) on one Q-Former; self-attention within each set; cross-attention every 2nd layer | same: 3 × 32 queries, 4 layers, d = 256, random init (BLIP-2 weights expect ViT tokens) |
| frozen ViT on 8 frames + temporal position embedding + temporal attention pooling | PointMLP shared over 8 segments of 4 frames + segment embedding. Point tokens are not aligned across segments, so all 128 tokens stay in the context and are not pooled per position |
| **text guidance** (training only): VLM prompts per branch → frozen BERT → context W[F, T_x] | structured prompts (`prompts_radar.py`). MM-Fi's RGB is not public, so biometrics text comes from the 3D skeleton (stature, shoulder and hip width, limb proportions), motion text from the activity, non-biometrics text from room or campaign; frozen BERT; same fusion |
| BNNeck L_ID + L_Tri on F_b; 0.01 L_Act on F_m; 0.01 L_Orth (gram) on F_b vs F_b̂ | same |
| adaptive similarity MLP, trained jointly (0.1 ranking loss) | same; features are **not** detached, unlike our B5 |
| AdamW 1e-4, wd 0.05, 60 epochs, cosine with 1 warmup epoch, P8 × K4 | same |
| retrieval α₁ cos_b + α₂ cos_m | same (`all`); also `disenq_biometrics`, `disenq_fixed` (0.5 / 0.5) |

```bash
# DisenQ prompt banks, once per dataset (needs `pip install transformers`; training does not)
PYTHONPATH=code python3 -m train.prompts_radar --dataset mmfi --raw Data/Datasets/MMFi_dataset/data
PYTHONPATH=code python3 -m train.prompts_radar --dataset mmadl
# one run
PYTHONPATH=code python3 -m train.train_full --method abnet  --dataset mmfi --splits mmfi_unseen_f0 ... --out runs/abnet_radar/mmfi_unseen
PYTHONPATH=code python3 -m train.train_full --method disenq --dataset mmfi --splits mmfi_unseen_f0 ... --out runs/disenq_radar/mmfi_unseen
# everything (24 jobs: seeds, recipe check, ablations, mm-ADL) on bv-ai-server
GPUS="0 1" nohup bash scripts/bv-ai-server/run_full_baselines.sh > runs/logs/full_baselines.log 2>&1 &
# or on Newton
TRAIN_MODULE=train.train_full scripts/ucf-newton/submit_train.sh runs/abnet_radar mmfi "mmfi_unseen mmfi_heldout" --method abnet
```

* **Recipes.** `--recipe paper` (default) uses each paper's optimiser and schedule. `--recipe ours` uses B0's (SGD 0.01, cosine, 60 epochs, P16 × K4). Both are run on the unseen folds, so a weak baseline cannot be blamed on the recipe.
* **Ablations.** ABNet: `--no-teacher`, `--no-distortion`, `--act-weight 0`, `--split shared`. DisenQ: `--no-text`, `--segments 1` (whole clip, as B4), `--orth-weight 0`, `--sim-weight 0`, `--text-drop p`.
* **Logged per epoch:** every loss term, `id_acc`, `act_acc`, plus `alpha_bio` (DisenQ's mean biometrics weight).
* **Apple MPS.** GaitGL's Conv3d backward returns NaN gradients on MPS (the forward is fine), so on a Mac the teacher trains on CPU. CUDA is unaffected.
* **`--encoder hash`** in `prompts_radar.py` gives pseudo-embeddings with no download, **for smoke tests only**.

## HDNet: radar gait-ID backbone baseline (`--backbone hdnet`)

HDNet (Huang et al., arXiv 2211.00312, ICASSP 2023) is the strongest mmWave gait-ID backbone that Beyond Gait reproduces (its Table VII: 67.7 % ID on mm-ADL, 80.8 % on mmGait-10; SRPNet reaches 56.3 % and 35.3 %). It replaces PointMLP and keeps B1's objective (identity CE + cross-activity triplet, P × K) and recipe, so only the backbone changes. Experiment E3.2.

| HDNet part (paper) | Here (`models/hdnet.py`) |
|---|---|
| T frames × N = 16 FPS points, (x, y, z, v) | our 32 frames, FPS to 16 points per frame, (x, y, z, Doppler); `--hdnet-in-ch 5` adds intensity |
| **point flow**: 1-NN of each point in the next frame, f = (x, y, z, v_next − v) | same; the last frame gets 0 |
| per-frame **AdaptConv** (adaptive kernels from [f_i, f_j − f_i] applied to [x_i, x_j − x_i]), separate weights per stream | 2 AdaptConv layers (32, 64) + EdgeConv 128, k = 8, kNN on xyz then on features; max + mean pool to 256 |
| **Dynamic Frame Sampling**: MLP → keep/drop → Gumbel-softmax mask, L_mask = (t − mean mask)², mask starts at 1 | hard Gumbel (straight-through, τ = 1), t = 0.7, β = 1; starts at ~88 % kept so the gate has a gradient; argmax at test time |
| **Transformer** temporal aggregator, mean pool, MLP classifier, NLL | 2 pre-LN layers, d = 256, 4 heads, learned frame embedding, mean over kept frames → 256-d embedding |

The paper gives no layer widths, k, Transformer size, DFS settings or training recipe, and no code. Those values are ours, as listed above; Beyond Gait faced the same gaps. Ablations: `--hdnet-no-flow`, `--hdnet-no-dfs` (the paper's Table 3 rows), `--hdnet-points 64`. Each epoch logs `keep` (the share of frames DFS kept) and `mask_loss`. The model has 2.0M parameters (PointMLP: 13.2M).

```bash
PYTHONPATH=code python3 -m train.train_id --dataset mmfi --splits mmfi_unseen_f0 ... \
    --backbone hdnet --triplet-weight 1 --sampler pk --out runs/hdnet_s0/mmfi_unseen
```

## P4Transformer: point-cloud video backbone baseline (`--backbone p4t`)

PointMLP treats a 32-frame clip as one static cloud. P4Transformer (Fan et al., CVPR 2021) is the standard point-cloud *video* backbone: point 4D convolution over short space-time tubes, then a Transformer over all space-time tokens. Experiment E3.1. [`models/p4transformer.py`](../models/p4transformer.py) is a pure-PyTorch port of the official code (`references/P4Transformer`, MIT), which needs CUDA pointnet2 ops. It keeps B1's objective, so only the backbone changes.

| Part (official `msr.py`, `point_4d_convolution.py`) | Here |
|---|---|
| P4DConv tube embedding: replicate padding [1, 0], kernel 3, stride 2; FPS anchors on the centre frame; ball query per window frame; [Δxyz, Δt] → 1×1 conv; max over neighbours and window | same. Ball query follows `ball_query_gpu.cu` exactly: hits in index order, the first hit repeated, no hit → index 0 (unit-tested) |
| 4D position embedding Conv1d(4 → dim) on [x, y, z, t], t = 1 … T′, added | same |
| 5 pre-norm blocks, dim 1024, 8 heads × 128, MLP 2048, attention output Linear → GELU, dropout 0; max over tokens; LN-Linear-GELU-Linear head | same (44.2M parameters) |
| 24 frames × 2048 points, 64 anchors per frame, radius 0.7 (≈ 0.21 m) | our 32 × 64: 16 anchors per frame, 16 × 16 = 256 tokens; radius 0.3 m (sparser radar frames) |
| xyz only (`in_planes = 0`) | same by default; `--p4-in-planes 2` adds Doppler and intensity via `conv_f` |
| SGD 0.01, 10 warmup epochs, steps at 20 and 30, 50 epochs; per-axis scale 0.9–1.1 | B1's SGD 0.01 cosine, 60 epochs, plus `--warmup 10`; no scaling, since it would remove stature |

Its 1024-d max-pooled output is the identity embedding, the same width as PointMLP's. The tokens and anchor positions are exposed, so `--queries` puts our query head on a temporal backbone. That combination is a candidate for E4.2 (temporal modelling). `--p4-dim 512` gives 11.1M parameters, as a capacity control against PointMLP's 13.2M.

```bash
PYTHONPATH=code python3 -m train.train_id --dataset mmfi --splits mmfi_unseen_f0 ... \
    --backbone p4t --triplet-weight 1 --sampler pk --warmup 10 --out runs/p4t_s0/mmfi_unseen
```

## LidarGait++: size-aware point-based gait ID (`--backbone lidargait`)

LidarGait++ (Shen et al., CVPR 2025) is the strongest point-based LiDAR gait-ID model: Set Abstraction layers, pyramid point pooling over height bins, and *size awareness*, i.e. metric height kept alongside a scale-normalised shape. Experiment E3.3. [`models/lidargait.py`](../models/lidargait.py) ports the official OpenGait code (`references/OpenGait`: `lidargaitv2.py`, `lidargaitv2_utils.py`, `PointCloudsTransform`, `configs/lidargaitv2/lidargaitv2_sustech1k.yaml`).

| Part (OpenGait) | Here |
|---|---|
| each cloud: xyz → unit sphere, plus a 4th channel h = z − min z (metric height) | same |
| 4 SA layers: FPS → kNN 32, [Δxyz, Δh] / radius (0.1, 0.2, 0.4), MLPs (2C,2C,4C) … (16C,16C,256), C = 16; SA4 groups all points with absolute [xyz, h] | same |
| PPP_HAP: points binned by h over [0, 2] m into 1 + 2 + 4 + 8 + 16 = 31 parts, max + mean | same (unit-tested) |
| max over frames, SeparateFCs 31 × 256 → 256 (embedding), SeparateBNNecks with cosine logits | same; the embedding is the 7936-d flattened output, retrieved by cosine (OpenGait: Euclidean) |
| loss: part-wise triplet (all pairs, m = 0.2) + 0.1 × part-wise CE (scale 31, smoothing 0.1); SGD 0.1, wd 5e-4 | `--lg-own-loss --ce-weight 0 --lr 0.1 --wd 5e-4`. The default is B1's objective, so only the backbone changes, as for the other backbones |
| 10 frames × 1024 LiDAR points per frame; FPS 512 / 256 / 128 | radar frames hold ~20–30 real points (64 slots), so one cloud = 4 frames (8 segments × 256 points), FPS 128 / 64 / 32 (the paper's ratios). `--lg-segments 32` is the literal per-frame variant (64 points; FPS 32 / 16 / 8; kNN 16) |

The model has 2.4M parameters. Size awareness is checked by a unit test: the same shape scaled by 1.3 gives a different embedding, while the unit-sphere xyz stays identical.

```bash
PYTHONPATH=code python3 -m train.train_id --dataset mmfi --splits mmfi_unseen_f0 ... \
    --backbone lidargait --triplet-weight 1 --sampler pk --out runs/lidargait_s0/mmfi_unseen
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
