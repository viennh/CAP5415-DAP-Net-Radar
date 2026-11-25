# Research Proposal: Doppler-Aware Radar Activity-Biometrics

**Working title:** Beyond Actions: Disentangled Doppler-Aware Representation Learning for Radar Activity-Biometrics  
**Date:** October 8, 2026  
**Status:** Initial research proposal

## 1. Research Objective

Develop a radar-based biometric identification system that recognizes people from **how they perform activities**, not merely which activity they perform. Adapt Doppler-aware radar representations from **DAP-Net (ECCV 2026)** and activity-biometrics concepts from **ABNet (CVPR 2024)** and **DisenQ (ICCV 2025)**. The central hypothesis is that separating activity category, person-specific movement style, and radar-domain nuisance factors can improve cross-activity identity matching.

## 2. Related Work

- **DAP-Net: Doppler-aware Point Network for Heterogeneous mmWave Action Recognition (ECCV 2026).** Radar point-cloud action recognition using Doppler-guided Geometry Reparameterization (DGR), Motion-aware Feature Recalibration (MFR), and PointMLP. Repository: https://github.com/jolin830/DAP-Net. Its published results concern action recognition, not biometric identification.
- **Activity-Biometrics / ABNet (CVPR 2024).** Person identification from daily RGB-video activities using activity-aware learning, silhouette-based knowledge distillation, and biometric distortion to reduce appearance dependence.
- **DisenQ: Disentangling Q-Former for Activity-Biometrics (ICCV 2025).** Learns biometric, motion, and non-biometric representations using specialized queries and language supervision; combines biometric and motion similarity adaptively. Its RGB language supervision cannot be assumed to transfer directly to radar.

## 3. Dataset and Feasibility

The **UniMM-HAR** benchmark in the DAP-Net paper integrates three sources:

| Source | Subjects | Actions | Processed sequences | Radar frequency |
|---|---:|---:|---:|---|
| RadHAR | 2 | 5 | 15,715 | 76–81 GHz |
| mRI | 20 | 12 | 8,332 | 76–81 GHz |
| MM-Fi | 40 | 27 | 16,447 | 60–64 GHz |
| **Total** | **62** | **33 unique** | **40,494** | Mixed |

Standardized sequence tensor: **32 frames × 64 points × 5 features**; each radar point contains `(x, y, z, Doppler velocity, intensity)`.

**Critical feasibility checks before training:**

1. Confirm subject IDs and whether they are globally unique across source datasets.
2. Count independent recordings per subject and activity; generate a subject × activity matrix.
3. Check available sessions, viewpoints, environments, and recording identifiers.
4. Determine whether cross-activity gallery/probe splits are possible for each subject.
5. Check how overlapping windows were created; split by original recording **before** windowing to prevent leakage.
6. Control for source-specific hardware, activity, and identity correlations; pooled UniMM-HAR scores may be confounded.

**Initial dataset recommendation:** Start with **MM-Fi** (40 subjects, 27 activities), subject to inspection of raw labels and independent recordings. Use mRI as a secondary experiment; RadHAR's two subjects make it unsuitable as a standalone substantive biometric benchmark.

**Additional dataset: mm-ADL** (Zenodo 10.5281/zenodo.22405011, CC BY 4.0; not part of UniMM-HAR). It was recorded for person identification across daily activities (*Beyond Gait*, arXiv 2609.08818).

| Source | Subjects | Activities | Runs | Radar | Doppler step | Sessions |
|---|---:|---|---:|---|---|---|
| mm-ADL | 11 | 10 posture/transition classes (walk, sit, lie, fall protocols), ~50–70 episodes per subject × class | 55 | IWR6843ISK-ODS, ~21 Hz | ≈ 0.07 m/s | 4 campaigns; sub-01–03 on two days |

Role: a secondary benchmark for same-activity identification (separate runs), a **pilot cross-day test** (sub-01–03, Jan 11 → Jan 18), a fine-Doppler test bed for D²R, and direct comparison with the *Beyond Gait* baselines. Limits: 11 identities, posture-only activities, and a campaign confound (the October campaign, all five women, has about 2.5× fewer points per frame), so results are reported within campaign. Audit: `docs/audit/mmADL_audit.md`.

## 4. Problem Formulation

For radar sequence $X \in \mathbb{R}^{32\times64\times5}$, learn an embedding $z_{id}=f_\theta(X)$ such that embeddings from the same identity remain similar across activities and recordings:

$$
\operatorname{sim}(z_{A,\mathrm{walk}},z_{A,\mathrm{squat}}) > \operatorname{sim}(z_{A,\mathrm{walk}},z_{B,\mathrm{walk}}).
$$

Distinguish **closed-set identification** (known identities with held-out recordings) from **unseen-identity biometric evaluation** (disjoint training identities; enrollment and probe samples from new people). Also distinguish cross-activity probes from completely unseen activity classes.

## 5. Proposed Model: DAP-BioNet

```text
mmWave radar sequence [32, 64, 5]
    ↓
DAP-Net D²R: Doppler-guided Geometry Reparameterization (DGR)
            + Motion-aware Feature Recalibration (MFR)
    ↓
PointMLP spatiotemporal radar backbone
    ↓
Radar feature representation
    ├── Identity queries / identity embedding ── ID classification + metric loss
    ├── Motion queries / activity embedding ─── Activity classification
    └── Optional domain/nuisance branch ─────── Sensor/session invariance
    ↓
Identity embedding + optional adaptive biometric-motion similarity
    ↓
Gallery/probe biometric matching
```

The main modeling challenge is separating **what activity is performed** from **how an individual performs it**, without suppressing identity-discriminative motion patterns. The optional nuisance branch should model radar-specific factors such as sensor viewpoint, range, recording session, and environment rather than RGB clothing appearance.

## 6. Training Objectives

Start with:

$$
\mathcal{L}=\lambda_1\mathcal{L}_{ID}+\lambda_2\mathcal{L}_{triplet}+\lambda_3\mathcal{L}_{activity}.
$$

- $\mathcal{L}_{ID}$: identity cross-entropy for known training identities.
- $\mathcal{L}_{triplet}=\max(0,d(z_a,z_p)-d(z_a,z_n)+m)$; prefer cross-activity positive pairs where supported.
- $\mathcal{L}_{activity}$: activity cross-entropy on the motion branch.

Potential follow-up objectives: supervised contrastive loss, cross-activity consistency, and domain-adversarial regularization. Avoid imposing complete identity-motion independence because motion may contain useful biometric cues.

## 7. Experimental Plan

| Stage | Model / experiment | Main question |
|---|---|---|
| B0 | PointMLP + identity classification | Is radar identity information learnable? |
| B1 | PointMLP + identity metric learning | Do embeddings support retrieval and verification? |
| B2 | DAP-Net D²R + identity objective | Does Doppler-aware processing improve biometrics? |
| B3 | D²R + activity multitask branch (ABNet-inspired) | Does activity supervision help? |
| B4 | D²R + identity/motion query disentanglement (DisenQ-inspired) | Does disentanglement improve cross-activity matching? |
| B5 | B4 + adaptive similarity fusion | Is activity-dependent motion weighting beneficial? |
| B6 | Optional nuisance/domain branch | Does robustness improve across sensors/sessions? |

Use matched backbone capacities, training budgets, and evaluation splits for fair comparisons.

### Evaluation protocols

| Protocol | Gallery vs probe | Purpose |
|---|---|---|
| P1: Same activity | Different recordings, same person/activity | Basic identity discrimination |
| P2: Cross activity | Same person, different activities | Activity-robust matching |
| P3: Held-out activity | Enrollment from known activities; probe from an excluded activity | Generalization to unseen activities |
| P4: Cross session | Enrollment and probe from different sessions | Temporal/session robustness, if available |
| P5: Cross viewpoint | Different sensor viewpoints | Viewpoint robustness, if available |
| P6: Unseen identity | Subject-disjoint representation training; new identities enrolled at evaluation | Transferable biometric embeddings |

All gallery/probe sets must contain multiple identities, with no overlapping raw recording segments. Do not claim session/viewpoint generalization unless metadata supports it.

### Metrics

- **Identification:** Rank-1, Rank-5, mean Average Precision (mAP).
- **Verification:** Equal Error Rate (EER), True Accept Rate at fixed False Accept Rate (TAR@FAR).
- Report per-activity and cross-activity breakdowns, with confidence intervals where feasible.

## 8. Main Risks and Mitigations

- **Action/identity confounding:** Verify subject-activity coverage and report cross-activity protocols.
- **Source/hardware confounding:** Start with one source; stratify pooled experiments by source.
- **Overlapping-window leakage:** Split original recordings before constructing windows.
- **Small identity population:** Treat early closed-set results as feasibility evidence; evaluate unseen identities separately.
- **Unrealistic disentanglement:** Preserve identity-specific movement style; evaluate feature leakage empirically.
- **Text supervision mismatch:** Do not assume RGB-generated biometric descriptions exist for radar; start without language supervision.

## 9. Milestones

1. **Dataset audit:** Download and inspect UniMM-HAR/MM-Fi labels, raw recordings, subject/activity coverage, and session metadata.
2. **Benchmark protocol:** Build reproducible, leakage-safe gallery/probe splits.
3. **Identity baselines:** Train PointMLP identity classification and embedding models.
4. **Doppler-aware baseline:** Adapt DAP-Net D²R to identity retrieval.
5. **Disentangled model:** Add identity/motion query branches and adaptive fusion.
6. **Evaluation:** Cross-activity and unseen-identity experiments; ablations and failure analysis.
7. **Publication preparation:** Frame contributions around identity-specific radar motion representations and rigorous biometric evaluation, not simply replacing an action classifier.

## 10. Immediate Next Step

**Audit the MM-Fi subset first.** Produce a subject-by-activity count matrix and identify independent recordings suitable for enrollment/probe splits. This determines whether the existing dataset supports the proposed biometric experiments before substantial model development.

## 11. Questions for Prof. Rawat

1. Are consistent per-subject IDs and raw recording/session boundaries available in the released UniMM-HAR data?
2. Which activities are shared across most MM-Fi subjects, and are multiple independent trials available?
3. Should the primary target be closed-set identification, unseen-identity verification, or both?
4. Are cross-session/viewpoint measurements available for robustness testing?
5. Would a DAP-Net baseline plus identity-motion disentanglement be the preferred initial research scope?
