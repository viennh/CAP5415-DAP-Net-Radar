"""Identity training on benchmark splits.

    B0 = PointMLP + identity cross-entropy:
    PYTHONPATH=code python3 -m train.train_id --dataset mmfi \
        --splits mmfi_unseen_f0 mmfi_unseen_f1 mmfi_unseen_f2 mmfi_unseen_f3 mmfi_unseen_f4 \
        --out runs/b0_pointmlp
    B1 = B0 + batch-hard triplet with cross-activity positives on P x K batches:
        ... --triplet-weight 1 --sampler pk --out runs/b1_pointmlp_triplet
    B2 = B1 + DAP-Net D2R front end (Doppler-guided densification + FiLM recalibration):
        ... --triplet-weight 1 --sampler pk --d2r --out runs/b2_d2r
    B3 = B2 + activity classification on the shared feature (ABNet-inspired multitask):
        ... --triplet-weight 1 --sampler pk --d2r --activity-weight 0.01 --out runs/b3_activity
        Test also scores ABNet's activity prior: [identity emb ; activity feature].
    B4 = B2 + DisenQ-style identity/motion query sets on the radar tokens (activity loss on the
         motion branch; retrieval on the identity branch):
        ... --triplet-weight 1 --sampler pk --d2r --queries --activity-weight 0.01 --out runs/b4_queries
        Test also scores [identity ; motion] with fixed equal weights (adaptive fusion = B5).
        --nuisance-weight / --orth-weight add DisenQ's third (nuisance) set: room CE + L_orth (B6).
    B5 = B4 + DisenQ adaptive similarity fusion (MLP on [cos_id, cos_mot] -> alpha), trained on
         batch pairs with detached features (identity/motion features unchanged from B4):
        ... --triplet-weight 1 --sampler pk --d2r --queries --activity-weight 0.01 --fusion --out runs/b5_fusion
        Test adds a "fused" scope and the mean alpha_id on same- vs cross-activity pairs.
    HDNet backbone (radar gait-ID baseline, E3.2): B1's objective with HDNet instead of PointMLP:
        ... --backbone hdnet --triplet-weight 1 --sampler pk --out runs/hdnet
    P4Transformer backbone (point-cloud video baseline, E3.1), alone or under the query head:
        ... --backbone p4t --triplet-weight 1 --sampler pk --out runs/p4t
        ... --backbone p4t --queries --activity-weight 1 --out runs/p4t_queries
    LidarGait++ backbone (point-based, size-aware gait ID, E3.3), B1 objective or its own:
        ... --backbone lidargait --triplet-weight 1 --sampler pk --out runs/lidargait
        ... --backbone lidargait --lg-own-loss --ce-weight 0 --sampler pk --lr 0.1 --wd 5e-4
    B3 on the query-head base (shared vs separate on one architecture): activity CE on the
    identity query set instead of the motion set; the motion set is then unsupervised:
        ... --queries --activity-weight 1 --activity-on identity --out runs/b0q_shared_act_w1
        Test also scores the activity prior [L2(f_id) ; L2(activity feature)] as with B3.

ICCV 2027 plan (docs/iccv2027/experiments-iccv2027.md):
    E5.1  --eval-seed S fixes the RNG of every validation / test embedding pass (D2R draws its points
          at random at test time); --eval-draws N also scores the mean of N draws (scope
          "mean_draws"). train.reembed applies both to saved checkpoints without training.
    E4.3  --point-aug redraw | dup | drop (+ --point-aug-p): point-level training augmentations
          that isolate the part of D2R that helps (benchmark.dataset.point_augment). --tta KIND with
          --eval-draws N: the same re-draws at test time, mean of N passes (D2R's mean of draws for any
          model; train.reembed --tta match applies it to saved checkpoints).
    E4.1  --inv orth | grl --inv-weight w: identity invariance on the query head, either
          orthogonality between f_id and f_mot, or an adversarial activity head on f_id behind a
          gradient-reversal layer (--inv-lambda).
    E4.4  --backbone lidargait --queries: the query head on LidarGait++'s height-binned part tokens
          (optionally with --lg-own-loss on its part embeddings); scope "backbone" scores
          LidarGait++'s own embedding from the same run.

Per split (runs/<name>/<split>/): config.json, log.csv, best.pt, embeddings.npz
(sample_id, emb for gallery+probe), results.json (every gallery rule, all
envs and within env). Across splits: summary.json and summary.md (mean +/- std).

Model selection uses the split's validation identities (cross-activity mAP,
gallery = probe = val clips); test identities are never used for selection.
Splits without a val set (closed-set) keep the last epoch.
"""

import argparse
import json
import os
import random
import time
from contextlib import contextmanager

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader

from benchmark import evaluate as bench_eval
from benchmark.dataset import POINT_AUGS, PKSampler, RadarClips
from models.d2r import D2RPointMLP
from models.disenq import QueryDisentangler, orthogonality
from models.fusion import SimilarityFusion
from models.hdnet import HDNet
from models.lidargait import LidarGaitPP
from models.p4transformer import P4Transformer
from models.heads import ActivityHead
from models.pointmlp import PointMLP
from train.losses import batch_hard_triplet


def pick_device(name):
    if name != "auto":
        return torch.device(name)
    if torch.cuda.is_available():
        return torch.device("cuda")
    if torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def to_inputs(batch, in_ch, time_feature, device):
    """[B, T, P, 5] clip -> xyz [B, T*P, 3], feats [B, T*P, C] (DAP-Net flattens time)."""
    x = batch["points"].to(device, non_blocking=True)
    B, T, P, _ = x.shape
    feats = x[..., :in_ch]
    if time_feature:
        t = torch.linspace(0, 1, T, device=device).view(1, T, 1, 1).expand(B, T, P, 1)
        feats = torch.cat([feats, t], dim=-1)
    return x[..., :3].reshape(B, T * P, 3), feats.reshape(B, T * P, -1)


def forward(model, batch, args, device):
    """D2R and HDNet models take the clip [B, T, P, 5]; plain PointMLP takes flattened xyz/feats."""
    if args.d2r or getattr(args, "backbone", "pointmlp") in ("hdnet", "p4t", "lidargait"):
        return model(batch["points"].to(device, non_blocking=True))
    return model(*to_inputs(batch, args.in_ch, args.time_feature, device))


def shared_act_head(model, args):
    """The activity head on the identity / shared embedding (B3), or None. Without --queries it is
    model.act_head (B3 checkpoints); with --queries --activity-on identity it is model.shared_act_head,
    because QueryDisentangler.act_head is the motion-branch head."""
    if args.queries:
        return getattr(model, "shared_act_head", None)
    return getattr(model, "act_head", None)


@contextmanager
def seeded(seed, device):
    """E5.1: run a block with a fixed torch RNG and restore the outer RNG afterwards, so a seeded
    evaluation pass does not change the training randomness that follows it. seed < 0: unseeded."""
    if seed is None or seed < 0:
        yield
        return
    devs = [device] if device.type == "cuda" else []
    with torch.random.fork_rng(devices=devs):
        torch.manual_seed(seed)
        yield


def has_test_randomness(args):
    """D2R draws points at random in eval mode (PointMLP / LidarGait++ FPS start at index 0); --tta
    adds random point re-draws to the test clips of any model (E4.3)."""
    return bool(getattr(args, "d2r", False)) or getattr(args, "tta", "none") != "none"


@torch.no_grad()
def embed(model, ds, args, device, extras=False, seed=None, draws=1):
    """-> {sample_id: identity emb}. With extras, -> {scope: {sample_id: vector}} where
    scope "emb" is the identity embedding plus, when the model has them,
    "activity_prior" (B3, ABNet: [L2(emb) ; L2(activity feature)]),
    "id_motion" (B4: [L2(f_id) ; L2(f_mot)], equal-weight identity + motion) and
    "backbone" (E4.4: the wrapped backbone's own embedding).
    seed: fixed RNG for the pass (E5.1). draws > 1: the mean of `draws` L2-normalised passes with
    seeds seed, seed + 1, ... (E5.1 "mean of N draws")."""
    if draws > 1:
        base = 0 if seed is None or seed < 0 else seed
        runs = []
        for i in range(draws):
            if getattr(ds, "tta", "none") != "none":
                ds.tta_seed = base + i   # E4.3: a different test-time re-draw per pass
            runs.append(embed(model, ds, args, device, extras=True, seed=base + i))
        out = {}
        for k in runs[0]:
            out[k] = {sid: np.mean([F.normalize(torch.from_numpy(r[k][sid]), dim=0).numpy() for r in runs], 0)
                      for sid in runs[0][k]}
        return out if extras else out["emb"]
    with seeded(seed, device):
        return _embed_once(model, ds, args, device, extras)


def _embed_once(model, ds, args, device, extras):
    model.eval()
    loader = DataLoader(ds, batch_size=args.eval_batch, shuffle=False, num_workers=args.workers)
    ids, out = [], {}
    for b in loader:
        r = forward(model, b, args, device)
        e = r["emb"]
        vecs = {"emb": e}
        head = shared_act_head(model, args)
        if extras and head is not None:
            vecs["activity_prior"] = torch.cat([F.normalize(e, dim=1), F.normalize(head(e)[0], dim=1)], 1)
        if extras and "f_mot" in r:
            vecs["id_motion"] = torch.cat([F.normalize(e, dim=1), F.normalize(r["f_mot"], dim=1)], 1)
        if extras and "emb_backbone" in r:
            vecs["backbone"] = r["emb_backbone"]
        for k, v in vecs.items():
            out.setdefault(k, []).append(v.float().cpu().numpy())
        ids += list(b["sample_id"])
    out = {k: dict(zip(ids, np.concatenate(v))) for k, v in out.items()}
    return out if extras else out["emb"]


def wrapped_backbone(model):
    """The backbone under a query head (QueryDisentangler.backbone), else the model itself."""
    return model.backbone if hasattr(model, "queries") else model


def build_model(args, n_ids, n_actions, n_envs, device):
    """The model for these args (B0-B6), shared by training and train.probe_activity."""
    if getattr(args, "backbone", "pointmlp") == "hdnet":
        model = HDNet(n_ids, in_ch=args.hdnet_in_ch, points=args.hdnet_points, k=args.hdnet_k,
                      flow=not args.hdnet_no_flow, dfs=not args.hdnet_no_dfs, keep_target=args.hdnet_keep,
                      mask_weight=args.hdnet_mask_weight).to(device)
    elif getattr(args, "backbone", "pointmlp") == "lidargait":
        model = LidarGaitPP(n_ids, C=args.lg_channels, segments=args.lg_segments).to(device)
    elif getattr(args, "backbone", "pointmlp") == "p4t":
        model = P4Transformer(n_ids, in_planes=args.p4_in_planes, radius=args.p4_radius, nsamples=args.p4_nsamples,
                              spatial_stride=args.p4_spatial_stride, dim=args.p4_dim, depth=args.p4_depth,
                              heads=args.p4_heads, dim_head=args.p4_dim // args.p4_heads,
                              mlp_dim=2 * args.p4_dim).to(device)
    elif args.d2r:
        model = D2RPointMLP(in_ch=args.in_ch, num_classes=n_ids, points=args.d2r_points,
                            fast_scale=args.fast_scale, quantile=args.quantile, first_anchors=args.anchors,
                            fill=args.d2r_fill, gate=args.d2r_gate, film=not getattr(args, "d2r_no_film", False),
                            resample=not getattr(args, "d2r_no_resample", False)).to(device)
        if args.d2r_freeze_q:  # control: q stays at --quantile (no learned Doppler threshold)
            model.upsampler.logit_q.requires_grad_(False)
    else:
        model = PointMLP(in_ch=args.in_ch + int(args.time_feature), num_classes=n_ids,
                         first_anchors=args.anchors).to(device)
    motion_act = args.activity_weight > 0 and args.queries and args.activity_on == "motion"
    if args.queries:  # B4: identity / motion (/ nuisance) query sets on the backbone's tokens
        token_dim = getattr(model, "token_dim", None) or (
            getattr(model, "out_dim", 1024) if getattr(args, "backbone", "pointmlp") == "p4t" else 1024)
        model = QueryDisentangler(model, n_ids=n_ids, token_dim=token_dim,
                                  n_actions=n_actions if motion_act else 0,
                                  n_envs=n_envs, nuisance=args.nuisance_weight > 0 or args.orth_weight > 0,
                                  d=args.query_dim, n_queries=args.n_queries, layers=args.query_layers).to(device)
        if getattr(args, "inv", "none") == "grl":  # E4.1: adversarial activity head on f_id
            model.add_adversary(n_actions, lam=args.inv_lambda).to(device)
    if args.fusion:  # B5: tiny MLP on the model, trained only through its detached pair loss
        model.fusion = SimilarityFusion().to(device)
    elif args.activity_weight > 0 and not args.queries:  # B3: registered on the model, checkpointed with it
        emb_dim = model.backbone.out_dim if args.d2r else model.out_dim  # HDNet: model.out_dim
        model.act_head = ActivityHead(emb_dim, n_actions).to(device)
    if args.activity_weight > 0 and args.queries and args.activity_on == "identity":  # B3 on the query head
        model.shared_act_head = ActivityHead(model.out_dim, n_actions).to(device)
    return model


def run_split(split_name, args, manifest, device):
    with open(os.path.join(args.processed, "splits", f"{split_name}.json")) as f:
        split = json.load(f)
    out = os.path.join(args.out, split_name)
    os.makedirs(out, exist_ok=True)
    with open(os.path.join(out, "config.json"), "w") as f:
        json.dump(dict(vars(args), split=split_name), f, indent=2)

    train_ids = split["train"]
    if args.max_train:  # smoke tests: seeded random subset, not the first (subject-sorted) clips
        train_ids = list(np.random.default_rng(args.seed).choice(train_ids, min(args.max_train, len(train_ids)),
                                                                 replace=False))
    common = dict(processed=args.processed, dataset=args.dataset, mode=args.mode, norm=args.norm)
    train_ds = RadarClips(sample_ids=train_ids, augment=not args.no_augment, seed=args.seed,
                          point_aug=args.point_aug, point_aug_p=args.point_aug_p, **common)
    if args.sampler == "pk":
        # small identity pools (mm-ADL folds: 6-7 ids): cap P, raise K to keep ~batch clips per step
        P = min(args.P, len(train_ds.subjects))
        K = max(args.K, args.batch // P)
        sampler = PKSampler(train_ds.subject_idx, train_ds.action_idx, P=P, K=K, seed=args.seed)
        loader = DataLoader(train_ds, batch_sampler=sampler, num_workers=args.workers)
        print(f"[{split_name}] P x K sampler: P={P}, K={K}")
    else:
        loader = DataLoader(train_ds, batch_size=args.batch, shuffle=True, drop_last=True,
                            num_workers=args.workers)
    model = build_model(args, len(train_ds.subjects), len(train_ds.actions), len(train_ds.envs), device)
    fusion_params = set(map(id, model.fusion.parameters())) if args.fusion else set()
    opt = torch.optim.SGD([p for p in model.parameters() if id(p) not in fusion_params],
                          lr=args.lr, momentum=0.9, weight_decay=args.wd)
    # B5: the fusion MLP sees only detached features, so it gets its own fast optimiser
    fusion_opt = torch.optim.Adam(model.fusion.parameters(), lr=args.fusion_lr) if args.fusion else None
    warm = min(getattr(args, "warmup", 0), args.epochs - 1)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, args.epochs - warm, eta_min=args.lr / 100)
    if warm:  # linear warmup (P4Transformer's recipe: 10 epochs from 1e-5 x lr), then cosine
        sched = torch.optim.lr_scheduler.SequentialLR(
            opt, [torch.optim.lr_scheduler.LinearLR(opt, start_factor=1e-5, total_iters=warm), sched], [warm])

    val_ids = split.get("val") or []
    val_ds = RadarClips(sample_ids=val_ids, **common) if val_ids else None
    if val_ds is not None and len(val_ds.subjects) < 2:  # retrieval needs impostors
        print(f"[{split_name}] val set has {len(val_ds.subjects)} identity: selection disabled, using last epoch")
        val_ds = None
    val_split = dict(probe=val_ids, gallery=val_ids)
    best, log = -1.0, []
    print(f"[{split_name}] train {len(train_ds)} clips / {len(train_ds.subjects)} ids, val {len(val_ids)} clips, "
          f"probe {len(split['probe'])}, device {device}")
    for epoch in range(1, args.epochs + 1):
        model.train()
        t0, tot, tot_ce, tot_tri, correct, n, active, steps = time.time(), 0.0, 0.0, 0.0, 0, 0, 0.0, 0
        fast_frac, tot_act, act_correct, tot_nui, tot_orth = 0.0, 0.0, 0, 0.0, 0.0
        tot_inv, adv_correct = 0.0, 0
        tot_fus, alpha_id, keep, tot_mask = 0.0, 0.0, 0.0, 0.0
        for b in loader:
            y = b["id"].to(device)
            out_ = forward(model, b, args, device)
            fast_frac += out_.get("info", {}).get("fast_frac", 0.0)
            keep += out_.get("info", {}).get("keep", 0.0)
            ce = F.cross_entropy(out_["logits"], y, label_smoothing=args.smoothing)
            loss = args.ce_weight * ce
            if getattr(args, "lg_own_loss", False):  # LidarGait++'s part-wise triplet + 0.1 CE (OpenGait)
                own = wrapped_backbone(model).own_objective(out_, y)
                loss = loss + own
                tot_mask += own.item() * len(y)
            if "aux_loss" in out_:  # HDNet DFS retention loss (already weighted by beta)
                loss = loss + out_["aux_loss"]
                tot_mask += out_["aux_loss"].item() * len(y)
            if args.triplet_weight > 0:
                tri, st = batch_hard_triplet(out_["emb"], y, b["action"].to(device), margin=args.margin,
                                             positives=args.positives)
                loss = loss + args.triplet_weight * tri
                tot_tri += tri.item() * len(y)
                active += st["active"]
            if args.activity_weight > 0:
                a = b["action"].to(device)
                a_logits = out_["act_logits"] if "act_logits" in out_ else shared_act_head(model, args)(out_["emb"])[1]
                act = F.cross_entropy(a_logits, a, label_smoothing=args.smoothing)
                loss = loss + args.activity_weight * act
                tot_act += act.item() * len(y)
                act_correct += (a_logits.argmax(1) == a).sum().item()
            if args.nuisance_weight > 0 and "env_logits" in out_:  # B6: nuisance set predicts room/campaign
                nui = F.cross_entropy(out_["env_logits"], b["env"].to(device))
                loss = loss + args.nuisance_weight * nui
                tot_nui += nui.item() * len(y)
            if args.fusion:  # detached: the fusion loss never changes the identity / motion features
                fus, alpha = model.fusion.pair_loss(out_["emb"].detach(), out_["f_mot"].detach(), y)
                loss = loss + fus
                tot_fus += fus.item() * len(y)
                alpha_id += alpha[0].item()
            if args.orth_weight > 0 and "f_nui" in out_:  # DisenQ L_orth: identity orthogonal to nuisance
                orth = orthogonality(out_["emb"], out_["f_nui"])
                loss = loss + args.orth_weight * orth
                tot_orth += orth.item() * len(y)
            if args.inv == "orth":  # E4.1: f_id orthogonal to f_mot (batch-centred, DisenQ's L_orth)
                inv = orthogonality(out_["emb"], out_["f_mot"])
                loss = loss + args.inv_weight * inv
                tot_inv += inv.item() * len(y)
            elif args.inv == "grl":  # E4.1: activity CE through gradient reversal on f_id
                a = b["action"].to(device)
                inv = F.cross_entropy(out_["adv_logits"], a)
                loss = loss + args.inv_weight * inv
                tot_inv += inv.item() * len(y)
                adv_correct += (out_["adv_logits"].argmax(1) == a).sum().item()
            opt.zero_grad(set_to_none=True)
            if fusion_opt is not None:
                fusion_opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
            if fusion_opt is not None:
                fusion_opt.step()
            tot += loss.item() * len(y)
            tot_ce += ce.item() * len(y)
            correct += (out_["logits"].argmax(1) == y).sum().item()
            n += len(y)
            steps += 1
        sched.step()
        row = dict(epoch=epoch, loss=tot / n, ce=tot_ce / n, train_acc=correct / n,
                   lr=opt.param_groups[0]["lr"], sec=round(time.time() - t0, 1))
        if args.triplet_weight > 0:
            row.update(triplet=tot_tri / n, tri_active=active / max(steps, 1))
        if args.activity_weight > 0:
            row.update(act_ce=tot_act / n, act_acc=act_correct / n)
        if args.nuisance_weight > 0:
            row.update(nui_ce=tot_nui / n)
        if args.fusion:
            row.update(fusion=tot_fus / n, alpha_id=alpha_id / max(steps, 1))
        if args.orth_weight > 0:
            row.update(orth=tot_orth / n)
        if args.inv == "orth":
            row.update(inv_orth=tot_inv / n)
        elif args.inv == "grl":  # adv_acc near chance (1 / n_actions) = activity hidden from f_id
            row.update(inv_adv_ce=tot_inv / n, adv_acc=adv_correct / n)
        if getattr(args, "lg_own_loss", False):
            row.update(own_loss=tot_mask / n)
        if getattr(args, "backbone", "pointmlp") == "hdnet" and not args.hdnet_no_dfs:  # DFS: share of frames kept
            row.update(keep=keep / max(steps, 1), mask_loss=tot_mask / n)
        if args.d2r:  # learned Doppler quantile and share of points marked fast
            row.update(q=model.upsampler.quantile().item(), fast_frac=fast_frac / max(steps, 1))
        last = epoch == args.epochs
        if val_ds is not None and (epoch % args.eval_every == 0 or last):
            res = bench_eval.evaluate(manifest, val_split, embed(model, val_ds, args, device,
                                                                 seed=getattr(args, "eval_seed", -1)),
                                      rules=["cross_activity"])["cross_activity"]
            row.update(val_mAP=res["mAP"], val_rank1=res["rank1"])
            if res["mAP"] > best:
                best = res["mAP"]
                torch.save(model.state_dict(), os.path.join(out, "best.pt"))
        log.append(row)
        print("  " + " ".join(f"{k}={v:.4f}" if isinstance(v, float) else f"{k}={v}" for k, v in row.items()))
    pd.DataFrame(log).to_csv(os.path.join(out, "log.csv"), index=False)
    if val_ds is None:
        torch.save(model.state_dict(), os.path.join(out, "best.pt"))
    model.load_state_dict(torch.load(os.path.join(out, "best.pt"), map_location=device))

    results = evaluate_test(model, args, split, manifest, device, common, out)
    results = dict(split=split_name, best_val_mAP=best, **results)
    with open(os.path.join(out, "results.json"), "w") as f:
        json.dump(results, f, indent=2)
    return results


def evaluate_test(model, args, split, manifest, device, common, out=None, seed=None, draws=None):
    """Embed the split's test clips (probe + gallery) and score every scope. Shared by run_split and
    train.reembed (E5.1). seed / draws default to --eval-seed / --eval-draws."""
    seed = getattr(args, "eval_seed", -1) if seed is None else seed
    draws = getattr(args, "eval_draws", 1) if draws is None else draws
    test_ids = sorted(set(split["probe"]) | set(split["gallery"]))
    test_ds = RadarClips(sample_ids=test_ids, **common)
    scopes = embed(model, test_ds, args, device, extras=True, seed=seed)
    emb = scopes.pop("emb")
    if out is not None:
        np.savez(os.path.join(out, "embeddings.npz"), sample_id=np.array(list(emb)),
                 emb=np.stack(list(emb.values())))
    results = dict(eval_seed=seed,
                   all=bench_eval.evaluate(manifest, split, emb, per_action=True),
                   within_env=bench_eval.evaluate(manifest, split, emb, within_env=True))
    for scope, vecs in scopes.items():  # activity_prior (B3), id_motion (B4), backbone (E4.4)
        results[scope] = bench_eval.evaluate(manifest, split, vecs)
    if draws > 1 and has_test_randomness(args):  # E5.1: mean of N seeded draws
        tta = getattr(args, "tta", "none")         # E4.3: the single-draw scopes above stay clean
        draw_ds = test_ds if tta == "none" else RadarClips(sample_ids=test_ids, tta=tta, tta_p=args.tta_p, **common)
        mean = embed(model, draw_ds, args, device, seed=seed, draws=draws)
        results["mean_draws"] = bench_eval.evaluate(manifest, split, mean)
        results["mean_draws_n"] = draws
    if args.fusion:  # B5: learned similarity on the [L2(f_id) ; L2(f_mot)] vectors
        d = model.out_dim
        model.fusion.eval()
        results["fused"] = bench_eval.evaluate(manifest, split, scopes["id_motion"],
                                               sim_fn=lambda P, G: model.fusion.similarity(P, G, d))
        results["fusion_alpha_id"] = fusion_alpha(model.fusion, manifest, split, scopes["id_motion"], d)
    return results


@torch.no_grad()
def fusion_alpha(fusion, manifest, split, vecs, d):
    """Mean alpha_id over admissible probe-gallery pairs, split by same vs cross activity:
    does the fused matcher lean on identity more when the activities differ?"""
    m = manifest.set_index("sample_id", drop=False)
    probe, gallery = m.loc[split["probe"]], m.loc[split["gallery"]]
    P = torch.tensor(np.stack([vecs[i] for i in probe.sample_id]), dtype=torch.float32)
    G = torch.tensor(np.stack([vecs[i] for i in gallery.sample_id]), dtype=torch.float32)
    dev = next(fusion.parameters()).device
    G = G.to(dev)
    masks = {r: bench_eval.admissible(probe, gallery, r) for r in ("same_activity", "cross_activity")}
    sums, counts = {r: 0.0 for r in masks}, {r: 0 for r in masks}
    for i in range(0, len(P), 512):  # chunked: the MLP runs on every probe-gallery pair
        p = P[i:i + 512].to(dev)
        a = fusion(p[:, :d] @ G[:, :d].t(), p[:, d:] @ G[:, d:].t())[1][..., 0].cpu().numpy()
        for r, mk in masks.items():
            sums[r] += float(a[mk[i:i + 512]].sum())
            counts[r] += int(mk[i:i + 512].sum())
    return {r: sums[r] / counts[r] if counts[r] else float("nan") for r in masks}


def summarise(all_results, out, scopes=("all", "within_env", "activity_prior", "id_motion", "fused", "backbone",
                                        "mean_draws"), tag=""):
    """tag: filename prefix (train.reembed writes <tag>summary.md next to the training summary)."""
    rows = []
    for r in all_results:
        for scope in scopes:
            for rule, m in r.get(scope, {}).items():
                rows.append(dict(split=r["split"], scope=scope, rule=rule,
                                 **{k: m[k] for k in ("rank1", "rank5", "mAP", "EER", "TAR@FAR=0.01")},
                                 probes_scored=m.get("probes_scored", np.nan), probes_total=m.get("probes_total", np.nan)))
    df = pd.DataFrame(rows)
    metrics = ["rank1", "rank5", "mAP", "EER", "TAR@FAR=0.01"]
    agg = df.groupby(["scope", "rule"])[metrics].agg(["mean", "std"])
    agg.columns = [f"{a}_{b}" for a, b in agg.columns]
    agg = agg.join(df.groupby(["scope", "rule"])[["probes_scored", "probes_total"]].sum(min_count=1)).reset_index()
    df.to_csv(os.path.join(out, f"{tag}per_split.csv"), index=False)
    with open(os.path.join(out, f"{tag}summary.json"), "w") as f:
        json.dump(agg.to_dict(orient="records"), f, indent=2)
    lines = ["| scope | rule | Rank-1 | Rank-5 | mAP | EER | TAR@FAR=1% | probes scored |",
             "|---|---|---|---|---|---|---|---|"]
    for d in agg.to_dict(orient="records"):  # not itertuples: it renames 'TAR@FAR=0.01'
        def cell(k):
            mu, sd = d[k + "_mean"], d[k + "_std"]
            if np.isnan(mu):  # no probe had both a genuine match and an impostor
                return "n/a"
            return f"{100 * mu:.1f} ± {100 * (0 if np.isnan(sd) else sd):.1f}"
        scored = "?" if np.isnan(d["probes_total"]) else f"{int(d['probes_scored'])}/{int(d['probes_total'])}"
        lines.append(f"| {d['scope']} | {d['rule']} | {cell('rank1')} | {cell('rank5')} | {cell('mAP')} | "
                     f"{cell('EER')} | {cell('TAR@FAR=0.01')} | {scored} |")
    md = "\n".join(lines) + (f"\n\n{df.split.nunique()} split(s); values in %, mean ± std over splits. "
                             "n/a = no probe had both a genuine match and an impostor in its gallery "
                             "(e.g. within_env with one test identity per env).\n")
    with open(os.path.join(out, f"{tag}summary.md"), "w") as f:
        f.write(md)
    print(md)


def build_parser():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--dataset", choices=["mmfi", "mmadl"], required=True)
    ap.add_argument("--splits", nargs="+", required=True)
    ap.add_argument("--processed", default="Data/processed/dap_bionet")
    ap.add_argument("--out", default="runs/b0_pointmlp")
    ap.add_argument("--mode", choices=["resample", "pad"], default="resample",
                    help="resample: every slot a real frame (no padding/tempo cue); pad: DAP-Net style")
    ap.add_argument("--norm", choices=["biometric", "dapnet", "raw"], default="biometric")
    ap.add_argument("--in-ch", type=int, choices=[3, 5], default=5, help="3 = xyz only (DAP-Net), 5 = + Doppler, intensity")
    ap.add_argument("--time-feature", action="store_true", help="append normalised frame index as a feature")
    ap.add_argument("--anchors", type=int, default=512, help="stage-1 anchors (halved per stage)")
    ap.add_argument("--lg-segments", type=int, default=8,
                    help="LidarGait++: point clouds per clip (8 = 4-frame segments; 32 = per frame, as LiDAR)")
    ap.add_argument("--lg-channels", type=int, default=16, help="LidarGait++ C (paper: 16 SUSTech1K, 32 FreeGait)")
    ap.add_argument("--lg-own-loss", action="store_true",
                    help="LidarGait++: add its OpenGait loss (part-wise triplet m=0.2 + 0.1 part-wise CE)")
    ap.add_argument("--backbone", choices=["pointmlp", "hdnet", "p4t", "lidargait"], default="pointmlp",
                    help="hdnet: radar gait-ID baseline (models/hdnet.py); p4t: P4Transformer point-cloud video "
                         "baseline (models/p4transformer.py); lidargait: LidarGait++ (models/lidargait.py); "
                         "all replace PointMLP")
    ap.add_argument("--p4-in-planes", type=int, choices=[0, 2], default=0,
                    help="P4Transformer: 0 = xyz only (official), 2 = + Doppler, intensity via conv_f")
    ap.add_argument("--p4-radius", type=float, default=0.3, help="P4Transformer ball-query radius (m)")
    ap.add_argument("--p4-nsamples", type=int, default=32)
    ap.add_argument("--p4-spatial-stride", type=int, default=4, help="anchors per frame = points / stride")
    ap.add_argument("--p4-dim", type=int, default=1024, help="P4Transformer width (official 1024; mlp = 2x)")
    ap.add_argument("--p4-depth", type=int, default=5)
    ap.add_argument("--p4-heads", type=int, default=8)
    ap.add_argument("--hdnet-points", type=int, default=16, help="HDNet: FPS points per frame (paper: 16)")
    ap.add_argument("--hdnet-in-ch", type=int, choices=[4, 5], default=4, help="HDNet: 4 = (x, y, z, v) as the paper")
    ap.add_argument("--hdnet-k", type=int, default=8, help="HDNet: graph neighbours")
    ap.add_argument("--hdnet-keep", type=float, default=0.7, help="HDNet DFS: target share of frames kept (t)")
    ap.add_argument("--hdnet-mask-weight", type=float, default=1.0, help="HDNet DFS: beta of the mask loss")
    ap.add_argument("--hdnet-no-flow", action="store_true", help="HDNet ablation: no point-flow stream")
    ap.add_argument("--hdnet-no-dfs", action="store_true", help="HDNet ablation: keep every frame")
    ap.add_argument("--d2r", action="store_true", help="B2: DAP-Net D2R (DGR + MFR) before PointMLP")
    ap.add_argument("--queries", action="store_true", help="B4: DisenQ-style identity/motion query sets")
    ap.add_argument("--query-dim", type=int, default=256)
    ap.add_argument("--n-queries", type=int, default=8, help="queries per set")
    ap.add_argument("--query-layers", type=int, default=2)
    ap.add_argument("--fusion", action="store_true", help="B5: DisenQ adaptive identity/motion similarity fusion")
    ap.add_argument("--fusion-lr", type=float, default=1e-3, help="Adam learning rate of the fusion MLP")
    ap.add_argument("--nuisance-weight", type=float, default=0.0, help="B6: nuisance set predicts room/campaign")
    ap.add_argument("--orth-weight", type=float, default=0.0, help="B6: DisenQ L_orth between identity and nuisance")
    ap.add_argument("--activity-weight", type=float, default=0.0,
                    help="B3: weight of the activity cross-entropy on the shared feature (ABNet: 0.01)")
    ap.add_argument("--activity-on", choices=["motion", "identity"], default="motion",
                    help="with --queries: activity CE on the motion set (B4) or on the identity set (B3 on the "
                         "query head); ignored without --queries (always the shared feature)")
    ap.add_argument("--d2r-points", type=int, default=1024, help="points per frame after DGR (DAP-Net: 1024)")
    ap.add_argument("--d2r-fill", choices=["zeros", "sample"], default="zeros",
                    help="DGR output: zeros = DAP-Net (masked slots are zero rows); sample = live points only (B2 v2)")
    ap.add_argument("--d2r-gate", choices=["doppler", "shuffle"], default="doppler",
                    help="DGR gating score: doppler = |Doppler| (DAP-Net); shuffle = control, |Doppler| "
                         "permuted among each frame's points (same fast fraction, no motion guidance)")
    ap.add_argument("--d2r-freeze-q", action="store_true", help="control: keep the Doppler quantile q fixed")
    ap.add_argument("--d2r-no-film", action="store_true",
                    help="ablation: keep the re-drawn D2R slots, drop the fast-point FiLM branch")
    ap.add_argument("--d2r-no-resample", action="store_true",
                    help="ablation: feed the original frame points (as B0), keep FiLM from the fast points")
    ap.add_argument("--fast-scale", type=int, default=5, help="DGR fast-point duplication factor")
    ap.add_argument("--quantile", type=float, default=0.3, help="initial learnable Doppler quantile q")
    ap.add_argument("--epochs", type=int, default=60)
    ap.add_argument("--warmup", type=int, default=0, help="linear warmup epochs before the cosine schedule")
    ap.add_argument("--batch", type=int, default=64)
    ap.add_argument("--sampler", choices=["random", "pk"], default="random")
    ap.add_argument("--P", type=int, default=16)
    ap.add_argument("--K", type=int, default=4)
    ap.add_argument("--lr", type=float, default=0.01)
    ap.add_argument("--wd", type=float, default=1e-4)
    ap.add_argument("--smoothing", type=float, default=0.1)
    ap.add_argument("--ce-weight", type=float, default=1.0)
    ap.add_argument("--triplet-weight", type=float, default=0.0, help="> 0 enables the B1 triplet loss")
    ap.add_argument("--margin", type=float, default=0.3, help="triplet margin on L2-normalised embeddings")
    ap.add_argument("--positives", choices=["cross", "any"], default="cross",
                    help="cross: hardest positive from a different activity (falls back to any)")
    ap.add_argument("--no-augment", action="store_true")
    ap.add_argument("--eval-every", type=int, default=5)
    ap.add_argument("--eval-batch", type=int, default=128)
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--device", default="auto")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--max-train", type=int, default=0, help="smoke test: cap training clips")
    ap.add_argument("--eval-seed", type=int, default=0,
                    help="E5.1: fixed RNG for every validation / test embedding pass (D2R draws points at "
                         "random at test time); -1 = unseeded (behaviour before 2026-12)")
    ap.add_argument("--eval-draws", type=int, default=1,
                    help="E5.1: > 1 also scores the mean of N seeded draws (scope mean_draws; D2R only)")
    ap.add_argument("--point-aug", choices=POINT_AUGS, default="none",
                    help="E4.3: point-level training augmentation (redraw / dup / drop; see "
                         "benchmark.dataset.point_augment)")
    ap.add_argument("--point-aug-p", type=float, default=0.3,
                    help="E4.3: share of points duplicated (dup) or dropped (drop)")
    ap.add_argument("--tta", choices=POINT_AUGS, default="none",
                    help="E4.3: test-time point augmentation; with --eval-draws N > 1 scope mean_draws is the "
                         "mean of N augmented passes (the clean single pass stays in scope all). "
                         "The non-D2R counterpart of D2R's mean of draws")
    ap.add_argument("--tta-p", type=float, default=0.3, help="E4.3: --point-aug-p for --tta dup / drop")
    ap.add_argument("--inv", choices=["none", "orth", "grl"], default="none",
                    help="E4.1: identity invariance on the query head: orth = f_id decorrelated from f_mot over "
                         "the batch (DisenQ L_orth); "
                         "grl = adversarial activity head on f_id behind gradient reversal")
    ap.add_argument("--inv-weight", type=float, default=0.1, help="E4.1: weight of the invariance loss")
    ap.add_argument("--inv-lambda", type=float, default=1.0, help="E4.1: gradient-reversal scale (grl)")
    return ap


def main(argv=None):
    ap = build_parser()
    args = ap.parse_args(argv)
    if args.fusion and not args.queries:
        ap.error("--fusion needs the identity/motion features of --queries")
    if args.backbone == "p4t" and (args.d2r or args.time_feature):
        ap.error("--backbone p4t replaces PointMLP: not combinable with --d2r / --time-feature")
    if args.backbone == "lidargait" and (args.d2r or args.time_feature):
        ap.error("--backbone lidargait replaces PointMLP: not combinable with --d2r / --time-feature")
    if args.inv != "none" and not args.queries:
        ap.error("--inv needs the identity / motion query sets of --queries")
    if args.inv == "grl" and args.activity_weight > 0 and args.activity_on == "identity":
        ap.error("--inv grl hides activity from f_id; --activity-on identity supervises it there")
    if args.tta != "none" and args.d2r:
        ap.error("--tta re-draws points at test time; D2R already does (use --eval-draws alone)")
    if args.point_aug != "none" and args.no_augment:
        ap.error("--point-aug is a training augmentation: drop --no-augment")
    if args.lg_own_loss and args.backbone != "lidargait":
        ap.error("--lg-own-loss needs --backbone lidargait")
    if args.backbone == "hdnet" and (args.d2r or args.queries or args.time_feature):
        ap.error("--backbone hdnet replaces PointMLP: not combinable with --d2r / --queries / --time-feature")
    if args.d2r and args.time_feature:
        ap.error("--time-feature is not supported with --d2r")
    if args.triplet_weight > 0 and args.sampler != "pk":
        print("triplet loss needs identities with several clips per batch: using --sampler pk")
        args.sampler = "pk"

    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    device = pick_device(args.device)
    os.makedirs(args.out, exist_ok=True)
    manifest = pd.read_csv(os.path.join(args.processed, args.dataset, "manifest.csv"))
    results = [run_split(s, args, manifest, device) for s in args.splits]
    summarise(results, args.out)


if __name__ == "__main__":
    main()
