"""Linear probes on a trained split: how much activity and identity each embedding carries.

For every split directory (runs/<name>/<group>/<split>/ with config.json + best.pt), the model is
rebuilt from its config, the test clips (probe + gallery, unseen identities) are embedded, and
linear classifiers (multinomial logistic regression, full batch, standardised features) are fit on:

  f_id   identity embedding (what retrieval uses)
  f_mot  motion query set (--queries runs only)

Two probes, both on held-out partitions so they measure linearly decodable information, not fitting:
  activity  train on half the test identities, test on the other half (2 folds, swapped)
  identity  train on half of each identity's activities, test on the other half (2 folds, swapped)
            (cross-activity identity decoding; only identities with >= 2 activities)

Disentanglement shows as: activity accuracy high on f_mot and low on f_id; identity accuracy high on
f_id and low on f_mot. Chance = 1 / #classes (printed).

    PYTHONPATH=code python3 -m train.probe_activity runs_ucf_newton/b0q_act_w1/mmfi_unseen/mmfi_unseen_f*
    PYTHONPATH=code python3 -m train.probe_activity --out probe.csv runs/*/mmfi_unseen/mmfi_unseen_f0

Writes probe.json next to each best.pt, and one row per (split, embedding, probe) to --out if given.
"""

import argparse
import json
import os

import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader

from benchmark.dataset import RadarClips
from train.train_id import build_model, forward, pick_device

CONFIG_DEFAULTS = dict(activity_on="motion", d2r_fill="zeros", d2r_gate="doppler", d2r_freeze_q=False, d2r_no_film=False, d2r_no_resample=False, nuisance_weight=0.0, orth_weight=0.0,
                       fusion=False, time_feature=False)


@torch.no_grad()
def features(model, ds, args, device, batch=128):
    model.eval()
    f_id, f_mot = [], []
    for b in DataLoader(ds, batch_size=batch, shuffle=False, num_workers=0):
        r = forward(model, b, args, device)
        f_id.append(r["emb"].float().cpu())
        if "f_mot" in r:
            f_mot.append(r["f_mot"].float().cpu())
    out = {"f_id": torch.cat(f_id)}
    if f_mot:
        out["f_mot"] = torch.cat(f_mot)
    return out


def fit_probe(x_tr, y_tr, x_te, y_te, n_cls, steps=500, wd=1e-3, seed=0):
    """Multinomial logistic regression on standardised features -> test accuracy."""
    torch.manual_seed(seed)
    mu, sd = x_tr.mean(0), x_tr.std(0) + 1e-6
    x_tr, x_te = (x_tr - mu) / sd, (x_te - mu) / sd
    lin = torch.nn.Linear(x_tr.shape[1], n_cls)
    opt = torch.optim.Adam(lin.parameters(), lr=1e-2, weight_decay=wd)
    for _ in range(steps):
        opt.zero_grad()
        torch.nn.functional.cross_entropy(lin(x_tr), y_tr).backward()
        opt.step()
    with torch.no_grad():
        return (lin(x_te).argmax(1) == y_te).float().mean().item()


def two_fold(x, y, group, n_cls, rng):
    """Split the unique values of `group` in half, fit on one half, test on the other, and swap."""
    g = np.unique(group)
    rng.shuffle(g)
    halves = [set(g[: len(g) // 2]), set(g[len(g) // 2:])]
    accs = []
    for a, b in [(0, 1), (1, 0)]:
        tr = torch.tensor([v in halves[a] for v in group])
        te = torch.tensor([v in halves[b] for v in group])
        if tr.sum() == 0 or te.sum() == 0:
            continue
        accs.append(fit_probe(x[tr], y[tr], x[te], y[te], n_cls))
    return float(np.mean(accs)) if accs else float("nan")


def probe_split(split_dir, device, seed=0):
    with open(os.path.join(split_dir, "config.json")) as f:
        cfg = {**CONFIG_DEFAULTS, **json.load(f)}
    args = argparse.Namespace(**cfg)
    with open(os.path.join(args.processed, "splits", f"{args.split}.json")) as f:
        split = json.load(f)
    common = dict(processed=args.processed, dataset=args.dataset, mode=args.mode, norm=args.norm)
    train_ds = RadarClips(sample_ids=split["train"], **common)  # class counts of the checkpoint's heads
    model = build_model(args, len(train_ds.subjects), len(train_ds.actions), len(train_ds.envs), device)
    state = torch.load(os.path.join(split_dir, "best.pt"), map_location=device)
    head = state.get("id_head.1.weight", state.get("classifier.8.weight"))
    if head is not None and head.shape[0] != len(train_ds.subjects):
        raise SystemExit(f"{split_dir}: checkpoint has {head.shape[0]} identities but {args.split} in "
                         f"{args.processed} has {len(train_ds.subjects)}. Run where the run's data lives.")
    model.load_state_dict(state)
    test_ds = RadarClips(sample_ids=sorted(set(split["probe"]) | set(split["gallery"])), **common)
    feats = features(model, test_ds, args, device)

    act = torch.as_tensor(test_ds.action_idx, dtype=torch.long)
    subj = torch.as_tensor(test_ds.subject_idx, dtype=torch.long)
    n_act, n_subj = len(test_ds.actions), len(test_ds.subjects)
    # identity probe: per identity, half its activities train and half test -> needs >= 2 activities
    per_subj_acts = pd.Series(test_ds.action_idx).groupby(test_ds.subject_idx).nunique()
    keep = torch.as_tensor(np.isin(test_ds.subject_idx, per_subj_acts[per_subj_acts >= 2].index))
    rng_seed = np.random.default_rng(seed).integers(1 << 31)
    res = dict(split=args.split, run=split_dir, n_clips=len(test_ds), n_activities=n_act, n_identities=n_subj,
               chance_activity=1 / n_act, chance_identity=1 / n_subj)
    for name, x in feats.items():
        rng = np.random.default_rng(rng_seed)
        res[f"{name}_activity"] = two_fold(x, act, test_ds.subject_idx, n_act, rng)
        # activities split in half globally (same halves for every identity): cross-activity identity
        rng = np.random.default_rng(rng_seed)
        res[f"{name}_identity"] = two_fold(x[keep], subj[keep], test_ds.action_idx[keep.numpy()], n_subj, rng)
    with open(os.path.join(split_dir, "probe.json"), "w") as f:
        json.dump(res, f, indent=2)
    return res


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("split_dirs", nargs="+", help="runs/<name>/<group>/<split> directories")
    ap.add_argument("--out", help="CSV with one row per split")
    ap.add_argument("--device", default="auto")
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args(argv)
    device = pick_device(a.device)
    rows = []
    for d in a.split_dirs:
        if not os.path.isfile(os.path.join(d, "best.pt")):
            print(f"skip {d}: no best.pt")
            continue
        r = probe_split(d, device, a.seed)
        rows.append(r)
        vals = " ".join(f"{k}={100 * v:.1f}" for k, v in r.items() if k.startswith(("f_", "chance")))
        print(f"{d}: {vals}")
    if rows:
        df = pd.DataFrame(rows)
        cols = [c for c in df.columns if c.startswith(("f_", "chance"))]
        print("\nmean over splits (%):")
        print((100 * df[cols].mean()).round(1).to_string())
        if a.out:
            df.to_csv(a.out, index=False)


if __name__ == "__main__":
    main()
