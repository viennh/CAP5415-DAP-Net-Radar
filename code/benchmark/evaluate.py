"""Identification / verification metrics under benchmark gallery rules.

    PYTHONPATH=code python3 -m benchmark.evaluate --split Data/processed/dap_bionet/splits/mmfi_unseen_f0.json \
        --embeddings run/embeddings.npz            # npz: sample_id [N] str, emb [N, D]
    PYTHONPATH=code python3 -m benchmark.evaluate --split ... --baseline random|length

Admissible gallery clip g for probe q: g != q and (different recording, or same
recording with both blocks >= 0 and different). Rules then restrict by action:
same_activity / cross_activity / all. With --within-env, the gallery is further
restricted to the probe's env (room / campaign), removing env shortcuts.
Probes without any admissible same-subject clip are skipped (and counted).
"""

import argparse
import json
import os

import numpy as np
import pandas as pd

RULES = ("same_activity", "cross_activity", "all")


def admissible(probe, gallery, rule, within_env=False):
    """Boolean [Q, G] mask from manifest rows (DataFrames with sample_id,
    recording_id, block, action, env)."""
    def pair(col, op=np.equal):  # pandas 3 string columns: use numpy object arrays
        return op(probe[col].to_numpy()[:, None], gallery[col].to_numpy()[None, :])

    same_rec = pair("recording_id")
    pb, gb = probe.block.to_numpy()[:, None], gallery.block.to_numpy()[None, :]
    ok = ~pair("sample_id") & (~same_rec | ((pb >= 0) & (gb >= 0) & (pb != gb)))
    same_act = pair("action")
    if rule == "same_activity":
        ok &= same_act
    elif rule == "cross_activity":
        ok &= ~same_act
    elif rule != "all":
        raise ValueError(rule)
    if within_env:
        ok &= pair("env")
    return ok


def eer_tar(genuine, impostor, fars=(1e-2, 1e-3)):
    """Tie-aware: operating points are the distinct score thresholds
    (accept if score >= threshold), so tied scores never favour either class."""
    if len(genuine) == 0 or len(impostor) == 0:
        return float("nan"), {f: float("nan") for f in fars}
    g, im = np.sort(genuine), np.sort(impostor)
    th = np.unique(np.concatenate([g, im]))[::-1]                      # high -> low
    tar = 1 - np.searchsorted(g, th, side="left") / len(g)             # P(genuine >= th)
    far = 1 - np.searchsorted(im, th, side="left") / len(im)           # P(impostor >= th)
    tar, far = np.concatenate([[0.0], tar]), np.concatenate([[0.0], far])  # reject-all point
    i = int(np.argmin(np.abs((1 - tar) - far)))
    eer = float(((1 - tar[i]) + far[i]) / 2)
    out = {}
    for f in fars:
        ok = far <= f
        out[f] = float(tar[ok].max()) if ok.any() else 0.0
    return eer, out


def retrieval_metrics(sim, pos, mask, ks=(1, 5), seed=0):
    """sim/pos/mask: [Q, G]. Returns dict of Rank-k, mAP, EER, TAR@FAR, counts.
    Tied scores are ordered by a seeded random key, so ties give chance level."""
    rng = np.random.default_rng(seed)
    ranks, aps = [], []
    for s, p, m in zip(sim, pos, mask):
        neg = m & ~p
        p = p & m
        if not p.any() or not neg.any():  # no genuine match, or no impostor to rank against
            continue
        cand = np.flatnonzero(m)
        order = cand[np.lexsort((rng.random(len(cand)), -s[cand]))]
        hits = p[order]
        ranks.append(int(np.argmax(hits)))
        prec = np.cumsum(hits) / np.arange(1, len(hits) + 1)
        aps.append(float((prec * hits).sum() / hits.sum()))
    eer, tar = eer_tar(sim[pos & mask], sim[~pos & mask])
    ranks = np.asarray(ranks)
    out = {f"rank{k}": float((ranks < k).mean()) if len(ranks) else float("nan") for k in ks}
    out.update(mAP=float(np.mean(aps)) if aps else float("nan"), EER=eer,
               **{f"TAR@FAR={f:g}": v for f, v in tar.items()},
               probes_scored=len(ranks), probes_total=int(len(sim)))
    return out


def cosine(a, b):
    a = a / np.maximum(np.linalg.norm(a, axis=1, keepdims=True), 1e-12)
    b = b / np.maximum(np.linalg.norm(b, axis=1, keepdims=True), 1e-12)
    return a @ b.T


def evaluate(manifest, split, emb_by_id, rules=None, within_env=False, per_action=False, sim_fn=cosine):
    m = manifest.set_index("sample_id", drop=False)
    probe, gallery = m.loc[split["probe"]], m.loc[split["gallery"]]
    P = np.stack([emb_by_id[i] for i in probe.sample_id])
    G = np.stack([emb_by_id[i] for i in gallery.sample_id])
    sim = sim_fn(P, G)
    pos = probe.subject.to_numpy()[:, None] == gallery.subject.to_numpy()[None, :]
    res = {}
    for rule in rules or split["rules"]:
        mask = admissible(probe, gallery, rule, within_env)
        res[rule] = retrieval_metrics(sim, pos, mask)
        if per_action:
            res[rule]["per_action"] = {
                a: retrieval_metrics(sim[sel], pos[sel], mask[sel])
                for a in sorted(probe.action.unique()) for sel in [probe.action.to_numpy() == a]}
    return res


def baseline_embeddings(manifest, ids, kind, seed=0):
    """Shortcut / chance baselines. random: chance level. length: identity
    predicted from clip length alone (tempo shortcut via padding)."""
    m = manifest.set_index("sample_id")
    if kind == "random":
        rng = np.random.default_rng(seed)
        return {i: rng.standard_normal(16) for i in ids}
    if kind == "length":
        return {i: np.array([float(m.at[i, "length"])]) for i in ids}
    raise ValueError(kind)


def neg_abs_diff(a, b):
    return -np.abs(a[:, :1] - b[:, :1].T)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--split", required=True)
    ap.add_argument("--processed", default=None, help="defaults to <split dir>/..")
    ap.add_argument("--embeddings")
    ap.add_argument("--baseline", choices=["random", "length"])
    ap.add_argument("--within-env", action="store_true")
    ap.add_argument("--per-action", action="store_true")
    ap.add_argument("--out")
    args = ap.parse_args(argv)

    with open(args.split) as f:
        split = json.load(f)
    processed = args.processed or os.path.dirname(os.path.dirname(os.path.abspath(args.split)))
    man = pd.read_csv(os.path.join(processed, split["dataset"], "manifest.csv"))
    need = sorted(set(split["probe"]) | set(split["gallery"]))
    sim_fn = cosine
    if args.baseline:
        emb = baseline_embeddings(man, need, args.baseline)
        if args.baseline == "length":
            sim_fn = neg_abs_diff
    elif args.embeddings:
        z = np.load(args.embeddings, allow_pickle=False)
        emb = dict(zip(z["sample_id"].astype(str), z["emb"]))
    else:
        raise SystemExit("give --embeddings or --baseline")
    res = evaluate(man, split, emb, within_env=args.within_env, per_action=args.per_action, sim_fn=sim_fn)
    print(json.dumps(res, indent=2))
    if args.out:
        with open(args.out, "w") as f:
            json.dump(dict(split=split["name"], within_env=args.within_env, results=res), f, indent=2)


if __name__ == "__main__":
    main()
