"""Recording-level protocol splits with leakage checks.

    PYTHONPATH=code python3 -m benchmark.splits --dataset mmfi --processed Data/processed/dap_bionet

Split file (JSON): train / val / gallery / probe sample_id lists plus `rules`,
the gallery rules to evaluate (see evaluate.py):
    same_activity   gallery restricted to the probe's activity     (P1)
    cross_activity  gallery restricted to other activities         (P2)
    all             every admissible gallery clip
A gallery clip is *admissible* for a probe if it comes from a different
recording, or from the same recording but a different temporal block (blocks
are separated by guard repetitions). Clips flagged != ok are excluded.

Protocols written:
    <ds>_closed            closed-set: train = gallery = block 0, probe = block 1
    <ds>_unseen_f{k}       unseen identity (P6); gallery = probe = test-subject clips
                           (rules P1/P2). Fold modes (--fold-mode):
                             stratified  subjects round-robin over folds by env
                                         (MM-Fi: 2 test IDs per room)
                             env         every fold's test subjects share one env
                                         (mm-ADL: campaigns hold 2-5 subjects, so
                                         stratifying leaves one test ID per campaign
                                         and the campaign alone identifies the person)
                           Either way, every env in a test fold must hold >= 2 test
                           identities (checked).
    <ds>_heldout_f{k}      held-out activity (P3) on the unseen-identity folds:
                           training never sees the held-out activities
    mmadl_crossday         cross-session pilot (P4): probe = later sessions of
                           subjects recorded on >1 day, gallery = their first session
"""

import argparse
import json
import os

import numpy as np
import pandas as pd

DEFAULT_HELD_OUT = {"mmfi": ["A22", "A23", "A24", "A25", "A26", "A27"],  # MM-Fi manual_split
                    "mmadl": ["Falling", "Floor-to-Stand"]}


def load_manifest(processed, dataset):
    return pd.read_csv(os.path.join(processed, dataset, "manifest.csv"))


def ids(df):
    return df.sample_id.tolist()


def make_split(name, protocol, dataset, train, gallery, probe, rules, val=None, **params):
    return dict(name=name, protocol=protocol, dataset=dataset, rules=rules, params=params,
                train=ids(train), val=ids(val) if val is not None else [],
                gallery=ids(gallery), probe=ids(probe))


def closed_set(man, dataset):
    return make_split(f"{dataset}_closed", "closed-set (P1 proxy / P2 closed)", dataset,
                      train=man[man.block == 0], gallery=man[man.block == 0], probe=man[man.block == 1],
                      rules=["same_activity", "cross_activity", "all"])


def subject_folds(man, k, seed, val_per_env):
    """Stratify subjects by env, round-robin into k folds. Returns list of
    (test_subjects, val_subjects)."""
    rng = np.random.default_rng(seed)
    envs = man.groupby("subject").env.first()
    folds = [[] for _ in range(k)]
    offset = 0
    for env in sorted(envs.unique()):
        subs = sorted(envs[envs == env].index)
        rng.shuffle(subs)
        for i, s in enumerate(subs):
            folds[(i + offset) % k].append(s)
        offset += len(subs)
    out = []
    for i, test in enumerate(folds):
        rest = man[~man.subject.isin(test)]
        val = []
        for env, g in rest.groupby("env"):
            cand = sorted(g.subject.unique())
            if len(cand) > val_per_env + 1:  # keep >= 2 training subjects per env
                val += list(rng.choice(cand, val_per_env, replace=False))
        out.append((sorted(test), sorted(val)))
    return out


def env_folds(man, k, seed, val_per_env, min_train=2):
    """Folds whose test subjects all come from one env (room / campaign), so the env
    cannot identify the person. Each env with n >= 2 + min_train subjects is cut into
    n // 2 chunks of 2-3 subjects, keeping >= min_train training subjects in that env;
    folds alternate between envs and are capped at k."""
    rng = np.random.default_rng(seed)
    envs = man.groupby("subject").env.first()
    per_env = []
    for env in sorted(envs.unique()):
        subs = sorted(envs[envs == env].index)
        if len(subs) < 2 + min_train:
            print(f"  env {env}: {len(subs)} subjects, too few for a same-env test fold (always in training)")
            continue
        rng.shuffle(subs)
        per_env.append([sorted(c.tolist()) for c in np.array_split(np.array(subs, dtype=object), len(subs) // 2)])
    tests = [c[i] for i in range(max(map(len, per_env), default=0)) for c in per_env if i < len(c)][:k]
    out = []
    for test in tests:
        rest = man[~man.subject.isin(test)]
        val = []
        for env, g in rest.groupby("env"):
            cand = sorted(g.subject.unique())
            if len(cand) > val_per_env + 1:
                val += list(rng.choice(cand, val_per_env, replace=False))
        out.append((test, sorted(val)))
    return out


def unseen_identity(man, dataset, folds, held_out):
    splits = []
    for k, (test, val) in enumerate(folds):
        is_test, is_val = man.subject.isin(test), man.subject.isin(val)
        train, valset, testset = man[~is_test & ~is_val], man[is_val], man[is_test]
        splits.append(make_split(f"{dataset}_unseen_f{k}", "unseen identity (P6; P1/P2 rules)", dataset,
                                 train, testset, testset, ["cross_activity", "same_activity", "all"],
                                 val=valset, fold=k, test_subjects=test, val_subjects=val))
        if held_out:
            ho = man.action.isin(held_out)
            splits.append(make_split(
                f"{dataset}_heldout_f{k}", "held-out activity (P3) + unseen identity", dataset,
                train[~ho[train.index]], testset[~ho[testset.index]], testset[ho[testset.index]], ["all"],
                val=valset[~ho[valset.index]], fold=k, test_subjects=test, held_out_actions=held_out))
    return splits


def cross_day(man, dataset):
    """P4 pilot: subjects with >1 session; first session -> gallery, later -> probe."""
    sess = man.groupby("subject").session.unique()
    multi = {s: sorted(v) for s, v in sess.items() if len(v) > 1}
    if not multi:
        return None
    probe_mask = man.apply(lambda r: r.subject in multi and r.session != multi[r.subject][0], axis=1)
    gal_mask = man.subject.isin(multi) & ~probe_mask
    return make_split(f"{dataset}_crossday", "cross-session pilot (P4), closed-set", dataset,
                      train=man[~probe_mask], gallery=man[gal_mask], probe=man[probe_mask],
                      rules=["all", "same_activity", "cross_activity"],
                      subjects={s: list(v) for s, v in multi.items()})


def check_split(man, split):
    """Return a list of leakage violations (empty = clean)."""
    m = man.set_index("sample_id")
    errs = []
    sets = {k: set(split[k]) for k in ("train", "val", "gallery", "probe")}
    for k, v in sets.items():
        missing = v - set(m.index)
        if missing:
            errs.append(f"{k}: {len(missing)} ids not in manifest")
        bad = m.loc[list(v & set(m.index))].flag != "ok"
        if bad.any():
            errs.append(f"{k}: {int(bad.sum())} flagged samples")
    if sets["gallery"] and m.loc[list(sets["gallery"] & set(m.index))].subject.nunique() < 2:
        errs.append("gallery has fewer than 2 identities (retrieval needs impostors)")
    if sets["train"] & sets["probe"]:
        errs.append(f"{len(sets['train'] & sets['probe'])} probe samples also in train")
    if sets["val"] & (sets["probe"] | sets["gallery"]):
        errs.append("val overlaps test")
    tr, pr = m.loc[list(sets["train"])], m.loc[list(sets["probe"])]
    if split["protocol"].startswith(("unseen", "held-out")):
        shared = set(tr.subject) & set(pr.subject)
        if shared:
            errs.append(f"unseen-identity split shares subjects: {sorted(shared)}")
        test = m.loc[list(sets["gallery"] | sets["probe"])]
        per_env = test.groupby("env").subject.nunique()
        if len(per_env) > 1 and (per_env < 2).any():  # the env alone would identify the person
            errs.append(f"env with a single test identity (env shortcut): {per_env[per_env < 2].index.tolist()}")
    if split["protocol"].startswith("held-out"):
        leaked = set(tr.action) & set(split["params"]["held_out_actions"])
        if leaked:
            errs.append(f"held-out actions in train: {sorted(leaked)}")
    # a probe may share a recording with train only across distinct, non-guard blocks
    tr_blocks = tr.groupby("recording_id").block.apply(set).to_dict()
    for rec, b in zip(pr.recording_id, pr.block):
        tb = tr_blocks.get(rec)
        if tb and (b < 0 or b in tb or -1 in tb):
            errs.append(f"probe recording {rec} overlaps train (block {b} vs {sorted(tb)})")
            break
    if split["protocol"].startswith("cross-session"):
        for s, sessions in split["params"]["subjects"].items():
            later = set(sessions[1:])
            if set(tr[tr.subject == s].session) & later:
                errs.append(f"{s}: probe session in train")
    return errs


def summarise(man, split):
    m = man.set_index("sample_id")
    row = dict(name=split["name"])
    for k in ("train", "val", "gallery", "probe"):
        sub = m.loc[split[k]] if split[k] else m.iloc[:0]
        row[k] = len(sub)
        row[f"{k}_ids"] = sub.subject.nunique()
    return row


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--dataset", choices=["mmfi", "mmadl"], required=True)
    ap.add_argument("--processed", default="Data/processed/dap_bionet")
    ap.add_argument("--folds", type=int, default=5)
    ap.add_argument("--fold-mode", choices=["stratified", "env"],
                    help="unseen-identity folds (default: stratified for mmfi, env for mmadl)")
    ap.add_argument("--val-per-env", type=int, default=1)
    ap.add_argument("--held-out", nargs="*", help="actions held out for P3 (default per dataset)")
    ap.add_argument("--min-coverage", type=float, default=0.5, help="mm-ADL: min episode coverage of a window")
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args(argv)

    man = load_manifest(args.processed, args.dataset)
    keep = man.flag == "ok"
    if "coverage" in man:  # windows tiled inside long episodes must be mostly that episode;
        # a short episode (e.g. a 0.6 s transition) is kept whole inside its centred window
        keep &= (man.coverage.fillna(1) >= args.min_coverage) | (man.n_frames <= man.length)
    print(f"{args.dataset}: {keep.sum()} / {len(man)} samples usable")
    usable = man[keep]
    held_out = args.held_out if args.held_out is not None else DEFAULT_HELD_OUT[args.dataset]
    held_out = [a for a in held_out if a in set(usable.action)]

    mode = args.fold_mode or {"mmfi": "stratified", "mmadl": "env"}[args.dataset]
    if mode == "env":
        folds = env_folds(usable, args.folds, args.seed, args.val_per_env)
    else:
        k = min(args.folds, usable.subject.nunique() // 2)  # every test fold needs >= 2 identities
        if k < args.folds:
            print(f"only {usable.subject.nunique()} subjects: using {k} folds instead of {args.folds}")
        folds = subject_folds(usable, k, args.seed, args.val_per_env)
    print(f"{len(folds)} unseen-identity folds ({mode}): " + "; ".join(",".join(t) for t, _ in folds))
    splits = [closed_set(usable, args.dataset)] + unseen_identity(usable, args.dataset, folds, held_out)
    cd = cross_day(usable, args.dataset)
    if cd:
        splits.append(cd)

    out_dir = os.path.join(args.processed, "splits")
    os.makedirs(out_dir, exist_ok=True)
    for f in os.listdir(out_dir):  # stale folds from an earlier build (fold count may change)
        if f.startswith((f"{args.dataset}_unseen_f", f"{args.dataset}_heldout_f")) and f.endswith(".json"):
            os.remove(os.path.join(out_dir, f))
    rows = []
    for sp in splits:
        errs = check_split(man, sp)
        if errs:
            raise SystemExit(f"leakage check failed for {sp['name']}: {errs}")
        sp["params"]["seed"] = args.seed
        sp["params"]["fold_mode"] = mode
        with open(os.path.join(out_dir, f"{sp['name']}.json"), "w") as f:
            json.dump(sp, f)
        rows.append(summarise(man, sp))
    summary = pd.DataFrame(rows)
    summary.to_csv(os.path.join(out_dir, f"{args.dataset}_summary.csv"), index=False)
    print(summary.to_string(index=False))
    print(f"all {len(splits)} splits passed leakage checks -> {out_dir}")


if __name__ == "__main__":
    main()
