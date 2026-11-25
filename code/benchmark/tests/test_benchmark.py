"""Run: PYTHONPATH=code python3 -m unittest discover -s code/benchmark/tests -t code"""

import json
import os
import tempfile
import unittest

import numpy as np
import pandas as pd

from benchmark import build, evaluate, splits
from benchmark.common import block_assign, frame_indices, isolate_body, sample_points, stable_seed, tensorise
from benchmark.dataset import PKSampler, RadarClips, normalise
from benchmark.sources.mmadl import LABEL_FIX, windows_for
from benchmark.sources.mmfi import TO_CANONICAL, parse_segments


class Primitives(unittest.TestCase):
    def test_block_assign_guard(self):
        b = block_assign(10, 2, guard=1)
        self.assertEqual(list(b), [0, 0, 0, 0, -1, -1, 1, 1, 1, 1])
        self.assertEqual(len(block_assign(0)), 0)

    def test_frame_indices(self):
        self.assertEqual(list(frame_indices(3, 5, "pad")), [0, 1, 2, -1, -1])
        idx = frame_indices(100, 32, "pad")
        self.assertEqual((idx[0], idx[-1], len(idx)), (0, 99, 32))
        r = frame_indices(3, 6, "resample")
        self.assertTrue((r >= 0).all() and r[0] == 0 and r[-1] == 2)

    def test_sample_points_and_tensorise(self):
        rng = np.random.default_rng(0)
        pts, ok = sample_points(np.zeros((0, 5)), 64, rng)
        self.assertFalse(ok)
        pts, ok = sample_points(rng.normal(size=(200, 5)), 64, rng)
        self.assertEqual(pts.shape, (64, 5))
        frames = [rng.normal(size=(n, 5)) for n in (10, 0, 80)]
        x, valid, npts = tensorise(frames, 8, 64, "pad", seed=1)
        self.assertEqual(x.shape, (8, 64, 5))
        self.assertEqual(list(valid[:3]), [True, False, True])
        self.assertFalse(valid[3:].any())
        self.assertEqual(list(npts[:3]), [10, 0, 80])
        x2, _, _ = tensorise(frames, 8, 64, "pad", seed=1)
        np.testing.assert_array_equal(x, x2)  # deterministic

    def test_isolate_removes_ghosts(self):
        body = np.column_stack([np.zeros(20), np.full(20, 3.0), np.linspace(-1, .5, 20), np.zeros((20, 2))])
        ghost = np.array([[0, 3.0, -4.0, 0, 0], [3.0, 6.0, 0, 0, 0]])
        out, kept = isolate_body([np.vstack([body, ghost])])
        self.assertEqual(len(out[0]), 20)
        self.assertAlmostEqual(kept, 20 / 22)

    def test_stable_seed(self):
        self.assertEqual(stable_seed("abc"), stable_seed("abc"))
        self.assertNotEqual(stable_seed("abc"), stable_seed("abd"))

    def test_sources_helpers(self):
        self.assertEqual(parse_segments("1-7; 8-15; 217-148"), [(1, 7), (8, 15), (217, 148)])
        self.assertEqual(TO_CANONICAL, [1, 0, 2, 4, 3])
        w = windows_for(100, 110, 1000, 32)  # short episode: one window centred on it
        self.assertEqual(w, [(89, 121)])
        self.assertEqual(windows_for(0, 100, 1000, 32), [(2, 34), (34, 66), (66, 98)])
        self.assertEqual(windows_for(0, 5, 20, 32), [(0, 20)])
        self.assertIn("LayFloor", LABEL_FIX)


class MmadlRadarFrames(unittest.TestCase):
    """Frame numbers repeat in mm-ADL: duplicate logs (~1 frame later) and spliced
    recordings (~25 min apart). Frames must come out deduplicated and time-sorted."""

    def write_run(self, rows):
        d = tempfile.mkdtemp()
        pd.DataFrame(rows, columns=["Frame Number", "X", "Y", "Z", "velocity", "snr", "timestamp", "target_id"]) \
            .to_csv(os.path.join(d, "radar_data.csv"), index=False)
        return d

    def test_duplicates_splices_and_corrupt_rows(self):
        from benchmark.sources.mmadl import load_radar
        t0 = 1.7e9
        rows = [(10, 0, 1, 0, 0, 5, t0 + 1500, 0),          # part 2 of a splice, frame 10 again
                (10, 0, 2, 0, 0, 5, t0, 0), (10, 0, 2, 0, 0, 5, t0 + 0.05, 0),  # frame 10 + duplicate log
                (11, 0, 3, 0, 0, 5, t0 + 0.1, 0),
                (12, 0, 4, 0, 0, 5, 26.5, 1.7e9)]            # corrupted shifted row
        frames, ts = load_radar(self.write_run(rows), tracked_only=False)
        self.assertEqual(len(frames), 3)                     # dup dropped, corrupt dropped, splice kept
        self.assertTrue((np.diff(ts) > 0).all())
        self.assertEqual([f[0, 1] for f in frames], [2, 3, 1])  # time order, not frame-number order
        self.assertEqual([len(f) for f in frames], [1, 1, 1])


def man_rows(rows):
    return pd.DataFrame(rows, columns=["sample_id", "subject", "recording_id", "block", "action", "env",
                                       "session", "flag", "length"])


class EvalAndSplits(unittest.TestCase):
    def setUp(self):
        rows = []
        for s in range(4):
            for a in range(3):
                for r in range(4):
                    blk = [0, -1, 1, 1][r]
                    rows.append((f"s{s}_a{a}_r{r}", f"S{s}", f"S{s}_A{a}", blk, f"A{a}", "E1", "x", "ok", 10 + s))
        self.man = man_rows(rows)

    def test_admissible_rules(self):
        m = self.man
        q, g = m.iloc[[0]], m
        same = evaluate.admissible(q, g, "same_activity")[0]
        # same recording: block 0 probe may match only block 1 items (r2, r3), never itself or the guard
        self.assertEqual(set(m.sample_id[same]), {"s0_a0_r2", "s0_a0_r3"} | {f"s{s}_a0_r{r}" for s in (1, 2, 3) for r in range(4)})
        cross = evaluate.admissible(q, g, "cross_activity")[0]
        self.assertFalse((m.action[cross] == "A0").any())

    def test_perfect_and_random_embeddings(self):
        m = self.man
        emb = {i: np.eye(4)[int(s[1])] for i, s in zip(m.sample_id, m.subject)}
        split = dict(probe=list(m.sample_id), gallery=list(m.sample_id), rules=["cross_activity", "same_activity"])
        res = evaluate.evaluate(m, split, emb)
        for rule in ("cross_activity", "same_activity"):
            self.assertEqual(res[rule]["rank1"], 1.0)
            self.assertAlmostEqual(res[rule]["mAP"], 1.0)
            self.assertEqual(res[rule]["EER"], 0.0)
        rnd = evaluate.evaluate(m, split, evaluate.baseline_embeddings(m, m.sample_id, "random"))
        self.assertLess(rnd["cross_activity"]["rank1"], 0.75)

    def test_ties_give_chance(self):
        sim = np.zeros((200, 4))
        pos = np.tile([True, False, False, False], (200, 1))
        r = evaluate.retrieval_metrics(sim, pos, np.ones_like(pos))
        self.assertAlmostEqual(r["EER"], 0.5)
        self.assertLess(abs(r["rank1"] - 0.25), 0.1)

    def test_eer(self):
        eer, tar = evaluate.eer_tar(np.array([.9, .8, .7]), np.array([.1, .2, .75]))
        self.assertAlmostEqual(eer, 1 / 3)
        self.assertAlmostEqual(tar[0.01], 2 / 3)

    def test_leakage_checks(self):
        m = self.man
        folds = splits.subject_folds(m, 2, 0, 0)
        sp = splits.unseen_identity(m, "toy", folds, ["A2"])
        for s in sp:
            self.assertEqual(splits.check_split(m, s), [], s["name"])
        bad = dict(sp[0], train=sp[0]["train"] + sp[0]["probe"][:1])
        self.assertTrue(splits.check_split(m, bad))
        ho = [s for s in sp if s["name"].startswith("toy_heldout")][0]
        self.assertNotIn("A2", set(m.set_index("sample_id").loc[ho["train"]].action))
        closed = splits.closed_set(m, "toy")
        self.assertEqual(splits.check_split(m, closed), [])
        leaky = dict(closed, train=closed["train"] + list(m.sample_id[m.block == -1]))
        self.assertTrue(splits.check_split(m, leaky))

    def test_env_shortcut_rejected_and_env_folds(self):
        m = self.man.copy()
        m["env"] = np.where(m.subject.isin(["S0", "S1"]), "E1", "E2")
        # one test identity per env: the env alone identifies the person -> rejected
        sp = splits.unseen_identity(m, "toy", [(["S0", "S2"], [])], [])[0]
        self.assertTrue(any("env shortcut" in e for e in splits.check_split(m, sp)))
        # env folds: test subjects share one env (needs >= 2 + min_train subjects in that env)
        m6 = pd.concat([m, m[m.subject == "S0"].assign(
            subject="S4", sample_id=lambda d: "s4" + d.sample_id.str[2:], recording_id=lambda d: "S4" + d.recording_id.str[2:]),
            m[m.subject == "S1"].assign(
            subject="S5", sample_id=lambda d: "s5" + d.sample_id.str[2:], recording_id=lambda d: "S5" + d.recording_id.str[2:])])
        folds = splits.env_folds(m6, 5, 0, 0, min_train=2)  # E1: S0,S1,S4,S5 -> 2 folds; E2: 2 subjects -> none
        self.assertEqual(len(folds), 2)
        env_of = m6.groupby("subject").env.first()
        for test, _ in folds:
            self.assertEqual(len(test), 2)
            self.assertEqual(env_of[test].nunique(), 1)
            sp = splits.unseen_identity(m6, "toy", [(test, [])], [])[0]
            self.assertEqual(splits.check_split(m6, sp), [])

    def test_cross_day(self):
        m = self.man.copy()
        for s in ("S0", "S1"):  # two subjects recorded on two days
            m.loc[m.subject == s, "session"] = np.where(m[m.subject == s].action == "A0", "d1", "d2")
        cd = splits.cross_day(m, "toy")
        self.assertEqual(splits.check_split(m, cd), [])
        self.assertTrue(all(i.startswith(("s0_", "s1_")) for i in cd["probe"]))
        one = self.man.copy()
        one.loc[one.subject == "S0", "session"] = np.where(one[one.subject == "S0"].action == "A0", "d1", "d2")
        self.assertTrue(splits.check_split(one, splits.cross_day(one, "toy")))  # 1 identity: rejected

    def test_pk_sampler(self):
        subj = np.repeat(np.arange(6), 6)
        act = np.tile(np.repeat(np.arange(3), 2), 6)
        batches = list(PKSampler(subj, act, P=3, K=4, seed=1))
        for b in batches:
            self.assertEqual(len(b), 12)
            for s in set(subj[b]):
                self.assertGreaterEqual(len(set(act[[i for i in b if subj[i] == s]])), 2)


class EndToEndSynthetic(unittest.TestCase):
    """build -> splits -> dataset -> evaluate on a tiny fake MM-Fi tree."""

    def test_pipeline(self):
        rng = np.random.default_rng(0)
        with tempfile.TemporaryDirectory() as root:
            rows = []
            for e, subs in (("E01", ["S01", "S02", "S03", "S04"]), ("E02", ["S11", "S12", "S13", "S14"])):
                for s in subs:
                    for a in ("A01", "A02", "A22"):
                        d = os.path.join(root, e, s, a, "mmwave")
                        os.makedirs(d)
                        for t in range(1, 41):
                            # raw order [range, lateral, up, intensity, doppler]
                            n = int(rng.integers(5, 40))
                            pts = np.column_stack([3 + rng.normal(0, .2, n), rng.normal(0, .2, n), rng.normal(0, .5, n),
                                                   rng.uniform(11, 30, n), rng.choice([-0.604, 0, 0.604], n)])
                            pts.astype(np.float64).tofile(os.path.join(d, f"frame{t:03d}.bin"))
                        rows.append((e, s, a, "1-8; 9-16; 17-24; 25-32; 33-40"))
            pd.DataFrame(rows, columns=["Environment", "Student", "Action", "Segments"]).to_csv(
                os.path.join(root, "MMFi_action_segments.csv"), index=False)
            out = os.path.join(root, "processed")
            build.main(["--dataset", "mmfi", "--root", root, "--out", out, "--T", "8", "--P", "16", "--workers", "1"])
            man = pd.read_csv(os.path.join(out, "mmfi", "manifest.csv"))
            self.assertEqual(len(man), 8 * 3 * 5)
            z = np.load(os.path.join(out, "mmfi", "T8P16.npz"))
            self.assertEqual(z["points_pad"].shape, (120, 8, 16, 5))
            # channel fix: Doppler slot holds the quantised velocities, intensity slot the 11-30 values
            d = z["points_pad"][z["valid_pad"]][..., 3]
            self.assertTrue(np.isclose(d[:, :, None], [-0.604, 0, 0.604], atol=1e-4).any(-1).all())
            self.assertTrue((z["points_pad"][z["valid_pad"]][..., 4] >= 11).all())

            splits.main(["--dataset", "mmfi", "--processed", out, "--folds", "2", "--val-per-env", "0"])  # 2 test IDs per room
            with open(os.path.join(out, "splits", "mmfi_unseen_f0.json")) as f:
                sp = json.load(f)
            with open(os.path.join(out, "splits", "mmfi_heldout_f0.json")) as f:
                ho = json.load(f)
            self.assertTrue(all("A22" not in i for i in ho["train"]))
            ds = RadarClips(out, "mmfi", sp["train"], T=8, P=16, augment=True)
            item = ds[0]
            self.assertEqual(tuple(item["points"].shape), (8, 16, 5))
            emb = {i: np.eye(8)[k] for k, i in zip(pd.factorize(man.subject)[0], man.sample_id)}
            res = evaluate.evaluate(man, sp, emb)
            self.assertEqual(res["cross_activity"]["rank1"], 1.0)

    def test_normalise_modes(self):
        rng = np.random.default_rng(0)
        x = rng.normal(size=(4, 8, 5)).astype(np.float32)
        x[..., 1] += 3.0
        valid = np.array([True, True, True, False])
        x[3] = 0
        scales = dict(doppler_abs_p999=2.0, intensity_log1p_p99=3.0)
        b = normalise(x, valid, "biometric", scales)
        self.assertAlmostEqual(float(b[valid][..., :2].reshape(-1, 2).mean(0)[1]), 0.0, places=5)
        np.testing.assert_allclose(b[valid][..., 2], x[valid][..., 2])  # height kept
        self.assertTrue((b[3] == 0).all())
        dn = normalise(x, valid, "dapnet", scales)
        self.assertLess(np.quantile(np.linalg.norm(dn[valid][..., :3].reshape(-1, 3), axis=1), .99), 1.01)


if __name__ == "__main__":
    unittest.main()
