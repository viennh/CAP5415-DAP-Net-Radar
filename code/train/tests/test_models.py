"""Run: PYTHONPATH=code python3 -m unittest discover -s code/train/tests -t code"""

import unittest

import numpy as np
import torch

from benchmark.common import fps as np_fps
from models.pointmlp import PointMLP, farthest_point_sample, index_points, knn


class PointMLPTests(unittest.TestCase):
    def test_torch_fps_matches_reference(self):
        xyz = torch.rand(2, 300, 3)
        idx = farthest_point_sample(xyz, 32)
        self.assertEqual(idx.shape, (2, 32))
        self.assertEqual(len(set(idx[0].tolist())), 32)  # distinct points
        for b in range(2):  # same greedy rule as the numpy reference started at index 0
            rng = type("R", (), {"integers": staticmethod(lambda n: 0)})()
            ref = np_fps(xyz[b].numpy().astype(np.float64), 32, rng)
            self.assertEqual(idx[b].tolist(), ref.tolist())

    def test_knn_and_index(self):
        xyz = torch.tensor([[[0., 0, 0], [1, 0, 0], [5, 0, 0]]])
        nn_idx = knn(2, xyz, xyz[:, :1])
        self.assertEqual(nn_idx[0, 0].tolist(), [0, 1])
        self.assertEqual(index_points(xyz, nn_idx).shape, (1, 1, 2, 3))

    def test_forward_shapes_and_backward(self):
        model = PointMLP(in_ch=6, num_classes=7, first_anchors=64)
        xyz, feats = torch.rand(3, 256, 3), torch.rand(3, 256, 6)
        out = model(xyz, feats)
        self.assertEqual(out["emb"].shape, (3, 1024))
        self.assertEqual(out["logits"].shape, (3, 7))
        out["logits"].sum().backward()
        self.assertIsNotNone(model.embedding[0].weight.grad)



class TripletTests(unittest.TestCase):
    def test_separated_identities_give_zero_loss(self):
        from train.losses import batch_hard_triplet
        emb = torch.tensor([[1., 0], [1, 0.01], [0, 1], [0.01, 1]])
        ids = torch.tensor([0, 0, 1, 1])
        loss, st = batch_hard_triplet(emb, ids, margin=0.3)
        self.assertAlmostEqual(loss.item(), 0.0, places=5)
        self.assertEqual(st["active"], 0.0)

    def test_cross_activity_positive_selection(self):
        from train.losses import batch_hard_triplet
        # anchor 0 (id 0, act 0): same-activity clip 1 is FAR, other-activity clip 2 is NEAR.
        emb = torch.tensor([[1., 0], [0, 1], [0.9, 0.1], [-1, 0]])
        ids = torch.tensor([0, 0, 0, 1])
        acts = torch.tensor([0, 0, 1, 0])
        l_any, s_any = batch_hard_triplet(emb, ids, acts, margin=0.0, positives="any", normalize=False)
        l_cross, s_cross = batch_hard_triplet(emb, ids, acts, margin=0.0, positives="cross", normalize=False)
        self.assertGreater(s_any["d_pos"], s_cross["d_pos"])  # cross ignores the far same-activity clip

    def test_fallback_when_single_activity(self):
        from train.losses import batch_hard_triplet
        emb = torch.randn(6, 8, requires_grad=True)
        ids = torch.tensor([0, 0, 0, 1, 1, 1])
        acts = torch.zeros(6, dtype=torch.long)  # no cross-activity positives available
        loss, st = batch_hard_triplet(emb, ids, acts, positives="cross")
        self.assertTrue(torch.isfinite(loss))
        loss.backward()
        self.assertIsNotNone(emb.grad)


def load_original_upsampler():
    """DAP-Net's reference DopplerUpsampler (pure torch), straight from references/."""
    import importlib.util
    import os
    path = os.path.join(os.path.dirname(__file__), "..", "..", "..", "references", "DAP-Net", "models",
                        "MMWave_SF_learn.py")
    spec = importlib.util.spec_from_file_location("dapnet_upsampler", path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod.DopplerUpsampler


class D2RTests(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(0)
        self.x = torch.randn(2, 4, 64, 5)  # [B, T, P, C], Doppler in channel 3, no ties
        self.cfg = dict(doppler_idx=3, fast_scale=5, max_point=1024, temperature=0.5, rank_sigma_frac=0.06)

    def test_matches_dapnet_reference(self):
        from models.d2r import DopplerUpsampler
        ref = load_original_upsampler()(init_quantile=0.3, learnable=True, shuffle=True, **self.cfg)
        ours = DopplerUpsampler(init_quantile=0.3, **self.cfg)
        out_r, fast_r, info_r = ref(self.x)
        out_o, fast_o, info_o = ours(self.x)
        n_fast = (self.x[..., 3].abs() > 0).sum()  # sanity: data has Doppler everywhere
        self.assertGreater(int(n_fast), 0)
        self.assertEqual(out_o.shape, out_r.shape)
        torch.testing.assert_close(fast_o, fast_r)  # MFR input: exact
        counts_r = torch.tensor(info_r["fast_counts"]).view(2, 4)
        for b in range(2):
            for t in range(4):
                frame, k = self.x[b, t], int(counts_r[b, t])
                for out in (out_o, out_r):
                    rows = out[b, t]
                    zero = (rows.abs().sum(-1) == 0).sum().item()
                    self.assertEqual(zero, (64 - k) * 5 + k)  # masked-out slots, as in DAP-Net
                    occ = (rows[:, None, :] == frame[None]).all(-1).sum(0)  # occurrences per point
                    self.assertTrue((occ >= 1).all())
                    self.assertGreaterEqual(int((occ >= 5).sum()), k)  # fast points duplicated x5

    def test_quantile_receives_gradient(self):
        from models.d2r import D2RPointMLP
        model = D2RPointMLP(in_ch=5, num_classes=3, points=128, first_anchors=64)
        res = model(self.x)
        self.assertEqual(res["emb"].shape, (2, 1024))
        res["logits"].sum().backward()
        g = model.upsampler.logit_q.grad
        self.assertIsNotNone(g)
        self.assertNotEqual(float(g), 0.0)
        self.assertIsNotNone(model.film.gamma[-1].weight.grad)

    def test_empty_frames_stay_empty(self):
        from models.d2r import DopplerUpsampler
        x = self.x.clone()
        x[0, 1] = 0  # a padded frame
        out, fast, _ = DopplerUpsampler(**self.cfg)(x)
        self.assertTrue((out[0, 1] == 0).all())
        self.assertTrue(torch.isfinite(fast).all())

    def test_sample_fill_has_no_zero_rows(self):
        from models.d2r import DopplerUpsampler
        x = self.x.clone()
        x[0, 1] = 0  # a padded frame stays empty
        for pts in (64, 1024):  # fewer and more slots than live rows
            cfg = dict(self.cfg, max_point=pts)
            out, fast, _ = DopplerUpsampler(fill="sample", **cfg)(x)
            torch.testing.assert_close(fast, DopplerUpsampler(fill="zeros", **cfg)(x)[1])  # same MFR input
            self.assertEqual(out.shape, (2, 4, pts, 5))
            self.assertTrue((out[0, 1] == 0).all())
            live = out.reshape(-1, pts, 5)[[0, 2, 3, 4, 5, 6, 7]]
            self.assertEqual(int((live.abs().sum(-1) == 0).sum()), 0)
            # every output row is one of the frame's raw points
            for b, t in ((0, 0), (1, 3)):
                self.assertTrue((out[b, t][:, None, :] == x[b, t][None]).all(-1).any(1).all())

    def test_sample_fill_quantile_receives_gradient(self):
        from models.d2r import D2RPointMLP
        model = D2RPointMLP(in_ch=5, num_classes=3, points=64, first_anchors=64, fill="sample")
        model(self.x)["logits"].sum().backward()
        self.assertNotEqual(float(model.upsampler.logit_q.grad), 0.0)

    def test_shuffle_gate_keeps_fast_fraction_but_not_assignment(self):
        from models.d2r import DopplerUpsampler
        torch.manual_seed(0)
        x = torch.randn(4, 8, 64, 5)
        x[..., 3] = torch.randn(4, 8, 64)  # distinct Doppler values: no ties
        cfg = dict(self.cfg, max_point=64)
        up_d, up_s = DopplerUpsampler(fill="sample", **cfg), DopplerUpsampler(fill="sample", gate="shuffle", **cfg)
        _, fast_d, info_d = up_d(x)
        _, fast_s, info_s = up_s(x)
        self.assertAlmostEqual(info_d["fast_frac"], info_s["fast_frac"], places=6)  # same score distribution
        # Doppler gating selects the high-|d| points; shuffled gating does not
        self.assertGreater(fast_d[..., 3].abs().mean().item(), fast_s[..., 3].abs().mean().item() + 0.2)

    def test_freeze_q_flag(self):
        from train.train_id import build_model, main  # noqa: F401  (import check)
        import argparse
        args = argparse.Namespace(d2r=True, in_ch=5, d2r_points=64, fast_scale=5, quantile=0.3, anchors=64,
                                  d2r_fill="sample", d2r_gate="doppler", d2r_freeze_q=True, time_feature=False,
                                  queries=False, activity_weight=0.0, activity_on="motion", fusion=False,
                                  nuisance_weight=0.0, orth_weight=0.0)
        model = build_model(args, 3, 2, 1, torch.device("cpu"))
        self.assertFalse(model.upsampler.logit_q.requires_grad)
        model(self.x)["logits"].sum().backward()
        self.assertIsNone(model.upsampler.logit_q.grad)

    def test_no_film_and_no_resample_ablations(self):
        from models.d2r import D2RPointMLP
        torch.manual_seed(0)
        base = dict(in_ch=5, num_classes=3, points=self.x.shape[2], first_anchors=64, fill="sample")
        # no FiLM: the fast-point branch gets no gradient
        m = D2RPointMLP(**base, film=False)
        m(self.x)["logits"].sum().backward()
        self.assertTrue(all(p.grad is None for p in m.film.parameters()))
        self.assertTrue(all(p.grad is None for p in m.fast_embedding.parameters()))
        # no resample: output is deterministic given the input (no re-drawn slots), FiLM still trained
        m = D2RPointMLP(**base, resample=False).eval()
        with torch.no_grad():
            a, b = m(self.x)["emb"], m(self.x)["emb"]
        self.assertTrue(torch.allclose(a, b))
        m.train()
        m(self.x)["logits"].sum().backward()
        # (gamma/beta output layers start at zero weight, so only they get gradient at init)
        self.assertTrue(m.film.gamma[-1].weight.grad.abs().sum() > 0)


class ActivityHeadTests(unittest.TestCase):
    def test_shapes_and_checkpoint_roundtrip(self):
        from models.heads import ActivityHead
        model = PointMLP(in_ch=5, num_classes=4, first_anchors=64)
        model.act_head = ActivityHead(model.out_dim, 7)
        f = model(torch.rand(3, 256, 3), torch.rand(3, 256, 5))["emb"]
        h, logits = model.act_head(f)
        self.assertEqual((h.shape, logits.shape), ((3, 512), (3, 7)))
        clone = PointMLP(in_ch=5, num_classes=4, first_anchors=64)
        clone.act_head = ActivityHead(clone.out_dim, 7)
        clone.load_state_dict(model.state_dict())  # head is saved with the model


class QueryDisentanglerTests(unittest.TestCase):
    def make(self, nuisance=False):
        from models.disenq import QueryDisentangler
        torch.manual_seed(0)
        return QueryDisentangler(PointMLP(in_ch=5, num_classes=4, first_anchors=64), n_ids=4, n_actions=6,
                                 n_envs=3, nuisance=nuisance, d=32, n_queries=4, heads=4).eval()

    def test_outputs(self):
        m = self.make(nuisance=True)
        out = m(torch.rand(2, 256, 3), torch.rand(2, 256, 5))
        self.assertEqual(out["emb"].shape, (2, 32))
        self.assertEqual(out["logits"].shape, (2, 4))
        self.assertEqual(out["act_logits"].shape, (2, 6))
        self.assertEqual(out["env_logits"].shape, (2, 3))

    def test_query_sets_do_not_mix(self):
        m = self.make()
        x = (torch.rand(2, 256, 3), torch.rand(2, 256, 5))
        f_id = m(*x)["emb"].clone()
        with torch.no_grad():
            m.queries["mot"].add_(torch.randn_like(m.queries["mot"]))  # change only the motion queries
        out = m(*x)
        torch.testing.assert_close(out["emb"], f_id)                   # identity branch unaffected

    def test_orthogonality(self):
        from models.disenq import orthogonality
        torch.manual_seed(0)
        a, b = torch.randn(4096, 8), torch.randn(4096, 8)
        same, indep = orthogonality(a, a).item(), orthogonality(a, b).item()
        self.assertLess(indep, 0.1 * same)          # independent features are close to orthogonal
        self.assertAlmostEqual(orthogonality(a, -a).item(), same, places=5)  # sign-invariant


class FusionTests(unittest.TestCase):
    def test_convex_combination_and_init(self):
        from models.fusion import SimilarityFusion
        f = SimilarityFusion()
        ci, cm = torch.rand(5, 7) * 2 - 1, torch.rand(5, 7) * 2 - 1
        s, alpha = f(ci, cm)
        torch.testing.assert_close(alpha.sum(-1), torch.ones(5, 7))
        torch.testing.assert_close(s, 0.5 * ci + 0.5 * cm)  # zero-initialised: equal weights
        self.assertTrue(((s >= torch.minimum(ci, cm) - 1e-6) & (s <= torch.maximum(ci, cm) + 1e-6)).all())

    def test_pair_loss_trains_only_the_mlp(self):
        from models.fusion import SimilarityFusion
        torch.manual_seed(0)
        f = SimilarityFusion()
        f_id = torch.randn(12, 8, requires_grad=True)
        f_mot = torch.randn(12, 8, requires_grad=True)
        ids = torch.arange(4).repeat_interleave(3)
        loss, alpha = f.pair_loss(f_id.detach(), f_mot.detach(), ids)
        loss.backward()
        self.assertIsNone(f_id.grad)                       # features untouched (detached)
        self.assertIsNotNone(f.mlp[-1].weight.grad)
        self.assertAlmostEqual(alpha.sum().item(), 1.0, places=5)

    def test_identity_informative_pairs_learn_identity_weight(self):
        """If identity similarity separates people and motion is noise, alpha_id should grow."""
        from models.fusion import SimilarityFusion
        torch.manual_seed(0)
        f = SimilarityFusion()
        opt = torch.optim.Adam(f.parameters(), lr=0.05)
        ids = torch.arange(8).repeat_interleave(4)
        f_id = torch.nn.functional.one_hot(ids, 8).float() + 0.05 * torch.randn(32, 8)
        first = None
        for _ in range(300):
            f_mot = torch.randn(32, 8)
            loss, _ = f.pair_loss(f_id, f_mot, ids)
            first = loss.item() if first is None else first
            opt.zero_grad(); loss.backward(); opt.step()
        self.assertLess(loss.item(), 0.1 * first)
        zi = torch.nn.functional.normalize(f_id, dim=1)
        zm = torch.nn.functional.normalize(torch.randn(32, 8), dim=1)
        _, a = f(zi @ zi.t(), zm @ zm.t())
        pos = (ids[:, None] == ids[None, :]) & ~torch.eye(32, dtype=torch.bool)
        self.assertGreater(a[..., 0][pos].mean().item(), 0.9)  # trusts identity on same-person pairs

    def test_similarity_matches_forward(self):
        from models.fusion import SimilarityFusion
        f = SimilarityFusion()
        P = torch.nn.functional.normalize(torch.randn(5, 4), dim=1)
        G = torch.nn.functional.normalize(torch.randn(6, 4), dim=1)
        Pc, Gc = torch.cat([P, P], 1), torch.cat([G, G], 1)
        np.testing.assert_allclose(f.similarity(Pc, Gc, 4), (P @ G.t()).numpy(), rtol=1e-5, atol=1e-6)


if __name__ == "__main__":
    unittest.main()
