#!/usr/bin/env python3
"""Unit and numerical verification tests for Ling-3.2 Lipschitz-weighted ASVD."""

from __future__ import annotations

import math
import unittest

import torch

from asvd_kda_gates import (
    LING32_HIDDEN,
    LING32_KDA_WIDTH,
    asvd_factorize,
    benchmark_synthetic_ling32,
    compute_gate_jacobian_diag,
    compute_gram_cholesky,
    max_decay_lipschitz,
    tp4_gate_bytes_mb,
    waterfill_ranks,
)


class TestLing32Asvd(unittest.TestCase):
    def test_exact_decay_lipschitz_constant(self) -> None:
        lip, s_star = max_decay_lipschitz(-5.0)
        self.assertAlmostEqual(lip, 0.30196215, places=6)
        self.assertAlmostEqual(s_star, (7.0 - math.sqrt(29.0)) / 10.0, places=9)
        # Verify by dense grid search over u in [-20, 20].
        u = torch.linspace(-20.0, 20.0, 100_001, dtype=torch.float64)
        s = torch.sigmoid(u)
        grid_max = float(torch.max(5.0 * torch.exp(-5.0 * s) * s * (1.0 - s)))
        self.assertAlmostEqual(lip, grid_max, places=7)

    def test_eckart_young_exactness_and_balanced_factors(self) -> None:
        gen = torch.Generator().manual_seed(7)
        n, k, r = 128, 64, 16
        x = torch.randn((256, k), generator=gen)
        w = torch.randn((n, k), generator=gen)
        l_chol = compute_gram_cholesky(x, ridge=1e-4)
        d_diag = compute_gate_jacobian_diag(w, x, gate_kind="g")

        fac = asvd_factorize(w, l_chol=l_chol, d_diag=d_diag, rank=r)
        self.assertEqual(tuple(fac.a.shape), (n, r))
        self.assertEqual(tuple(fac.b.shape), (r, k))
        # Achieved weighted Frobenius error must match Eckart-Young tail to float32 tol.
        self.assertLess(
            abs(fac.weighted_fro_err - fac.theoretical_tail_err),
            1e-5 * (1.0 + fac.theoretical_tail_err),
        )
        # Exact rank-r matrix must reconstruct to ~0 error.
        w_lr = (
            torch.randn((n, r), generator=gen) @ torch.randn((r, k), generator=gen)
        )
        fac_lr = asvd_factorize(w_lr, l_chol=l_chol, d_diag=d_diag, rank=r)
        self.assertLess(fac_lr.weighted_fro_rel, 1e-5)

    def test_lipschitz_asvd_beats_unweighted_svd(self) -> None:
        # Compact problem with T_cal >= 2*K verifying D W L strictly beats unweighted SVD.
        rows, _ = benchmark_synthetic_ling32(
            ranks=(32, 64), n_out=512, k_in=256, n_tokens=1024, heads=4, seed=11
        )
        by_key = {(r.gate, r.method, r.rank): r for r in rows}
        for gate in ("f", "g"):
            for rank in (32, 64):
                unw = by_key[(gate, "unweighted_svd", rank)]
                asvd = by_key[(gate, "lipschitz_gram_asvd", rank)]
                self.assertLess(
                    asvd.weighted_fro_rel,
                    unw.weighted_fro_rel,
                    f"{gate} r={rank}: ASVD must beat unweighted weighted-Fro",
                )
                self.assertLess(
                    asvd.post_act_mse,
                    unw.post_act_mse,
                    f"{gate} r={rank}: ASVD must beat unweighted post-act MSE",
                )
                self.assertLess(
                    asvd.logit_proxy_kl,
                    unw.logit_proxy_kl,
                    f"{gate} r={rank}: ASVD must beat unweighted output KL",
                )

    def test_waterfill_rank_allocation_respects_budget_and_sensitivity(self) -> None:
        # 63 layers: early/late layers have slower spectral decay -> should get higher rank.
        spectra = []
        for l_idx in range(63):
            decay = 0.6 if (l_idx < 6 or l_idx >= 57) else 1.4
            s = 10.0 / ((1.0 + torch.arange(512, dtype=torch.float32) / 16.0) ** decay)
            spectra.append(s)
        ranks = waterfill_ranks(
            spectra, target_avg_rank=224, min_rank=64, max_rank=512, step=32
        )
        self.assertEqual(len(ranks), 63)
        self.assertLessEqual(sum(ranks), 224 * 63)
        self.assertTrue(all(r % 32 == 0 and 64 <= r <= 512 for r in ranks))
        edge_avg = sum(ranks[:6] + ranks[57:]) / 12.0
        mid_avg = sum(ranks[6:57]) / 51.0
        self.assertGreater(edge_avg, mid_avg)

    def test_tp4_byte_savings_exact_math(self) -> None:
        base_fg = 2.0 * tp4_gate_bytes_mb(None, LING32_KDA_WIDTH, LING32_HIDDEN)
        r256_fg = 2.0 * tp4_gate_bytes_mb(256, LING32_KDA_WIDTH, LING32_HIDDEN)
        r192_256_fg = tp4_gate_bytes_mb(
            192, LING32_KDA_WIDTH, LING32_HIDDEN
        ) + tp4_gate_bytes_mb(256, LING32_KDA_WIDTH, LING32_HIDDEN)
        # Exact byte counts: 63 * 2 * 2048 * 4096 * (33/32) = 1,089,994,752 B
        self.assertAlmostEqual(base_fg, 1089.994752, places=6)
        self.assertAlmostEqual(r256_fg, 204.374016, places=6)
        self.assertAlmostEqual(r192_256_fg, 178.827264, places=6)
        # -81.25% at r=256, -83.59% at (192, 256)
        red_256 = 1.0 - r256_fg / base_fg
        red_mix = 1.0 - r192_256_fg / base_fg
        self.assertTrue(math.isclose(red_256, 0.8125, rel_tol=1e-6))
        self.assertTrue(math.isclose(red_mix, 0.8359375, rel_tol=1e-6))


if __name__ == "__main__":
    unittest.main()
