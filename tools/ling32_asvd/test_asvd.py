#!/usr/bin/env python3
"""Unit and numerical verification tests for Ling-3.2 Lipschitz-weighted ASVD."""

from __future__ import annotations

import math
import unittest

import torch

from asvd_kda_gates import (
    LING32_HIDDEN,
    LING32_KDA_WIDTH,
    _exact_svd_scaled,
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
        # Reject tp=0 and non-divisible widths; handle partial MX blocks accurately.
        with self.assertRaises(ValueError):
            tp4_gate_bytes_mb(None, n_global=8192, k_in=4096, tp=0)
        with self.assertRaises(ValueError):
            tp4_gate_bytes_mb(None, n_global=8190, k_in=4096, tp=4)
        # Non-32-multiple rank=17 requires ceil(17/32)=1 scale byte per row of A_r.
        mb_17 = tp4_gate_bytes_mb(17, n_global=128, k_in=64, tp=4, layers=1)
        expected_bytes = 17 * (64 + 2) + 32 * (17 + 1)
        self.assertAlmostEqual(mb_17, expected_bytes / 1e6, places=9)

    def test_full_rank_small_singular_value_and_post_narrow_error(self) -> None:
        # Astra R1 MAJOR #4 counterexample: w=eye(257, float64), w[-1,-1]=1e-13,
        # D=L=I, rank=257 must preserve the 1e-13 mode instead of discarding it.
        w = torch.eye(257, dtype=torch.float64)
        w[-1, -1] = 1e-13
        eye = torch.eye(257, dtype=torch.float64)
        ones = torch.ones(257, dtype=torch.float64)
        fac = asvd_factorize(w, l_chol=eye, d_diag=ones, rank=257)
        self.assertEqual(fac.theoretical_tail_err, 0.0)
        self.assertLess(fac.weighted_fro_err, 1e-14)
        self.assertLess(float(torch.max(torch.abs(fac.a @ fac.b - w))), 1e-14)

        # Narrowed bf16 output must report post-narrowing error, not pre-narrowing float64.
        gen = torch.Generator().manual_seed(19)
        w_bf16 = torch.randn((64, 64), generator=gen, dtype=torch.bfloat16)
        fac_bf16 = asvd_factorize(w_bf16, l_chol=None, d_diag=None, rank=64)
        direct_err = float(
            torch.linalg.norm(
                w_bf16.to(torch.float64)
                - fac_bf16.a.to(torch.float64) @ fac_bf16.b.to(torch.float64),
                ord="fro",
            )
        )
        self.assertAlmostEqual(fac_bf16.weighted_fro_err, direct_err, places=12)
        self.assertGreater(fac_bf16.weighted_fro_err, 0.0)

        # Non-positive or non-finite D must be rejected before division.
        for bad_val in (0.0, -1.0, float("nan"), float("inf")):
            bad_d = torch.ones(64, dtype=torch.float64)
            bad_d[3] = bad_val
            with self.assertRaises(ValueError):
                asvd_factorize(w_bf16, l_chol=None, d_diag=bad_d, rank=16)

    def test_extreme_scales_and_lower_triangular_l_contract(self) -> None:
        # Astra R2 MINOR #4 counterexample: 1e-200 scale must not underflow Gram/norms.
        w_tiny = torch.eye(257, dtype=torch.float64) * 1e-200
        fac_tiny = asvd_factorize(w_tiny, l_chol=None, d_diag=None, rank=257)
        self.assertEqual(fac_tiny.theoretical_tail_err, 0.0)
        self.assertLess(fac_tiny.weighted_fro_rel, 1e-12)
        self.assertLess(float(torch.max(torch.abs(fac_tiny.a @ fac_tiny.b - w_tiny))), 1e-212)

        # Symmetric extreme scale 1e+200 must not overflow Gram/norms.
        w_huge = torch.eye(257, dtype=torch.float64) * 1e200
        fac_huge = asvd_factorize(w_huge, l_chol=None, d_diag=None, rank=257)
        self.assertEqual(fac_huge.theoretical_tail_err, 0.0)
        self.assertLess(fac_huge.weighted_fro_rel, 1e-12)

        # Astra R3 MINOR #4 counterexample: near-DBL_MAX relative error must stay 0.5.
        w_max = torch.eye(4, dtype=torch.float64) * 1e308
        fac_max = asvd_factorize(w_max, l_chol=None, d_diag=None, rank=3)
        self.assertAlmostEqual(fac_max.weighted_fro_err, 1e308, delta=1e296)
        self.assertAlmostEqual(fac_max.weighted_fro_rel, 0.5, places=12)

        # Astra R4 & R5 MINOR: rank-1 all-1e308 direct and scaled-cache sweep paths.
        w_r1 = torch.full((2, 2), 1e308, dtype=torch.float64)
        for cache in (None, _exact_svd_scaled(w_r1, rank=1)):
            fac_r1 = asvd_factorize(w_r1, l_chol=None, d_diag=None, rank=1, precomputed_svd=cache)
            self.assertTrue(torch.isfinite(fac_r1.a).all() and torch.isfinite(fac_r1.b).all())
            self.assertLess(fac_r1.weighted_fro_rel, 1e-12)
            self.assertEqual(fac_r1.theoretical_tail_err, 0.0)

        # Astra R5 MINOR: wide dynamic-range unscaled precomputed SVD preserves small mode.
        s_wide = torch.tensor([1e200, 1e-150], dtype=torch.float64)
        w_wide = torch.diag(s_wide)
        eye2 = torch.eye(2, dtype=torch.float64)
        fac_w1 = asvd_factorize(
            w_wide, l_chol=None, d_diag=None, rank=1, precomputed_svd=(eye2, s_wide, eye2)
        )
        self.assertAlmostEqual(fac_w1.theoretical_tail_err, 1e-150, delta=1e-162)
        self.assertAlmostEqual(fac_w1.weighted_fro_err, 1e-150, delta=1e-162)
        self.assertTrue(torch.equal(fac_w1.singular_values, s_wide))
        fac_w2 = asvd_factorize(
            w_wide, l_chol=None, d_diag=None, rank=2, precomputed_svd=(eye2, s_wide, eye2)
        )
        recon_w2 = fac_w2.a @ fac_w2.b
        self.assertAlmostEqual(float(recon_w2[0, 0]), 1e200, delta=1e188)
        self.assertAlmostEqual(float(recon_w2[1, 1]), 1e-150, delta=1e-162)
        self.assertEqual(fac_w2.theoretical_tail_err, 0.0)
        self.assertTrue(torch.equal(fac_w2.singular_values, s_wide))

        # Astra R6 MINOR: equivalent 3-tuple and 4-tuple caches must match at extreme scales.
        eye3 = torch.eye(3, dtype=torch.float64)
        s_hi = torch.full((3,), 1.5e308, dtype=torch.float64)
        k_lo = 1e-308
        s_lo = torch.full((3,), 1e-308, dtype=torch.float64)
        k_hi = 1.5e308
        w_eq = torch.diag(s_hi * k_lo)
        ref_eq = asvd_factorize(
            w_eq, l_chol=None, d_diag=None, rank=1, precomputed_svd=(eye3, s_hi * k_lo, eye3)
        )
        for cache in ((eye3, s_hi, eye3, k_lo), (eye3, s_lo, eye3, k_hi)):
            got_eq = asvd_factorize(w_eq, l_chol=None, d_diag=None, rank=1, precomputed_svd=cache)
            self.assertAlmostEqual(got_eq.theoretical_tail_err, ref_eq.theoretical_tail_err, places=12)
            self.assertAlmostEqual(got_eq.weighted_fro_rel, ref_eq.weighted_fro_rel, places=12)
            self.assertAlmostEqual(got_eq.weighted_fro_err, ref_eq.weighted_fro_err, places=12)

        # Astra R3, R4 & R5 MINOR: exact waterfill ordering across scales and near ties.
        self.assertEqual(
            waterfill_ranks(
                [
                    torch.tensor([1.0, 0.0], dtype=torch.float64),
                    torch.tensor([1.0, 1e-8], dtype=torch.float64),
                ],
                target_avg_rank=1,
                min_rank=0,
                max_rank=2,
                step=2,
            ),
            [0, 2],
        )
        for exp in (-700, 0, 700):
            base = math.ldexp(1.0, exp)
            tiny = math.ldexp(1.0, exp - 100)
            self.assertEqual(
                waterfill_ranks(
                    [
                        torch.tensor([base, 0.0], dtype=torch.float64),
                        torch.tensor([base, tiny], dtype=torch.float64),
                    ],
                    target_avg_rank=1,
                    min_rank=0,
                    max_rank=2,
                    step=2,
                ),
                [0, 2],
                f"near-tie exp={exp}",
            )
        for scale in (1e-200, 1.0, 1e200):
            s_a = torch.tensor([1.0, 1.0], dtype=torch.float64) * scale
            s_b = torch.tensor([2.0, 2.0], dtype=torch.float64) * scale
            got = waterfill_ranks([s_a, s_b], target_avg_rank=1, min_rank=0, max_rank=2, step=1)
            self.assertEqual(got, [0, 2], f"scale={scale}: got {got}")
        for exp in (-700, 0, 700):
            a = math.ldexp(1.0, exp)
            b = math.nextafter(a, math.inf)
            got = waterfill_ranks(
                [
                    torch.tensor([a, a], dtype=torch.float64),
                    torch.tensor([b, b], dtype=torch.float64),
                ],
                target_avg_rank=1,
                min_rank=0,
                max_rank=2,
                step=1,
            )
            self.assertEqual(got, [0, 2], f"exp={exp}: got {got}")
        # Mixed-scale spectra must still distinguish 1e-200 vs 2e-200 after saturating 1.0.
        mixed = [
            torch.tensor([1.0, 0.0], dtype=torch.float64),
            torch.tensor([1e-200, 1e-200], dtype=torch.float64),
            torch.tensor([2e-200, 2e-200], dtype=torch.float64),
        ]
        self.assertEqual(
            waterfill_ranks(mixed, target_avg_rank=1, min_rank=0, max_rank=2, step=1),
            [1, 0, 2],
        )

        # Narrowed float16 factor underflow to zero must report true relative error 1.0.
        w_f16 = torch.eye(16, dtype=torch.float16) * (2.0**-14)
        d_big = torch.full((16,), 1e11, dtype=torch.float64)
        fac_u = asvd_factorize(w_f16, l_chol=None, d_diag=d_big, rank=16)
        self.assertEqual(float(fac_u.a.abs().max()), 0.0)
        self.assertTrue(torch.isfinite(fac_u.b).all())
        self.assertAlmostEqual(fac_u.weighted_fro_rel, 1.0, places=6)

        # Non-triangular L (e.g. 2x2 all-ones, singular) must be rejected.
        w_small = torch.eye(4, dtype=torch.float64)
        bad_l = torch.ones((4, 4), dtype=torch.float64)
        with self.assertRaises(ValueError):
            asvd_factorize(w_small, l_chol=bad_l, d_diag=None, rank=2)

    def test_waterfill_rejects_invalid_and_hanging_inputs(self) -> None:
        # Astra R1 MAJOR #7 counterexample: step=0 must raise, never hang.
        spec = [torch.linspace(10.0, 1.0, 128)]
        with self.assertRaises(ValueError):
            waterfill_ranks(spec, target_avg_rank=64, min_rank=64, max_rank=128, step=0)
        with self.assertRaises(ValueError):
            waterfill_ranks(spec, target_avg_rank=64, min_rank=64, max_rank=128, step=-32)
        # Initial min_rank exceeding spectrum length must be rejected.
        short_spec = [torch.linspace(10.0, 1.0, 32)]
        with self.assertRaises(ValueError):
            waterfill_ranks(
                short_spec, target_avg_rank=64, min_rank=64, max_rank=128, step=32
            )
        # Misaligned bounds must be rejected.
        with self.assertRaises(ValueError):
            waterfill_ranks(spec, target_avg_rank=64, min_rank=30, max_rank=128, step=32)


if __name__ == "__main__":
    unittest.main()
