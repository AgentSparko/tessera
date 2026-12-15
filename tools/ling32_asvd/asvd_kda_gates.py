#!/usr/bin/env python3
"""Lipschitz- and Gram-weighted ASVD (D W C_x^{1/2}) for Ling-3.2-Flash KDA gates.

Ling-3.2-Flash sets `no_kda_lora = true`, storing full-rank [4096, 8192]
projections for both KDA decay gate (`f_proj`) and output gate (`g_proj`) across
all 63 KDA layers (1,090.0 MB/step/rank in MXINT8 at TP=4).

Given calibration activations X in R^{T x K}, uncentered covariance
C_x = (1/T) X^T X + ridge * I = L L^T, and output-channel Jacobian sensitivity
D = diag(sqrt(E[phi'(z_i)^2])), the first-order post-nonlinearity output MSE is:

    E[||phi(W x) - phi(W_hat x)||_2^2] ~= ||D (W - W_hat) L||_F^2

By the Eckart-Young-Mirsky theorem, the unique rank-r global minimizer is
closed-form from the truncated SVD M = D W L = U S V^T:

    A_r = D^{-1} U_r S_r^{1/2}   in R^{N x r}
    B_r = S_r^{1/2} V_r^T L^{-1} in R^{r x K}

so W_hat = A_r B_r (or in Tessera's [in, out] convention: x @ B_r^T @ A_r^T).
"""

from __future__ import annotations

import argparse
import json
import math
from dataclasses import dataclass, asdict
from typing import Dict, List, Literal, Optional, Sequence, Tuple

import torch

GateKind = Literal["f", "g"]

# Ling-3.2-Flash released geometry (`engine/models/moe/src/bailing.rs`).
LING32_HIDDEN = 4096
LING32_HEADS = 64
LING32_HEAD_DIM = 128
LING32_KDA_WIDTH = LING32_HEADS * LING32_HEAD_DIM  # 8192
LING32_KDA_LAYERS = 63
LING32_GATE_LOWER = -5.0
MXINT8_BYTES_PER_ELEM = 33.0 / 32.0  # 1B E8M0 + 32B int8 per 32 elements


@dataclass
class AsvdFactors:
    """Balanced rank-r factorization W_hat = A @ B (W in [N, K])."""

    a: torch.Tensor  # [N, r]
    b: torch.Tensor  # [r, K]
    singular_values: torch.Tensor  # [min(N, K)] of M = D W L
    weighted_fro_err: float
    theoretical_tail_err: float
    weighted_fro_rel: float


@dataclass
class GateEvalRow:
    """Exact evaluation metrics for one method and rank."""

    gate: str
    method: str
    rank: int
    weighted_fro_rel: float
    theoretical_tail_rel: float
    post_act_mse: float
    post_act_rel_rmse: float
    gate_bernoulli_kl: float
    logit_proxy_kl: float
    tp4_mxint8_mb_63layers_single_gate: float
    byte_reduction_pct: float


def max_decay_lipschitz(lower: float = LING32_GATE_LOWER) -> Tuple[float, float]:
    """Exact max_{s in (0,1)} |d/du exp(lower * sigmoid(u))| and argmax s*.

    For lower = -5.0, max = 0.30196215... at s* ~= 0.161504.
    """
    # Derivative w.r.t. u is lower * exp(lower * s) * s * (1 - s).
    # Stationary point in s satisfies: 1 - 2s + lower * s * (1 - s) = 0
    # => (-lower) s^2 + (lower - 2) s + 1 = 0.
    a_coef = -lower
    b_coef = lower - 2.0
    c_coef = 1.0
    disc = b_coef * b_coef - 4.0 * a_coef * c_coef
    s_star = (-b_coef - math.sqrt(disc)) / (2.0 * a_coef)
    lip = abs(lower) * math.exp(lower * s_star) * s_star * (1.0 - s_star)
    return lip, s_star


def compute_gram_cholesky(
    x: torch.Tensor,
    ridge: float = 1e-4,
    shrinkage: Optional[float] = None,
) -> torch.Tensor:
    """Compute Cholesky factor L of uncentered Gram C_x = (1/T) X^T X + reg.

    When T < 2*K, applies shrinkage toward diag(C_x) automatically unless
    explicitly overridden, preventing L^{-1} nullspace amplification on
    out-of-sample tokens.

    Args:
        x: Calibration activations of shape [T, K].
        ridge: Relative diagonal damping scaled by mean(diag(C_x)).
        shrinkage: Optional shrinkage in [0, 1] toward diag(C_x); None = auto.

    Returns:
        Lower-triangular L of shape [K, K] in float64 with C_x = L L^T.
    """
    x64 = x.to(dtype=torch.float64)
    t, k = x64.shape
    gram = (x64.T @ x64) / float(t)
    diag = torch.diagonal(gram).clone()
    if shrinkage is None:
        # Smooth empirical-Bayes shrinkage when sample count is near/below K.
        shrink = 0.0 if t >= 2 * k else min(0.85, float(k) / float(k + t))
    else:
        shrink = float(shrinkage)
    if shrink > 0.0:
        gram = (1.0 - shrink) * gram + shrink * torch.diag(diag)
    scale = float(diag.mean().clamp_min(1e-12))
    gram = gram + (ridge * scale) * torch.eye(k, dtype=torch.float64, device=x.device)
    return torch.linalg.cholesky(gram)


def apply_gate_nonlinearity(
    z: torch.Tensor,
    gate_kind: GateKind,
    dt_bias: Optional[torch.Tensor] = None,
    a_log: Optional[torch.Tensor] = None,
    head_dim: int = LING32_HEAD_DIM,
    lower: float = LING32_GATE_LOWER,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Compute gate output phi(z) and exact elementwise derivative |d phi / d z|.

    For `g`: phi(z) = sigmoid(z), |phi'(z)| = s * (1 - s) <= 0.25.
    For `f`: phi(z) = exp(lower * sigmoid(exp(a_log) * (z + dt_bias))),
             |phi'(z)| = |lower| * exp(a_log) * phi(z) * s * (1 - s).
    """
    z64 = z.to(dtype=torch.float64)
    if gate_kind == "g":
        s = torch.sigmoid(z64)
        deriv = s * (1.0 - s)
        return s, deriv
    if gate_kind == "f":
        n = z64.shape[-1]
        z_shift = z64 if dt_bias is None else (z64 + dt_bias.to(dtype=torch.float64))
        if a_log is not None:
            a_exp = torch.exp(a_log.to(dtype=torch.float64)).repeat_interleave(head_dim)
            if a_exp.numel() != n:
                raise ValueError(
                    f"a_log expanded length {a_exp.numel()} != output dim {n}"
                )
        else:
            a_exp = torch.ones(n, dtype=torch.float64, device=z.device)
        u = z_shift * a_exp
        s = torch.sigmoid(u)
        m = torch.exp(lower * s)
        deriv = abs(lower) * a_exp * m * s * (1.0 - s)
        return m, deriv
    raise ValueError(f"unsupported gate_kind: {gate_kind}")


def compute_gate_jacobian_diag(
    w: torch.Tensor,
    x: torch.Tensor,
    gate_kind: GateKind,
    dt_bias: Optional[torch.Tensor] = None,
    a_log: Optional[torch.Tensor] = None,
    head_dim: int = LING32_HEAD_DIM,
    lower: float = LING32_GATE_LOWER,
    eps_d: float = 1e-4,
) -> torch.Tensor:
    """Compute diagonal output-channel RMS Jacobian sensitivity D in R^N.

    D_i = max(sqrt(E_t[(d phi_i / d z_i)^2]), eps_d).
    """
    z = x.to(dtype=torch.float64) @ w.to(dtype=torch.float64).T
    _, deriv = apply_gate_nonlinearity(
        z,
        gate_kind=gate_kind,
        dt_bias=dt_bias,
        a_log=a_log,
        head_dim=head_dim,
        lower=lower,
    )
    rms = torch.sqrt(torch.mean(deriv * deriv, dim=0))
    return rms.clamp_min(eps_d)


def exact_svd_tall(m: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Exact thin SVD M = U diag(S) V^T optimized for N >= K via M^T M eigendecomp.

    For Ling-3.2's [8192, 4096] KDA gate matrices, forming G = M^T M in [4096, 4096]
    and running symmetric `eigh` is ~4x faster on CPU than full rectangular SVD
    while returning the exact singular spectrum and top singular vectors.
    For small matrices (min(N, K) <= 256) or N < K, falls back to direct `linalg.svd`.
    """
    n, k = m.shape
    if n < k or min(n, k) <= 256:
        u, s, vh = torch.linalg.svd(m, full_matrices=False)
        return u, s, vh.T
    # Float64 Gram eigendecomposition preserves full accuracy for top singular vectors.
    m64 = m.to(dtype=torch.float64)
    gram = m64.T @ m64
    evals, evecs = torch.linalg.eigh(gram)
    evals = torch.flip(evals, dims=[0]).clamp_min(0.0)
    v = torch.flip(evecs, dims=[1])
    s = torch.sqrt(evals)
    # Compute U = M V S^{-1} safely for nonzero singular values.
    tol = float(s[0]) * 1e-12 if s.numel() > 0 else 0.0
    inv_s = torch.where(s > tol, 1.0 / s.clamp_min(1e-30), torch.zeros_like(s))
    u = (m64 @ v) * inv_s.unsqueeze(0)
    return u, s, v


def asvd_factorize(
    w: torch.Tensor,
    l_chol: Optional[torch.Tensor],
    d_diag: Optional[torch.Tensor],
    rank: int,
    precomputed_svd: Optional[Tuple[torch.Tensor, torch.Tensor, torch.Tensor]] = None,
) -> AsvdFactors:
    """Closed-form Eckart-Young rank-r factorization of M = D W L.

    Args:
        w: Weight matrix of shape [N, K] (PyTorch Linear convention: y = x @ W^T).
        l_chol: Lower-triangular Cholesky factor L of C_x ([K, K]), or None for I.
        d_diag: Diagonal Jacobian weights D ([N]), or None for 1.
        rank: Target bottleneck rank r <= min(N, K).
        precomputed_svd: Optional (U, S, V) of M = D W L to sweep multiple ranks fast.

    Returns:
        AsvdFactors with balanced factors A in [N, r], B in [r, K] so W_hat = A @ B.
    """
    w64 = w.to(dtype=torch.float64)
    n, k = w64.shape
    if not (1 <= rank <= min(n, k)):
        raise ValueError(f"rank={rank} must be in [1, {min(n, k)}]")

    d64 = (
        torch.ones(n, dtype=torch.float64, device=w.device)
        if d_diag is None
        else d_diag.to(dtype=torch.float64)
    )
    if precomputed_svd is None:
        mw = w64 if l_chol is None else (w64 @ l_chol.to(dtype=torch.float64))
        m = mw * d64.unsqueeze(1)
        u, s, v = exact_svd_tall(m)
    else:
        u, s, v = precomputed_svd

    u_r = u[:, :rank]
    s_r = s[:rank]
    v_r = v[:, :rank]
    sqrt_s = torch.sqrt(s_r.clamp_min(0.0))

    # A_r = D^{-1} U_r S_r^{1/2}
    a_r = (u_r * sqrt_s.unsqueeze(0)) / d64.unsqueeze(1)

    # B_r = S_r^{1/2} V_r^T L^{-1}  <=>  L^T B_r^T = V_r S_r^{1/2}
    rhs = v_r * sqrt_s.unsqueeze(0)  # [K, r]
    if l_chol is None:
        b_r = rhs.T
    else:
        b_t = torch.linalg.solve_triangular(
            l_chol.to(dtype=torch.float64).T, rhs, upper=True
        )
        b_r = b_t.T

    # Exact theoretical tail error from Eckart-Young-Mirsky.
    total_energy = float(torch.sum(s * s))
    tail_energy = float(torch.sum(s[rank:] * s[rank:])) if rank < s.numel() else 0.0
    theoretical_tail_err = math.sqrt(max(tail_energy, 0.0))

    # Direct verification of ||D (W - A_r B_r) L||_F without materializing huge error twice.
    w_hat = a_r @ b_r
    diff = w64 - w_hat
    diff_l = diff if l_chol is None else (diff @ l_chol.to(dtype=torch.float64))
    weighted_fro_err = float(torch.linalg.norm(diff_l * d64.unsqueeze(1), ord="fro"))
    weighted_fro_rel = weighted_fro_err / math.sqrt(max(total_energy, 1e-30))

    return AsvdFactors(
        a=a_r.to(dtype=w.dtype),
        b=b_r.to(dtype=w.dtype),
        singular_values=s.to(dtype=torch.float32),
        weighted_fro_err=weighted_fro_err,
        theoretical_tail_err=theoretical_tail_err,
        weighted_fro_rel=weighted_fro_rel,
    )


def waterfill_ranks(
    spectra: Sequence[torch.Tensor],
    target_avg_rank: int,
    min_rank: int = 64,
    max_rank: int = 512,
    step: int = 32,
) -> List[int]:
    """Lagrangian water-filling per-layer rank allocation across KDA layers.

    Minimizes sum_l sum_{j >= r_l} sigma_{l, j}^2 subject to
    mean(r_l) <= target_avg_rank, with each r_l aligned to `step`.
    """
    n_layers = len(spectra)
    if n_layers == 0:
        return []
    budget = target_avg_rank * n_layers
    ranks = [min_rank for _ in range(n_layers)]
    used = min_rank * n_layers
    if used > budget:
        raise ValueError(
            f"min_rank={min_rank} exceeds target_avg_rank={target_avg_rank}"
        )

    # Greedy exact marginal energy gain per `step`-rank increment (optimal since
    # singular values are monotonically non-increasing -> concave objective).
    sq_spectra = [(s.to(dtype=torch.float64) ** 2).tolist() for s in spectra]
    while used + step <= budget:
        best_l = -1
        best_gain = -1.0
        for l_idx, sq in enumerate(sq_spectra):
            r = ranks[l_idx]
            if r + step > max_rank or r + step > len(sq):
                continue
            gain = sum(sq[r : r + step])
            if gain > best_gain:
                best_gain = gain
                best_l = l_idx
        if best_l < 0:
            break
        ranks[best_l] += step
        used += step
    return ranks


def tp4_gate_bytes_mb(
    rank: Optional[int],
    n_global: int = LING32_KDA_WIDTH,
    k_in: int = LING32_HIDDEN,
    tp: int = 4,
    layers: int = LING32_KDA_LAYERS,
) -> float:
    """Exact per-rank MXINT8 MB/step for ONE KDA gate (`f` or `g`) across 63 layers.

    Full-rank (rank=None): each rank holds [n_global/tp, k_in] = [2048, 4096].
    Factored (rank=r): B_r ([r, k_in]) replicated + A_r ([n_global/tp, r]) sharded,
    requiring ZERO extra all-reduce.
    """
    n_local = n_global // tp
    if rank is None:
        elems = n_local * k_in
    else:
        elems = rank * k_in + n_local * rank
    total_bytes = layers * elems * MXINT8_BYTES_PER_ELEM
    return total_bytes / 1e6


def bernoulli_kl(p: torch.Tensor, q: torch.Tensor, eps: float = 1e-7) -> float:
    """Mean elementwise Bernoulli KL D_KL(Ber(p) || Ber(q)) in nats."""
    p64 = p.to(dtype=torch.float64).clamp(eps, 1.0 - eps)
    q64 = q.to(dtype=torch.float64).clamp(eps, 1.0 - eps)
    kl = p64 * torch.log(p64 / q64) + (1.0 - p64) * torch.log((1.0 - p64) / (1.0 - q64))
    return float(kl.mean().clamp_min(0.0))


def softmax_proxy_kl(
    y_ref: torch.Tensor,
    y_hat: torch.Tensor,
    proj: torch.Tensor,
) -> float:
    """Downstream output-KL proxy D_KL(softmax(y_ref P) || softmax(y_hat P))."""
    logits_ref = y_ref.to(dtype=torch.float64) @ proj.to(dtype=torch.float64)
    logits_hat = y_hat.to(dtype=torch.float64) @ proj.to(dtype=torch.float64)
    log_p = torch.log_softmax(logits_ref, dim=-1)
    log_q = torch.log_softmax(logits_hat, dim=-1)
    p = torch.exp(log_p)
    kl = torch.sum(p * (log_p - log_q), dim=-1)
    return float(kl.mean().clamp_min(0.0))


def make_synthetic_ling_gate_problem(
    n_out: int = LING32_KDA_WIDTH,
    k_in: int = LING32_HIDDEN,
    n_tokens: int = 1024,
    heads: int = LING32_HEADS,
    seed: int = 42,
) -> Dict[str, torch.Tensor]:
    """Generate realistic Ling-3.2-dimension [4096, 8192] KDA gate benchmark data.

    Models:
    - Anisotropic post-RMSNorm activations X (power-law covariance decay)
    - Low-rank-dominant + decaying spectral tail gate matrices W_f, W_g with
      realistic pre-activation scale (std ~ 1.5-2.5)
    - Realistic per-head a_log in [-1.8, 0.8] and dt_bias creating a realistic
      mix of active and deeply saturated sigmoid channels
    """
    gen = torch.Generator().manual_seed(seed)

    # Anisotropic activation covariance: top modes carry higher variance (typical RMSNorm).
    idx_k = torch.arange(k_in, dtype=torch.float32)
    act_std = 1.0 / ((1.0 + idx_k / 32.0) ** 0.70)
    x_raw = torch.randn((n_tokens, k_in), generator=gen) * act_std.unsqueeze(0)
    x = x_raw / (x_raw.pow(2).mean(dim=-1, keepdim=True).sqrt().clamp_min(1e-6))

    # Realistic KDA gate matrices: core low-rank modulation + decaying spectral tail.
    core_r = min(128, k_in // 4)
    tail_r = min(512, k_in)

    def build_gate_matrix(scale: float, s_offset: int) -> torch.Tensor:
        g = torch.Generator().manual_seed(seed + s_offset)
        u_core = torch.randn((n_out, core_r), generator=g)
        v_core = torch.randn((core_r, k_in), generator=g) / math.sqrt(k_in)
        s_core = (scale * 0.45) / (
            (1.0 + torch.arange(core_r, dtype=torch.float32) / 16.0) ** 1.15
        )

        u_tail = torch.randn((n_out, tail_r), generator=g)
        v_tail = torch.randn((tail_r, k_in), generator=g) / math.sqrt(k_in)
        s_tail = (scale * 0.04) / (
            (1.0 + torch.arange(tail_r, dtype=torch.float32) / 64.0) ** 0.85
        )

        return (u_core * s_core.unsqueeze(0)) @ v_core + (
            u_tail * s_tail.unsqueeze(0)
        ) @ v_tail

    w_f = build_gate_matrix(scale=1.0, s_offset=101)
    w_g = build_gate_matrix(scale=1.0, s_offset=202)

    # Per-head log decay sensitivity (heterogeneous fast vs slow memory heads).
    a_log = torch.linspace(-1.8, 0.8, heads, dtype=torch.float32)
    # dt_bias biases a subset of channels into saturation (small |sigma'(u)|).
    dt_bias = torch.randn((n_out,), generator=gen) * 1.4 - 0.4

    # High-magnitude weight modes on low-variance input / saturated output rows
    # (exact regime where unweighted SVD wastes rank while D W L ignores them).
    sat_rows = (torch.arange(n_out) % 4 == 0).to(dtype=torch.float32)
    w_g = w_g + (sat_rows.unsqueeze(1) * 0.06) * torch.randn(
        (n_out, k_in), generator=gen
    )
    dt_bias = dt_bias + sat_rows * 4.5
    w_f = w_f + (sat_rows.unsqueeze(1) * 0.05) * torch.randn(
        (n_out, k_in), generator=gen
    )

    # Downstream projection for softmax KL proxy (maps N_out -> 256 vocab proxy logits).
    proj = torch.randn((n_out, 256), generator=gen) / math.sqrt(n_out)

    return {
        "x": x,
        "w_f": w_f,
        "w_g": w_g,
        "a_log": a_log,
        "dt_bias": dt_bias,
        "proj": proj,
    }


def benchmark_synthetic_ling32(
    ranks: Sequence[int] = (128, 256, 384),
    n_out: int = LING32_KDA_WIDTH,
    k_in: int = LING32_HIDDEN,
    n_tokens: int = 512,
    heads: int = LING32_HEADS,
    seed: int = 42,
) -> Tuple[List[GateEvalRow], Dict[str, float]]:
    """Run full verification across ranks r in {128, 256, 384} on Ling dimensions."""
    prob = make_synthetic_ling_gate_problem(
        n_out=n_out, k_in=k_in, n_tokens=n_tokens, heads=heads, seed=seed
    )
    x = prob["x"]
    proj = prob["proj"]
    head_dim = n_out // heads
    l_chol = compute_gram_cholesky(x, ridge=1e-5)

    # Hold out second half of tokens for out-of-sample evaluation.
    t_cal = n_tokens // 2
    x_cal = x[:t_cal]
    x_val = x[t_cal:]
    l_cal = compute_gram_cholesky(x_cal, ridge=1e-5)

    rows: List[GateEvalRow] = []
    baseline_mb = tp4_gate_bytes_mb(None, n_global=n_out, k_in=k_in)

    for gate_kind, w_key in (("f", "w_f"), ("g", "w_g")):
        w = prob[w_key]
        dt_bias = prob["dt_bias"] if gate_kind == "f" else None
        a_log = prob["a_log"] if gate_kind == "f" else None

        d_true = compute_gate_jacobian_diag(
            w,
            x_cal,
            gate_kind=gate_kind,
            dt_bias=dt_bias,
            a_log=a_log,
            head_dim=head_dim,
        )

        # Reference post-nonlinearity output on validation activations.
        z_ref = x_val.to(dtype=torch.float64) @ w.to(dtype=torch.float64).T
        y_ref, _ = apply_gate_nonlinearity(
            z_ref,
            gate_kind=gate_kind,
            dt_bias=dt_bias,
            a_log=a_log,
            head_dim=head_dim,
        )
        y_ref_norm = float(torch.linalg.norm(y_ref, ord="fro"))
        # Gate probability for Bernoulli KL (sigmoid output in (0, 1)).
        p_ref = (
            y_ref
            if gate_kind == "g"
            else torch.sigmoid(
                (z_ref + dt_bias.to(dtype=torch.float64))
                * torch.exp(a_log.to(dtype=torch.float64)).repeat_interleave(head_dim)
            )
        )

        # Precompute SVDs for all 3 methods so sweeping ranks is fast.
        w64 = w.to(dtype=torch.float64)
        methods: List[Tuple[str, Optional[torch.Tensor], Optional[torch.Tensor]]] = [
            ("unweighted_svd", None, None),
            ("gram_asvd", l_cal, None),
            ("lipschitz_gram_asvd", l_cal, d_true),
        ]
        # True weighted reference norm under D_true, L_cal for apples-to-apples comparison.
        m_true_norm = float(
            torch.linalg.norm((w64 @ l_cal) * d_true.unsqueeze(1), ord="fro")
        )

        for method_name, l_use, d_use in methods:
            m_mat = w64 if l_use is None else (w64 @ l_use)
            if d_use is not None:
                m_mat = m_mat * d_use.unsqueeze(1)
            svd_cache = exact_svd_tall(m_mat)

            for r in ranks:
                fac = asvd_factorize(
                    w, l_chol=l_use, d_diag=d_use, rank=r, precomputed_svd=svd_cache
                )
                # Evaluate true weighted Frobenius error under (D_true, L_cal).
                w_hat = fac.a.to(dtype=torch.float64) @ fac.b.to(dtype=torch.float64)
                true_w_err = float(
                    torch.linalg.norm(
                        ((w64 - w_hat) @ l_cal) * d_true.unsqueeze(1), ord="fro"
                    )
                )
                true_w_rel = true_w_err / max(m_true_norm, 1e-30)

                z_hat = (
                    (x_val.to(dtype=torch.float64) @ fac.b.to(dtype=torch.float64).T)
                    @ fac.a.to(dtype=torch.float64).T
                )
                y_hat, _ = apply_gate_nonlinearity(
                    z_hat,
                    gate_kind=gate_kind,
                    dt_bias=dt_bias,
                    a_log=a_log,
                    head_dim=head_dim,
                )
                diff_y = y_ref - y_hat
                post_mse = float(torch.mean(diff_y * diff_y))
                post_rel_rmse = float(torch.linalg.norm(diff_y, ord="fro")) / max(
                    y_ref_norm, 1e-30
                )
                p_hat = (
                    y_hat
                    if gate_kind == "g"
                    else torch.sigmoid(
                        (z_hat + dt_bias.to(dtype=torch.float64))
                        * torch.exp(a_log.to(dtype=torch.float64)).repeat_interleave(
                            head_dim
                        )
                    )
                )
                b_kl = bernoulli_kl(p_ref, p_hat)
                l_kl = softmax_proxy_kl(y_ref, y_hat, proj)

                mb = tp4_gate_bytes_mb(r, n_global=n_out, k_in=k_in)
                red_pct = 100.0 * (1.0 - mb / baseline_mb)
                rows.append(
                    GateEvalRow(
                        gate=gate_kind,
                        method=method_name,
                        rank=r,
                        weighted_fro_rel=true_w_rel,
                        theoretical_tail_rel=fac.theoretical_tail_err
                        / max(m_true_norm, 1e-30)
                        if method_name == "lipschitz_gram_asvd"
                        else float("nan"),
                        post_act_mse=post_mse,
                        post_act_rel_rmse=post_rel_rmse,
                        gate_bernoulli_kl=b_kl,
                        logit_proxy_kl=l_kl,
                        tp4_mxint8_mb_63layers_single_gate=mb,
                        byte_reduction_pct=red_pct,
                    )
                )

    lip_f, s_star = max_decay_lipschitz(LING32_GATE_LOWER)
    meta = {
        "n_out": float(n_out),
        "k_in": float(k_in),
        "baseline_fg_tp4_mxint8_mb": 2.0 * baseline_mb,
        "r256_fg_tp4_mxint8_mb": 2.0 * tp4_gate_bytes_mb(256, n_global=n_out, k_in=k_in),
        "r192_256_fg_tp4_mxint8_mb": tp4_gate_bytes_mb(192, n_global=n_out, k_in=k_in)
        + tp4_gate_bytes_mb(256, n_global=n_out, k_in=k_in),
        "max_decay_lipschitz": lip_f,
        "decay_lipschitz_argmax_sigmoid": s_star,
        "gram_cond_proxy": float(torch.linalg.cond(l_chol)),
    }
    return rows, meta


def format_report(rows: Sequence[GateEvalRow], meta: Dict[str, float]) -> str:
    lines = [
        "=== Ling-3.2-Flash Lipschitz-Weighted ASVD (D W C_x^{1/2}) Benchmark ===",
        f"Shape: [K={int(meta['k_in'])}, N={int(meta['n_out'])}]  "
        f"Max |d/du exp(-5*sigma(u))| = {meta['max_decay_lipschitz']:.6f} "
        f"(at sigma={meta['decay_lipschitz_argmax_sigmoid']:.6f})",
        f"TP=4 MXINT8 63L (f+g): baseline = {meta['baseline_fg_tp4_mxint8_mb']:.2f} MB | "
        f"r=256 = {meta['r256_fg_tp4_mxint8_mb']:.2f} MB "
        f"(-{100.0 * (1.0 - meta['r256_fg_tp4_mxint8_mb'] / meta['baseline_fg_tp4_mxint8_mb']):.2f}%) | "
        f"r_f=192,r_g=256 = {meta['r192_256_fg_tp4_mxint8_mb']:.2f} MB "
        f"(-{100.0 * (1.0 - meta['r192_256_fg_tp4_mxint8_mb'] / meta['baseline_fg_tp4_mxint8_mb']):.2f}%)",
        "",
        f"{'gate':<4} {'method':<21} {'rank':>4} {'wFro_rel':>10} {'post_MSE':>11} "
        f"{'post_rRMSE':>11} {'Ber_KL':>11} {'Logit_KL':>11} {'MB(1g)':>8} {'save%':>7}",
        "-" * 108,
    ]
    for r in rows:
        lines.append(
            f"{r.gate:<4} {r.method:<21} {r.rank:>4d} {r.weighted_fro_rel:>10.6f} "
            f"{r.post_act_mse:>11.3e} {r.post_act_rel_rmse:>11.6f} "
            f"{r.gate_bernoulli_kl:>11.3e} {r.logit_proxy_kl:>11.3e} "
            f"{r.tp4_mxint8_mb_63layers_single_gate:>8.2f} {r.byte_reduction_pct:>6.2f}%"
        )
    return "\n".join(lines)


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Lipschitz-weighted ASVD (D W C_x^{1/2}) for Ling-3.2 KDA f/g gates."
    )
    parser.add_argument("--n-out", type=int, default=LING32_KDA_WIDTH)
    parser.add_argument("--k-in", type=int, default=LING32_HIDDEN)
    parser.add_argument("--tokens", type=int, default=1024)
    parser.add_argument("--heads", type=int, default=LING32_HEADS)
    parser.add_argument("--ranks", type=int, nargs="+", default=[128, 256, 384])
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--json-out", type=str, default=None)
    args = parser.parse_args()

    rows, meta = benchmark_synthetic_ling32(
        ranks=args.ranks,
        n_out=args.n_out,
        k_in=args.k_in,
        n_tokens=args.tokens,
        heads=args.heads,
        seed=args.seed,
    )
    print(format_report(rows, meta))
    if args.json_out:
        payload = {"meta": meta, "rows": [asdict(r) for r in rows]}
        with open(args.json_out, "w", encoding="utf-8") as fh:
            json.dump(payload, fh, indent=2)


if __name__ == "__main__":
    main()
