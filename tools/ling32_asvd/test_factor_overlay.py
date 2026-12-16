#!/usr/bin/env python3
"""Tests for the Ling-3.2 k2 KDA gate overlay builder."""

from __future__ import annotations

import json
import struct
import tempfile
import unittest
from pathlib import Path

import torch
from safetensors.torch import load_file, save_file

from factor_k2_overlay import (
    BLOCK,
    FACTORS_FILE,
    FP8_BLOCK_FORMAT,
    KDA_FACTORS_PREFIX,
    build_overlay_dir,
    config_schedule,
    decode_fp8_block,
    e4m3_lut,
    kda_schedule,
    kda_slot,
    load_fp8_block,
    svd_factor,
)


def write_safetensors(path: Path, tensors: dict, metadata: dict | None = None) -> None:
    save_file(tensors, str(path), metadata=metadata)


def encode_fp8_block(w: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Encodes a small f32 matrix as exact fp8 b128 (power-of-two scales)."""
    out, inp = w.shape
    rows = (out + BLOCK - 1) // BLOCK
    cols = (inp + BLOCK - 1) // BLOCK
    scale = torch.ones((rows, cols), dtype=torch.float32)
    # Pick a power-of-two block scale so codes stay exact in E4M3.
    codes = torch.zeros((out, inp), dtype=torch.uint8)
    lut = e4m3_lut()
    for br in range(rows):
        for bc in range(cols):
            block = w[
                br * BLOCK : min((br + 1) * BLOCK, out),
                bc * BLOCK : min((bc + 1) * BLOCK, inp),
            ]
            peak = float(block.abs().max()) if block.numel() else 0.0
            if peak == 0.0:
                continue
            exp = torch.ceil(torch.log2(torch.tensor(peak / 448.0))).clamp_min(-6).item()
            s = 2.0**exp
            scale[br, bc] = s
            scaled = block / s
            # Nearest finite LUT code (small matrices in tests are exact on grid).
            flat = scaled.reshape(-1)
            finite = torch.where(torch.isnan(lut), torch.full_like(lut, 1e9), lut)
            diffs = (flat[:, None] - finite[None, :]).abs()
            diffs[:, 0x7F] = float("inf")
            diffs[:, 0xFF] = float("inf")
            idx = diffs.argmin(dim=1)
            codes[
                br * BLOCK : min((br + 1) * BLOCK, out),
                bc * BLOCK : min((bc + 1) * BLOCK, inp),
            ] = idx.to(torch.uint8).reshape(block.shape)
    return codes, scale


class TestFactorOverlay(unittest.TestCase):
    def test_e4m3_lut_known_values(self) -> None:
        lut = e4m3_lut()
        self.assertEqual(float(lut[0x00]), 0.0)
        self.assertEqual(float(lut[0x38]), 1.0)
        self.assertEqual(float(lut[0x40]), 2.0)
        self.assertEqual(float(lut[0x48]), 4.0)
        self.assertTrue(torch.isnan(lut[0x7F]))
        self.assertAlmostEqual(float(lut[0x01]), 2.0**-9, places=9)

    def test_decode_fp8_block_scales(self) -> None:
        codes = torch.full((256, 256), 0x38, dtype=torch.uint8)  # 1.0
        scale = torch.tensor([[0.5, 2.0], [4.0, 8.0]], dtype=torch.float32)
        w = decode_fp8_block(codes, scale)
        self.assertEqual(tuple(w.shape), (256, 256))
        self.assertEqual(float(w[0, 0]), 0.5)
        self.assertEqual(float(w[0, 127]), 0.5)
        self.assertEqual(float(w[0, 128]), 2.0)
        self.assertEqual(float(w[128, 0]), 4.0)
        self.assertEqual(float(w[255, 255]), 8.0)

    def test_decode_fp8_block_roundtrip(self) -> None:
        gen = torch.Generator().manual_seed(3)
        w = torch.randn((64, 32), generator=gen) * 0.25
        codes, scale = encode_fp8_block(w)
        decoded = decode_fp8_block(codes, scale)
        self.assertLess(float((w - decoded).abs().max()), 0.05)

    def test_svd_factor_orientation_and_layout(self) -> None:
        gen = torch.Generator().manual_seed(5)
        n, k, r = 64, 32, 8
        a_true = torch.randn((n, r), generator=gen)
        b_true = torch.randn((r, k), generator=gen)
        w = a_true @ b_true
        for method in ("exact", "lowrank"):
            a, b = svd_factor(w, r, method=method, oversample=8, niter=4)
            self.assertEqual(tuple(a.shape), (n, r))
            self.assertEqual(tuple(b.shape), (r, k))
            w_hat = a @ b
            rel = float((w - w_hat).norm() / w.norm())
            self.assertLess(rel, 1e-3, method)
        # Engine orientation: factor.a = B [r, K], factor.b = A [N, r].
        a, b = svd_factor(w, r, method="exact")
        factor_a, factor_b = b, a
        self.assertEqual(tuple(factor_a.shape), (r, k))
        self.assertEqual(tuple(factor_b.shape), (n, r))
        # Engine applies x @ factor_a.T @ factor_b.T == x @ W.T.
        x = torch.randn((3, k), generator=gen)
        out = (x @ factor_a.T) @ factor_b.T
        self.assertLess(float((out - x @ w.T).abs().max()), 1e-3)

    def test_schedule_and_slots(self) -> None:
        flags = kda_schedule(72, 8)
        self.assertEqual(flags.count(True), 63)
        self.assertEqual(flags.count(False), 9)
        self.assertFalse(flags[7])
        self.assertFalse(flags[71])
        self.assertEqual(kda_slot(flags, 0), 0)
        self.assertEqual(kda_slot(flags, 8), 7)
        self.assertEqual(kda_slot(flags, 70), 62)

    def test_build_overlay_dir(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            k2 = root / "k2"
            (k2 / "dense").mkdir(parents=True)
            (k2 / "manifests").mkdir()
            (k2 / "experts").mkdir()
            (k2 / "tokenizer.json").write_text("{}")
            # 4 layers, every 2 => KDA layers 0, 2 (slots 0, 1).
            cfg = {
                "model_type": "bailing_moe_v3_vl",
                "text_config": {
                    "num_hidden_layers": 4,
                    "layer_group_size": 2,
                    "hidden_size": 32,
                    "num_attention_heads": 4,
                    "head_dim": 8,
                },
            }
            (k2 / "config.json").write_text(json.dumps(cfg))
            flags = config_schedule(cfg)
            self.assertEqual(flags, [True, False, True, False])
            gen = torch.Generator().manual_seed(9)
            for layer in range(4):
                path = k2 / "dense" / f"exlr8-dense-{layer:03}.safetensors"
                if not flags[layer]:
                    # MLA layer: only bf16 g_proj, no f_proj record.
                    write_safetensors(
                        path,
                        {"attention.g_proj.bf16": torch.zeros((8, 32), dtype=torch.bfloat16)},
                        {"layer": str(layer)},
                    )
                    continue
                w_f = torch.randn((32, 32), generator=gen) * 0.25
                w_g = torch.randn((32, 32), generator=gen) * 0.25
                tensors = {}
                for gate, w in (("f", w_f), ("g", w_g)):
                    codes, scale = encode_fp8_block(w)
                    rec = torch.tensor(
                        [FP8_BLOCK_FORMAT, 32, 32, 0, 0, 0, 0, 0], dtype=torch.int64
                    )
                    tensors[f"attention.{gate}_proj.record"] = rec
                    tensors[f"attention.{gate}_proj.fp8"] = codes
                    tensors[f"attention.{gate}_proj.scale"] = scale
                write_safetensors(path, tensors, {"layer": str(layer)})
            manifest = {
                "format": "exlr8-v4-manifest",
                "name": "k2",
                "set_id": "abc",
                "requires": {"trellis": ["k2 mul1"], "stores": [], "mixing": "none"},
                "layers": {},
            }
            (k2 / "manifests" / "exlr8-manifest-k2.json").write_text(json.dumps(manifest))
            (k2 / "experts" / "exlr8-layer-000.index.safetensors").write_bytes(b"")
            original_config = (k2 / "config.json").read_bytes()
            original_manifest = (k2 / "manifests" / "exlr8-manifest-k2.json").read_bytes()

            from factor_k2_overlay import factor_dense_shards

            tensors = factor_dense_shards(k2, flags, (8, 12), "exact", torch.bfloat16)
            self.assertEqual(len(tensors), 8)  # 2 layers * 2 gates * 2 factors
            self.assertEqual(
                set(tensors),
                {
                    f"{KDA_FACTORS_PREFIX}.{slot}.{gate}.{part}"
                    for slot in (0, 1)
                    for gate in ("f", "g")
                    for part in ("a", "b")
                },
            )
            out = root / "overlay"
            build_overlay_dir(k2, out, tensors, "asvd-test", "k2-asvd-test", (8, 12))

            # Originals unchanged.
            self.assertEqual((k2 / "config.json").read_bytes(), original_config)
            self.assertEqual(
                (k2 / "manifests" / "exlr8-manifest-k2.json").read_bytes(),
                original_manifest,
            )
            # New config carries ranks.
            new_cfg = json.loads((out / "config.json").read_text())
            self.assertEqual(new_cfg["text_config"]["kda_gate_ranks"], [8, 12])
            # New manifest carries dense override, old manifest still linked.
            new_man = json.loads(
                (out / "manifests" / "exlr8-manifest-k2-asvd-test.json").read_text()
            )
            self.assertEqual(new_man["dense"], ["asvd-test"])
            self.assertEqual(new_man["name"], "k2-asvd-test")
            self.assertTrue((out / "manifests" / "exlr8-manifest-k2.json").is_symlink())
            self.assertTrue((out / "experts").is_symlink())
            self.assertTrue((out / "tokenizer.json").is_symlink())
            # Factors shard readable and shapes match engine layout.
            factors = load_file(str(out / "dense" / "asvd-test" / FACTORS_FILE))
            self.assertEqual(set(factors), set(tensors))
            self.assertEqual(tuple(factors[f"{KDA_FACTORS_PREFIX}.0.f.a"].shape), (8, 32))
            self.assertEqual(tuple(factors[f"{KDA_FACTORS_PREFIX}.0.f.b"].shape), (32, 8))
            self.assertEqual(tuple(factors[f"{KDA_FACTORS_PREFIX}.1.g.a"].shape), (12, 32))
            self.assertEqual(tuple(factors[f"{KDA_FACTORS_PREFIX}.1.g.b"].shape), (32, 12))
            # Reconstructed W matches the decoded source matrix.
            src = load_fp8_block(
                k2 / "dense" / "exlr8-dense-000.safetensors", "attention.f_proj"
            )
            w_hat = (
                factors[f"{KDA_FACTORS_PREFIX}.0.f.b"].to(torch.float32)
                @ factors[f"{KDA_FACTORS_PREFIX}.0.f.a"].to(torch.float32)
            )
            u, s, vh = torch.linalg.svd(src, full_matrices=False)
            expected = u[:, :8] @ torch.diag(s[:8]) @ vh[:8]
            self.assertLess(
                float((expected - w_hat).norm() / expected.norm()), 0.01
            )



if __name__ == "__main__":
    unittest.main()
