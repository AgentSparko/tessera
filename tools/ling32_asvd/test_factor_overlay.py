#!/usr/bin/env python3
"""Tests for the Ling-3.2 k2 KDA gate overlay builder."""

from __future__ import annotations

import json
import struct
import tempfile
import unittest
from pathlib import Path

from unittest.mock import patch

import torch
from safetensors import safe_open
from safetensors.torch import load_file, save_file

from asvd_kda_gates import asvd_factorize, compute_gate_jacobian_diag, compute_gram_cholesky
from factor_k2_overlay import (
    BLOCK,
    FACTORS_FILE,
    FP8_BLOCK_FORMAT,
    KDA_FACTORS_PREFIX,
    build_overlay_dir,
    calibrated_factor,
    config_schedule,
    decode_fp8_block,
    e4m3_lut,
    expected_factor_shapes,
    factor_dense_shards,
    kda_schedule,
    kda_slot,
    load_fp8_block,
    svd_factor,
    validate_factors,
    width_k4,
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


def write_fp8_gate(path: Path, stem: str, w: torch.Tensor, record0: int = 4) -> None:
    codes, scale = encode_fp8_block(w)
    out, inp = w.shape
    tensors = {
        f"{stem}.record": torch.tensor(
            [record0, out, inp, 0, 0, 0, 0, 0], dtype=torch.int64
        ),
        f"{stem}.fp8": codes,
        f"{stem}.scale": scale,
    }
    existing = load_file(str(path)) if path.exists() else {}
    meta = None
    if path.exists():
        with safe_open(str(path), framework="pt", device="cpu") as f:
            meta = f.metadata()
    existing.update(tensors)
    save_file(existing, str(path), metadata=meta)


def make_k2_fixture(
    root: Path,
    layers: int = 2,
    every: int = 2,
    hidden: int = 32,
    heads: int = 4,
    head_dim: int = 8,
    seed: int = 17,
) -> tuple[Path, list[bool], torch.Generator]:
    k2 = root / "k2"
    (k2 / "dense").mkdir(parents=True)
    (k2 / "manifests").mkdir()
    cfg = {
        "model_type": "bailing_moe_v3_vl",
        "text_config": {
            "num_hidden_layers": layers,
            "layer_group_size": every,
            "hidden_size": hidden,
            "num_attention_heads": heads,
            "head_dim": head_dim,
            "kda_lower_bound": -5.0,
        },
    }
    (k2 / "config.json").write_text(json.dumps(cfg))
    flags = config_schedule(cfg)
    gen = torch.Generator().manual_seed(seed)
    for layer, is_kda in enumerate(flags):
        path = k2 / "dense" / f"exlr8-dense-{layer:03}.safetensors"
        if is_kda:
            for gate in ("f", "g"):
                w = torch.randn((heads * head_dim, hidden), generator=gen) * 0.25
                write_fp8_gate(path, f"attention.{gate}_proj", w)
            with safe_open(str(path), framework="pt", device="cpu") as f:
                meta = f.metadata() or {}
            existing = load_file(str(path))
            save_file(existing, str(path), metadata={**meta, "layer": str(layer)})
        else:
            write_safetensors(
                path,
                {"attention.g_proj.bf16": torch.zeros((8, hidden), dtype=torch.bfloat16)},
                {"layer": str(layer)},
            )
    manifest = {
        "format": "exlr8-v4-manifest",
        "name": "k2",
        "set_id": "abc",
        "requires": {"trellis": [], "stores": [], "mixing": "none"},
        "layers": {},
    }
    (k2 / "manifests" / "exlr8-manifest-k2.json").write_text(json.dumps(manifest))
    return k2, flags, gen


class TestR2Fixes(unittest.TestCase):
    def test_override_names_and_missing_dense_dirs_rejected(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            k2, _, _ = make_k2_fixture(root)
            tensors = {f"{KDA_FACTORS_PREFIX}.0.f.a": torch.zeros((2, 4))}
            out = root / "overlay"
            with self.assertRaises(ValueError):
                build_overlay_dir(k2, out, tensors, "_bad", "k2-bad", (2, 4))
            self.assertFalse(out.exists())
            manifest_path = k2 / "manifests" / "exlr8-manifest-k2.json"
            manifest = json.loads(manifest_path.read_text())
            manifest["dense"] = ["gone"]
            manifest_path.write_text(json.dumps(manifest))
            with self.assertRaises(FileNotFoundError):
                build_overlay_dir(k2, out, tensors, "opt", "k2-opt", (2, 4))
            self.assertFalse(out.exists())
            (k2 / "dense" / "empty").mkdir()
            manifest["dense"] = ["empty"]
            manifest_path.write_text(json.dumps(manifest))
            with self.assertRaises(ValueError):
                build_overlay_dir(k2, out, tensors, "opt", "k2-opt", (2, 4))
            self.assertFalse(out.exists())
            manifest["dense"] = ["opt"]
            manifest_path.write_text(json.dumps(manifest))
            (k2 / "dense" / "opt").mkdir()
            (k2 / "dense" / "opt" / "dummy.safetensors").write_bytes(b"")
            with self.assertRaises(ValueError):
                build_overlay_dir(k2, out, tensors, "opt", "k2-opt", (2, 4))
            self.assertFalse(out.exists())
            manifest["dense"] = ["gone"]
            manifest_path.write_text(json.dumps(manifest))
            cfg = json.loads((k2 / "config.json").read_text())
            flags = config_schedule(cfg)
            with self.assertRaises(FileNotFoundError):
                factor_dense_shards(k2, flags, (8, 8), "exact", torch.float32)

    def test_malformed_width_and_unit_bounds_rejected(self) -> None:
        self.assertIsNone(width_k4(1 << 30))
        self.assertEqual(width_k4((1 << 30) - 1), (1 << 32) - 4)
        self.assertIsNone(width_k4(-(1 << 63)))
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            path = root / "bad-width.safetensors"
            gen = torch.Generator().manual_seed(31)
            w = torch.randn((32, 32), generator=gen) * 0.25
            codes, scale = encode_fp8_block(w)
            tensors = {
                "attention.f_proj.record": torch.tensor(
                    [FP8_BLOCK_FORMAT, 32, 32, 1 << 30, 0, 0, 0, 0],
                    dtype=torch.int64,
                ),
                "attention.f_proj.fp8": codes,
                "attention.f_proj.scale": scale,
            }
            save_file(tensors, str(path))
            with self.assertRaises(ValueError):
                load_fp8_block(path, "attention.f_proj")
            tensors["attention.f_proj.record"] = torch.tensor(
                [FP8_BLOCK_FORMAT, 32, 32, 0, 0, 0, 0, 0], dtype=torch.int64
            )
            tensors["attention.g_proj.record"] = torch.tensor(
                [FP8_BLOCK_FORMAT, 32, 32, 0, 1, 1, 0, 0], dtype=torch.int64
            )
            tensors["attention.g_proj.fp8"] = codes.clone()
            tensors["attention.g_proj.scale"] = scale.clone()
            described = {
                "attention.f_proj": {
                    "format": "fp8 b128",
                    "side": "replicated",
                    "solve": "copy",
                },
                "attention.g_proj": {
                    "format": "fp8 b128",
                    "side": "out",
                    "unit": 1 << 63,
                    "solve": "copy",
                },
            }
            for bad_unit in (1 << 63, -(1 << 63) - 1):
                described["attention.g_proj"]["unit"] = bad_unit
                save_file(
                    tensors, str(path), metadata={"matrices": json.dumps(described)}
                )
                with self.assertRaises(ValueError):
                    load_fp8_block(path, "attention.f_proj")
            described["attention.g_proj"]["unit"] = (1 << 63) - 1
            save_file(tensors, str(path), metadata={"matrices": json.dumps(described)})
            self.assertEqual(
                tuple(load_fp8_block(path, "attention.f_proj").shape), (32, 32)
            )

    def test_manifest_name_collision_rejected_before_writing(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            k2, _, _ = make_k2_fixture(root)
            src_manifest = k2 / "manifests" / "exlr8-manifest-k2.json"
            before = src_manifest.read_bytes()
            out = root / "overlay"
            tensors = {f"{KDA_FACTORS_PREFIX}.0.f.a": torch.zeros((2, 4))}
            with self.assertRaises(FileExistsError):
                build_overlay_dir(k2, out, tensors, "opt", "k2", (2, 4))
            self.assertEqual(src_manifest.read_bytes(), before)
            self.assertFalse(out.exists())
            with self.assertRaises(ValueError):
                build_overlay_dir(k2, out, tensors, "opt", "../k2", (2, 4))
            self.assertFalse(out.exists())

    def test_described_record_field0_unset_and_unsupported_format(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            path = root / "shard.safetensors"
            gen = torch.Generator().manual_seed(21)
            w = torch.randn((32, 32), generator=gen) * 0.25
            codes, scale = encode_fp8_block(w)
            expected = decode_fp8_block(codes, scale)
            tensors = {
                "attention.f_proj.record": torch.tensor(
                    [0, 32, 32, 0, 0, 0, 0, 0], dtype=torch.int64
                ),
                "attention.f_proj.fp8": codes,
                "attention.f_proj.scale": scale,
            }
            described = {
                "attention.f_proj": {
                    "format": "fp8 b128",
                    "side": "replicated",
                    "solve": "copy",
                }
            }
            save_file(tensors, str(path), metadata={"matrices": json.dumps(described)})
            loaded = load_fp8_block(path, "attention.f_proj")
            self.assertTrue(torch.equal(loaded, expected))
            # Unsupported described format is rejected explicitly, not skipped.
            described["attention.f_proj"]["format"] = "trellis k1.5"
            save_file(tensors, str(path), metadata={"matrices": json.dumps(described)})
            with self.assertRaises(ValueError):
                load_fp8_block(path, "attention.f_proj")
            # Side != 0 is rejected explicitly.
            described["attention.f_proj"] = {
                "format": "fp8 b128",
                "side": "out",
                "unit": 1,
                "solve": "copy",
            }
            save_file(tensors, str(path), metadata={"matrices": json.dumps(described)})
            with self.assertRaises(ValueError):
                load_fp8_block(path, "attention.f_proj")

    def test_rank_bounds_missing_gate_and_factor_set(self) -> None:
        gen = torch.Generator().manual_seed(4)
        w = torch.randn((32, 16), generator=gen)
        with self.assertRaises(ValueError):
            svd_factor(w, 0, method="exact")
        with self.assertRaises(ValueError):
            svd_factor(w, 17, method="exact")
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            k2, flags, _ = make_k2_fixture(root)
            with self.assertRaises(ValueError):
                factor_dense_shards(k2, flags, (33, 8), "exact", torch.float32)
            # Remove g_proj record: must raise, not skip.
            shard = k2 / "dense" / "exlr8-dense-000.safetensors"
            data = load_file(str(shard))
            del data["attention.g_proj.record"]
            save_file(data, str(shard), metadata={"layer": "0"})
            with self.assertRaises(KeyError):
                factor_dense_shards(k2, flags, (8, 8), "exact", torch.float32)
        # Full-size k2 schedule expects 63 KDA slots * 4 = 252 factors.
        expected = expected_factor_shapes(kda_schedule(72, 8), (256, 512), 8192, 4096)
        self.assertEqual(len(expected), 252)
        self.assertEqual(expected[f"{KDA_FACTORS_PREFIX}.62.g.b"], (8192, 512))
        fake = {k: type("T", (), {"shape": v})() for k, v in expected.items()}
        validate_factors(fake, expected)
        missing = dict(fake)
        del missing[f"{KDA_FACTORS_PREFIX}.62.g.b"]
        with self.assertRaises(ValueError):
            validate_factors(missing, expected)

    def test_dense_override_shard_is_honored(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            k2, flags, gen = make_k2_fixture(root)
            base = load_fp8_block(
                k2 / "dense" / "exlr8-dense-000.safetensors", "attention.f_proj"
            )
            w_ov = torch.randn(base.shape, generator=gen) * 0.5
            ov_dir = k2 / "dense" / "ov"
            ov_dir.mkdir()
            write_fp8_gate(ov_dir / "exlr8-dense-000.safetensors", "attention.f_proj", w_ov)
            write_fp8_gate(
                ov_dir / "exlr8-dense-000.safetensors",
                "attention.g_proj",
                torch.randn(base.shape, generator=gen) * 0.5,
            )
            path = ov_dir / "exlr8-dense-000.safetensors"
            with safe_open(str(path), framework="pt", device="cpu") as f:
                meta = f.metadata() or {}
            save_file(load_file(str(path)), str(path), metadata={**meta, "layer": "0"})
            manifest_path = k2 / "manifests" / "exlr8-manifest-k2.json"
            manifest = json.loads(manifest_path.read_text())
            manifest["dense"] = {"overrides": ["ov"]}
            manifest_path.write_text(json.dumps(manifest))
            tensors = factor_dense_shards(k2, flags, (8, 8), "exact", torch.float32)
            w_hat = (
                tensors[f"{KDA_FACTORS_PREFIX}.0.f.b"]
                @ tensors[f"{KDA_FACTORS_PREFIX}.0.f.a"]
            )
            decoded_ov = load_fp8_block(path, "attention.f_proj")
            u, s, vh = torch.linalg.svd(decoded_ov, full_matrices=False)
            rank8 = u[:, :8] @ torch.diag(s[:8]) @ vh[:8]
            self.assertLess(float((rank8 - w_hat).norm() / rank8.norm()), 1e-4)
            u0, s0, vh0 = torch.linalg.svd(base, full_matrices=False)
            base8 = u0[:, :8] @ torch.diag(s0[:8]) @ vh0[:8]
            self.assertGreater(float((base8 - w_hat).norm() / base8.norm()), 0.05)
            # Per-layer width maps are rejected explicitly.
            manifest["dense"] = {"overrides": ["ov"], "0": {"attention.f_proj": 32}}
            manifest_path.write_text(json.dumps(manifest))
            with self.assertRaises(ValueError):
                factor_dense_shards(k2, flags, (8, 8), "exact", torch.float32)

    def test_calibrated_asvd_matches_direct_and_labels_plain_svd(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            k2, flags, gen = make_k2_fixture(root, layers=2, every=2)
            x = torch.randn((64, 32), generator=gen)
            dt_bias = torch.randn((32,), generator=gen) * 0.1
            a_log = torch.randn((4,), generator=gen) * 0.1
            calib = {
                "slot.0.x": x,
                "slot.0.dt_bias": dt_bias,
                "slot.0.a_log": a_log,
            }
            tensors = factor_dense_shards(
                k2, flags, (8, 8), "exact", torch.float32, calib=calib
            )
            shard = k2 / "dense" / "exlr8-dense-000.safetensors"
            for gate in ("f", "g"):
                w = load_fp8_block(shard, f"attention.{gate}_proj")
                l_chol = compute_gram_cholesky(x, ridge=1e-5)
                d_diag = compute_gate_jacobian_diag(
                    w,
                    x,
                    gate,
                    dt_bias=dt_bias if gate == "f" else None,
                    a_log=a_log if gate == "f" else None,
                    head_dim=8,
                    lower=-5.0,
                )
                fac = asvd_factorize(w, l_chol=l_chol, d_diag=d_diag, rank=8)
                self.assertTrue(
                    torch.allclose(tensors[f"{KDA_FACTORS_PREFIX}.0.{gate}.a"], fac.b)
                )
                self.assertTrue(
                    torch.allclose(tensors[f"{KDA_FACTORS_PREFIX}.0.{gate}.b"], fac.a)
                )
            # Missing calibration slot raises.
            with self.assertRaises(ValueError):
                factor_dense_shards(
                    k2,
                    flags,
                    (8, 8),
                    "exact",
                    torch.float32,
                    calib={"slot.0.x": x[:, :-1]},
                )
            with self.assertRaises(ValueError):
                factor_dense_shards(k2, flags, (8, 8), "exact", torch.float32, calib={})
            # Lowrank forwards oversample and niter to torch.svd_lowrank.
            calls = []
            orig = torch.svd_lowrank

            def spy(m, q=None, niter=2, **kwargs):
                calls.append((q, niter))
                return orig(m, q=q, niter=niter, **kwargs)

            with patch("torch.svd_lowrank", side_effect=spy):
                w = load_fp8_block(shard, "attention.f_proj")
                calibrated_factor(
                    w,
                    x,
                    "f",
                    8,
                    dtype=torch.float32,
                    head_dim=8,
                    method="lowrank",
                    oversample=7,
                    niter=3,
                )
                svd_factor(w, 8, method="lowrank", oversample=7, niter=3)
            self.assertEqual(calls, [(15, 3), (15, 3)])
            # Labels: calibrated ASVD vs plain-SVD control.
            out_cal = root / "cal"
            build_overlay_dir(
                k2,
                out_cal,
                tensors,
                "asvd-cal",
                "k2-asvd-cal",
                (8, 8),
                solver="asvd-calibrated",
                calibrated=True,
                method="exact",
                dtype_name="f32",
            )
            with safe_open(
                str(out_cal / "dense" / "asvd-cal" / FACTORS_FILE),
                framework="pt",
                device="cpu",
            ) as f:
                meta = f.metadata()
            self.assertEqual(meta["solver"], "asvd-calibrated")
            self.assertEqual(meta["calibrated"], "true")
            man = json.loads(
                (out_cal / "manifests" / "exlr8-manifest-k2-asvd-cal.json").read_text()
            )
            self.assertEqual(man["overlay"]["solver"], "asvd-calibrated")
            self.assertTrue(man["overlay"]["calibrated"])
            plain_tensors = factor_dense_shards(
                k2, flags, (8, 8), "exact", torch.float32
            )
            out_plain = root / "plain"
            build_overlay_dir(k2, out_plain, plain_tensors, "opt", "k2-opt", (8, 8))
            with safe_open(
                str(out_plain / "dense" / "opt" / FACTORS_FILE),
                framework="pt",
                device="cpu",
            ) as f:
                meta = f.metadata()
            self.assertEqual(meta["solver"], "plain-svd")
            self.assertEqual(meta["calibrated"], "false")
            man = json.loads(
                (out_plain / "manifests" / "exlr8-manifest-k2-opt.json").read_text()
            )
            self.assertEqual(man["overlay"]["solver"], "plain-svd")
            self.assertFalse(man["overlay"]["calibrated"])


if __name__ == "__main__":
    unittest.main()
