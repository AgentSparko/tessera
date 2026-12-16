#!/usr/bin/env python3
"""Build a lightweight ASVD-factor overlay for Ling-3.2-Flash `k2` KDA gates.

Reads the released `k2` dense shards (`dense/exlr8-dense-*.safetensors`), decodes
each KDA layer's `f_proj`/`g_proj` (exlr8 fp8 b128 block format), factorizes them
to low-rank `W ~= b @ a`, and writes a new directory that symlinks the original
release while adding only:

  - `dense/<opt>/exlr8-extra-factors.safetensors` (plain BF16 factor tensors),
  - `manifests/exlr8-manifest-<new>.json` (copy of `k2` with `"dense": ["<opt>"]`),
  - `config.json` (copy with `text_config.kda_gate_ranks = [r_f, r_g]`).

Original files are never modified. Tensor layout matches Tessera's `Factored`
weights: `f.a` = B `[r, in]`, `f.b` = A `[out, r]`, so `W_hat = f.b @ f.a`.
"""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import torch
from safetensors import safe_open
from safetensors.torch import save_file

KDA_FACTORS_PREFIX = "ling32_kda_factors"
FACTORS_FILE = "exlr8-extra-factors.safetensors"
FP8_BLOCK_FORMAT = 4
BLOCK = 128


def e4m3_lut() -> torch.Tensor:
    """OCP E4M3FN decode table (matches Tessera `E4M3`)."""
    values = []
    for bits in range(256):
        sign = -1.0 if bits & 0x80 else 1.0
        exp = (bits >> 3) & 0x0F
        mant = bits & 0x07
        if exp == 0x0F and mant == 0x07:
            value = float("nan")
        elif exp == 0:
            value = mant / 8.0 * 2.0**-6
        else:
            value = (1.0 + mant / 8.0) * 2.0 ** (exp - 7)
        values.append(sign * value)
    return torch.tensor(values, dtype=torch.float32)


def decode_fp8_block(codes: torch.Tensor, scale: torch.Tensor) -> torch.Tensor:
    """Decode exlr8 fp8 b128 block matrix to f32 `[out, in]`."""
    if codes.dtype != torch.uint8:
        raise ValueError(f"fp8 codes must be U8, got {codes.dtype}")
    if codes.ndim != 2:
        raise ValueError(f"fp8 codes must be 2-D, got {tuple(codes.shape)}")
    out, inp = codes.shape
    scale_rows, scale_cols = scale.shape
    if (scale_rows, scale_cols) != ((out + BLOCK - 1) // BLOCK, (inp + BLOCK - 1) // BLOCK):
        raise ValueError(
            f"scale shape {tuple(scale.shape)} does not cover fp8 shape {tuple(codes.shape)}"
        )
    lut = e4m3_lut()
    values = lut[codes.to(torch.int64)]
    rows = torch.arange(out) // BLOCK
    cols = torch.arange(inp) // BLOCK
    return values * scale.to(torch.float32)[rows][:, cols]


def read_record(f, stem: str) -> List[int]:
    """Reads an exlr8 `<stem>.record` tensor as its 8 i64 fields."""
    key = f"{stem}.record"
    if key not in f.keys():
        raise KeyError(key)
    return [int(v) for v in f.get_tensor(key).tolist()]


def load_fp8_block(path: Path, stem: str) -> torch.Tensor:
    """Loads one exlr8 fp8 b128 matrix as f32 `[out, in]`."""
    with safe_open(str(path), framework="pt", device="cpu") as f:
        rec = read_record(f, stem)
        fmt = rec[0]
        if fmt != FP8_BLOCK_FORMAT:
            raise ValueError(f"{path}:{stem} is format {fmt}, not fp8 b128 ({FP8_BLOCK_FORMAT})")
        out, inp = rec[1], rec[2]
        codes = f.get_tensor(f"{stem}.fp8")
        scale = f.get_tensor(f"{stem}.scale")
        if tuple(codes.shape) != (out, inp):
            raise ValueError(f"{path}:{stem} fp8 shape {tuple(codes.shape)} != {(out, inp)}")
        return decode_fp8_block(codes, scale)


def svd_factor(
    w: torch.Tensor,
    rank: int,
    method: str = "lowrank",
    oversample: int = 16,
    niter: int = 2,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Factorizes `w [out, in] ~= a @ b` with `a [out, r]`, `b [r, in]`."""
    if rank <= 0:
        raise ValueError("rank must be positive")
    w32 = w.to(torch.float32)
    out, inp = w32.shape
    r = min(rank, out, inp)
    if method == "exact":
        u, s, vh = torch.linalg.svd(w32, full_matrices=False)
        u, s, vh = u[:, :r], s[:r], vh[:r]
    elif method == "lowrank":
        q = min(min(out, inp), r + max(oversample, 1))
        u, s, v = torch.svd_lowrank(w32, q=q, niter=niter)
        order = torch.argsort(s, descending=True)
        u, s, v = u[:, order], s[order], v[:, order]
        u, s, vh = u[:, :r], s[:r], v[:, :r].T
    else:
        raise ValueError(f"unknown method {method!r}")
    root = s.clamp_min(0).sqrt()
    a = u * root.unsqueeze(0)
    b = root.unsqueeze(1) * vh
    return a, b


def kda_schedule(layers: int, every: int) -> List[bool]:
    """True for KDA layers, False for MLA layers (mirrors engine `schedule`)."""
    tail = layers // every * every
    return [not ((l + 1) % every == 0 or l >= tail) for l in range(layers)]


def kda_slot(kda_flags: List[bool], layer: int) -> int:
    return sum(1 for flag in kda_flags[:layer] if flag)


def find_dense_shards(k2_dir: Path) -> List[Path]:
    dense = k2_dir / "dense"
    shards = sorted(dense.glob("exlr8-dense-*.safetensors"))
    if not shards:
        raise FileNotFoundError(f"no dense/exlr8-dense-*.safetensors in {k2_dir}")
    return shards


def shard_layer(path: Path) -> int:
    with safe_open(str(path), framework="pt", device="cpu") as f:
        meta = f.metadata() or {}
        if "layer" in meta:
            return int(meta["layer"])
    return int(path.stem.rsplit("-", 1)[-1])


def shard_gate_record(path: Path, gate: str) -> Optional[Tuple[int, int]]:
    stem = f"attention.{gate}_proj"
    with safe_open(str(path), framework="pt", device="cpu") as f:
        if f"{stem}.record" not in f.keys():
            return None
        rec = read_record(f, stem)
    if rec[0] != FP8_BLOCK_FORMAT:
        return None
    return rec[1], rec[2]


def factor_dense_shards(
    k2_dir: Path,
    kda_flags: List[bool],
    ranks: Tuple[int, int],
    method: str,
    dtype: torch.dtype,
) -> Dict[str, torch.Tensor]:
    """Returns all factor tensors keyed by overlay tensor name."""
    tensors: Dict[str, torch.Tensor] = {}
    r_f, r_g = ranks
    for path in find_dense_shards(k2_dir):
        layer = shard_layer(path)
        if layer >= len(kda_flags) or not kda_flags[layer]:
            continue
        slot = kda_slot(kda_flags, layer)
        for gate, rank in (("f", r_f), ("g", r_g)):
            stem = f"attention.{gate}_proj"
            if shard_gate_record(path, gate) is None:
                continue
            w = load_fp8_block(path, stem)
            a, b = svd_factor(w, rank, method=method)
            base = f"{KDA_FACTORS_PREFIX}.{slot}.{gate}"
            # Engine: a = B [r, in], b = A [out, r]; W_hat = b @ a.
            tensors[f"{base}.a"] = b.to(dtype).contiguous()
            tensors[f"{base}.b"] = a.to(dtype).contiguous()
    return tensors


def _symlink(src: Path, dst: Path) -> None:
    dst.parent.mkdir(parents=True, exist_ok=True)
    os.symlink(os.path.abspath(src), dst)


def build_overlay_dir(
    k2_dir: Path,
    out_dir: Path,
    tensors: Dict[str, torch.Tensor],
    opt_name: str,
    manifest_name: str,
    ranks: Tuple[int, int],
    base_manifest: str = "k2",
) -> None:
    """Creates `out_dir` with symlinks plus the factor overlay."""
    if out_dir.exists():
        raise FileExistsError(f"{out_dir} already exists")
    out_dir.mkdir(parents=True)
    r_f, r_g = ranks

    config = json.loads((k2_dir / "config.json").read_text(encoding="utf-8"))
    target = config["text_config"] if isinstance(config.get("text_config"), dict) else config
    target["kda_gate_ranks"] = [int(r_f), int(r_g)]
    (out_dir / "config.json").write_text(json.dumps(config, indent=2) + "\n", encoding="utf-8")

    src_manifests = k2_dir / "manifests"
    out_manifests = out_dir / "manifests"
    out_manifests.mkdir()
    for entry in sorted(src_manifests.iterdir()):
        _symlink(entry, out_manifests / entry.name)
    base_path = src_manifests / f"exlr8-manifest-{base_manifest}.json"
    manifest = json.loads(base_path.read_text(encoding="utf-8"))
    manifest["name"] = manifest_name
    dense = manifest.get("dense")
    if isinstance(dense, list):
        manifest["dense"] = list(dense) + [opt_name]
    elif isinstance(dense, dict):
        dense = dict(dense)
        overrides = list(dense.get("overrides", []))
        overrides.append(opt_name)
        dense["overrides"] = overrides
        manifest["dense"] = dense
    elif dense is None:
        manifest["dense"] = [opt_name]
    else:
        raise ValueError("manifest dense field must be array, object or absent")
    new_manifest = out_manifests / f"exlr8-manifest-{manifest_name}.json"
    new_manifest.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")

    src_dense = k2_dir / "dense"
    out_dense = out_dir / "dense"
    out_dense.mkdir()
    for entry in sorted(src_dense.iterdir()):
        if entry.name == opt_name:
            raise FileExistsError(f"{src_dense / opt_name} already exists")
        _symlink(entry, out_dense / entry.name)
    opt_dir = out_dense / opt_name
    opt_dir.mkdir()
    save_file(tensors, str(opt_dir / FACTORS_FILE))

    for entry in sorted(k2_dir.iterdir()):
        if entry.name in {"config.json", "manifests", "dense"}:
            continue
        _symlink(entry, out_dir / entry.name)


def config_schedule(config: dict) -> List[bool]:
    target = config["text_config"] if isinstance(config.get("text_config"), dict) else config
    layers = int(target["num_hidden_layers"])
    every = int(target["layer_group_size"])
    return kda_schedule(layers, every)


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Factor Ling-3.2-Flash k2 KDA f/g gates into a lightweight overlay directory."
    )
    parser.add_argument("--k2-dir", type=Path, required=True)
    parser.add_argument("--out-dir", type=Path, required=True)
    parser.add_argument("--r-f", type=int, default=256)
    parser.add_argument("--r-g", type=int, default=512)
    parser.add_argument("--method", choices=["lowrank", "exact"], default="lowrank")
    parser.add_argument("--oversample", type=int, default=16)
    parser.add_argument("--niter", type=int, default=2)
    parser.add_argument("--dtype", choices=["bf16", "f32"], default="bf16")
    parser.add_argument("--opt-name", default=None)
    parser.add_argument("--manifest-name", default=None)
    parser.add_argument("--base-manifest", default="k2")
    args = parser.parse_args()

    opt_name = args.opt_name or f"asvd-f{args.r_f}-g{args.r_g}"
    manifest_name = args.manifest_name or f"k2-{opt_name}"
    dtype = torch.bfloat16 if args.dtype == "bf16" else torch.float32
    config = json.loads((args.k2_dir / "config.json").read_text(encoding="utf-8"))
    flags = config_schedule(config)
    print(
        f"Ling-3.2 k2: {sum(flags)} KDA layers, ranks f={args.r_f} g={args.r_g}, "
        f"method={args.method}, dtype={args.dtype}"
    )
    tensors = factor_dense_shards(
        args.k2_dir, flags, (args.r_f, args.r_g), args.method, dtype
    )
    if not tensors:
        raise RuntimeError("no KDA f/g fp8 b128 gates found")
    build_overlay_dir(
        args.k2_dir,
        args.out_dir,
        tensors,
        opt_name,
        manifest_name,
        (args.r_f, args.r_g),
        base_manifest=args.base_manifest,
    )
    total = sum(t.numel() * t.element_size() for t in tensors.values())
    print(
        f"Wrote {len(tensors)} tensors ({total / 1e6:.1f} MB) to "
        f"{args.out_dir}/dense/{opt_name}/{FACTORS_FILE}"
    )
    print(f"Manifest: {manifest_name} ({args.out_dir}/manifests/exlr8-manifest-{manifest_name}.json)")


if __name__ == "__main__":
    main()
