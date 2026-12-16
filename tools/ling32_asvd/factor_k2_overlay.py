#!/usr/bin/env python3
"""Build a lightweight KDA gate factor overlay for Ling-3.2-Flash `k2`.

Reads the released `k2` dense shards (`dense/exlr8-dense-*.safetensors`),
decodes each KDA layer's `f_proj`/`g_proj` (exlr8 fp8 b128 block format),
factorizes them to low-rank `W ~= a @ b`, and writes a new directory that
symlinks the original release while adding only:

  - `dense/<opt>/exlr8-extra-factors.safetensors` (factor tensors),
  - `manifests/exlr8-manifest-<new>.json` (copy of `k2` with `"dense": ["<opt>"]`),
  - `config.json` (copy with `text_config.kda_gate_ranks = [r_f, r_g]`).

With `--calib-path`, the solver is calibrated ASVD (D W L, `asvd_kda_gates.py`):
`L` is the Cholesky factor of the calibration activation Gram and `D` is the
output-gate Jacobian RMS diagonal. Without `--calib-path`, the solver is a
plain unweighted SVD control on `W`; that mode is recorded in the manifest and
the safetensors metadata.

Original files are never modified. Tensor layout matches Tessera's `Factored`
weights: `f.a` = B `[r, in]`, `f.b` = A `[out, r]`, so `W_hat = f.b @ f.a`.

With a recipe that sets `weight_dtype = "mxint8"`, both the dense f/g gates
(2,179,989,504 B/rank) and these overlay factors (408,748,032 B/rank) repack
to MXINT8, for an estimated 1.771 GB/rank saving per full read.
"""

from __future__ import annotations

import argparse
import json
import os
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import torch
from safetensors import safe_open
from safetensors.torch import load_file, save_file

import asvd_kda_gates as asvd

KDA_FACTORS_PREFIX = "ling32_kda_factors"
FACTORS_FILE = "exlr8-extra-factors.safetensors"
FP8_BLOCK_FORMAT = 4
BLOCK = 128

# exlr8 record format codes (frontend/checkpoint/src/exlr8/format.rs).
TRELLIS = 1
INT4 = 2
MXFP8 = 3
FP8_BLOCK = 4
FP8_ROW = 5
BF16 = 6
FP32 = 7
ROWS = 9
INT2 = 10
INT8 = 11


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


U32_MAX = (1 << 32) - 1
I64_MIN = -(1 << 63)
I64_MAX = (1 << 63) - 1
OVERRIDE_NAME = re.compile(r"[A-Za-z0-9][A-Za-z0-9._-]*\Z")


def width_k4(v: int) -> Optional[int]:
    """Legacy record width field decoded to quarter-bits (mirrors format.rs)."""
    if v >= 0:
        if v > U32_MAX or v * 4 > U32_MAX:
            return None
        return v * 4
    if -99 <= v <= -1:
        return (-v) * 2
    if v <= -103:
        q = -100 - v
        if q < 0 or q > U32_MAX:
            return None
        return q
    return None


@dataclass
class Record:
    format: int
    out: int
    inp: int
    side: int
    group: int


def read_record(f, stem: str) -> List[int]:
    """Reads an exlr8 `<stem>.record` tensor as its 8 i64 fields."""
    key = f"{stem}.record"
    if key not in f.keys():
        raise KeyError(key)
    tensor = f.get_tensor(key)
    if tensor.dtype != torch.int64:
        raise ValueError(f"{key}: expected I64, got {tensor.dtype}")
    if tensor.ndim != 1 or tensor.numel() < 5:
        raise ValueError(f"{key}: malformed record shape {tuple(tensor.shape)}")
    fields = [int(v) for v in tensor.tolist()]
    return (fields + [0] * 8)[:8]


def _pick(items: List[str], value: str) -> Optional[int]:
    return items.index(value) if value in items else None


def _entry_desc(matrix: str, entry: object, rotations: str) -> List[int]:
    """One `matrices` entry as record fields, mirroring format.rs `entry`."""
    if not isinstance(entry, dict):
        raise ValueError(f"matrices: {matrix}: entry must be an object")
    allowed = {"format", "side", "unit", "rotation", "solve"}
    unknown = sorted(set(entry) - allowed)
    if unknown:
        raise ValueError(f"matrices: {matrix}: unknown field(s) {unknown}")
    for required in ("format", "side", "solve"):
        if required not in entry:
            raise ValueError(f"matrices: {matrix}: missing {required}")
        if not isinstance(entry[required], str):
            raise ValueError(f"matrices: {matrix}: {required} must be a string")
    unit = entry.get("unit")
    if unit is not None and (isinstance(unit, bool) or not isinstance(unit, int)):
        raise ValueError(f"matrices: {matrix}: unit must be an integer")
    if unit is not None and not (I64_MIN <= unit <= I64_MAX):
        raise ValueError(f"matrices: {matrix}: unit {unit} out of i64 range")
    rotation = entry.get("rotation")
    if rotation is not None and not isinstance(rotation, str):
        raise ValueError(f"matrices: {matrix}: rotation must be a string")

    fmt = entry["format"]
    kind, _, arg = fmt.partition(" ")
    if " " not in fmt:
        kind, arg = fmt, ""

    def num(prefix: str) -> Optional[int]:
        if not arg.startswith(prefix):
            return None
        rest = arg[len(prefix) :]
        try:
            return int(rest)
        except ValueError:
            return None

    k = {
        "k0.75": -103,
        "k1.25": -105,
        "k1.5": -3,
        "k2.5": -5,
        "k3.5": -7,
        "k4.5": -9,
    }.get(arg)
    if k is None:
        parsed_k = num("k")
        if parsed_k is not None and 1 <= parsed_k <= 8:
            k = parsed_k
    g = num("g")
    if g is not None and g not in (16, 32, 64, 128):
        g = None

    plain = ["int4 g32", "mxfp8", "fp8 b128", "fp8 row", "bf16", "fp32"]
    if kind == "trellis":
        if k is None:
            raise ValueError(f"matrices: {matrix}: bad format {fmt!r}")
        code, group = TRELLIS, 0
    elif kind == "row-trellis":
        if k is None:
            raise ValueError(f"matrices: {matrix}: bad format {fmt!r}")
        code, group = ROWS, 0
    elif kind == "int8":
        if g is None:
            raise ValueError(f"matrices: {matrix}: bad format {fmt!r}")
        code, group = 0, g
    else:
        pos = _pick(plain, fmt)
        if pos is None:
            raise ValueError(f"matrices: {matrix}: unknown format {fmt!r}")
        code, group = pos + 2, 0
    if code in (TRELLIS, ROWS):
        k_out = k
    else:
        k_out = 0

    side = _pick(["replicated", "out", "in"], entry["side"])
    if side is None:
        raise ValueError(f"matrices: {matrix}: unknown side {entry['side']!r}")
    if side == 0 and unit is None:
        unit_out = 0
    elif side in (1, 2) and unit is not None and unit >= 1:
        unit_out = unit
    else:
        raise ValueError(f"matrices: {matrix}: bad unit {unit!r} for side {entry['side']!r}")

    if rotation is None or rotation == "own":
        rotation_out = 0
    elif code not in (TRELLIS, ROWS):
        raise ValueError(f"matrices: {matrix}: rotation {rotation!r} needs trellis")
    else:
        pos = _pick(rotations.split(","), rotation)
        if pos is None:
            raise ValueError(f"matrices: {matrix}: unknown rotation {rotation!r}")
        rotation_out = pos + 1

    solve_pos = _pick(["rtn", "hessian", "copy"], entry["solve"])
    if solve_pos is None:
        raise ValueError(f"matrices: {matrix}: unknown solve {entry['solve']!r}")
    return [code, 0, 0, k_out, side, unit_out, rotation_out, solve_pos % 2, group]


def described_record(f, name: str) -> Optional[List[int]]:
    """`name`'s legacy record fields, then int8 group, from metadata `matrices`."""
    meta = f.metadata() or {}
    raw = meta.get("matrices")
    if raw is None:
        return None
    try:
        all_entries = json.loads(raw)
    except json.JSONDecodeError as err:
        raise ValueError(f"matrices: {err}") from err
    if not isinstance(all_entries, dict):
        raise ValueError("matrices: expected a JSON object")
    held = [n[: -len(".record")] for n in f.keys() if n.endswith(".record")]
    for matrix in held:
        if matrix not in all_entries:
            raise ValueError(f"matrices: {matrix} is not described")
    rotations = meta.get("rotations", "attn_in,q_resid,mlp_in")
    found = None
    for matrix, entry in all_entries.items():
        if matrix not in held:
            raise ValueError(f"matrices: {matrix} is not in the file")
        desc = _entry_desc(matrix, entry, rotations)
        if matrix == name:
            found = desc
    return found


def resolve_record(f, stem: str) -> Record:
    """Resolve a matrix record, honoring metadata `matrices` like format.rs."""
    key = f"{stem}.record"
    if key not in f.keys():
        raise KeyError(key)
    fields = read_record(f, stem)
    desc = described_record(f, stem)
    if desc is not None:
        for i in (0, 3, 4, 5, 6, 7):
            got = fields[i]
            if got == 0:
                continue
            if i == 3:
                if width_k4(got) != width_k4(desc[i]):
                    raise ValueError(f"{key}: field 3 {got}, not {desc[i]}")
            elif got != desc[i]:
                raise ValueError(f"{key}: field {i} {got}, not {desc[i]}")
        desc = list(desc)
        desc[1], desc[2] = fields[1], fields[2]
    else:
        desc = fields + [0]
    out, inp, side = desc[1], desc[2], desc[4]
    if out < 0 or inp < 0:
        raise ValueError(f"{key}: invalid shape {(out, inp)}")
    if width_k4(desc[3]) is None:
        raise ValueError(f"{key}: invalid width {desc[3]}")
    if not (0 <= side <= 2):
        raise ValueError(f"{key}: invalid side {side}")
    if desc[8] == 0:
        fmt, group = desc[0], 0
    else:
        fmt, group = INT8, desc[8]
    return Record(format=fmt, out=out, inp=inp, side=side, group=group)


def load_fp8_block(path: Path, stem: str) -> torch.Tensor:
    """Loads one exlr8 fp8 b128 matrix as f32 `[out, in]`."""
    with safe_open(str(path), framework="pt", device="cpu") as f:
        rec = resolve_record(f, stem)
        if rec.format != FP8_BLOCK:
            raise ValueError(f"{path}:{stem} is format {rec.format}, not fp8 b128 ({FP8_BLOCK_FORMAT})")
        if rec.side != 0:
            raise ValueError(f"{path}:{stem} has side {rec.side}, expected replicated (0)")
        out, inp = rec.out, rec.inp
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
    """Plain-SVD control: factorizes `w [out, in] ~= a @ b` (unweighted)."""
    w32 = w.to(torch.float32)
    out, inp = w32.shape
    if not (1 <= rank <= min(out, inp)):
        raise ValueError(f"rank={rank} must be in [1, {min(out, inp)}]")
    r = rank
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


def calibrated_factor(
    w: torch.Tensor,
    x: torch.Tensor,
    gate_kind: str,
    rank: int,
    *,
    dtype: torch.dtype,
    dt_bias: Optional[torch.Tensor] = None,
    a_log: Optional[torch.Tensor] = None,
    head_dim: int = 128,
    lower: float = -5.0,
    method: str = "lowrank",
    oversample: int = 16,
    niter: int = 2,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Calibrated ASVD: rank-r factorization of `M = D W L`."""
    if method not in ("exact", "lowrank"):
        raise ValueError(f"unknown method {method!r}")
    l_chol = asvd.compute_gram_cholesky(x, ridge=1e-5)
    d_diag = asvd.compute_gate_jacobian_diag(
        w,
        x,
        gate_kind,
        dt_bias=dt_bias,
        a_log=a_log,
        head_dim=head_dim,
        lower=lower,
    )
    precomputed = None
    if method == "lowrank":
        m = (w.to(torch.float64) @ l_chol) * d_diag.to(torch.float64).unsqueeze(1)
        out, inp = m.shape
        q = min(min(out, inp), rank + max(oversample, 1))
        u, s, v = torch.svd_lowrank(m, q=q, niter=niter)
        order = torch.argsort(s, descending=True)
        precomputed = (u[:, order], s[order], v[:, order])
    fac = asvd.asvd_factorize(
        w, l_chol=l_chol, d_diag=d_diag, rank=rank, precomputed_svd=precomputed
    )
    return fac.a.to(dtype), fac.b.to(dtype)


def kda_schedule(layers: int, every: int) -> List[bool]:
    """True for KDA layers, False for MLA layers (mirrors engine `schedule`)."""
    tail = layers // every * every
    return [not ((l + 1) % every == 0 or l >= tail) for l in range(layers)]


def kda_slot(kda_flags: List[bool], layer: int) -> int:
    return sum(1 for flag in kda_flags[:layer] if flag)


def parse_dense_field(manifest: dict) -> List[str]:
    """Parses manifest `dense` overrides, rejecting per-layer width maps."""
    raw = manifest.get("dense")
    if raw is None:
        return []
    if isinstance(raw, list):
        return _override_list(raw)
    if isinstance(raw, dict):
        overrides: List[str] = []
        for key, value in raw.items():
            if key == "overrides":
                overrides = _override_list(value)
                continue
            try:
                layer = int(key)
            except ValueError as err:
                raise ValueError(f"dense layer {key!r}") from err
            if isinstance(value, dict) and value:
                raise ValueError(
                    f"dense per-layer width map for layer {layer} is unsupported"
                )
        return overrides
    raise ValueError("dense must be an array or layer map")


def validate_overrides(names: List[str]) -> List[str]:
    """Validates unique ASCII override names like shard.rs parse_override_list."""
    seen = set()
    for name in names:
        if not isinstance(name, str) or not OVERRIDE_NAME.fullmatch(name):
            raise ValueError(f"invalid dense override {name!r}")
        if name in seen:
            raise ValueError(f"duplicate dense override {name!r}")
        seen.add(name)
    return list(names)


def _override_list(raw: object) -> List[str]:
    if not isinstance(raw, list) or not all(isinstance(v, str) for v in raw):
        raise ValueError("dense overrides must be a list of strings")
    return validate_overrides(raw)


def check_local_dense_overrides(k2_dir: Path, overrides: List[str]) -> None:
    """Requires each inherited dense/<opt>/ to exist and hold a safetensors shard."""
    for opt in overrides:
        opt_dir = k2_dir / "dense" / opt
        if not opt_dir.is_dir():
            raise FileNotFoundError(f"missing dense/{opt}")
        if not any(
            entry.is_file() and entry.name.endswith(".safetensors")
            for entry in opt_dir.iterdir()
        ):
            raise ValueError(f"empty dense/{opt}")


def resolve_dense_shard(
    k2_dir: Path, layer: int, overrides: List[str]
) -> Path:
    """Resolves one dense layer shard through overrides (later wins), then base."""
    stem = f"exlr8-dense-{layer:03}.safetensors"
    for opt in reversed(overrides):
        candidate = k2_dir / "dense" / opt / stem
        if candidate.exists():
            return candidate
    base = k2_dir / "dense" / stem
    if not base.exists():
        raise FileNotFoundError(f"missing dense shard {base}")
    return base


def shard_layer(path: Path) -> int:
    with safe_open(str(path), framework="pt", device="cpu") as f:
        meta = f.metadata() or {}
        if "layer" in meta:
            return int(meta["layer"])
    return int(path.stem.rsplit("-", 1)[-1])


def shard_gate_record(path: Path, gate: str) -> Tuple[int, int]:
    """Returns `(out, in)` of a supported replicated fp8 b128 gate record."""
    stem = f"attention.{gate}_proj"
    with safe_open(str(path), framework="pt", device="cpu") as f:
        if f"{stem}.record" not in f.keys():
            raise KeyError(f"{path}: missing {stem}.record")
        rec = resolve_record(f, stem)
    if rec.format != FP8_BLOCK_FORMAT:
        raise ValueError(
            f"{path}:{stem} is format {rec.format}, not fp8 b128 ({FP8_BLOCK_FORMAT})"
        )
    if rec.side != 0:
        raise ValueError(f"{path}:{stem} has side {rec.side}, expected replicated (0)")
    return rec.out, rec.inp


def expected_factor_shapes(
    kda_flags: List[bool],
    ranks: Tuple[int, int],
    out_dim: int,
    in_dim: int,
) -> Dict[str, Tuple[int, int]]:
    """Expected overlay tensor names and shapes for every KDA slot."""
    r_f, r_g = ranks
    expected: Dict[str, Tuple[int, int]] = {}
    for slot in range(sum(1 for flag in kda_flags if flag)):
        for gate, rank in (("f", r_f), ("g", r_g)):
            base = f"{KDA_FACTORS_PREFIX}.{slot}.{gate}"
            expected[f"{base}.a"] = (rank, in_dim)
            expected[f"{base}.b"] = (out_dim, rank)
    return expected


def validate_factors(
    tensors: Dict[str, torch.Tensor], expected: Dict[str, Tuple[int, int]]
) -> None:
    """Asserts exact key set and shapes before any overlay file is written."""
    missing = sorted(set(expected) - set(tensors))
    extra = sorted(set(tensors) - set(expected))
    if missing or extra:
        raise ValueError(
            f"factor set mismatch: missing={missing[:4]} ({len(missing)}), "
            f"extra={extra[:4]} ({len(extra)})"
        )
    for name, shape in expected.items():
        actual = tuple(tensors[name].shape)
        if actual != shape:
            raise ValueError(f"{name}: shape {actual} != {shape}")


def load_calibration(path: Path) -> Dict[str, torch.Tensor]:
    """Loads calibration tensors from `.safetensors` or `.pt`."""
    if path.suffix == ".safetensors":
        data = load_file(str(path))
    elif path.suffix in (".pt", ".pth"):
        data = torch.load(str(path), map_location="cpu", weights_only=True)
    else:
        raise ValueError(f"unsupported calibration suffix {path.suffix!r}")
    if not isinstance(data, dict):
        raise ValueError(f"{path}: calibration must be a mapping")
    return {str(k): v for k, v in data.items()}


def slot_calibration(
    calib: Dict[str, torch.Tensor],
    slot: int,
    hidden: int,
    out_dim: int,
    heads: int,
) -> Tuple[torch.Tensor, Optional[torch.Tensor], Optional[torch.Tensor]]:
    """Validates and returns `(x, dt_bias, a_log)` for one KDA slot."""
    x_key = f"slot.{slot}.x"
    if x_key not in calib:
        raise ValueError(f"calibration missing {x_key}")
    x = calib[x_key]
    if not torch.is_tensor(x) or x.ndim != 2 or x.shape[1] != hidden or x.shape[0] < 1:
        raise ValueError(
            f"calibration {x_key} must be [T>=1, {hidden}], got "
            f"{tuple(x.shape) if torch.is_tensor(x) else type(x).__name__}"
        )
    dt_bias = calib.get(f"slot.{slot}.dt_bias")
    if dt_bias is not None and (
        not torch.is_tensor(dt_bias) or tuple(dt_bias.shape) != (out_dim,)
    ):
        raise ValueError(f"calibration slot.{slot}.dt_bias must be [{out_dim}]")
    a_log = calib.get(f"slot.{slot}.a_log")
    if a_log is not None and (
        not torch.is_tensor(a_log) or tuple(a_log.shape) != (heads,)
    ):
        raise ValueError(f"calibration slot.{slot}.a_log must be [{heads}]")
    return x, dt_bias, a_log


def factor_dense_shards(
    k2_dir: Path,
    kda_flags: List[bool],
    ranks: Tuple[int, int],
    method: str,
    dtype: torch.dtype,
    *,
    base_manifest: str = "k2",
    calib: Optional[Dict[str, torch.Tensor]] = None,
    oversample: int = 16,
    niter: int = 2,
) -> Dict[str, torch.Tensor]:
    """Returns all factor tensors keyed by overlay tensor name."""
    config = json.loads((k2_dir / "config.json").read_text(encoding="utf-8"))
    target = config["text_config"] if isinstance(config.get("text_config"), dict) else config
    hidden = int(target["hidden_size"])
    heads = int(target["num_attention_heads"])
    head_dim = int(target["head_dim"])
    lower = float(target.get("kda_lower_bound", -5.0))
    out_dim = heads * head_dim
    max_rank = min(hidden, out_dim)
    r_f, r_g = ranks
    for gate, rank in (("f", r_f), ("g", r_g)):
        if not (1 <= rank <= max_rank):
            raise ValueError(
                f"rank {gate}={rank} must be in [1, {max_rank}] "
                f"(hidden={hidden}, heads*head_dim={out_dim})"
            )

    manifest_path = k2_dir / "manifests" / f"exlr8-manifest-{base_manifest}.json"
    if not manifest_path.exists():
        raise FileNotFoundError(f"missing base manifest {manifest_path}")
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    overrides = parse_dense_field(manifest)
    check_local_dense_overrides(k2_dir, overrides)

    tensors: Dict[str, torch.Tensor] = {}
    kda_layers = sum(1 for flag in kda_flags if flag)
    for layer, is_kda in enumerate(kda_flags):
        if not is_kda:
            continue
        slot = kda_slot(kda_flags, layer)
        path = resolve_dense_shard(k2_dir, layer, overrides)
        meta_layer = shard_layer(path)
        if meta_layer != layer:
            raise ValueError(f"{path}: layer metadata {meta_layer} != {layer}")
        if calib is not None:
            x, dt_bias, a_log = slot_calibration(
                calib, slot, hidden, out_dim, heads
            )
        for gate, rank in (("f", r_f), ("g", r_g)):
            stem = f"attention.{gate}_proj"
            out, inp = shard_gate_record(path, gate)
            if out != out_dim or inp != hidden:
                raise ValueError(
                    f"{path}:{stem} shape {(out, inp)} != expected {(out_dim, hidden)}"
                )
            if rank > min(out, inp):
                raise ValueError(
                    f"{path}:{stem} rank {rank} > min(out, in) {min(out, inp)}"
                )
            w = load_fp8_block(path, stem)
            if calib is not None:
                a, b = calibrated_factor(
                    w,
                    x,
                    gate,
                    rank,
                    dtype=dtype,
                    dt_bias=dt_bias if gate == "f" else None,
                    a_log=a_log if gate == "f" else None,
                    head_dim=head_dim,
                    lower=lower,
                    method=method,
                    oversample=oversample,
                    niter=niter,
                )
            else:
                a, b = svd_factor(
                    w, rank, method=method, oversample=oversample, niter=niter
                )
                a, b = a.to(dtype), b.to(dtype)
            base = f"{KDA_FACTORS_PREFIX}.{slot}.{gate}"
            # Engine: a = B [r, in], b = A [out, r]; W_hat = b @ a.
            tensors[f"{base}.a"] = b.contiguous()
            tensors[f"{base}.b"] = a.contiguous()
    expected = expected_factor_shapes(kda_flags, ranks, out_dim, hidden)
    if len(expected) != kda_layers * 4:
        raise AssertionError("expected four factors per KDA slot")
    validate_factors(tensors, expected)
    return tensors


def _symlink(src: Path, dst: Path) -> None:
    dst.parent.mkdir(parents=True, exist_ok=True)
    os.symlink(os.path.abspath(src), dst)


def _write_exclusive(path: Path, text: str) -> None:
    with open(path, "x", encoding="utf-8") as f:
        f.write(text)


def _safe_component(name: str, what: str) -> None:
    if not name or name in {".", ".."} or "/" in name or "\\" in name or ".." in name:
        raise ValueError(f"unsafe {what} {name!r}")


def build_overlay_dir(
    k2_dir: Path,
    out_dir: Path,
    tensors: Dict[str, torch.Tensor],
    opt_name: str,
    manifest_name: str,
    ranks: Tuple[int, int],
    base_manifest: str = "k2",
    *,
    solver: str = "plain-svd",
    calibrated: bool = False,
    method: str = "lowrank",
    dtype_name: str = "bf16",
    oversample: int = 16,
    niter: int = 2,
) -> None:
    """Creates `out_dir` with symlinks plus the factor overlay."""
    _safe_component(manifest_name, "manifest name")
    _safe_component(opt_name, "opt name")
    if out_dir.exists():
        raise FileExistsError(f"{out_dir} already exists")
    src_manifests = k2_dir / "manifests"
    for suffix in (".json", ".safetensors"):
        existing = src_manifests / f"exlr8-manifest-{manifest_name}{suffix}"
        if existing.exists():
            raise FileExistsError(
                f"manifest name {manifest_name!r} collides with source {existing}"
            )
    base_path = src_manifests / f"exlr8-manifest-{base_manifest}.json"
    if not base_path.exists():
        raise FileNotFoundError(f"missing base manifest {base_path}")
    manifest = json.loads(base_path.read_text(encoding="utf-8"))
    inherited = parse_dense_field(manifest)
    validate_overrides(inherited + [opt_name])
    check_local_dense_overrides(k2_dir, inherited)
    if (k2_dir / "dense" / opt_name).exists():
        raise FileExistsError(f"{k2_dir / 'dense' / opt_name} already exists")
    r_f, r_g = ranks

    out_dir.mkdir(parents=True)
    config = json.loads((k2_dir / "config.json").read_text(encoding="utf-8"))
    target = config["text_config"] if isinstance(config.get("text_config"), dict) else config
    target["kda_gate_ranks"] = [int(r_f), int(r_g)]
    _write_exclusive(out_dir / "config.json", json.dumps(config, indent=2) + "\n")

    out_manifests = out_dir / "manifests"
    out_manifests.mkdir()
    for entry in sorted(src_manifests.iterdir()):
        _symlink(entry, out_manifests / entry.name)
    manifest["name"] = manifest_name
    combined = inherited + [opt_name]
    dense = manifest.get("dense")
    if isinstance(dense, dict):
        dense = dict(dense)
        dense["overrides"] = combined
        manifest["dense"] = dense
    else:
        manifest["dense"] = combined
    manifest["overlay"] = {
        "kind": KDA_FACTORS_PREFIX,
        "solver": solver,
        "calibrated": bool(calibrated),
        "method": method,
        "ranks": [int(r_f), int(r_g)],
        "dtype": dtype_name,
        "oversample": int(oversample),
        "niter": int(niter),
    }
    new_manifest = out_manifests / f"exlr8-manifest-{manifest_name}.json"
    _write_exclusive(new_manifest, json.dumps(manifest, indent=2) + "\n")

    src_dense = k2_dir / "dense"
    out_dense = out_dir / "dense"
    out_dense.mkdir()
    for entry in sorted(src_dense.iterdir()):
        _symlink(entry, out_dense / entry.name)
    opt_dir = out_dense / opt_name
    opt_dir.mkdir()
    metadata = {
        "format": "tessera-exlr8-extra-factors-v1",
        "kind": KDA_FACTORS_PREFIX,
        "solver": solver,
        "calibrated": "true" if calibrated else "false",
        "method": method,
        "ranks": f"{int(r_f)},{int(r_g)}",
        "dtype": dtype_name,
        "oversample": str(int(oversample)),
        "niter": str(int(niter)),
    }
    save_file(tensors, str(opt_dir / FACTORS_FILE), metadata=metadata)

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
        description=(
            "Factor Ling-3.2-Flash k2 KDA f/g gates into a lightweight overlay "
            "directory. With --calib-path uses calibrated ASVD (D*W*L); without "
            "it runs a plain unweighted SVD control on W."
        )
    )
    parser.add_argument("--k2-dir", type=Path, required=True)
    parser.add_argument("--out-dir", type=Path, required=True)
    parser.add_argument("--r-f", type=int, default=256)
    parser.add_argument("--r-g", type=int, default=512)
    parser.add_argument("--method", choices=["lowrank", "exact"], default="lowrank")
    parser.add_argument("--oversample", type=int, default=16)
    parser.add_argument("--niter", type=int, default=2)
    parser.add_argument("--dtype", choices=["bf16", "f32"], default="bf16")
    parser.add_argument(
        "--calib-path",
        type=Path,
        default=None,
        help="Calibration tensors (.safetensors or .pt) with slot.<slot>.x keys; "
        "enables calibrated ASVD (D*W*L). Omit for the plain-SVD control.",
    )
    parser.add_argument("--opt-name", default=None)
    parser.add_argument("--manifest-name", default=None)
    parser.add_argument("--base-manifest", default="k2")
    args = parser.parse_args()

    opt_name = args.opt_name or f"asvd-f{args.r_f}-g{args.r_g}"
    manifest_name = args.manifest_name or f"k2-{opt_name}"
    dtype = torch.bfloat16 if args.dtype == "bf16" else torch.float32
    config = json.loads((args.k2_dir / "config.json").read_text(encoding="utf-8"))
    flags = config_schedule(config)
    calibrated = args.calib_path is not None
    solver = "asvd-calibrated" if calibrated else "plain-svd"
    calib = load_calibration(args.calib_path) if args.calib_path is not None else None
    print(
        f"Ling-3.2 k2: {sum(flags)} KDA layers, ranks f={args.r_f} g={args.r_g}, "
        f"method={args.method}, dtype={args.dtype}, solver={solver}"
        + ("" if calibrated else " (control: unweighted SVD on W)")
    )
    tensors = factor_dense_shards(
        args.k2_dir,
        flags,
        (args.r_f, args.r_g),
        args.method,
        dtype,
        base_manifest=args.base_manifest,
        calib=calib,
        oversample=args.oversample,
        niter=args.niter,
    )
    build_overlay_dir(
        args.k2_dir,
        args.out_dir,
        tensors,
        opt_name,
        manifest_name,
        (args.r_f, args.r_g),
        base_manifest=args.base_manifest,
        solver=solver,
        calibrated=calibrated,
        method=args.method,
        dtype_name=args.dtype,
        oversample=args.oversample,
        niter=args.niter,
    )
    total = sum(t.numel() * t.element_size() for t in tensors.values())
    print(
        f"Wrote {len(tensors)} tensors ({total / 1e6:.1f} MB) to "
        f"{args.out_dir}/dense/{opt_name}/{FACTORS_FILE}"
    )
    print(f"Manifest: {manifest_name} ({args.out_dir}/manifests/exlr8-manifest-{manifest_name}.json)")


if __name__ == "__main__":
    main()
