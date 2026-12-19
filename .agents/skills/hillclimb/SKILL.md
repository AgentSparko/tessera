---
name: hillclimb
description: >-
  End-to-end GPU kernel and serving hill-climbing playbook for Tessera across
  CUDA, ROCm, Metal, and multi-node clusters. Use when profiling a model,
  optimizing kernels or dispatch thresholds, running paired benchmarks, or
  shipping verified performance PRs.
---

# Tessera Hill-Climbing Playbook

Systematic loop to find real GPU bottlenecks, validate wins in isolation with
cold-weight microbenchmarks and hardware parity, confirm end-to-end speedups,
and land clean incremental PRs.

## Core Principles

1. **Profile before editing.** Never guess the bottleneck. Start from
   `/tune/measure` per-kernel GPU timings (`spent`), not intuition.
2. **Keep every verified win.** Gains of `0.5%` compound across a campaign. Do
   not drop a real win as "within the noise floor"; let a human decide if an
   experiment is worth keeping.
3. **Measure cold weights, not L2 hits.** A single 20 MB projection fits inside
   L2 (24 MB on GB10, 32 MB on Strix Halo). In microbenchmarks, rotate at least
   `4–8` distinct weight copies (`> 2× L2`) so DRAM bandwidth matches full-model
   execution.
4. **Separate steady-state speed from compile/capture.** Warm up shapes once
   before `/tune/measure`. In `gr8`, salted prompts can hit a new remainder `M`
   and pay a one-time `plan: capture` cost; verify suspicious single-run deltas
   by inspecting per-call kernel times.
5. **Expose knobs, avoid arbitrary limits.** Turn tile sizes, warp counts,
   split-K wave targets, and row cutoffs into `knob_table!` entries so recipes
   and autotuners can tune them without recompiling.
6. **One subsystem per PR.** Keep each PR scoped to one clean win branched off
   fresh `origin/main`, with a complete Hardware Proof Card from
   `.agents/PULL_REQUESTS.md`.

## Cluster & Build Hygiene

- **Box booking:** Check and claim target hardware via the lab booking service
  before touching it. Never run on unbooked machines. Release boxes promptly
  when finished.
- **Multi-node weight staging:** Stage weights once on rank 0 NVMe and serve
  other ranks over high-speed NFS (`nconnect=8`, `O_DIRECT` verified) instead
  of duplicating hundreds of GBs per node. Verify RDMA/RoCE interfaces via
  `lldp` and `--verbs`.
- **Clean process restarts:** Never run `pkill -f <name>` inside the same SSH
  command that launches `<name>` (it can match and kill its own subshell). Stop
  with `pkill -TERM -x <binary>` in one command, confirm clean exit, then launch
  with `nohup ... < /dev/null &`.
- **Fast remote rebuilds:** Mount a persistent `CARGO_TARGET_DIR` and
  `CARGO_HOME` in your build container (e.g., `-e CARGO_HOME=/root/.cargo
  -e CARGO_TARGET_DIR=/target`). Single-crate test rebuilds drop to ~1 s and
  full `tesserax` relinks to ~15–20 s.
- **Sanity-check serving config first:** Before writing kernels, verify the
  recipe is not leaving free performance on the table:
  - `sum_wire = "fp8"` + `arx_sum:direct_stage=1` on multi-node ARX.
  - `kv_dtype` (`int4` or `nvfp4` where supported by the attention kernel).
  - `a8` / `mx8_f16` activations where supported.
  - Check `moe = "tp"` vs `moe = "tp2"` (`all_gather` + `reduce_scatter` cost).
  - Use `--effort none` in `gr8` when benchmarking raw decode speed so variable
    thinking length does not add noise.

## Step 1: Capture Baseline & Profile

Start `tesserax` with `--tune` on the target hardware and capture BOTH:

1. **End-to-end paired baseline (`gr8`):**
   ```bash
   python3 bench/bench.py \
     --url http://<host>:<port> --model <model> \
     --effort none --stages decode,concurrency,prefill \
     --streams 1,2,4 --runs 2 --duration 15 --warmup 1 \
     --prefill-sizes 512,2048 --json baseline.json
   ```
   Pass `--url` without `/v1` (`bench.py` appends `/metrics` and
   `/v1/chat/completions`).

2. **Per-kernel GPU profiles (`/tune/measure`):**
   Send `POST http://<host>:<port>/tune/measure` with JSON body
   `{"prompt_tokens": N, "tokens": M, "streams": S}` (strict schema: do not add
   unknown keys). Warm up once, then record:
   - `c1_decode`: `prompt_tokens=64, tokens=48, streams=1`
   - `c4_decode`: `prompt_tokens=64, tokens=48, streams=4`
   - `pf_512` / `pf_2048`: `prompt_tokens=512|2048, tokens=4, streams=1`

   Aggregate `spent` (skipping `engine:`, `gpu:`, `plan:`, `all_reduce:` wrapper
   buckets) by **kernel family** and by **kernel + shape**. For each top entry,
   record `ms`, `count`, `ms/call`, and `attrs` (`regs`, `local`, `shared`,
   `ctas`).

## Step 2: High-Yield Bottleneck Checklist

Inspect the top 5 kernels by GPU time against these recurring failure modes:

1. **Under-occupied small-M tiles (`M = 9..64`):**
   Speculative decode verify and multi-stream decode frequently land in
   `M = 9..64`. If a rule falls onto a `128×128` prefill tile, narrow projections
   launch fewer CTAs than SMs/CUs (e.g., `N=3072` -> 24 CTAs on 48 SMs; `N=896`
   -> 7 CTAs) and waste warps on zero-padded rows.
   - *Fix:* Add small-M tiles (`MT ∈ {16, 32, 64}`) with 2-stage async weight
     prefetch and single-launch split-K (`draft.scratch(...).counters(...)` with
     `st.global.cg` + `__threadfence()` + `prim::fetch_add_gpu` + `ld.global.cg`)
     driven by a tunable wave CTA target.
2. **Dispatch dead zones between decode and prefill rules:**
   Check whether `decode:max_rows` stops below `prefill:min_rows_per_expert *
   experts / top_k`. High-expert-count MoE models (e.g., 512 experts) can fall
   into this gap at `M = 33..63` and run unfused per-projection kernels.
3. **Disabled pipelining or scalar unpacks:**
   Check `pipe_min_rows` (disabling 2-stage `cp.async` below `M = 129`),
   `HOIST_W` disabled under `X_BF16`, scalar 16-bit loads where 128-bit `uint4`
   loads are aligned, and barrier counts per K-stage (2 barriers with wider `sx`
   often beats 3 barriers with half-width `sx`).
4. **Register spills & low occupancy:**
   Check `attrs.local > 0` (any spill is urgent) and `attrs.ctas == 1`. Balance
   `__launch_bounds__`, accumulator tile size (`NI`/`MI`), and shared memory
   footprint.
5. **Cost-model mis-scoring:**
   When adding split-K (`across *= ks`) or new tiles, update `kernel_load` to
   divide `trips` by `ks` and avoid inflating `x_bytes` by `sqrt(ks)`. If the
   cost model over-estimates work, the lowerer silently picks a slower fallback.
6. **Fallback sites:**
   Check startup warnings (`lowering fell off fast path`) with
   `--explain-lowering`. Any hot layer shape missing a fast rule is immediate
   headroom.
7. **On-disk weight format mismatch:**
   Confirm what weight dtype is actually running. Recipe `weight_dtype` only
   repacks unquantized formats (`bf16`/`f16`/`f32`/`fp8_g128`); pre-quantized
   tensors (e.g., `q8_0` / `int8_g32`) stay in their native rule crate.

## Step 3: Fast Inner Loop (Parity -> Cold Microbench -> Cluster)

1. Create a clean git worktree off `origin/main`:
   ```bash
   git worktree add -b perf/<crate>-<topic> /private/tmp/tessera-wt-<topic> origin/main
   ```
2. Implement the kernel and knob table changes. Keep comments concise
   (stickler enforces `max_comment_words = 10` and `max_name_segments = 3`).
3. **Run real GPU parity first** on the target box (`TESSERA_REQUIRE_GPU=cuda`
   or `rocm`), covering:
   - All supported weight forms and both `F32` and `BF16` I/O.
   - Aligned `N` and tail-masked `N` (non-multiple of tile width).
   - Both `ks = 1` and `ks > 1` split-K paths.
4. **Run a cold-weight microbenchmark** (in a scratch/untracked test on the GPU
   box; remove before commit) sweeping the exact `(M, N, K)` shapes from Step 1
   with `>= 4` rotating weight buffers (`> 2× L2`). Verify speedups across all
   hot shapes and confirm zero regressions before relinking `tesserax`.
5. **Build `tesserax` and run paired end-to-end verification:**
   - Re-run `/tune/measure` (`c1_decode`, `c4_decode`, `pf_512`/`pf_2048`) and
     verify per-call kernel times and `attrs` (`local == 0`).
   - Re-run `gr8/bench/bench.py` with `--baseline baseline.json`.
   - Check GPU clocks and temperatures (`nvidia-smi` / `rocm-smi`) if any stage
     drifts unexpectedly.

## Step 4: Ship Clean PRs & Monitor CI

Before committing, run all local gates inside the worktree:

```bash
cargo fmt --check -p <crate>
cargo clippy -p <crate> --all-targets -- -D warnings
cargo nextest run -p <crate>
bash tools/scripts/stickler.sh lint --staged
```

Check `.agents/PULL_REQUESTS.md` for full PR requirements:

- Conventional Commit title (`perf(<scope>): ...`), no AI `Co-Authored-By`.
- Start the PR body with the **Hardware Proof Card** (exact revision SHA vs
  parent, spill counts, real GPU parity details, fallback counts, protected
  files touched, paired speed table).
- Monitor every open PR until CI is green; rebase promptly if `main` moves and
  re-verify hardware parity if conflict resolution touches kernel code.
- Clean up scratch files and remove temporary worktrees once merged.
