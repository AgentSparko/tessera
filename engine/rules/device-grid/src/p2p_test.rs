use crate::arx::{
    PIPE_GATHER_BYTES, SINGLE_CTA_BYTES, SINGLE_LANE_BYTES, TWO_SHOT_BYTES,
    resolve_knobs as arx_resolve_knobs, sum_chunk, use_pipe_gather, use_single_lane,
};
use crate::p2p::{
    CROSS, CROSSOVER, LARGE_GRID, SLOT_BYTES, Schedule, ack_offset, area_bytes, intel_source, pick,
    resolve_knobs as p2p_resolve_knobs, resolved_grids, source, spin_limit, wire_bytes,
};
use tessera_device::{Backend, Options, flatten};
use tessera_lower::Knobs;
use tessera_mem::DType;

#[test]
fn p2p_kernel_flattens() {
    let source = source();
    let mut texts = vec![intel_source()];
    for backend in [Backend::Cuda, Backend::Rocm] {
        let options = Options::plain(backend);
        let flat = flatten("p2p.kernel", &source, &|_| None, &options).unwrap();
        texts.push(flat.text);
    }
    for text in &texts {
        assert!(text.contains("tessera_p2p_sum"));
        assert!(text.contains("tessera_p2p_sum_bf16"));
        assert!(text.contains("tessera_p2p_sum_fp16"));
        assert!(text.contains("tessera_p2p_sum_fp8"));
        assert!(text.contains("tessera_p2p_rs_fp8"));
        assert!(text.contains("tessera_p2p_gather"));
        assert!(text.contains("tessera_p2p_gather_rows"));
        assert!(text.contains("tessera_p2p_gather_rows_bf16"));
        assert!(text.contains("tessera_p2p_gather_rows_fp16"));
        assert!(text.contains("tessera_p2p_gather_rows_fp8"));
        assert!(text.contains("rs_ag_n"));
        assert!(text.contains("rs_reduce_own"));
        assert!(text.contains("sum_range"));
        assert!(text.contains("add_pair"));
        assert!(text.contains("seq_ptr"));
        assert!(text.contains("timeout_ticks"));
        assert!(text.contains("SCHED_IO_BF16"));
        assert!(text.contains("load_io4"));
    }
}

#[test]
fn p2p_layout_and_schedule() {
    assert_eq!(ack_offset(4), 8 * SLOT_BYTES);
    assert_eq!(area_bytes(4), 8 * SLOT_BYTES + 4096);
    let p = |b, r, s, c| pick(b, b, r, s, c);
    assert_eq!(p(12 << 10, 4, Schedule::Auto, CROSS), (0, 1));
    assert_eq!(
        p(12 << 10, 4, Schedule::Auto, [0, 8 << 10]),
        (3, LARGE_GRID)
    );
    assert_eq!(p(CROSSOVER, 4, Schedule::Auto, CROSS), (2, LARGE_GRID));
    assert_eq!(p(CROSSOVER, 8, Schedule::Auto, CROSS), (2, LARGE_GRID));
    assert_eq!(p(CROSSOVER, 3, Schedule::Auto, CROSS), (1, LARGE_GRID));
    assert_eq!(p(CROSSOVER, 5, Schedule::Auto, CROSS), (1, LARGE_GRID));
    assert_eq!(p(CROSSOVER, 6, Schedule::Auto, CROSS), (1, LARGE_GRID));
    assert_eq!(p(64 << 10, 3, Schedule::Auto, CROSS), (3, LARGE_GRID));
    assert_eq!(p(64 << 10, 5, Schedule::Auto, CROSS), (3, LARGE_GRID));
    assert_eq!(p(64 << 10, 6, Schedule::Auto, CROSS), (3, LARGE_GRID));
    assert_eq!(p(CROSSOVER, 2, Schedule::Auto, CROSS), (0, LARGE_GRID));
    assert_eq!(p(1 << 20, 4, Schedule::Auto, CROSS), (3, LARGE_GRID));
    assert_eq!(p(1 << 20, 5, Schedule::Auto, CROSS), (3, LARGE_GRID));
    assert_eq!(p(1 << 20, 8, Schedule::Auto, CROSS), (3, LARGE_GRID));
    assert_eq!(p(1 << 20, 4, Schedule::Fanout, CROSS), (0, LARGE_GRID));
    assert_eq!(p(128 << 10, 4, Schedule::Fanout, CROSS), (0, LARGE_GRID));
    assert_eq!(p(1024, 4, Schedule::Rounds, CROSS), (1, 1));
    assert_eq!(p(1024, 4, Schedule::Butterfly, CROSS), (2, 1));
    assert_eq!(p(1024, 8, Schedule::Butterfly, CROSS), (2, 1));
    assert_eq!(p(1024, 3, Schedule::Scatter, CROSS), (3, 1));
    assert_eq!(p(1024, 4, Schedule::Scatter, CROSS), (3, 1));
    assert_eq!(p(1024, 5, Schedule::Scatter, CROSS), (3, 1));
    assert_eq!(p(1024, 8, Schedule::Scatter, CROSS), (3, 1));
    assert_eq!(p(1024, 2, Schedule::Scatter, CROSS), (0, 1));
    assert_eq!(p(1024, 3, Schedule::Butterfly, CROSS), (1, 1));
    assert_eq!(p(1024, 2, Schedule::Butterfly, CROSS), (0, 1));

    // Narrow wire types keep small payloads in butterfly.
    assert_eq!(wire_bytes(65536, DType::F32), 256 << 10);
    assert_eq!(wire_bytes(65536, DType::Bf16), 128 << 10);
    assert_eq!(wire_bytes(65536, DType::Fp8), 65536 + 4096 * 2);
    for (elems, wire, sched) in [
        (8192, DType::Bf16, 2),
        (65536, DType::F32, 3),
        (65536, DType::Bf16, 2),
        (65536, DType::Fp8, 2),
        (131072, DType::Bf16, 3),
        (131072, DType::Fp8, 2),
        (262144, DType::Fp8, 3),
    ] {
        assert_eq!(
            pick(elems * 4, wire_bytes(elems, wire), 4, Schedule::Auto, CROSS),
            (sched, LARGE_GRID),
            "elems={elems} wire={wire:?}"
        );
    }
}

#[test]
fn collective_chip_scoping() {
    let mut knobs = Knobs::default();
    // Rank-local launch knobs may vary by chip.
    for spec in [
        "grid_sum:threads=256,chip=sm_121",
        "grid_sum:share=4,chip=sm_121",
        "p2p_sum:threads=128,chip=sm_121",
        "p2p_sum:grid=8,chip=sm_121",
        "p2p_sum:collect_grid=48,chip=sm_121",
        "p2p_sum:min_blocks=4,chip=sm_121",
        "arx_sum:single_cta_bytes=32768,chip=sm_121",
        "arx_sum:max_grid=24,chip=sm_121",
        "arx_sum:gather_max_grid=20,chip=sm_121",
        "arx_sum:min_blocks=2,chip=sm_121",
        // Peer-visible protocol switches stay group-wide across mixed chips.
        "p2p_sum:crossover=131072,chip=sm_121",
        "p2p_sum:scatter_crossover=16384,chip=sm_121",
        "arx_sum:two_shot_bytes=4096,chip=sm_121",
        "arx_sum:single_lane_bytes=4096,chip=sm_121",
        "arx_sum:pipe_gather_bytes=4096,chip=sm_121",
        // Row-scoped entries do not match rowless resident collectives.
        "arx_sum:max_grid=12,rows=1..4,chip=sm_121",
    ] {
        knobs.parse(spec).unwrap();
    }

    let hit_k = crate::chip_knobs(&knobs, "sm_121");
    let miss_k = crate::chip_knobs(&knobs, "sm_120");
    let hit_grid = crate::sums::Tune::of(&hit_k);
    let miss_grid = crate::sums::Tune::of(&miss_k);
    assert_eq!((hit_grid.threads(), hit_grid.share()), (256, 4));
    assert_eq!((miss_grid.threads(), miss_grid.share()), (512, 64));

    let (p2p_a, p2p_b) = (
        p2p_resolve_knobs(&knobs, "sm_121"),
        p2p_resolve_knobs(&knobs, "sm_120"),
    );
    assert_eq!(
        (
            p2p_a.threads,
            p2p_a.grid,
            p2p_a.collect_grid,
            p2p_a.min_blocks
        ),
        (128, Some(8), Some(48), Some(4)),
    );
    assert_eq!(
        (
            p2p_b.threads,
            p2p_b.grid,
            p2p_b.collect_grid,
            p2p_b.min_blocks
        ),
        (256, None, None, None),
    );
    assert_eq!((p2p_a.cross, p2p_b.cross), (CROSS, CROSS));
    assert_eq!(
        pick(64 << 10, 64 << 10, 4, Schedule::Auto, p2p_a.cross),
        pick(64 << 10, 64 << 10, 4, Schedule::Auto, p2p_b.cross),
    );

    let (arx_a, arx_b) = (
        arx_resolve_knobs(&knobs, "sm_121", 32, 4, 1),
        arx_resolve_knobs(&knobs, "sm_120", 32, 4, 1),
    );
    assert_eq!(
        (
            arx_a.single_cta_bytes,
            arx_a.max_grid_cap,
            arx_a.gather_max_grid,
            arx_a.min_blocks,
        ),
        (32768, 24, 20, Some(2)),
    );
    assert_eq!(
        (
            arx_b.single_cta_bytes,
            arx_b.max_grid_cap,
            arx_b.gather_max_grid,
            arx_b.min_blocks,
        ),
        (SINGLE_CTA_BYTES, 32, 32, None),
    );
    assert_eq!(
        (
            arx_a.two_shot_bytes,
            arx_a.single_lane_bytes,
            arx_a.pipe_gather_bytes,
        ),
        (TWO_SHOT_BYTES, SINGLE_LANE_BYTES, PIPE_GATHER_BYTES),
    );
    assert_eq!(
        (
            arx_b.two_shot_bytes,
            arx_b.single_lane_bytes,
            arx_b.pipe_gather_bytes,
        ),
        (TWO_SHOT_BYTES, SINGLE_LANE_BYTES, PIPE_GATHER_BYTES),
    );
    assert_eq!(
        sum_chunk(16384, DType::F32, 4, true, arx_a.two_shot_bytes),
        sum_chunk(16384, DType::F32, 4, true, arx_b.two_shot_bytes),
    );
    assert_eq!(
        use_single_lane(true, 64 << 10, arx_a.single_lane_bytes),
        use_single_lane(true, 64 << 10, arx_b.single_lane_bytes),
    );
    assert_eq!(
        use_pipe_gather(DType::Bf16, 64 << 10, arx_a.pipe_gather_bytes),
        use_pipe_gather(DType::Bf16, 64 << 10, arx_b.pipe_gather_bytes),
    );

    // Unscoped protocol overrides shift every rank identically.
    knobs.parse("p2p_sum:crossover=131072").unwrap();
    knobs.parse("arx_sum:two_shot_bytes=4096").unwrap();
    let (p2p_ga, p2p_gb) = (
        p2p_resolve_knobs(&knobs, "sm_121"),
        p2p_resolve_knobs(&knobs, "sm_120"),
    );
    assert_eq!(
        pick(64 << 10, 64 << 10, 4, Schedule::Auto, p2p_ga.cross),
        (0, 1),
    );
    assert_eq!(p2p_ga.cross, p2p_gb.cross);
    let (arx_ga, arx_gb) = (
        arx_resolve_knobs(&knobs, "sm_121", 32, 4, 1),
        arx_resolve_knobs(&knobs, "sm_120", 32, 4, 1),
    );
    assert!(sum_chunk(16384, DType::F32, 4, true, arx_ga.two_shot_bytes).1);
    assert_eq!(arx_ga.two_shot_bytes, arx_gb.two_shot_bytes);
}

#[test]
fn spin_units_backend_split() {
    assert_eq!(spin_limit(true, 19.2e6, 999), 999, "intel waits on spins");
    assert_eq!(spin_limit(true, 1.0e6, 999), 999, "intel ignores ticks");
    assert_eq!(
        spin_limit(false, 1.0e6, 999),
        120_000_000,
        "non-intel waits on ticks"
    );
    assert_eq!(
        spin_limit(false, 1.0e6, u64::MAX),
        120_000_000,
        "non-intel ignores spins"
    );
    assert_eq!(
        spin_limit(false, 2.0e6, 999),
        240_000_000,
        "tick budget scales with ticks"
    );
}

#[test]
fn p2p_grid_and_packer() {
    let mut k = Knobs::default();
    let d = p2p_resolve_knobs(&k, "sm_120");
    assert_eq!(resolved_grids(&d, 188), (LARGE_GRID, 64));
    assert_eq!(resolved_grids(&d, 48), (LARGE_GRID, 24));
    assert_eq!(resolved_grids(&d, 8), (8, 8));

    // Legacy `grid` override caps both all-reduce and collective paths.
    k.parse("p2p_sum:grid=10").unwrap();
    let g_only = p2p_resolve_knobs(&k, "sm_120");
    assert_eq!(resolved_grids(&g_only, 188), (10, 10));

    // Explicit `collect_grid` overrides `grid` for reduce-scatter / gather-rows.
    k.parse("p2p_sum:collect_grid=48").unwrap();
    let both = p2p_resolve_knobs(&k, "sm_120");
    assert_eq!(resolved_grids(&both, 188), (10, 48));
    assert_eq!(resolved_grids(&both, 32), (10, 32));

    // CUDA/ROCm P2P kernels must keep the shared exact `prim::pack_fp8_blk`.
    let flat = flatten(
        "p2p.kernel",
        &source(),
        &|_| None,
        &Options::plain(Backend::Cuda),
    )
    .unwrap();
    assert!(flat.text.contains("using prim::pack_fp8_blk;"));
    let bits = (598.5_f32 / 448.0_f32).to_bits();
    assert_eq!(((bits + 0xFFFF) >> 16) as u16, 0x3FAB);
}

#[test]
fn intel_one_shot_dispatch() {
    use std::{fs, process::Command};
    let intel = intel_source();
    assert!(intel.contains("else if (sched == 4u && blocks == 1u"));
    assert_eq!(intel.matches("spin_peers(areas, mine").count(), 3);
    // Post-broadcast barrier prevents multi-row SLM WAR hazard.
    let wg = intel.find("norm_wg_sum(").unwrap();
    assert!(intel[wg..wg + 500].contains("res = red[0];\n    barrier(CLK_LOCAL_MEM_FENCE);"));
    // Peer ack wait precedes slot writes in `fused_push`.
    let p = &intel[intel.find("fused_push(").unwrap()..][..1024];
    let ack = p.find("spin_peers(areas, mine, seq, me, nr, seq - (ulong)2, true");
    assert!(ack.unwrap() < p.find("write_slice(").unwrap());
    let c = crate::p2p::ONE_SHOT_MAX;
    assert_eq!(crate::p2p::intel_sched(true, 0, 1, 4, 5120, c), 4);
    assert_eq!(crate::p2p::intel_sched(true, 0, 1, 4, 8192, c), 4);
    // Verify Xe2 LSC coherence ISA when `ocloc` is installed.
    let run = |s: &str| Command::new("ocloc").args(s.split_whitespace()).output();
    if run("--version").is_err() {
        return;
    }
    let d = format!("/tmp/p2p_lsc_{}", std::process::id());
    let _ = fs::remove_dir_all(&d);
    fs::create_dir_all(&d).unwrap();
    fs::write(format!("{d}/k.cl"), &intel).unwrap();
    let b = run(&format!(
        "compile -file {d}/k.cl -device 0xe223 -output {d}/k -options -cl-std=CL2.0"
    ))
    .unwrap();
    let cmd = format!("disasm -file {d}/k_bmg.bin -device 0xe223 -dump {d} -q");
    let dis = b.status.success() && run(&cmd).unwrap().status.success();
    let rd = |f| fs::read_to_string(format!("{d}/{f}")).unwrap_or_default();
    let (ze, a0, a1) = (
        rd(".ze_info"),
        rd(".text.tessera_p2p_sum_bf16.asm"),
        rd(".text.tessera_p2p_sum_norm_bf16.asm"),
    );
    let _ = fs::remove_dir_all(&d);
    let log = String::from_utf8_lossy(&b.stdout).into_owned() + &String::from_utf8_lossy(&b.stderr);
    assert!(dis && !log.contains("warning:"), "ocloc:\n{log}");
    assert!(!ze.contains("spill_mem_size:") && !ze.contains("scratch_mem_size:"));
    let ops = "fence.ugm.evict.sysrel fence.ugm.invalidate.gpus load.ugm.d32x2.a64.uc.uc store.ugm.d32x2.a64.uc.uc";
    for asm in [a0, a1] {
        for op in ops.split(' ') {
            assert!(asm.contains(op), "missing {op}");
        }
    }
}
