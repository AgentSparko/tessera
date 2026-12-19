//! CUDA exact-FP32 listed GQA-256 edges on crafted inputs.

use tessera_attention as _;
use tessera_cuda_attention as _;
use tessera_cuda_gqa256 as _;

mod common;

use tessera_graph::DimName::{self, Context, Rows, Seqs};
use tessera_graph::{Graph, Mask, NodeId, Op, Role};
use tessera_interp::{Store, Tensor, run, run_kept};
use tessera_kv::Move;
use tessera_lower::{
    Arg, Cache, Compute, Device, Extent, Pins, Settings,
    form::{BF16_FORM, F32_FORM, FP8_FORM, Load},
    kept, lower,
};
use tessera_rule_cases::testing::cuda::{cuda_runs, find_step};
use tessera_run::{Backed, HostPool, open};

use common::{
    HOST_BIT, SKIP, assert_close, assert_out, forward_gqa256_graph, make_ids, max_abs_diff,
    ragged_gqa256_graph,
};

fn draw_f32(len: usize, state: &mut u64) -> Vec<f32> {
    (0..len)
        .map(|_| {
            *state = state
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            let bits = (*state >> 40) as i32 - (1 << 23);
            (bits as f32) * (1.0 / (1u32 << 23) as f32)
        })
        .collect()
}

/// Noise q, k and v feeds over 32 picks.
fn noise_feeds(slots: Vec<u32>, pos: Vec<u32>, ctx: usize, seed: &mut u64) -> [Tensor; 6] {
    let (rows, ids) = (pos.len(), make_ids(&pos, 32, ctx));
    let mut draw = |shape: Vec<usize>| {
        let n = shape.iter().product();
        Tensor::f32(shape, draw_f32(n, seed))
    };
    let qkv = [
        draw(vec![rows, 24, 256]),
        draw(vec![rows, 2, 256]),
        draw(vec![rows, 2, 256]),
    ];
    common::pack_feeds(qkv, ids, slots, pos, 32)
}

fn exact_dev(settings: &Settings, kv: &'static dyn Load) -> Device {
    let pins = Pins::all(F32_FORM).kept(kv);
    Device::guess(settings)
        .pinned(pins)
        .with_compute(Compute::Exact)
}

fn exact_dev_min1(settings: &tessera_lower::Settings) -> Device {
    let mut dev = exact_dev(settings, F32_FORM);
    let spec = "fast_gqa256_f32_attend:min_groups=1";
    dev.knobs.parse(spec).unwrap();
    dev
}

/// Lowers `g`, checks the exact kernel pick, and runs `ins`.
fn run_f32(
    settings: &Settings,
    dev: &Device,
    g: &Graph,
    sizes: &[(DimName, u64)],
    ins: &[Tensor],
) -> Vec<Tensor> {
    let plan = lower(g, 0, sizes, dev).unwrap();
    find_step(&plan, "fast_gqa256_f32_attend");
    let views: Vec<_> = ins.iter().map(Tensor::view).collect();
    open(plan, settings).unwrap().run(&views).unwrap()
}

/// `run_f32` against the interpreter, within 1e-5.
fn check_f32(
    settings: &Settings,
    dev: &Device,
    g: &Graph,
    sizes: &[(DimName, u64)],
    ins: &[Tensor],
    label: &str,
) {
    let want = run(g, &[], 0, ins).unwrap();
    let got = run_f32(settings, dev, g, sizes, ins);
    assert_out(label, &got, &want, 1.0e-5);
}

fn near_max(v: &f32) -> bool {
    v.is_finite() && (v - f32::MAX).abs() <= f32::MAX * 1.0e-5
}

fn all_max(got: &[Tensor]) -> bool {
    got[0].floats().unwrap().iter().all(near_max)
}

fn check_exact_and_range(settings: &tessera_lower::Settings) {
    let g = forward_gqa256_graph(Mask::Causal, 1, None, 16, 24, 2, 32);
    let z = |h, val| Tensor::f32(vec![1, 16, h, 256], vec![val; 16 * h * 256]);
    let mut ids_one = vec![SKIP; 16 * 32];
    for row in ids_one.chunks_mut(32) {
        row[0] = 0;
    }
    let ins_257 = [
        z(24, 0.0),
        z(2, 0.0),
        z(2, 257.0),
        Tensor::u32(vec![1, 16, 32], ids_one),
    ];

    let mut ids_multi = vec![SKIP; 16 * 32];
    for (r, row) in ids_multi.chunks_mut(32).enumerate() {
        for (i, dst) in row.iter_mut().take((r + 1).min(16)).enumerate() {
            *dst = i as u32;
        }
    }
    let ins_max = [
        z(24, 0.0),
        z(2, 0.0),
        z(2, f32::MAX),
        Tensor::u32(vec![1, 16, 32], ids_multi.clone()),
    ];

    let mut k_ext = vec![0.0f32; 16 * 2 * 256];
    let mut v_ext = vec![0.0f32; 16 * 2 * 256];
    for t in 0..16 {
        let k_val = if t % 2 == 0 { 40.0f32 } else { -40.0f32 };
        let v_val = (t as f32) + 1.5;
        for h in 0..2 {
            for d in 0..256 {
                k_ext[(t * 2 + h) * 256 + d] = k_val;
                v_ext[(t * 2 + h) * 256 + d] = v_val;
            }
        }
    }
    let ins_ext = vec![
        z(24, 1.0),
        Tensor::f32(vec![1, 16, 2, 256], k_ext),
        Tensor::f32(vec![1, 16, 2, 256], v_ext),
        Tensor::u32(vec![1, 16, 32], ids_multi),
    ];
    let dev = exact_dev(settings, F32_FORM);
    let sizes = [(Seqs, 1), (Context, 16)];
    let got_257 = run_f32(settings, &dev, &g, &sizes, &ins_257);
    assert!(
        got_257[0].floats().unwrap().iter().all(|&v| v == 257.0),
        "expected exact 257.0"
    );
    let got_max = run_f32(settings, &dev, &g, &sizes, &ins_max);
    assert!(all_max(&got_max), "expected finite f32::MAX output");
    check_f32(settings, &dev, &g, &sizes, &ins_ext, "extreme");
}

fn check_holes_and_windows(settings: &tessera_lower::Settings) {
    let g_hole = forward_gqa256_graph(Mask::Causal, 1, None, 16, 24, 2, 32);
    let z = |r, h, val| Tensor::f32(vec![1, r, h, 256], vec![val; r * h * 256]);
    let mut hole_ids = vec![SKIP; 16 * 32];
    for (r, row) in hole_ids.chunks_mut(32).enumerate() {
        if r == 0 {
            continue;
        }
        row[11] = 0;
        if r >= 2 {
            row[29] = r as u32;
        }
    }
    let hole_ins = vec![
        z(16, 24, 0.25),
        z(16, 2, 0.5),
        z(16, 2, 12.5),
        Tensor::u32(vec![1, 16, 32], hole_ids),
    ];
    for kv in [F32_FORM, BF16_FORM] {
        let dev = exact_dev(settings, kv);
        let sizes = [(Seqs, 1), (Context, 16)];
        let label = format!("holes kv={}", kv.name());
        check_f32(settings, &dev, &g_hole, &sizes, &hole_ins, &label);
    }

    let g_bi = forward_gqa256_graph(Mask::Bidirectional, 1, Some(4), 2, 24, 2, 1);
    let bi_ins = vec![
        z(4, 24, 0.0),
        z(2, 2, 0.0),
        z(2, 2, 3.25),
        Tensor::u32(vec![1, 4, 1], vec![0; 4]),
    ];
    let dev = exact_dev_min1(settings);
    let bi_sizes = [(Seqs, 1), (Rows, 4), (Context, 2)];
    check_f32(settings, &dev, &g_bi, &bi_sizes, &bi_ins, "bidir");

    let mut win_ids = vec![SKIP; 4 * 32];
    for row in win_ids.chunks_mut(32) {
        row[23] = 0;
    }
    let win_ins = [
        z(4, 24, 0.0),
        z(4, 2, 0.0),
        z(4, 2, 2.0),
        Tensor::u32(vec![1, 4, 32], win_ids),
    ];
    for (mask, want_after) in [
        (Mask::Within(1u64 << 32), u32::MAX),
        (Mask::Back(1u64 << 32), 0u32),
    ] {
        let g = forward_gqa256_graph(mask, 1, None, 4, 24, 2, 32);
        let sizes = [(Seqs, 1), (Context, 4)];
        let plan = lower(&g, 0, &sizes, &dev).unwrap();
        let step = find_step(&plan, "fast_gqa256_f32_attend");
        let args = &step.launches()[0].args;
        assert_eq!(args[17].u32(), Some(u32::MAX));
        assert_eq!(args[18].u32(), Some(want_after));
        check_f32(settings, &dev, &g, &sizes, &win_ins, &format!("{mask:?}"));
    }
}

fn check_empty_sink(settings: &tessera_lower::Settings) {
    let sink = common::empty_sink_case();
    let dev = exact_dev_min1(settings);
    let plan = lower(&sink.graph, 0, &[(Seqs, 1), (Context, 64), (Rows, 1)], &dev).unwrap();
    find_step(&plan, "fast_gqa256_f32_attend");
    let mut runner = open(plan, settings).unwrap();
    runner.load(0, sink.weight.view()).unwrap();
    for (label, feeds, want) in [("call0", &sink.f0, &sink.w0), ("empty", &sink.f1, &sink.w1)] {
        let views: Vec<_> = feeds.iter().map(Tensor::view).collect();
        let got = runner.run(&views).unwrap();
        assert_out(&format!("sink {label}"), &got, want, 1.0e-5);
    }
}

fn check_small_and_extreme(settings: &tessera_lower::Settings) {
    let dev = exact_dev_min1(settings);

    // Small probability (exp(-103) * 1e38) across tiles.
    let g_sp = forward_gqa256_graph(Mask::Causal, 1, None, 2, 24, 2, 32);
    let mut q_sp = vec![0.0f32; 2 * 24 * 256];
    for row in q_sp.chunks_mut(256) {
        row[0] = 16.0;
    }
    let mut k_sp = vec![0.0f32; 2 * 2 * 256];
    for h in 0..2 {
        k_sp[(2 + h) * 256] = -103.0;
    }
    let mut v_sp = vec![0.0f32; 2 * 2 * 256];
    v_sp[2 * 256..].fill(1.0e38);
    let mut ids_sp = vec![SKIP; 2 * 32];
    ids_sp[0] = 0;
    ids_sp[32] = 0;
    ids_sp[32 + 16] = 1;
    let ins_sp = vec![
        Tensor::f32(vec![1, 2, 24, 256], q_sp),
        Tensor::f32(vec![1, 2, 2, 256], k_sp),
        Tensor::f32(vec![1, 2, 2, 256], v_sp),
        Tensor::u32(vec![1, 2, 32], ids_sp),
    ];
    let exp_sp = run(&g_sp, &[], 0, &ins_sp).unwrap();
    let sp_sizes = [(Seqs, 1), (Context, 2)];
    let got = run_f32(settings, &dev, &g_sp, &sp_sizes, &ins_sp);
    let got_r1 = &got[0].floats().unwrap()[24 * 256..];
    let exp_r1 = &exp_sp[0].floats().unwrap()[24 * 256..];
    let diff = max_abs_diff(got_r1, exp_r1);
    assert!(
        diff <= 1.0e-10 && got_r1[0] > 1.0e-7,
        "small_prob: got={} exp={} diff={diff}",
        got_r1[0],
        exp_r1[0]
    );

    // Subnormal V=from_bits(1) and mixed-channel (f32::MAX + from_bits(1)).
    let tiny = f32::from_bits(1);
    let mut v_mix = vec![tiny; 2 * 2 * 256];
    for row in v_mix.chunks_mut(256) {
        row[0] = f32::MAX;
    }
    let mut ids_one = vec![SKIP; 2 * 32];
    ids_one[0] = 0;
    ids_one[32] = 0;
    let ins_mix = [
        Tensor::f32(vec![1, 2, 24, 256], vec![0.0; 2 * 24 * 256]),
        Tensor::f32(vec![1, 2, 2, 256], vec![0.0; 2 * 2 * 256]),
        Tensor::f32(vec![1, 2, 2, 256], v_mix),
        Tensor::u32(vec![1, 2, 32], ids_one),
    ];
    let got = run_f32(settings, &dev, &g_sp, &sp_sizes, &ins_mix);
    for (i, &val) in got[0].floats().unwrap().iter().enumerate() {
        if i % 256 == 0 {
            assert!(near_max(&val), "mixed d=0 at {i}: got {val}");
        } else {
            assert_eq!(val.to_bits(), 1, "subnormal at {i}: got {val:e}");
        }
    }

    // Three equal f32::MAX keys across tiles.
    let g_max3 = forward_gqa256_graph(Mask::Causal, 1, None, 3, 24, 2, 48);
    let mut ids_max3 = vec![SKIP; 3 * 48];
    for r in 0..3 {
        ids_max3[r * 48] = 0;
        if r >= 1 {
            ids_max3[r * 48 + 16] = 1;
        }
        if r >= 2 {
            ids_max3[r * 48 + 32] = 2;
        }
    }
    let ins_max3 = [
        Tensor::f32(vec![1, 3, 24, 256], vec![0.0; 3 * 24 * 256]),
        Tensor::f32(vec![1, 3, 2, 256], vec![0.0; 3 * 2 * 256]),
        Tensor::f32(vec![1, 3, 2, 256], vec![f32::MAX; 3 * 2 * 256]),
        Tensor::u32(vec![1, 3, 48], ids_max3),
    ];
    let sizes3 = [(Seqs, 1), (Context, 3)];
    let got3 = run_f32(settings, &dev, &g_max3, &sizes3, &ins_max3);
    assert!(all_max(&got3), "max3: expected finite f32::MAX");
}

fn check_split_pool(settings: &tessera_lower::Settings) {
    let at = |g: &Graph, f: fn(&Op) -> bool| g.nodes.iter().position(|n| f(&n.op)).unwrap();
    let mut g = ragged_gqa256_graph(1, 32, 16, 24, 2, 32, false);
    let mut extra = g.nodes[at(&g, |o| *o == Op::Append(0))].clone();
    extra.op = Op::Append(2);
    g.kept.push(g.kept[0].clone());
    let extra_id = NodeId(g.nodes.len() as u32);
    g.nodes.push(extra);
    let mut extra_out = g.entries[0].outputs[0].clone();
    extra_out.node = extra_id;
    extra_out.role = Role::Keys;
    g.entries[0].outputs.push(extra_out);
    tessera_graph::verify(&g).unwrap();

    // Mixed sparse/dense K vs V must decline fast_gqa256_f32_attend cleanly.
    let mut g_mix = ragged_gqa256_graph(1, 32, 4, 24, 2, 32, false);
    let v_id = NodeId(at(&g_mix, |o| *o == Op::Append(1)) as u32);
    let mut dense_att = g_mix.nodes[at(&g_mix, |o| matches!(o, Op::Attend(_)))].clone();
    if let Op::Attend(ref mut a) = dense_att.op {
        a.picked = false;
    }
    let a = &dense_att.args;
    dense_att.args = vec![a[0], v_id, v_id, a[3], a[4]];
    let touch_id = NodeId(g_mix.nodes.len() as u32);
    g_mix.nodes.push(dense_att);
    let mut v_out = g_mix.entries[0].outputs[0].clone();
    v_out.node = touch_id;
    g_mix.entries[0].outputs.push(v_out);
    tessera_graph::verify(&g_mix).unwrap();

    let mut dev = exact_dev_min1(settings);
    dev.kept = &kept::PAGED16;
    dev.index_rows = Some((64, 128));
    let plan_mix = lower(&g_mix, 0, &[(Seqs, 1), (Context, 32), (Rows, 4)], &dev).unwrap();
    assert!(
        plan_mix
            .steps
            .iter()
            .all(|s| s.kernel.name() != "fast_gqa256_f32_attend"),
        "mixed sparse/dense KV pools must decline fast_gqa256_f32_attend"
    );

    let plan_pre = lower(&g, 0, &[(Seqs, 1), (Context, 32), (Rows, 16)], &dev).unwrap();
    let plan_dec = lower(&g, 0, &[(Seqs, 1), (Context, 32), (Rows, 4)], &dev).unwrap();
    let sparse_tbl = plan_pre.table.expect("sparse page table");
    let dense_tbl = plan_pre.index_table.expect("dense index page table");
    assert_ne!(sparse_tbl, dense_tbl);
    for plan in [&plan_pre, &plan_dec] {
        let step = find_step(plan, "fast_gqa256_f32_attend");
        assert_eq!(
            step.launches()[0].args[20],
            Arg::at(plan.table.unwrap(), 0),
            "sparse picked KV must bind plan.table, not plan.index_table"
        );
    }

    let mut seed = 713u64;
    let pre_in = noise_feeds(vec![0; 16], (0..16).collect(), 32, &mut seed);
    let dec_in = noise_feeds(vec![0; 4], (16..20).collect(), 32, &mut seed);
    let mut store = Store::default();
    let want_pre = run_kept(&g, &[], &mut store, 0, &pre_in).unwrap();
    let want_dec = run_kept(&g, &[], &mut store, 0, &dec_in).unwrap();

    let upload_u32 = |r: &mut dyn tessera_run::Run, slot, vals: &[u32]| {
        let bytes: Vec<u8> = vals.iter().flat_map(|v| v.to_le_bytes()).collect();
        r.held_mut().upload(slot, &bytes).unwrap();
    };
    let mut runner = open(plan_pre.clone(), settings).unwrap();
    assert_ne!(
        runner.open_host_kv(4, 16, Backed::Own).unwrap(),
        HostPool::None
    );
    // Distinct sparse [1, 0] vs dense [0, 1] maps.
    upload_u32(&mut *runner, sparse_tbl, &[1, 0]);
    upload_u32(&mut *runner, dense_tbl, &[0, 1]);
    let close = |label, inputs: &[Tensor], want: &[Tensor], runner: &mut dyn tessera_run::Run| {
        let views: Vec<_> = inputs.iter().map(Tensor::view).collect();
        let got = runner.run(&views).unwrap();
        assert_out(label, &got, want, 1.0e-5);
    };
    close("split-pool prefill", &pre_in, &want_pre, &mut *runner);

    // Demote sparse phys page 1 to host and poison VRAM.
    assert!(runner.move_kv_pages(Move::Demote, &[(1, 2)]).unwrap());
    let pbytes = 16 * 2 * 256 * 4;
    let poison = f32::NAN.to_le_bytes().repeat(16 * 2 * 256);
    for &(_, slot) in &plan_pre.kept[..2] {
        runner.held_mut().upload_at(slot, pbytes, &poison).unwrap();
    }

    runner.replan(&plan_dec).unwrap();
    upload_u32(&mut *runner, plan_dec.table.unwrap(), &[HOST_BIT | 2, 0]);
    upload_u32(&mut *runner, plan_dec.index_table.unwrap(), &[0, 1]);
    close("split-pool host decode", &dec_in, &want_dec, &mut *runner);
}

fn pad_f32(t: &Tensor, bucket: usize) -> Tensor {
    let mut shape = t.shape.clone();
    let row_len: usize = shape[1..].iter().product();
    shape[0] = bucket;
    let mut data = vec![f32::NAN; bucket * row_len];
    let src = t.floats().unwrap();
    data[..src.len()].copy_from_slice(src);
    Tensor::f32(shape, data)
}

fn pad_u32(t: &Tensor, bucket: usize, fill_val: u32) -> Tensor {
    let mut shape = t.shape.clone();
    let row_len: usize = shape[1..].iter().product();
    shape[0] = bucket;
    let mut data = vec![fill_val; bucket * row_len];
    let bytes = t.view().bytes().unwrap();
    let (chunks, _) = bytes.as_chunks::<4>();
    for (dst, &chunk) in data.iter_mut().zip(chunks) {
        *dst = u32::from_le_bytes(chunk);
    }
    Tensor::u32(shape, data)
}

fn check_bucketed_rows(settings: &tessera_lower::Settings) {
    let g = ragged_gqa256_graph(2, 64, 16, 24, 2, 32, false);
    let dev = exact_dev(settings, F32_FORM);
    let mut cache = Cache::default();
    let (plan, bound) = cache
        .upto(&g, 0, &[(Rows, 3), (Context, 64), (Seqs, 2)], &[Rows], &dev)
        .unwrap();
    let bucket = bound[0].1 as usize;
    assert!(bucket >= 16);
    let rows_arg = &find_step(plan, "fast_gqa256_f32_attend").launches()[0].args[9];
    let dim = |e: &Extent| {
        matches!(
            e,
            Extent::Dim {
                name: Rows,
                mul: 1,
                add: 0,
                ..
            }
        )
    };
    assert!(
        matches!(rows_arg, Arg::Size(e) if dim(e)),
        "got {rows_arg:?}"
    );

    let mut runner = open(plan.clone(), settings).unwrap();
    let mut store = Store::default();
    let mut seed = 919u64;
    let mut cursor = [0u32; 2];
    for live in [5usize, 3, 1, 7, 2] {
        let mut slots = Vec::with_capacity(live);
        let mut pos = Vec::with_capacity(live);
        for r in 0..live {
            let s = r % 2;
            slots.push(s as u32);
            pos.push(cursor[s]);
            cursor[s] += 1;
        }
        let raw = noise_feeds(slots, pos, 64, &mut seed);
        let want = run_kept(&g, &[], &mut store, 0, &raw).unwrap();
        let padded = [
            pad_f32(&raw[0], bucket),
            pad_f32(&raw[1], bucket),
            pad_f32(&raw[2], bucket),
            pad_u32(&raw[3], bucket, 0),
            pad_u32(&raw[4], bucket, 0),
            pad_u32(&raw[5], bucket, 63),
        ];
        let views: Vec<_> = padded.iter().map(Tensor::view).collect();
        let out_slot = plan.outputs[0].slot;
        let sentinel = (-777.0f32).to_le_bytes().repeat(bucket * 24 * 256);
        runner.held_mut().upload(out_slot, &sentinel).unwrap();
        runner.bind(Rows, live as u32);
        let got = runner.run(&views).unwrap();
        let all_out = got[0].floats().unwrap();
        let live_elems = live * 24 * 256;
        let label = format!("bucketed live={live}");
        let want = want[0].floats().unwrap();
        assert_close(&label, &all_out[..live_elems], want, 1.0e-5);
        assert!(
            all_out[live_elems..].iter().all(|&v| v == -777.0),
            "{label}: inactive output rows were overwritten"
        );
    }
}

fn check_same_channel_cancel(settings: &tessera_lower::Settings) {
    let dev = exact_dev_min1(settings);
    let case =
        |label: &str, scores: &[f32], vals: &[f32], picks: usize, at: &[usize], want: f32| {
            let n = vals.len();
            let g = forward_gqa256_graph(Mask::Causal, 1, None, n as u64, 24, 2, picks as u64);
            let mut q_data = vec![0.0f32; n * 24 * 256];
            for row in q_data.chunks_mut(256) {
                row[0] = 16.0;
            }
            let mut k_data = vec![0.0f32; n * 2 * 256];
            let mut v_data = vec![0.0f32; n * 2 * 256];
            for (k, (&sc, &val)) in scores.iter().zip(vals).enumerate() {
                for h in 0..2 {
                    k_data[(k * 2 + h) * 256] = sc;
                }
                v_data[k * 2 * 256..(k + 1) * 2 * 256].fill(val);
            }
            let mut ids = vec![SKIP; n * picks];
            for (k, &pos) in at.iter().enumerate() {
                ids[(n - 1) * picks + pos] = k as u32;
            }
            let ins = vec![
                Tensor::f32(vec![1, n, 24, 256], q_data),
                Tensor::f32(vec![1, n, 2, 256], k_data),
                Tensor::f32(vec![1, n, 2, 256], v_data),
                Tensor::u32(vec![1, n, picks], ids),
            ];
            let exp = run(&g, &[], 0, &ins).unwrap();
            let got = run_f32(settings, &dev, &g, &[(Seqs, 1), (Context, n as u64)], &ins);
            let off = (n - 1) * 24 * 256;
            let same = |v: &f32| *v == want || (v.is_nan() && want.is_nan());
            assert!(exp[0].floats().unwrap()[off..].iter().all(same));
            let got = &got[0].floats().unwrap()[off..];
            assert!(
                got.iter().all(same),
                "{label} picks={picks}: got {}",
                got[0]
            );
        };
    let (max, z4, bit1) = (f32::MAX, [0.0; 4], f32::from_bits(1));

    // Four equal scores: MAX, -MAX, from_bits(4), 0 -> bits(1).
    let four = [max, -max, f32::from_bits(4), 0.0];
    case("cancel4", &z4, &four, 8, &[0, 1, 2, 3], bit1);
    case("cancel4", &z4, &four, 32, &[0, 8, 16, 24], bit1);

    // Three equal scores: MAX, -MAX, 0 -> exact 0.0.
    let three = [max, -max, 0.0];
    case("cancel3", &[0.0; 3], &three, 8, &[0, 1, 2], 0.0);
    case("cancel3", &[0.0; 3], &three, 24, &[0, 8, 16], 0.0);

    // Unequal 3+2 occupancy: MAX, 0, 0, -MAX, 0 -> exact 0.0.
    let five = [max, 0.0, 0.0, -max, 0.0];
    case("cancel5", &[0.0; 5], &five, 16, &[0, 1, 2, 8, 9], 0.0);

    // Finite cancellation residual across tiles: [2^25, 0, -2^25, 1] -> 0.25.
    let finite = [33554432.0, 0.0, -33554432.0, 1.0];
    case("finite_cancel", &z4, &finite, 16, &[0, 1, 8, 9], 0.25);

    // Underflowing merge weight must propagate valid NaN (both tile orders).
    for (sc, vs) in [
        ([-200.0, -200.0, 0.0, 0.0], [f32::NAN, 0.0, 2.0, 2.0]),
        ([0.0, 0.0, -200.0, -200.0], [2.0, 2.0, f32::NAN, 0.0]),
    ] {
        case("underflow_nan", &sc, &vs, 16, &[0, 1, 8, 9], f32::NAN);
    }
}

fn check_fp8_predecode(settings: &tessera_lower::Settings) {
    let g = ragged_gqa256_graph(1, 32, 20, 24, 2, 32, false);
    let mut seed = 0x51a7_9f03_2211_4c6du64;
    let slots = vec![0u32; 20];
    let pos: Vec<u32> = (0..20).collect();
    let mut ids = make_ids(&pos, 32, 32);
    for r in [3usize, 11, 19] {
        ids[r * 32 + 2] = SKIP;
        ids[r * 32 + 13] = SKIP;
    }
    let mut draw = |shape: Vec<usize>| {
        let n = shape.iter().product();
        Tensor::f32(shape, draw_f32(n, &mut seed))
    };
    let qkv = [
        draw(vec![20, 24, 256]),
        draw(vec![20, 2, 256]),
        draw(vec![20, 2, 256]),
    ];
    let ins = common::pack_feeds(qkv, ids, slots, pos, 32);
    let sizes = [(Seqs, 1), (Context, 32), (Rows, 20)];
    let mut dev0 = exact_dev(settings, FP8_FORM);
    dev0.knobs
        .parse("fast_gqa256_f32_attend:min_groups=1")
        .unwrap();
    dev0.knobs
        .parse("fast_gqa256_f32_attend:fp8_predecode=0")
        .unwrap();
    let mut dev1 = exact_dev(settings, FP8_FORM);
    dev1.knobs
        .parse("fast_gqa256_f32_attend:min_groups=1")
        .unwrap();
    dev1.knobs
        .parse("fast_gqa256_f32_attend:fp8_predecode=1")
        .unwrap();
    let want = run_f32(settings, &dev0, &g, &sizes, &ins);
    let got = run_f32(settings, &dev1, &g, &sizes, &ins);
    assert_out("fp8_predecode", &got, &want, 1.0e-6);
}

#[test]
fn gqa256_f32_edges() {
    for settings in cuda_runs() {
        check_exact_and_range(&settings);
        check_holes_and_windows(&settings);
        check_empty_sink(&settings);
        check_small_and_extreme(&settings);
        check_same_channel_cancel(&settings);
        check_split_pool(&settings);
        check_bucketed_rows(&settings);
        check_fp8_predecode(&settings);
    }
}
