//! Attention rules against the interpreter, and the rule plans pick.

#[allow(dead_code)]
mod common;

use tessera_attention as _;
use tessera_kernels as _;

use common::{close, kept_feeds, noise, ragged_kept, ragged_scaled, rows, run_step as step_plan};

use tessera_graph::DimName::{Context, Rows, Seqs};
use tessera_graph::{Dim, Graph};
use tessera_interp::{Store, Tensor, run, run_kept};
use tessera_lower::kept;
use tessera_lower::{Cache, Device, Pick, Settings, View, lower, rules};
use tessera_run::{Run, open};
use tessera_run_device::testing::{host, runs};
use tessera_testkit::{Noise, fill, graphs, max_abs_diff, unit_keys};
use tessera_trace::Mask;

/// Attention under `mask` over `heads` query heads of `width`.
fn attention(mask: Mask, heads: u64, width: u64) -> Graph {
    let (seqs, max_rows, context, scale) = (4, 128, 256, 0.125);
    let head_dim = width;
    graphs::attend(&graphs::Attend {
        seqs,
        max_rows,
        context,
        heads,
        head_dim,
        mask,
        scale,
    })
}

#[test]
fn flash_matches_cpu() {
    let mut draws = Noise(41);
    // Rows off, on and past the block, with older keys.
    let cases = [
        (1, 1, 1),
        (1, 1, 38),
        (2, 7, 7),
        (1, 33, 33),
        (2, 70, 93),
        (1, 128, 128),
    ];
    let masks = [
        Mask::Causal,
        Mask::Bidirectional,
        Mask::Within(5),
        Mask::Within(40),
        Mask::Back(5),
    ];
    let shapes = [(2u64, 16u64), (4, 64), (2, 128)];
    for (mask, (heads, width)) in masks.into_iter().flat_map(|m| shapes.map(|s| (m, s))) {
        let g = attention(mask, heads, width);
        for (settings, (seqs, rows, keys)) in runs().iter().flat_map(|s| cases.map(|c| (s, c))) {
            let (h, w) = (heads as usize, width as usize);
            let q = noise(vec![seqs, rows, h, w], &mut draws);
            let k = noise(vec![seqs, keys, h, w], &mut draws);
            let v = noise(vec![seqs, keys, h, w], &mut draws);
            let inputs = [q, k, v];
            let want = run(&g, &[], 0, &inputs).unwrap();
            let sizes = [
                (Seqs, seqs as u64),
                (Rows, rows as u64),
                (Context, keys as u64),
            ];
            let views: Vec<_> = inputs.iter().map(|t| t.view()).collect();
            let mut device = Device::guess(settings).favoring("flash");
            // Each way in turn. The runner names the platform.
            let ways = ["flash", "flash_k32", "flash_held", "flash_k32_held"];
            for way in ways {
                let others = ways.into_iter().filter(|o| *o != way);
                let barred = others.fold(device.clone(), |d, o| d.without(o));
                let plan = lower(&g, 0, &sizes, &barred).unwrap();
                let names: Vec<&str> = plan.steps.iter().map(|s| s.kernel.name()).collect();
                let label = format!("{mask:?} {seqs}x{rows}x{keys} at {width}, {way}");
                // A way that does not fit leaves the first.
                if names[1] != way && way != ways[0] {
                    continue;
                }
                assert_eq!(names, ["map", way], "{label}");
                let mut runner = open(plan, settings).unwrap();
                let got = runner.run(&views).unwrap().remove(0);
                close(&got, &want[0], 1e-3, &label);
                if settings.gpu().is_some() {
                    device = device.on(runner.platform());
                }
            }
        }
    }
}

/// Ragged rows over kept keys: `heads` query heads over `kv_heads`.
fn ragged(mask: Mask, heads: u64, kv_heads: u64, width: u64) -> Graph {
    ragged_kept([4, 128, 256], mask, [heads, kv_heads, width], false)
}

#[test]
fn attention_streams() {
    let bounded = [
        Dim::bounded(Seqs, 4),
        Dim::bounded(Rows, 8),
        Dim::bounded(Context, 16),
    ];
    let g = graphs::attention(&bounded, [2, 2, 16]);
    let sizes = [(Seqs, 2), (Rows, 3), (Context, 5)];
    let plan = lower(&g, 0, &sizes, &Device::guess(&host())).unwrap();
    let streams = |s: &&tessera_lower::Step| matches!(s.kernel.name(), "attend" | "flash");
    assert_eq!(plan.steps.iter().filter(streams).count(), 1);
}

/// Largest gap between the interpreter and rule `name`.
fn gap(g: &Graph, inputs: &[Tensor], name: &str, settings: &Settings) -> f32 {
    let sizes = [(Seqs, 2), (Rows, 3), (Context, 5)];
    let want = run(g, &[], 0, inputs).unwrap();
    let device = Device::guess(settings).favoring(name);
    let mut runner = open(lower(g, 0, &sizes, &device).unwrap(), settings).unwrap();
    let feeds: Vec<View> = inputs.iter().map(Tensor::view).collect();
    let got = runner.run(&feeds).unwrap().remove(0);
    max_abs_diff(got.floats().unwrap(), want[0].floats().unwrap())
}

#[test]
fn gpu_rules_match() {
    let dims = [
        Dim::bounded(Seqs, 4),
        Dim::bounded(Rows, 8),
        Dim::bounded(Context, 16),
    ];
    let g = graphs::attention(&dims, [2, 2, 16]);
    let mut noise = Noise(7);
    let inputs: Vec<Tensor> = g.entries[0]
        .inputs
        .iter()
        .map(|p| fill(&g, &p.ty, &[(Seqs, 2), (Rows, 3), (Context, 5)], &mut noise).unwrap())
        .collect();
    // The CPU rules need a CPU zone.
    let gpu =
        |m: &str| m.starts_with("tessera_attention::") && !m.starts_with("tessera_attention::cpu");
    for rule in rules().into_iter().filter(|r| gpu(r.module)) {
        for settings in runs() {
            let off = gap(&g, &inputs, rule.name, &settings);
            assert!(off < 1e-4, "{} is off by {off:e}", rule.name);
        }
    }
}

/// Filtered values, then six value heads over two key heads.
#[test]
fn delta_matches_interp() {
    let g = graphs::delta_rule(&graphs::DeltaRule {
        seqs: 2,
        context: 64,
        max_rows: None,
        heads: 6,
        kv_heads: 2,
        dk: 16,
        dv: 8,
        decay: graphs::Decay::Scalar,
        taps: 4,
    });
    let mut draws = Noise(7);
    let taps = noise(vec![48, 4], &mut draws);
    let native = Settings {
        backend: Pick::Cpu,
        ..host()
    };
    for settings in runs().into_iter().chain([native]) {
        let device = Device::guess(&settings);
        let inputs = delta_inputs(50, &mut draws);
        let want = run(&g, std::slice::from_ref(&taps), 0, &inputs).unwrap();
        let plan = lower(&g, 0, &[(Seqs, 2), (Context, 50)], &device).unwrap();
        let names: Vec<&str> = plan.steps.iter().map(|s| s.kernel.name()).collect();
        let ours = |n: &&str| n.ends_with("delta") || n.ends_with("conv");
        assert!(names.iter().all(ours), "{names:?}");
        let mut runner = open(plan, &settings).unwrap();
        runner.load(0, taps.view()).unwrap();
        let views: Vec<_> = inputs.iter().map(|t| t.view()).collect();
        let got = runner.run(&views).unwrap().remove(0);
        close(&got, &want[0], 1e-4, &format!("{:?}", settings.backend));
        // One 64-row plan. A cache launch binds the bucket.
        let mut plans = Cache::default();
        for len in [50, 33] {
            let inputs = delta_inputs(len, &mut draws);
            let want = run(&g, std::slice::from_ref(&taps), 0, &inputs).unwrap();
            let sizes = [(Seqs, 2), (Context, len as u64)];
            let (plan, bound) = plans.upto(&g, 0, &sizes, &[Context], &device).unwrap();
            let names: Vec<&str> = plan.steps.iter().map(|s| s.kernel.name()).collect();
            assert!(names.iter().all(ours), "{names:?}");
            let slot = plan.outputs[0].slot;
            runner.replan(plan).unwrap();
            runner.bind_all(&bound);
            // Bound below the bucket, the kernels read the count.
            let rows = if len == 33 { len } else { bound[0].1 as usize };
            runner.bind(Context, rows as u32);
            let fed: Vec<Tensor> = (inputs.iter().zip(&runner.plan().inputs))
                .map(|(t, s)| flat(&padded(t, rows), s.len))
                .collect();
            let views: Vec<_> = fed.iter().map(|t| t.view()).collect();
            runner.feed(&views).unwrap();
            runner.submit(0..runner.plan().steps.len()).unwrap();
            let out = runner.read(slot).unwrap().floats().unwrap()[..2 * rows * 48].to_vec();
            let got = padded(&Tensor::f32(vec![2, rows, 48], out), len);
            close(
                &got,
                &want[0],
                1e-4,
                &format!("{len} rows {:?}", settings.backend),
            );
        }
        assert_eq!(plans.len(), 1);
    }
}

/// `t`, `[seqs, len, ..]`, cut or zero filled to `rows`.
fn padded(t: &Tensor, rows: usize) -> Tensor {
    let [seqs, len] = [t.shape[0], t.shape[1]];
    let row = t.len() / (seqs * len);
    let x = t.floats().unwrap();
    let mut out = vec![0.0; seqs * rows * row];
    let kept = len.min(rows) * row;
    for s in 0..seqs {
        out[s * rows * row..][..kept].copy_from_slice(&x[s * len * row..][..kept]);
    }
    let mut shape = t.shape.clone();
    shape[1] = rows;
    Tensor::f32(shape, out)
}

/// `t`'s values, zero filled to `len`.
fn flat(t: &Tensor, len: usize) -> Tensor {
    let mut x = t.floats().unwrap().to_vec();
    x.resize(len, 0.0);
    Tensor::f32(vec![len], x)
}

/// Two sequences of `len` rows: unit keys, decays and rates.
fn delta_inputs(len: usize, draws: &mut Noise) -> [Tensor; 5] {
    let seqs = 2;
    // Unit keys and rates below one keep the state bounded.
    let unit = |draws: &mut Noise| unit_keys(vec![seqs, len, 2, 16], 16, draws);
    let gate = |draws: &mut Noise, f: fn(f32) -> f32| {
        let x = (0..seqs * len * 6).map(|_| f(draws.draw())).collect();
        Tensor::f32(vec![seqs, len, 6], x)
    };
    [
        unit(draws),
        unit(draws),
        noise(vec![seqs, len, 48], draws),
        gate(draws, |x| -x.abs()),
        gate(draws, |x| (x + 1.0) / 2.0),
    ]
}

/// Lightning Indexer scores over `max_rows` ragged rows or whole sequences.
fn indexer(heads: u64, dim: u64, context: u64, max_rows: Option<u64>, mask: Option<Mask>) -> Graph {
    graphs::lightning(&graphs::Lightning {
        seqs: 4,
        context,
        max_rows,
        heads,
        dim,
        mask,
    })
}

#[test]
fn register_slot_caps() {
    let dev = Device::guess(&host());
    for (name, g, shape, rule) in [
        (
            "listed_fused",
            ragged(Mask::Causal, 2, 1, 160),
            vec![(Seqs, 1), (Context, 3), (Rows, 3)],
            "listed_attend",
        ),
        (
            "indexer",
            indexer(2, 160, 64, None, None),
            vec![(Seqs, 1), (Context, 3)],
            "indexer_warp",
        ),
    ] {
        let mut dev = dev.clone().favoring(name);
        let offers = |dev: &Device| {
            lower(&g, 0, &shape, dev)
                .unwrap()
                .steps
                .iter()
                .any(|s| s.kernel.name() == rule)
        };
        assert!(offers(&dev));
        dev.knobs.set(&format!("{name}:reg_slots"), 4).unwrap();
        assert!(!offers(&dev));
    }
}

#[test]
fn indexer_128k_scratch() {
    let g = indexer(32, 128, 131_072, Some(64), Some(Mask::Causal));
    let device = Device::guess(&host());
    let bare = device.clone().without("indexer_warp").without("indexer");
    for n in [1u64, 64] {
        let sizes = [(Seqs, 1), (Rows, n), (Context, 131_072)];
        let fused = lower(&g, 0, &sizes, &device).unwrap();
        let unfused = lower(&g, 0, &sizes, &bare).unwrap();
        let f_cost = device.cost(&fused);
        let u_cost = bare.cost(&unfused);
        assert_eq!(fused.steps.len(), 2);
        assert!(fused.scratch() * 100 < unfused.scratch());
        assert!(f_cost.bytes * 2 < u_cost.bytes);
    }
}

#[test]
fn sliding_ring_wraps() {
    let g = ragged_scaled([2, 4, 24], (Mask::Back(3), 0.25), [4, 2, 16], false);
    let mut draws = Noise(71);
    let mut batches = Vec::new();
    let mut store = Store::default();
    for step in 0..12u32 {
        let runs = [(0, step * 2, 2), (1, step * 2, 2)];
        let widths: [&[usize]; 3] = [&[4, 16], &[2, 16], &[2, 16]];
        let (feeds, _) = kept_feeds(&runs, &widths, &mut draws);
        let want = run_kept(&g, &[], &mut store, 0, &feeds).unwrap().remove(0);
        batches.push((feeds, want));
    }
    for settings in runs() {
        for layout in [kept::DENSE, &kept::PAGED16] {
            let mut device = Device::guess(&settings);
            device.kept = layout;
            let mut runner: Option<Box<dyn Run>> = None;
            for (feeds, want) in &batches {
                let sizes = [(Seqs, 2), (Rows, 4), (Context, 24)];
                let plan = lower(&g, 0, &sizes, &device).unwrap();
                assert_eq!(plan.kept_info[0].context, 8);
                assert!(plan.table.is_none());
                let got = step_plan(&mut runner, plan, &settings, feeds);
                close(
                    &got,
                    want,
                    1e-4,
                    &format!("{:?} {layout:?}", settings.backend),
                );
            }
        }
    }
}

tessera_kernel_registry::knob_table! {
    kernel "kv" as KvRingTest;
    ring_chunk = tessera_lower::RING_CHUNK, knob 64..=65_536;
}

#[test]
fn sliding_ring_chunk() {
    let g = ragged_scaled([1, 4096, 8192], (Mask::Back(127), 0.25), [1, 1, 16], false);
    let ring = |dev: &Device, r| {
        lower(&g, 0, &[(Seqs, 1), (Rows, r), (Context, 8192)], dev)
            .unwrap()
            .kept_info[0]
            .context
    };
    let mut dev = Device::guess(&host());
    assert_eq!(ring(&dev, 4096), 2176);
    dev.knobs.parse("kv:ring_chunk=1024,rows=1..1").unwrap();
    assert_eq!(ring(&dev, 1), 2176);
    dev.knobs.parse("kv:ring_chunk=4096").unwrap();
    assert_eq!((ring(&dev, 4096), ring(&dev, 1)), (4224, 4224));
}

#[test]
fn attend_flash_knobs() {
    let g = attention(Mask::Bidirectional, 4, 64);
    let mut dev = Device::guess(&host()).favoring("attend");
    let base = lower(&g, 0, &[(Seqs, 1), (Rows, 2), (Context, 16)], &dev).unwrap();
    dev.knobs.parse("attend:threads=128").unwrap();
    let tuned = lower(&g, 0, &[(Seqs, 1), (Rows, 2), (Context, 16)], &dev).unwrap();
    let attend_id = |p: &tessera_lower::Plan| {
        p.steps
            .iter()
            .find(|s| s.kernel.name() == "attend")
            .unwrap()
            .kernel
            .identity()
    };
    assert_ne!(attend_id(&base), attend_id(&tuned));

    let mut fdev = Device::guess(&host()).favoring("flash");
    let full =
        tessera_lower::select(&g, 0, &[(Seqs, 1), (Rows, 64), (Context, 64)], &fdev).unwrap();
    fdev.knobs.parse("flash:bk=16").unwrap();
    let sub = tessera_lower::select(&g, 0, &[(Seqs, 1), (Rows, 64), (Context, 64)], &fdev).unwrap();
    assert!(sub.ways["flash"].len() < full.ways["flash"].len());
}

/// Ragged conv references match whole sequences, row for row.
#[test]
fn conv_rows_match_whole() {
    let mut draws = Noise(11);
    let whole = graphs::conv_whole(&graphs::ConvWhole {
        seqs: 4,
        context: 16,
        width: 6,
        taps: 3,
        dilation: 2,
    });
    let ragged = graphs::conv_rows(&graphs::ConvRows {
        max_rows: 16,
        width: 6,
        taps: 3,
        dilation: 2,
        dynamic: true,
        weight: false,
        post: graphs::ConvPost::Plain,
    });
    let launches: [&[(u32, u32, u32)]; 2] =
        [&[(0, 0, 7), (1, 0, 3)], &[(0, 7, 2), (1, 3, 1), (2, 0, 4)]];
    let inputs = [
        noise(vec![2, 9, 6], &mut draws),
        noise(vec![2, 9, 6, 3], &mut draws),
    ];
    let want = run(&whole, &[], 0, &inputs).unwrap();
    // Slot 0 of the ragged steps is sequence 0 again.
    let mut store = Store::default();
    let (xs, ws) = (inputs[0].floats().unwrap(), inputs[1].floats().unwrap());
    for launch in launches {
        let (slots, positions) = rows(launch);
        let n = slots.len();
        let (x, w) = (
            noise(vec![n, 6], &mut draws),
            noise(vec![n, 6, 3], &mut draws),
        );
        let (first, count) = (launch[0].1 as usize, launch[0].2 as usize);
        let feeds = [
            Tensor::f32(vec![n, 6], splice(&x, &xs[first * 6..][..count * 6])),
            Tensor::f32(vec![n, 6, 3], splice(&w, &ws[first * 18..][..count * 18])),
            Tensor::u32(vec![n], slots),
            Tensor::u32(vec![n], positions),
        ];
        let want_rows = run_kept(&ragged, &[], &mut store, 0, &feeds).unwrap();
        let same = &want[0].floats().unwrap()[first * 6..][..count * 6];
        let off = max_abs_diff(&want_rows[0].floats().unwrap()[..count * 6], same);
        assert!(off < 1e-6, "{launch:?}: off by {off:e}");
    }
}

/// `t`'s values with `head` over the first ones.
fn splice(t: &Tensor, head: &[f32]) -> Vec<f32> {
    let mut out = t.floats().unwrap().to_vec();
    out[..head.len()].copy_from_slice(head);
    out
}

/// CPU `ssm` and `ssm_rows` match the reference interpreter.
#[test]
fn cpu_ssm_matches_interp() {
    let whole = graphs::ssm_scan(&graphs::SsmScan {
        seqs: 2,
        context: 12,
        max_rows: None,
        heads: 4,
        groups: 2,
        state_dim: 8,
        head_dim: 4,
    });
    let ragged = graphs::ssm_scan(&graphs::SsmScan {
        seqs: 2,
        context: 0,
        max_rows: Some(8),
        heads: 4,
        groups: 2,
        state_dim: 8,
        head_dim: 4,
    });
    let mut draws = Noise(19);
    let native = Settings {
        backend: Pick::Cpu,
        ..host()
    };
    let device = Device::guess(&native);
    let ins = [
        noise(vec![2, 6, 4, 4], &mut draws),
        noise(vec![2, 6, 2, 8], &mut draws),
        noise(vec![2, 6, 2, 8], &mut draws),
        Tensor::f32(vec![2, 6, 4], vec![-0.25; 48]),
        Tensor::f32(vec![2, 6, 4], vec![0.35; 48]),
    ];
    let want = run(&whole, &[], 0, &ins).unwrap();
    let plan = lower(&whole, 0, &[(Seqs, 2), (Context, 6)], &device).unwrap();
    assert_eq!(plan.steps[0].kernel.name(), "cpu_ssm");
    let got = step_plan(&mut None, plan, &native, &ins);
    close(&got, &want[0], 1e-5, "cpu_ssm");

    let r_ins = [
        noise(vec![4, 4, 4], &mut draws),
        noise(vec![4, 2, 8], &mut draws),
        noise(vec![4, 2, 8], &mut draws),
        Tensor::f32(vec![4, 4], vec![-0.25; 16]),
        Tensor::f32(vec![4, 4], vec![0.35; 16]),
        Tensor::u32(vec![4], vec![0, 0, 1, 0]),
        Tensor::u32(vec![4], vec![0, 1, 0, 2]),
    ];
    let mut store = Store::default();
    let want_r = run_kept(&ragged, &[], &mut store, 0, &r_ins).unwrap();
    let plan_r = lower(&ragged, 0, &[(Seqs, 2), (Rows, 4)], &device).unwrap();
    assert_eq!(plan_r.steps[0].kernel.name(), "cpu_ssm_rows");
    let got_r = step_plan(&mut None, plan_r, &native, &r_ins);
    close(&got_r, &want_r[0], 1e-5, "cpu_ssm_rows");
}
