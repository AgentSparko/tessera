//! Sampling, guides and logit edits.

use tessera_engine::testing::{gen_ids, host_settings, open_target, req, zero_last};
use tessera_engine::{Allowed, Edit, Engine, Fault, Guide, Penalties, Request, Sampling, Steps};
use tessera_engine_settings::Backend;
use tessera_gpukit::device::Device;
use tessera_gpukit::launch::Launch;
use tessera_lower::Settings;
use tessera_models::decoder::{Config, stepper};
use tessera_models::shared::Swiglu;
use tessera_run_device::testing::runs;
use tessera_testkit::{Noise, weights};
use tessera_trace::Norm;

fn request(sampling: Sampling, guide: Option<Box<dyn Guide>>) -> Request {
    Request {
        sampling,
        guide,
        ..req(&[3, 9, 4], 6)
    }
}

fn engine() -> Engine {
    engine_on(Steps::Plain, &Settings::default())
}

fn engine_on(steps: Steps, settings: &Settings) -> Engine {
    let mut c = Config::toy(2, 16);
    c.stack.steps = steps;
    let g = stepper::<Norm, Swiglu>(&c);
    let w = weights(&g, &mut Noise(41));
    open_target(&g, &w, 16, settings)
}

/// Allows any token and makes fixed edits.
struct Edits(Vec<Edit>);

impl Guide for Edits {
    fn allowed(&mut self) -> Result<Allowed, Fault> {
        Ok(Allowed::Any)
    }

    fn accept(&mut self, _: u32) -> Result<(), Fault> {
        Ok(())
    }

    fn edits(&mut self) -> Vec<Edit> {
        self.0.clone()
    }
}

#[test]
fn edits_steer_greedy() {
    let mut engine = engine();
    let greedy = Sampling::default();
    let plain = gen_ids(&mut engine, request(greedy, None));
    let none = Some(Box::new(Edits(Vec::new())) as Box<dyn Guide>);
    assert_eq!(gen_ids(&mut engine, request(greedy, none)), plain);
    let ban = Edit {
        id: plain[0],
        add: -1e9,
        rep: 1.0,
    };
    let banned = gen_ids(
        &mut engine,
        request(greedy, Some(Box::new(Edits(vec![ban])))),
    );
    assert!(!banned.contains(&plain[0]), "{banned:?}");
    let once = Penalties {
        presence: 1e9,
        ..Penalties::default()
    };
    let mut fresh = gen_ids(&mut engine, request(greedy, once.guide(&[])));
    fresh.sort_unstable();
    fresh.dedup();
    assert_eq!(fresh.len(), 6);
}

/// Allows a fixed set and edits fixed ids.
fn add(id: u32, add: f32, rep: f32) -> Edit {
    Edit { id, add, rep }
}

#[test]
fn device_edits_match_host() {
    let greedy = Sampling::default();
    for s in runs() {
        let (mut host, mut device) = (engine_on(Steps::Plain, &s), engine_on(Steps::Masked, &s));
        let plain = gen_ids(&mut host, request(greedy, None));
        let mut ids = plain.clone();
        ids.sort_unstable();
        ids.dedup();
        // Unsorted, with each id twice.
        let each = ids
            .iter()
            .rev()
            .flat_map(|&id| [add(id, -0.5, 1.5), add(id, 0.25, 1.2)]);
        let edits: Vec<Edit> = each.collect();
        let guide = || Some(Box::new(Edits(edits.clone())) as Box<dyn Guide>);
        let want = gen_ids(&mut host, request(greedy, guide()));
        assert_ne!(want, plain);
        assert_eq!(gen_ids(&mut device, request(greedy, guide())), want);
    }
}

/// A prefill report covers one step, within the context.
#[test]
fn prefill_report_fits_context() {
    let mut e = engine();
    let most = e.chunk(None);
    assert_eq!(e.chunk(Some(2)), 2);
    assert_eq!(e.chunk(Some(usize::MAX)), most);
    let r = e.prefill_report(usize::MAX).unwrap();
    assert!(r.label.starts_with("prefill rows="), "{}", r.label);
    assert!(r.total_ops > 0);
    e.warm(4, true).unwrap();
    e.warm(1, false).unwrap();
    e.warm(2, false).unwrap();
}

#[test]
fn min_tokens_holds() {
    let settings = host_settings();
    for steps in [Steps::Plain, Steps::Masked] {
        let mut cfg = Config::toy(1, 16);
        cfg.stack.steps = steps;
        let g = stepper::<Norm, Swiglu>(&cfg);
        let mut w = weights(&g, &mut Noise(19));
        // Zero output head so greedy argmax picks stop token 0.
        zero_last(&mut w);
        let mut engine = open_target(&g, &w, 16, &settings);
        let mut run = |min_tokens| {
            gen_ids(
                &mut engine,
                Request {
                    min_tokens,
                    stop: vec![0],
                    ..req(&[2, 3], 4)
                },
            )
        };
        assert!(run(0).is_empty(), "steps={steps:?}");
        let held = run(3);
        assert_eq!(held.len(), 3, "steps={steps:?}");
        assert!(held.iter().all(|&id| id != 0), "steps={steps:?}");
    }
}

/// One seed draws alike on the device and host paths.
#[test]
fn seeded_paths_agree() {
    let filtered = |seed| Sampling {
        temperature: 1.3,
        top_p: 0.9,
        top_k: 12,
        min_p: 0.01,
        seed: Some(seed),
        ..Sampling::default()
    };
    let plain = |seed| Sampling {
        temperature: 2.0,
        seed: Some(seed),
        ..Sampling::default()
    };
    for s in runs() {
        let mut engine = engine_on(Steps::Plain, &s);
        for seed in 0..8 {
            for sampling in [filtered(seed), plain(seed)] {
                let drawn = gen_ids(&mut engine, request(sampling, None));
                // Logprobs keep every step on the host path.
                let host = Request {
                    logprobs: Some(0),
                    ..request(sampling, None)
                };
                assert_eq!(gen_ids(&mut engine, host), drawn, "{sampling:?}");
            }
        }
    }
}

mod device {
    use tessera_engine_hooks::sample::{Sampler, Sampling, Weights};
    use tessera_engine_settings::Backend;
    use tessera_gpukit::device::{Device, DeviceBuffer, cached_context};
    use tessera_gpukit::launch::Launch;
    use tessera_gpukit::testing;
    use tessera_run::{NO_DRAFT, SampleRow, VerifyRow};
    use tessera_run_device::DeviceSampler;

    const VOCAB: usize = 200_058;
    const BATCH: usize = 128;

    fn cfg(temperature: f32, top_p: f32, min_p: f32, top_k: usize) -> Sampling {
        Sampling {
            temperature,
            top_p,
            top_k,
            min_p,
            seed: Some(0),
            ..Sampling::default()
        }
    }

    /// The device context, or `None` where tests may skip.
    fn opened<D: Device + Launch<Kernel = <D as Device>::Kernel>>() -> Option<&'static D> {
        testing::require_gpu();
        let ctx = match cached_context::<D>() {
            Ok(ctx) => ctx,
            Err(e) => {
                let required = testing::gpu_required(D::BACKEND);
                assert!(!required, "the required GPU did not open: {e}");
                return None;
            }
        };
        if !DeviceSampler::<D>::supported(ctx) {
            let wide = ctx.platform().limits.lanes != 32;
            let required = testing::gpu_required(D::BACKEND);
            assert!(wide || !required, "the required GPU refused the sampler");
            match DeviceSampler::<D>::open() {
                Ok(mut sampler) => {
                    let (buf, one) = (upload(ctx, &[0.0]), SampleRow::new(1.0, 1.0, 0.0, 0.5, 0));
                    let drew = sampler.draw(ctx, (buf.device_ptr(), 1, false), &[one]);
                    let refused = drew.is_err_and(|e| e.to_string().contains("32-lane"));
                    assert!(refused, "an unsupported device drew");
                }
                Err(e) => assert!(e.to_string().contains("plain compiler flags"), "{e}"),
            }
            return None;
        }
        Some(ctx)
    }

    /// Edge rows, each with settings and one telling unit.
    fn edge_rows() -> Vec<(Vec<f32>, Sampling, f32)> {
        let rows = (0..14).map(|_| vec![-100.0f32; VOCAB]);
        let mut rows: Vec<Vec<f32>> = rows.collect();
        // Greedy with ties and NaN.
        rows[0][17] = 5.0;
        rows[0][12345] = f32::NAN;
        rows[0][199_999] = 5.0;
        // At most 256 candidates, with top_k and top_p.
        for k in 0..80 {
            rows[1][k * 2500] = 10.0 - k as f32 * 0.15;
        }
        for k in 0..40 {
            rows[2][3 + k * 4000] = 8.0 - k as f32 * 0.25;
        }
        // Over 256 candidates.
        for k in 0..600 {
            rows[3][k * 333] = 4.0 - (k % 20) as f32 * 0.1;
            rows[4][k * 333] = 6.0 - (k as f32) * 0.01;
        }
        // Top-p meets equal weights exactly.
        for k in 0..300 {
            rows[5][7 + k * 600] = 5.0;
            rows[6][7 + k * 600] = 5.0;
        }
        // `total_cmp` puts +0 above -0.
        rows[7][10] = -0.0;
        rows[7][20] = 0.0;
        // An unfused `20 * temp` drops the first logit.
        rows[8][3] = -(2.0f32.powi(-27));
        rows[8][9] = 1.0;
        // A tail before the max takes low units.
        for k in 0..128 {
            rows[9][1 + 2 * k] = -17.0;
        }
        rows[9][300] = 0.0;
        // A top_k cutting nothing.
        rows[10][3] = -20.0;
        rows[10][9] = 0.0;
        // Near-unit weights at the top-p cut.
        rows[11][0] = 0.0;
        rows[11][1] = -(2.0f32.powi(-24));
        rows[11][2] = -(2.0f32.powi(-24));
        rows[11][3..257].fill(-1.0);
        // Logits one below and at the min-p floor.
        let ln = 0.5f32.ln();
        rows[12][0] = f32::from_bits(ln.to_bits() + 1);
        rows[12][1] = ln;
        rows[12][2] = 0.0;
        // A subnormal temperature and logit.
        rows[13][0] = -f32::from_bits(1);
        rows[13][1] = 0.0;
        let settings = [
            (cfg(0.0, 1.0, 0.0, 0), 0.5),
            (cfg(0.7, 0.9, 0.0, 40), 0.42),
            (cfg(0.8, 1.0, 0.05, 0), 0.73),
            (cfg(1.0, 1.0, 0.0, 0), 0.37),
            (cfg(0.9, 0.9, 0.0, 50), 0.25),
            (cfg(1.0, 0.5, 0.0, 10), 0.99),
            (cfg(1.0, 0.1, 0.0, 0), 0.99),
            (cfg(1.0, 1.0, 0.0, 1), 0.5),
            (cfg(0.05, 1.0, 0.0, 0), 0.0),
            (cfg(1.0, 1.0, 0.0, 129), 3.0e-6),
            (cfg(1.0, 1.0, 0.0, 2), 0.0),
            (cfg(1.0, 2.0 / 3.0, 0.0, 3), 0.9),
            (cfg(1.0, 1.0, 0.5, 0), 0.0),
            (cfg(f32::from_bits(1), 1.0, 0.0, 0), 0.25),
        ];
        let rows = rows.into_iter().zip(settings);
        rows.map(|(row, (c, unit))| (row, c, unit)).collect()
    }

    /// A seeded row: peaked head, normal tail, rounded to `step`.
    fn tail_row(step: f32) -> Vec<f32> {
        let mut noise = Sampler::new(cfg(1.0, 1.0, 0.0, 0));
        let mut logits = Vec::with_capacity(VOCAB);
        for _ in 0..VOCAB {
            let (a, b) = (f64::from(noise.unit()).max(1e-12), f64::from(noise.unit()));
            let z = (-2.0 * a.ln()).sqrt() * (std::f64::consts::TAU * b).cos();
            let v = (2.0 * z) as f32;
            logits.push(if step > 0.0 {
                (v / step).round() * step
            } else {
                v
            });
        }
        for k in 0..24 {
            logits[(k * 7919 + 101) % VOCAB] = 14.0 - 0.4 * k as f32;
        }
        logits
    }

    /// F32 units either side of each change of drawn id.
    fn turns(weights: &Weights) -> Vec<f32> {
        let last = (1.0f32).to_bits() - 1;
        let end = weights.draw(f32::from_bits(last));
        let (mut out, mut at) = (Vec::new(), 0u32);
        // Wide kept sets take their first turns only.
        while out.len() < 4096 {
            let id = weights.draw(f32::from_bits(at));
            if id == end {
                break;
            }
            // Gallop up from `at`, then halve.
            let (mut lo, mut step) = (at, 1u32);
            let mut hi = loop {
                let probe = at.saturating_add(step).min(last);
                if probe == last || weights.draw(f32::from_bits(probe)) != id {
                    break probe;
                }
                (lo, step) = (probe, step.saturating_mul(2));
            };
            while hi - lo > 1 {
                let mid = lo + (hi - lo) / 2;
                match weights.draw(f32::from_bits(mid)) == id {
                    true => lo = mid,
                    false => hi = mid,
                }
            }
            out.extend([f32::from_bits(lo), f32::from_bits(hi)]);
            at = hi;
        }
        out
    }

    /// Two hundred logits falling by steps, spread over `width` ids.
    fn falling(width: usize) -> Vec<f32> {
        let mut row = vec![-100.0f32; width];
        for k in 0..width.min(200) {
            row[k * 7919 % width] = -(k as f32) * 0.0975;
        }
        row
    }

    /// A device copy of `data`, repeated `reps` times.
    fn upload_reps<D: Device>(ctx: &D, data: &[f32], reps: usize) -> DeviceBuffer<D> {
        let mut one = Vec::with_capacity(std::mem::size_of_val(data));
        for &v in data {
            one.extend_from_slice(&v.to_ne_bytes());
        }
        let bytes = if reps == 1 {
            one
        } else {
            let mut out = Vec::with_capacity(one.len() * reps);
            for _ in 0..reps {
                out.extend_from_slice(&one);
            }
            out
        };
        let buf = DeviceBuffer::alloc(ctx, bytes.len()).unwrap();
        buf.write_bytes(&bytes).unwrap();
        buf
    }

    /// A device copy of `data`.
    fn upload<D: Device>(ctx: &D, data: &[f32]) -> DeviceBuffer<D> {
        upload_reps(ctx, data, 1)
    }

    /// Draws `units` on the device and on the host.
    fn compare<D: Device + Launch<Kernel = <D as Device>::Kernel>>(
        ctx: &D,
        sampler: &mut DeviceSampler<D>,
        row: &[f32],
        c: Sampling,
        units: &[f32],
    ) {
        let buf = upload_reps(ctx, row, BATCH);
        let (ptr, width) = (buf.device_ptr(), row.len());
        let weights = Sampler::new(c).weights(&mut row.to_vec(), None, &[]);
        let top_k = c.top_k.min(u32::MAX as usize) as u32;
        let mut units = units.to_vec();
        units.extend(turns(&weights));
        for part in units.chunks(BATCH) {
            let each = |&u| SampleRow::new(c.temperature, c.top_p, c.min_p, u, top_k);
            let params: Vec<SampleRow> = part.iter().map(each).collect();
            let got = sampler.draw(ctx, (ptr, width, false), &params).unwrap();
            for (&unit, id) in part.iter().zip(got) {
                assert_eq!(id, weights.draw(unit), "{c:?} at unit {unit}");
            }
            // Verify rows redraw without a draft, as on the host.
            let drafts = [weights.draw(0.5), weights.draw(0.0), 0, NO_DRAFT];
            let ask = |i: usize| VerifyRow::new(params[i], drafts[i % 4], i as u32);
            let asks: Vec<_> = (0..params.len()).map(ask).collect();
            let got = sampler.verify(ctx, (ptr, width, false), &asks).unwrap();
            for (a, dev) in asks.iter().zip(got) {
                let host = weights.drawn(a.draft, a.sample.unit);
                assert_eq!(dev, host, "{c:?} verify {a:?}");
            }
        }
    }

    /// Every unit draws the host's id, seeded or stratified.
    pub(super) fn matches_host<D: Device + Launch<Kernel = <D as Device>::Kernel>>() {
        if !matches!(D::BACKEND, Backend::Cuda | Backend::Rocm) {
            return;
        }
        let Some(ctx) = opened::<D>() else {
            return;
        };
        let mut sampler = DeviceSampler::<D>::open().unwrap();
        let seeded = |c: Sampling| {
            (0..64).map(move |s| Sampler::new(Sampling { seed: Some(s), ..c }).unit())
        };
        let spread = |n: usize| (0..n).map(move |j| ((j as f64 + 0.5) / n as f64) as f32);
        let ends = [0.0, 1.0 - 2.0f32.powi(-24)];
        let edges = edge_rows();
        for (row, c, unit) in &edges {
            let units: Vec<f32> = seeded(*c)
                .chain(spread(256))
                .chain([*unit])
                .chain(ends)
                .collect();
            compare(ctx, &mut sampler, row, *c, &units);
        }
        // One launch of unlike rows: each row reads its own.
        let mut all = Vec::with_capacity(edges.len() * VOCAB);
        for (row, _, _) in &edges {
            all.extend_from_slice(row);
        }
        let buf = upload(ctx, &all);
        let param = |(_, c, u): &(Vec<f32>, Sampling, f32)| {
            SampleRow::new(c.temperature, c.top_p, c.min_p, *u, c.top_k as u32)
        };
        let params: Vec<SampleRow> = edges.iter().map(param).collect();
        let got = sampler
            .draw(ctx, (buf.device_ptr(), VOCAB, false), &params)
            .unwrap();
        for ((row, c, unit), id) in edges.iter().zip(got) {
            let host = Sampler::new(*c)
                .weights(&mut row.clone(), None, &[])
                .draw(*unit);
            assert_eq!(id, host, "{c:?} at unit {unit}, in one launch");
        }
        // Odd, short, power-of-two and model widths, at extreme settings.
        let extremes = [
            cfg(1.0, 1.0, 0.0, 0),
            cfg(1.0, 0.9, 0.0, 0),
            cfg(0.8, 0.95, 0.0, 100),
            cfg(5.0, 1.0, 0.0, 0),
            cfg(0.02, 1.0, 0.0, 0),
            cfg(1.0, 0.0, 0.0, 0),
            cfg(1.0, 1.0, 1.0, 0),
            cfg(0.6, 1.0, 0.05, 0),
            cfg(1.0, 1.0, 2.0, 0),
            cfg(1.0, 0.9, 2.0, 0),
        ];
        for width in [257, 300, 1 << 16, VOCAB] {
            let row = falling(width);
            for c in extremes {
                let units: Vec<f32> = seeded(c).chain(ends).collect();
                compare(ctx, &mut sampler, &row, c, &units);
            }
        }
        // BF16 device draw and verify parity against host.
        for width in [257usize, 300, VOCAB] {
            let raw = falling(width);
            let mut bf16_bytes = Vec::with_capacity(width * 2 * BATCH);
            let mut unpacked = Vec::with_capacity(width);
            for &v in &raw {
                let bits = (v.to_bits() >> 16) as u16;
                unpacked.push(f32::from_bits(u32::from(bits) << 16));
            }
            for _ in 0..BATCH {
                for &v in &raw {
                    let bits = (v.to_bits() >> 16) as u16;
                    bf16_bytes.extend_from_slice(&bits.to_ne_bytes());
                }
            }
            let buf = DeviceBuffer::alloc(ctx, bf16_bytes.len()).unwrap();
            buf.write_bytes(&bf16_bytes).unwrap();
            for c in [
                cfg(0.7, 0.95, 0.0, 0),
                cfg(1.0, 1.0, 0.0, 0),
                cfg(0.8, 0.95, 0.05, 40),
            ] {
                let weights = Sampler::new(c).weights(&mut unpacked.clone(), None, &[]);
                let top_k = c.top_k.min(u32::MAX as usize) as u32;
                let units: Vec<f32> = seeded(c).take(BATCH).collect();
                let params: Vec<SampleRow> = units
                    .iter()
                    .map(|&u| SampleRow::new(c.temperature, c.top_p, c.min_p, u, top_k))
                    .collect();
                let got = sampler
                    .draw(ctx, (buf.device_ptr(), width, true), &params)
                    .unwrap();
                for (&unit, id) in units.iter().zip(got) {
                    assert_eq!(id, weights.draw(unit), "bf16 {c:?} w={width} u={unit}");
                }
                let drafts = [weights.draw(0.5), weights.draw(0.0), 0, NO_DRAFT];
                let asks: Vec<VerifyRow> = (0..params.len())
                    .map(|i| VerifyRow::new(params[i], drafts[i % 4], i as u32))
                    .collect();
                let got = sampler
                    .verify(ctx, (buf.device_ptr(), width, true), &asks)
                    .unwrap();
                for (a, dev) in asks.iter().zip(got) {
                    let host = weights.drawn(a.draft, a.sample.unit);
                    assert_eq!(dev, host, "bf16 verify {c:?} w={width} {a:?}");
                }
            }
        }
        let mut flat = vec![-100.0f32; VOCAB];
        for k in 0..1000 {
            flat[k * 199 + 7] = 5.0;
        }
        let settings = [
            cfg(1.0, 1.0, 0.0, 0),
            cfg(0.6, 1.0, 0.05, 0),
            cfg(0.7, 0.95, 0.0, 0),
            cfg(0.8, 1.0, 0.0, 40),
            cfg(0.9, 0.9, 0.0, 50),
            cfg(1.0, 0.0, 0.0, 0),
            cfg(1.0, 1.0, 1.0, 0),
        ];
        // Coarse and flat rows hold equal logits at each cut.
        for row in [tail_row(0.0), tail_row(0.25), flat] {
            for c in settings {
                let units: Vec<f32> = seeded(c).chain(spread(4096)).chain(ends).collect();
                compare(ctx, &mut sampler, &row, c, &units);
            }
        }
    }
}

/// The parity check on this build's GPU.
struct Parity;

impl tessera_gpukit::backend::OnGpu for Parity {
    type Out = ();
    fn on<D: Device + Launch<Kernel = <D as Device>::Kernel>>(self) {
        device::matches_host::<D>();
    }
}

#[test]
fn device_draws_match_host() {
    tessera_gpukit::testing::require_gpu();
    for backend in [Backend::Cuda, Backend::Rocm] {
        let _ = tessera_gpukit::backend::dispatch(Some(backend), Parity);
    }
}
