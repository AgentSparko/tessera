use super::{Model, ModelInput, StepInput, StepRunner};
use tessera_engine_hooks::Error::Run;
use tessera_engine_settings::{Memory, Pick};
use tessera_graph::{Graph, Role};
use tessera_interp::{Store, Tensor, run_kept};
use tessera_lower::{Recipe, Settings, Wants, Weight};
use tessera_models::drama3::{Config, tts_stepper};
use tessera_models::shared::PlainExperts;
use tessera_rules as _;
use tessera_run::{Error::OverBudget, sizer};
use tessera_run_device as _;
use tessera_testkit::{Noise, max_abs_diff, weights};

/// A small TTS runner with its graph, weights and noise.
fn opened(seed: u64) -> (Graph, Vec<Tensor>, Noise, StepRunner) {
    let g = tts_stepper::<PlainExperts>(&Config::small());
    let mut noise = Noise(seed);
    let ws = weights(&g, &mut noise);
    let mut runner =
        StepRunner::open(g.clone(), 16, &Recipe::default(), &Settings::default()).unwrap();
    for (at, w) in ws.iter().enumerate() {
        runner
            .load_one(at as u32, &Weight::Floats(w.clone()))
            .unwrap();
    }
    (g, ws, noise, runner)
}

/// Rows of `noise` PLE, positions from `pos` and slot ids.
fn step_in(noise: &mut Noise, h: usize, pos: Vec<u32>, slots: Vec<u32>) -> [Tensor; 3] {
    let n = pos.len();
    let ple = Tensor::f32(vec![n, h], (0..n * h).map(|_| noise.draw()).collect());
    [ple, Tensor::u32(vec![n], pos), Tensor::u32(vec![n], slots)]
}

#[test]
fn matches_interp_wants() {
    let (g, ws, mut noise, mut runner) = opened(7);
    let h = Config::small().stack.hidden as usize;
    let in0 = step_in(&mut noise, h, vec![0, 1], vec![0, 0]);
    let taps_only = Wants::role(&g, 0, Role::Taps);
    let out0 = runner.run_step(0, &in0, 2, 1, 1, taps_only).unwrap();
    assert_eq!(out0.len(), 1);
    let in1 = step_in(&mut noise, h, vec![2], vec![0]);
    let out1 = runner.run_step(0, &in1, 1, 2, 1, Wants::ALL).unwrap();
    assert_eq!(out1.len(), 2);
    let mut store = Store::default();
    let want0 = run_kept(&g, &ws, &mut store, 0, &in0).unwrap();
    let want1 = run_kept(&g, &ws, &mut store, 0, &in1).unwrap();
    assert!(max_abs_diff(out0[0].floats().unwrap(), want0[0].floats().unwrap()) < 1e-4);
    assert!(max_abs_diff(out1[0].floats().unwrap(), want1[0].floats().unwrap()) < 1e-4);
    assert!(max_abs_diff(out1[1].floats().unwrap(), want1[1].floats().unwrap()) < 1e-4);
}

#[test]
fn bucketed_matches_interp() {
    let (g, ws, mut noise, mut runner) = opened(19);
    let cfg = Config::small();
    // 10 rows pad into row_bucket(10) = 12, then decode row 10.
    assert_eq!(runner.bucket_rows(10), 12);
    let taps_only = Wants::role(&g, 0, Role::Taps);
    runner.warm_step(0, 10, 1, taps_only).unwrap();
    let h = cfg.stack.hidden as usize;
    let in0 = step_in(&mut noise, h, (0..10).collect(), vec![0; 10]);
    let host0: Vec<_> = in0.iter().map(StepInput::Host).collect();
    let (slots0, filled0) = runner
        .launch_step(0, &host0, 10, 9, 1, taps_only, true)
        .unwrap();
    assert_eq!(filled0, 12);
    let _ = runner.output_addr(slots0[0]);
    let _ = runner.stage_rows(slots0[0], 0, 10, filled0).unwrap();
    assert!(runner.stage_inputs_u32(2, &[1, 2], 10).unwrap().is_none());
    assert!(runner.alloc_stage(1, 16).unwrap().is_none());
    assert!(runner.upload_stage_u32(2, &[]).unwrap().is_none());
    assert!(runner.upload_stage_u32(2, &[1, 2, 3]).unwrap().is_none());
    let _ = runner.read_stage_u32(1, 0, 0).unwrap();
    let sample_row = [tessera_run::SampleRow::new(0.0, 1.0, 0.0, 0.5, 1)];
    let _ = runner.sample_rows(slots0[0], h, &sample_row).unwrap();
    let ok = runner.sample_rows_into(slots0[0], h, &sample_row, 0, (0, 1));
    assert!(!ok.unwrap());
    let dev = StepInput::DeviceU32 { addr: 0 };
    let bad = [StepInput::Host(&in0[0]), dev, StepInput::Host(&in0[2])];
    assert!(
        runner
            .launch_step(0, &bad, 10, 9, 1, taps_only, true)
            .is_err()
    );
    let got0 = runner.read_rows(slots0[0], 10, filled0).unwrap();
    assert_eq!(got0.len(), 10 * h);
    let last_r = runner.read_row(slots0[0], 9, filled0).unwrap();
    assert_eq!(last_r, &got0.floats().unwrap()[9 * h..10 * h]);
    // Run Forward unembed via Prepend before testing slot prefix copy.
    let prep = [StepInput::Prepend {
        head: &last_r,
        tail_addr: 0,
        width: h,
    }];
    let (hs, hf) = runner
        .launch_step(1, &prep, 1, 0, 1, Wants::ALL, true)
        .unwrap();
    let head_logits = runner.read_rows(hs[0], 1, hf).unwrap();
    // Copy slot 0 prefix after Forward plan switch.
    assert!(runner.copy_slot_prefix(0, 1, 10).unwrap());
    let in1 = step_in(&mut noise, h, vec![10], vec![0]);
    let mut in1_copy = in1.clone();
    in1_copy[2] = Tensor::u32(vec![1], vec![1]);
    let got1 = runner.run_step(0, &in1, 1, 10, 1, Wants::ALL).unwrap();
    let got1_copy = runner.run_step(0, &in1_copy, 1, 10, 1, Wants::ALL).unwrap();
    assert_eq!(got1[0].floats().unwrap(), got1_copy[0].floats().unwrap());
    assert_eq!(got1[1].floats().unwrap(), got1_copy[1].floats().unwrap());
    let mut store = Store::default();
    let want0 = run_kept(&g, &ws, &mut store, 0, &in0).unwrap();
    let want1 = run_kept(&g, &ws, &mut store, 0, &in1).unwrap();
    let head_rows = cfg.special.main_head_rows() as usize;
    let want_last_logits = &want0[1].floats().unwrap()[9 * head_rows..10 * head_rows];
    assert!(max_abs_diff(head_logits.floats().unwrap(), want_last_logits) < 1e-4);
    assert!(max_abs_diff(got0.floats().unwrap(), want0[0].floats().unwrap()) < 1e-4);
    assert!(max_abs_diff(got1[0].floats().unwrap(), want1[0].floats().unwrap()) < 1e-4);
    assert!(max_abs_diff(got1[1].floats().unwrap(), want1[1].floats().unwrap()) < 1e-4);
}

#[test]
fn paged_multislot_pool() {
    let cfg = tessera_models::decoder::Config::toy(2, 20_000);
    let g = tessera_models::decoder::stepper::<tessera_trace::Norm, tessera_models::shared::Swiglu>(
        &cfg,
    );
    let recipe = Recipe {
        kept: &tessera_lower::kept::PAGED16,
        ..Recipe::default()
    };
    let r = StepRunner::open(g, 20_000, &recipe, &Settings::default()).unwrap();
    let lanes = r.lanes.as_ref().expect("paged lanes");
    assert!(!lanes.shared() && lanes.pages() == 2 * 20_000usize.div_ceil(16));
}

#[test]
fn device_rows_handoff() {
    use tessera_trace::DimName::{Hidden, Rows};
    use tessera_trace::{DType, Dim, EntryKind, Model as Trace, Port, TensorType};

    let (g, _, mut noise, mut runner) = opened(23);
    let h = Config::small().stack.hidden as usize;
    let in0 = step_in(&mut noise, h, (0..10).collect(), vec![0; 10]);
    let host0: Vec<_> = in0.iter().map(StepInput::Host).collect();
    let taps = Wants::role(&g, 0, Role::Taps);
    let (slots, filled) = runner.launch_step(0, &host0, 10, 9, 1, taps, true).unwrap();
    let want = runner.read_rows(slots[0], 10, filled).unwrap();
    let want_f = want.floats().unwrap();
    let m = Trace::new(vec![Dim::bounded(Rows, 32), Dim::fixed(Hidden, h as u64)]);
    let port = Port {
        role: Role::Tokens,
        ty: TensorType::new([Rows, Hidden], DType::F32),
    };
    let [x] = m.entry(EntryKind::Forward, [port]);
    let mg = m.finish([(Role::Logits, &x.scale(2.0))]);
    let mut model = Model::open(mg, &Recipe::default(), &Settings::default()).unwrap();
    let host_t = Tensor::f32(vec![10, h], want_f.to_vec());
    let host_out = model.run_inputs(&[ModelInput::Host(&host_t)]).unwrap();
    let host_f = host_out[0].floats().unwrap();
    for (g, w) in host_f.iter().zip(want_f) {
        assert!((g - w * 2.0).abs() < 1e-5);
    }
    if let Some(addr) = runner.output_addr(slots[0]) {
        let inp = ModelInput::DeviceRows {
            addr,
            rows: 10,
            filled: 16,
            width: h,
        };
        let dev_out = model.run_inputs(&[inp]).unwrap();
        let dev_f = dev_out[0].floats().unwrap();
        assert_eq!((dev_f.len(), &dev_f[..10 * h]), (16 * h, host_f));
        for r in 10..16 {
            assert_eq!(&dev_f[r * h..(r + 1) * h], &host_f[9 * h..10 * h]);
        }
    }
}

#[test]
fn warm_step_budget() {
    let g = tts_stepper::<PlainExperts>(&Config::small());
    let rec = Recipe::default();
    let cpu = |memory| Settings {
        backend: Pick::Cpu,
        memory,
        ..Default::default()
    };
    let guard = sizer::sizing();
    let mut r = StepRunner::open(g.clone(), 64, &rec, &cpu(Memory::Device)).unwrap();
    let init = guard.sized();
    r.warm_step_at(0, 32, 63, 1, Wants::ALL).unwrap();
    let warm = guard.sized();
    r.warm_step_at(0, 1, 0, 1, Wants::ALL).unwrap();
    assert!(warm.scratch > init.scratch && guard.sized().scratch >= warm.scratch);
    drop((r, guard));
    let mid = Memory::Bytes(init.weights + init.kept + (init.scratch + warm.scratch) / 2);
    let mut r = StepRunner::open(g, 64, &rec, &cpu(mid)).unwrap();
    let res = r.warm_step_at(0, 32, 63, 1, Wants::ALL);
    assert!(matches!(res, Err(Run(OverBudget { .. }))));
}
