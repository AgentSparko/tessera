use super::{StepInput, StepRunner};
use tessera_graph::Role;
use tessera_interp::{Store, Tensor, run_kept};
use tessera_lower::{Recipe, Settings, Wants, Weight};
use tessera_models::drama3::{Config, tts_stepper};
use tessera_models::shared::PlainExperts;
use tessera_testkit::{Noise, max_abs_diff, weights};

#[test]
fn matches_interp_wants() {
    let cfg = Config::small();
    let g = tts_stepper::<PlainExperts>(&cfg);
    let mut noise = Noise(7);
    let ws = weights(&g, &mut noise);
    let loaded: Vec<Weight> = ws.iter().cloned().map(Weight::Floats).collect();
    let settings = Settings::default();
    let mut runner = StepRunner::open(g.clone(), 16, &Recipe::default(), &settings).unwrap();
    for (at, w) in loaded.iter().enumerate() {
        runner.load_one(at as u32, w).unwrap();
    }

    let h = cfg.stack.hidden as usize;
    let ple0 = Tensor::f32(vec![2, h], (0..2 * h).map(|_| noise.draw()).collect());
    let pos0 = Tensor::u32(vec![2], vec![0, 1]);
    let sl0 = Tensor::u32(vec![2], vec![0, 0]);
    let taps_only = Wants::role(&g, 0, Role::Taps);
    let out0 = runner
        .run_step(
            0,
            &[ple0.clone(), pos0.clone(), sl0.clone()],
            2,
            1,
            1,
            taps_only,
        )
        .unwrap();
    assert_eq!(out0.len(), 1);

    let ple1 = Tensor::f32(vec![1, h], (0..h).map(|_| noise.draw()).collect());
    let pos1 = Tensor::u32(vec![1], vec![2]);
    let sl1 = Tensor::u32(vec![1], vec![0]);
    let out1 = runner
        .run_step(
            0,
            &[ple1.clone(), pos1.clone(), sl1.clone()],
            1,
            2,
            1,
            Wants::ALL,
        )
        .unwrap();
    assert_eq!(out1.len(), 2);

    let mut store = Store::default();
    let want0 = run_kept(&g, &ws, &mut store, 0, &[ple0, pos0, sl0]).unwrap();
    let want1 = run_kept(&g, &ws, &mut store, 0, &[ple1, pos1, sl1]).unwrap();
    assert!(max_abs_diff(out0[0].floats().unwrap(), want0[0].floats().unwrap()) < 1e-4);
    assert!(max_abs_diff(out1[0].floats().unwrap(), want1[0].floats().unwrap()) < 1e-4);
    assert!(max_abs_diff(out1[1].floats().unwrap(), want1[1].floats().unwrap()) < 1e-4);
}

#[test]
fn bucketed_prefill_matches_interp() {
    let cfg = Config::small();
    let g = tts_stepper::<PlainExperts>(&cfg);
    let mut noise = Noise(19);
    let ws = weights(&g, &mut noise);
    let loaded: Vec<Weight> = ws.iter().cloned().map(Weight::Floats).collect();
    let settings = Settings::default();
    let mut runner = StepRunner::open(g.clone(), 16, &Recipe::default(), &settings).unwrap();
    for (at, w) in loaded.iter().enumerate() {
        runner.load_one(at as u32, w).unwrap();
    }

    // 10 rows pad into row_bucket(10) = 12, then decode row 10.
    assert_eq!(runner.bucket_rows(10), 12);
    let taps_only = Wants::role(&g, 0, Role::Taps);
    runner.warm_step(0, 10, 1, taps_only).unwrap();

    let h = cfg.stack.hidden as usize;
    let ple0 = Tensor::f32(vec![10, h], (0..10 * h).map(|_| noise.draw()).collect());
    let pos0 = Tensor::u32(vec![10], (0..10).collect());
    let sl0 = Tensor::u32(vec![10], vec![0; 10]);
    let (slots0, filled0) = runner
        .launch_step(
            0,
            &[
                StepInput::Host(&ple0),
                StepInput::Host(&pos0),
                StepInput::Host(&sl0),
            ],
            10,
            9,
            1,
            taps_only,
            true,
        )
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
    assert!(
        !runner
            .sample_rows_into(slots0[0], h, &sample_row, 0, (0, 1))
            .unwrap()
    );
    assert!(
        runner
            .launch_step(
                0,
                &[
                    StepInput::Host(&ple0),
                    StepInput::DeviceU32 { addr: 0 },
                    StepInput::Host(&sl0),
                ],
                10,
                9,
                1,
                taps_only,
                true,
            )
            .is_err()
    );
    let got0 = runner.read_rows(slots0[0], 10, filled0).unwrap();
    assert_eq!(got0.len(), 10 * h);
    let last_r = runner.read_row(slots0[0], 9, filled0).unwrap();
    assert_eq!(last_r, &got0.floats().unwrap()[9 * h..10 * h]);
    // Run Forward unembed via Prepend before testing slot prefix copy.
    let (head_slots, head_filled) = runner
        .launch_step(
            1,
            &[StepInput::Prepend {
                head: &last_r,
                tail_addr: 0,
                width: h,
            }],
            1,
            0,
            1,
            Wants::ALL,
            true,
        )
        .unwrap();
    let head_logits = runner.read_rows(head_slots[0], 1, head_filled).unwrap();

    // Copy slot 0 prefix after Forward plan switch.
    assert!(runner.copy_slot_prefix(0, 1, 10).unwrap());
    let ple1 = Tensor::f32(vec![1, h], (0..h).map(|_| noise.draw()).collect());
    let pos1 = Tensor::u32(vec![1], vec![10]);
    let sl1 = Tensor::u32(vec![1], vec![0]);
    let sl1_copy = Tensor::u32(vec![1], vec![1]);
    let got1 = runner
        .run_step(
            0,
            &[ple1.clone(), pos1.clone(), sl1.clone()],
            1,
            10,
            1,
            Wants::ALL,
        )
        .unwrap();
    let got1_copy = runner
        .run_step(
            0,
            &[ple1.clone(), pos1.clone(), sl1_copy],
            1,
            10,
            1,
            Wants::ALL,
        )
        .unwrap();
    assert_eq!(got1[0].floats().unwrap(), got1_copy[0].floats().unwrap());
    assert_eq!(got1[1].floats().unwrap(), got1_copy[1].floats().unwrap());

    let mut store = Store::default();
    let want0 = run_kept(&g, &ws, &mut store, 0, &[ple0, pos0, sl0]).unwrap();
    let want1 = run_kept(&g, &ws, &mut store, 0, &[ple1, pos1, sl1]).unwrap();
    let head_rows = cfg.special.main_head_rows() as usize;
    let want_last_logits = &want0[1].floats().unwrap()[9 * head_rows..10 * head_rows];
    assert!(max_abs_diff(head_logits.floats().unwrap(), want_last_logits) < 1e-4);
    assert!(max_abs_diff(got0.floats().unwrap(), want0[0].floats().unwrap()) < 1e-4);
    assert!(max_abs_diff(got1[0].floats().unwrap(), want1[0].floats().unwrap()) < 1e-4);
    assert!(max_abs_diff(got1[1].floats().unwrap(), want1[1].floats().unwrap()) < 1e-4);
}

#[test]
fn paged_multislot_pool() {
    let (g, _) = crate::testing::toy_decoder(2, 20_000, 3);
    let recipe = Recipe {
        kept: &tessera_lower::kept::PAGED16,
        ..Recipe::default()
    };
    let r = StepRunner::open(g, 20_000, &recipe, &Settings::default()).unwrap();
    let lanes = r.lanes.as_ref().expect("paged lanes");
    assert!(!lanes.shared() && lanes.pages() == 2 * 20_000usize.div_ceil(16));
}
