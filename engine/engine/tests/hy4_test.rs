//! Hy4 step parity with Engram PLE, and the vision graph.

use tessera_engine::hy4::{Config, Engram, PlainLatent, program, stepper};
use tessera_engine::testing::{argmax_rows, engram_tables, host_settings, open_target, row};
use tessera_engine::{PleStore, Row, Tensor};
use tessera_testkit::{Noise, Scratch, weights};

#[test]
fn step_matches_forward_engram() {
    let dir = Scratch::new("hy4-parity");
    let mut cfg = Config::hy4_small();
    cfg.engram = Some(Engram {
        layers: vec![0, 1],
        heads: 4,
        head_dim: 4,
        tables: Default::default(),
    });
    let ple_cfg = engram_tables(&dir, 2);
    let fwd = program::<PlainLatent>(&cfg);
    let step = stepper::<PlainLatent>(&cfg);
    let w = weights(&fwd, &mut Noise(17));
    let seq = [1u32, 4, 2, 7, 5, 3];
    let ctx = seq.len();
    let mut ref_ple = PleStore::open(ple_cfg.clone()).unwrap();
    let all_rows: Vec<Row> = (0..ctx).map(|p| row(0, seq[p], p as u32)).collect();
    let ple_flat = ref_ple.fill(&all_rows, ctx).unwrap();
    let ple_fwd = Tensor::f32(vec![1, ctx, 32], ple_flat.floats().unwrap().to_vec());
    let want = fwd_argmax(&cfg, &w, &seq, Some(ple_fwd));
    let mut eng = open_target(&step, &w, 16, &host_settings());
    eng.set_ple(PleStore::open(ple_cfg).unwrap());
    assert_eq!(eng.step(&all_rows[..4]).unwrap(), want[..4]);
    for t in 4..ctx {
        assert_eq!(eng.step(&all_rows[t..t + 1]).unwrap()[0], want[t]);
    }
}

/// Forward argmax ids of `seq`, with PLE rows if given.
fn fwd_argmax(cfg: &Config, w: &[Tensor], seq: &[u32], ple: Option<Tensor>) -> Vec<u32> {
    let fwd = program::<PlainLatent>(cfg);
    let ctx = seq.len();
    let mut ins = vec![
        Tensor::u32(vec![1, ctx], seq.to_vec()),
        Tensor::u32(vec![1, ctx], (0..ctx as u32).collect()),
    ];
    ins.extend(ple);
    let out = tessera_interp::run(&fwd, w, 0, &ins).unwrap();
    argmax_rows(out[0].floats().unwrap(), cfg.stack.vocab as usize)
}

/// Dense and paged group sparse steppers match forward past candidate_topk.
#[test]
fn sparse_step_matches_forward() {
    for (paged, ctx, seed, chunks) in [
        (false, 16usize, 41u64, &[10usize][..]),
        (true, 40usize, 43u64, &[16usize, 16][..]),
    ] {
        let mut cfg = Config::hy4_small_sparse();
        cfg.stack.max_context = if paged { 128 } else { 16 };
        let step = stepper::<PlainLatent>(&cfg);
        let w = weights(&program::<PlainLatent>(&cfg), &mut Noise(seed));
        let seq: Vec<u32> = (0..ctx).map(|i| ((i * 5 + 1) % 31) as u32).collect();
        let want = fwd_argmax(&cfg, &w, &seq, None);
        let rows: Vec<Row> = (0..ctx).map(|p| row(0, seq[p], p as u32)).collect();
        let mut eng = if paged {
            let mut r = tessera_engine::Recipe::default();
            r.share_kept(128);
            tessera_engine::testing::open_engine(&step, &w, 128, &r, &host_settings())
        } else {
            open_target(&step, &w, 16, &host_settings())
        };
        let mut at = 0;
        for &n in chunks {
            assert_eq!(eng.step(&rows[at..at + n]).unwrap(), want[at..at + n]);
            at += n;
        }
        for t in at..ctx {
            assert_eq!(eng.step(&rows[t..t + 1]).unwrap()[0], want[t]);
        }
    }
}

#[test]
fn hy4_vision_runs() {
    use tessera_engine::hy4::{VisionConfig, vision_program};
    use tessera_engine::progress::Progress;
    use tessera_engine::{Linear, Model, Recipe, Weight};
    let vc = VisionConfig::small();
    let g = vision_program::<Linear>(&vc);
    let ws: Vec<Weight> = g
        .weights
        .iter()
        .map(|w| {
            let shape: Vec<usize> =
                w.ty.shape
                    .0
                    .iter()
                    .map(|d| d.value(&g.dims, &|_| None).unwrap() as usize)
                    .collect();
            Weight::Floats(Tensor::f32(
                shape.clone(),
                vec![0.01f32; shape.iter().product()],
            ))
        })
        .collect();
    let host = host_settings();
    let mut model =
        Model::open_loaded(g, &Recipe::default(), &host, &ws, &Progress::default()).unwrap();
    let d = vc.patch_dim() as usize;
    let ins = [
        Tensor::f32(vec![2, 4, d], vec![0.1f32; 8 * d]),
        Tensor::u32(vec![2, 4, 4], vec![1u32; 32]),
        Tensor::f32(vec![2, 4, 4], vec![0.25f32; 32]),
        Tensor::u32(vec![2, 4, 2], (0..8).flat_map(|_| [0u32, 8]).collect()),
    ];
    assert_eq!(
        model.run(&ins).unwrap()[0].floats().unwrap().len(),
        2 * vc.out_hidden as usize
    );
}
