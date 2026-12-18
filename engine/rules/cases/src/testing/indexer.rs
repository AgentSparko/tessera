//! Live Lightning Indexer parity against the interpreter.

use super::tuned;
use tessera_gpukit::backend::{Backend, picked};
use tessera_graph::DimName::{Context, Rows, Seqs};
use tessera_graph::Graph;
use tessera_interp::{Store, Tensor, run_kept};
use tessera_lower::{Device, Pins, lower};
use tessera_run::open;
use tessera_testkit::Noise;

/// Tag, slots, positions, entry part and tolerance.
pub type IdxCase<'a> = (&'a str, &'a [u32], &'a [u32], &'a str, f32);

/// Fills one slot per `warmup` entry, then checks each case.
pub fn indexer_parity(
    g: &Graph,
    target: (Backend, &str, &[&str]),
    shape: (u64, u64),
    pins: Pins,
    warmup: &[u32],
    cases: &[IdxCase<'_>],
) {
    let ((backend, rule, knobs), (heads, ctx)) = (target, shape);
    let s = tessera_run_device::testing::runs()
        .into_iter()
        .find(|s| s.gpu() == Some(backend))
        .filter(|_| picked() == Some(backend));
    let Some(s) = s else { return };
    let seqs = warmup.len() as u64;
    let low = |r, d: &Device| lower(g, 0, &[(Rows, r), (Seqs, seqs), (Context, ctx)], d).unwrap();
    let plat = open(low(1, &Device::guess(&s)), &s).unwrap().platform();
    let d0 = Device::guess(&s).on(plat);
    if (backend == Backend::Cuda && d0.platform.fp16_tile().is_none())
        || (backend == Backend::Rocm
            && (d0.platform.limits.lanes != 32 || d0.platform.tile().is_none()))
    {
        return;
    }
    let dev = tuned(&d0.pinned(pins), knobs);
    let (mut rng, mut store) = (Noise(4242 + heads), Store::default());
    let mk = |n, sl: Vec<u32>, pos: Vec<u32>, r: &mut Noise| {
        let mut f = |sh: &[usize], sc: f32| {
            Tensor::f32(
                sh.to_vec(),
                (0..sh.iter().product()).map(|_| r.draw() * sc).collect(),
            )
        };
        vec![
            f(&[n, heads as usize, 128], 0.25),
            f(&[n, 128], 0.25),
            f(&[n, 1, heads as usize], 0.5),
            Tensor::u32(vec![n], sl),
            Tensor::u32(vec![n], pos),
        ]
    };
    let mut run = open(low(8, &dev), &s).unwrap();
    for (sl, &lim) in warmup.iter().enumerate() {
        for b0 in (0..lim).step_by(8) {
            let inp = mk(8, vec![sl as u32; 8], (b0..b0 + 8).collect(), &mut rng);
            let _ = run_kept(g, &[], &mut store, 0, &inp).unwrap();
            let v: Vec<_> = inp.iter().map(Tensor::view).collect();
            let _ = run.run(&v).unwrap();
        }
    }
    for &(tag, sl, pos, want, tol) in cases {
        let plan = low(sl.len() as u64, &dev);
        let st = plan.steps.iter().find(|x| x.rule == rule).unwrap();
        assert!(st.kernel.source().entry().contains(want), "h={heads} {tag}");
        run.replan(&plan).unwrap();
        let inp = mk(sl.len(), sl.to_vec(), pos.to_vec(), &mut rng);
        let w = run_kept(g, &[], &mut store, 0, &inp).unwrap();
        let v: Vec<_> = inp.iter().map(Tensor::view).collect();
        let g_out = run.run(&v).unwrap();
        let (wv, gv) = (w[0].floats().unwrap(), g_out[0].floats().unwrap());
        let (wc, mut max_abs, mut dot, mut n1, mut n2) =
            (wv.len() / sl.len(), 0.0f32, 0.0f64, 0.0f64, 0.0f64);
        for (r, &p) in pos.iter().enumerate() {
            for j in 0..ctx as usize {
                let gv0 = gv[r * ctx as usize + j];
                if j > p as usize {
                    assert_eq!(gv0, f32::NEG_INFINITY, "h={heads} {tag} r={r} j={j}");
                } else {
                    let refv = wv[r * wc + j];
                    max_abs = max_abs.max((refv - gv0).abs());
                    dot += f64::from(refv) * f64::from(gv0);
                    n1 += f64::from(refv) * f64::from(refv);
                    n2 += f64::from(gv0) * f64::from(gv0);
                }
            }
        }
        let cos = dot / (n1.sqrt() * n2.sqrt());
        assert!(
            max_abs <= tol && cos >= 0.999,
            "h={heads} {tag} ({want}): max_abs={max_abs} cos={cos}"
        );
    }
}
