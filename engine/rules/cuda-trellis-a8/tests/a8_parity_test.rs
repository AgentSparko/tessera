//! A8 prefill parity against a host int8 reference.

use tessera_cuda_rocm_trellis as _;
use tessera_cuda_trellis_a8::{quantize, weight_code};
use tessera_device_linear as _;
use tessera_graph::{Dim, DimName::Rows};
use tessera_interp::Tensor;
use tessera_kernels as _;
use tessera_lower::{Compute, form::Weight, form::named};
use tessera_mem::trellis::{Codebook, INPUT_SIDE, MUL1_SCALE, form_for_half, parse_form_half};
use tessera_rule_cases::testing::trellis::{
    fill_f32, first_out, live_cuda, low, pack_form, pinned,
};
use tessera_testkit::{Noise, cosine_f32, graphs::turned, max_abs_diff};

const K: usize = 512;

/// Natural-order Walsh-Hadamard transform of each 128 block.
fn rotate(v: &mut [f32]) {
    for blk in v.chunks_mut(128) {
        for h in (0..7).map(|b| 1 << b) {
            for i in (0..128).filter(|i| i & h == 0) {
                (blk[i], blk[i + h]) = (blk[i] + blk[i + h], blk[i] - blk[i + h]);
            }
        }
        blk.iter_mut().for_each(|x| *x /= 128f32.sqrt());
    }
}

/// Host int8 product of rotated rows, then output rotation.
fn reference(x: &[f32], [suh, w, svh]: [&[f32]; 3], k: usize, span: usize) -> Vec<f32> {
    let code = |v: &f32| weight_code((v / MUL1_SCALE).round() as i32) as f32 * 4.0 * MUL1_SCALE;
    let wq: Vec<f32> = w.iter().map(code).collect();
    let mut out = Vec::new();
    for row in x.chunks(k) {
        let mut xr: Vec<f32> = row.iter().zip(suh).map(|(a, s)| a * s).collect();
        rotate(&mut xr);
        for blk in xr.chunks_mut(span) {
            let (q, s) = quantize(blk);
            blk.iter_mut().zip(q).for_each(|(v, q)| *v = q as f32 * s);
        }
        let dot = |r: &[f32]| r.iter().zip(&xr).map(|(a, b)| a * b).sum();
        let mut y: Vec<f32> = wq.chunks(k).map(dot).collect();
        rotate(&mut y);
        out.extend(y.iter().zip(svh).map(|(v, s)| v * s));
    }
    out
}

fn turned_k(k: usize) -> tessera_graph::Graph {
    let mut g = turned(&[Dim::bounded(Rows, 256)]);
    for d in &mut g.dims {
        if d.name == tessera_graph::DimName::Hidden {
            *d = Dim::fixed(tessera_graph::DimName::Hidden, k as u64);
        }
    }
    g
}

/// Single-pass (K<=2048), two-pass (K>2048) token scales, and 8-row block scales.
#[test]
fn a8_turned_parity() {
    let Some((target, live)) = live_cuda() else {
        return;
    };
    let mut rng = Noise(0xA8A8);
    for (fname, k, block, m, tile) in [
        ("k3", K, 0, 37, 128),
        ("k2p5", K, 1, 130, 128),
        ("k4", K, 0, 200, 128),
        ("k4", K, 0, 200, 96),
        ("k4", 1024, 0, 129, 128),
        ("k4", 2048, 0, 73, 128),
        ("k4", 2048, 1, 73, 96),
        ("k4", 3072, 0, 65, 128),
    ] {
        let g = if k == K {
            turned(&[Dim::bounded(Rows, 256)])
        } else {
            turned_k(k)
        };
        let fname = format!("trellis_{fname}_pmul1x_f16");
        let k2 = parse_form_half(&fname).unwrap().0;
        let bytes = pack_form([1, k, 128], &fname, None, INPUT_SIDE, &mut rng);
        let form = form_for_half(k2, Codebook::Pmul1xF16).unwrap();
        let w = form.unpack_all(&bytes);
        let [suh, svh, x] = [vec![k], vec![128], vec![m, k]].map(|s| fill_f32(s, 1.0, &mut rng));
        let mut dev = pinned(&live, Compute::Bf16, &fname);
        for kv in [
            "a8=1",
            &format!("prefill_tile={tile}"),
            &format!("a8_scale={block}"),
        ] {
            dev.knobs.parse(&format!("trellis_turned:{kv}")).unwrap();
        }
        let mut runner = tessera_run::open(low(&g, m as u64, &dev), &target).unwrap();
        runner.load_weight(0, &Weight::Floats(suh.clone())).unwrap();
        let load = named(&fname).unwrap();
        runner.load_weight(1, &Weight::Packed(load, bytes)).unwrap();
        runner.load_weight(2, &Weight::Floats(svh.clone())).unwrap();
        let got = first_out(&mut *runner, std::slice::from_ref(&x));
        let f = |t: &Tensor| t.floats().unwrap().to_vec();
        let want = reference(&f(&x), [&f(&suh), &w, &f(&svh)], k, [k, 128][block]);
        let top = want.iter().fold(0f32, |a, v| a.max(v.abs()));
        let (off, cos) = (max_abs_diff(&got, &want) / top, cosine_f32(&got, &want));
        let lim = if k == K { 1e-4 } else { 1e-3 };
        assert!(
            off < lim && cos > 0.99999,
            "{fname} k={k} b={block}: {off} {cos}"
        );
    }
}
