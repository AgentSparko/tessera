//! Metal tree GQA and compaction lowering and parity tests.

use tessera_device::Backend;
use tessera_graph::DType::{self, F32, U32};
use tessera_graph::DimName::{Context, Rows, Seqs};
use tessera_graph::{Dim, DimExpr, EntryKind::Step, Graph, Mask, Port, Role, Shape, TensorType};
use tessera_interp::{Store, Tensor, run_kept};
use tessera_lower::form::{BF16_FORM, F32_FORM, FP8_FORM, Load as Stored};
use tessera_lower::{Device, Pins, Plan, Platform, Settings, kept, lower};
use tessera_rules as _;
use tessera_run::open;
use tessera_run_device::testing::runs;
use tessera_trace::Model;
use tessera_tree_attn::tree_meta;

fn pt(role: Role, dims: &[DimExpr], dtype: DType) -> Port {
    let ty = TensorType::new(Shape(dims.to_vec()), dtype);
    Port { role, ty }
}

fn fill(n: usize, mut s: u64) -> Vec<f32> {
    (0..n)
        .map(|_| {
            s = s
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            (((s >> 40) as i32 - (1 << 23)) as f32) * (0.5 / (1u32 << 23) as f32)
        })
        .collect()
}

fn build(ctx: u64, [h, kvh, d]: [u64; 3], mask: Mask, pk: u64, sk: bool) -> Graph {
    let r: DimExpr = Rows.into();
    let m = Model::new(vec![
        Dim::fixed(Seqs, 1),
        Dim::bounded(Context, ctx),
        Dim::bounded(Rows, ctx),
    ]);
    let kt = TensorType::new(
        Shape(vec![Seqs.into(), Context.into(), kvh.into(), d.into()]),
        F32,
    );
    let (kk, vk) = (m.kept(kt.clone()), m.kept(kt));
    let mut ps = vec![
        pt(Role::Tokens, &[r.clone(), h.into(), d.into()], F32),
        pt(Role::Tokens, &[r.clone(), kvh.into(), d.into()], F32),
        pt(Role::Tokens, &[r.clone(), kvh.into(), d.into()], F32),
        pt(Role::Slots, &[Rows.into()], U32),
        pt(Role::Positions, &[Rows.into()], U32),
        pt(Role::Allowed, &[r.clone(), 3u64.into()], U32),
    ];
    let si = sk.then(|| {
        ps.push(pt(Role::Tokens, &[h.into()], F32));
        ps.len() - 1
    });
    let pi = (pk > 0).then(|| {
        ps.push(pt(Role::Keys, &[r.clone(), pk.into()], U32));
        ps.len() - 1
    });
    let ins = m.entry_many(Step, &ps);
    let by = [&ins[3], &ins[4]];
    let (ka, va, sc) = (
        ins[1].append(&kk, by),
        ins[2].append(&vk, by),
        (d as f32).sqrt().recip(),
    );
    let opt = [pi.map(|i| &ins[i]), si.map(|i| &ins[i])];
    let a = m.attend_tree_rows(mask, sc, [&ins[0], &ka, &va], by, opt, &ins[5]);
    let _ = m.finish([(Role::Logits, &a)]);
    let cp = [Role::Slots, Role::Positions, Role::Positions].map(|k| pt(k, &[Rows.into()], U32));
    let [cs, src, dst] = m.entry(Step, cp);
    m.finish([(Role::Logits, &m.compact_kept(&kk, &cs, &src, &dst))])
}

fn exec_last(s: &Settings, steps: &[(&Plan, &[Tensor])], paged: bool) -> Vec<f32> {
    let mut run = open(steps[0].0.clone(), s).unwrap();
    let mut out = Vec::new();
    for (i, &(p, xs)) in steps.iter().enumerate() {
        if i > 0 {
            run.replan(p).unwrap();
        }
        if paged {
            for t in p.table.into_iter().chain(p.index_table) {
                let ids: Vec<u32> = (0..t.len as u32).collect();
                run.write(t, Tensor::u32(vec![t.len], ids).view()).unwrap();
            }
        }
        let vs: Vec<_> = xs.iter().map(Tensor::view).collect();
        out = run.run(&vs).unwrap();
    }
    out[0].floats().unwrap().to_vec()
}

fn has(p: &Plan, k: &str) -> bool {
    p.steps.iter().any(|s| s.kernel.name() == k)
}

fn check_diff(got: &[f32], exp: &[f32], tol: f32, tag: &str) {
    let diff = got.iter().zip(exp).fold(0.0f32, |m, (&a, &b)| {
        assert!(a.is_finite() && b.is_finite(), "{tag}: {a} vs {b}");
        m.max((a - b).abs())
    });
    assert!(diff <= tol, "{tag}: {diff} > {tol}");
}

fn mk(a: [usize; 6], pos: Vec<u32>, meta: Vec<u32>, sk: bool, seed: u64) -> Vec<Tensor> {
    let [h, kvh, d, r, hi, pk] = a;
    let mut xs = vec![
        Tensor::f32(vec![r, h, d], fill(r * h * d, seed)),
        Tensor::f32(vec![r, kvh, d], fill(r * kvh * d, seed + 1)),
        Tensor::f32(vec![r, kvh, d], fill(r * kvh * d, seed + 2)),
        Tensor::u32(vec![r], vec![0; r]),
        Tensor::u32(vec![r], pos),
        Tensor::u32(vec![r, 3], meta),
    ];
    if sk {
        xs.push(Tensor::f32(vec![h], fill(h, 99)));
    }
    if pk > 0 {
        let f = |j| match j % 5 {
            4 => u32::MAX,
            _ => ((j * 3) % hi) as u32,
        };
        let ids = (0..r).flat_map(|_| (0..pk).map(f)).collect();
        xs.push(Tensor::u32(vec![r, pk], ids));
    }
    xs
}

#[test]
fn metal_lowering_selects_native() {
    let plat = Platform::preset("metal", "applegpu_g16s").unwrap();
    let (mma, vec) = ("metal_tree_gqa_mma", "metal_tree_gqa_vec");
    let chk = |kv, mask, dims, pk, want| {
        let g = build(2048, dims, mask, pk, false);
        let d = Device::default()
            .on(plat.clone())
            .pinned(Pins::all(F32_FORM).kept(kv));
        let p = lower(&g, 0, &[(Rows, 16), (Context, 540)], &d).unwrap();
        assert!(has(&p, want) && !has(&p, "tree_attend_portable"));
        let c1 = lower(&g, 1, &[(Rows, 8)], &d).unwrap();
        let c2 = lower(&g, 1, &[(Rows, 72)], &d).unwrap();
        assert!(has(&c1, "metal_kv_compact") && has(&c2, "metal_kv_compact_read"));
    };
    chk(FP8_FORM, Mask::Back(511), [24, 8, 128], 0, mma);
    chk(BF16_FORM, Mask::Causal, [24, 8, 128], 0, mma);
    chk(FP8_FORM, Mask::Causal, [16, 1, 256], 64, mma);
    chk(F32_FORM, Mask::Back(255), [24, 8, 128], 0, vec);
}

#[test]
fn metal_tree_gqa_parity() {
    let Some(s) = runs().into_iter().find(|x| x.gpu() == Some(Backend::Metal)) else {
        return;
    };
    let par: &[i32] = &[-1, 0, 0, 1, 1, 2, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11];
    let run = |a: [usize; 7], mask, kv: &'static dyn Stored, io| {
        let [h, kvh, d, pre_n, m, pk, fl] = a;
        let (sk, pg, nc) = ((fl & 1) != 0, (fl & 2) != 0, (fl & 4) != 0);
        let ctx = (pre_n + m + 16) as u64;
        let g = build(ctx, [h as u64, kvh as u64, d as u64], mask, pk as u64, sk);
        let mkd = |f, fav: Option<&str>| {
            let mut dv = Device::guess(&s).pinned(Pins::all(f).kept(kv));
            if pg {
                dv.kept = &kept::PAGED16;
            }
            fav.map_or(dv.clone(), |r| dv.favoring(r))
        };
        let (dm, dc) = (mkd(io, None), mkd(F32_FORM, Some("cpu_tree_attend")));
        let lp = |dv, r, c| lower(&g, 0, &[(Rows, r as u64), (Context, c as u64)], dv).unwrap();
        let (p0, p1) = (lp(&dm, pre_n, pre_n), lp(&dm, m, pre_n + m));
        let (c0, c1) = (lp(&dc, pre_n, pre_n), lp(&dc, m, pre_n + m));
        assert!(!has(&p1, "tree_attend_portable"));
        let pm = (0..pre_n as u32).flat_map(|i| [i + 1, 0, 0]).collect();
        let pre = mk(
            [h, kvh, d, pre_n, pre_n, pk],
            (0..pre_n as u32).collect(),
            pm,
            sk,
            7,
        );
        let full = (1u64 << m) - 1;
        let tm = if nc {
            (0..m)
                .flat_map(|_| [pre_n as u32, full as u32, (full >> 32) as u32])
                .collect()
        } else {
            tree_meta(pre_n as u32, &par[..m])
        };
        let pos = (0..m as u32).map(|i| pre_n as u32 + i).collect();
        let tr = mk([h, kvh, d, m, pre_n + m, pk], pos, tm, sk, 19);
        let got = exec_last(&s, &[(&p0, &pre), (&p1, &tr)], pg);
        let exp = exec_last(&s, &[(&c0, &pre), (&c1, &tr)], pg);
        let tol = if kv.name() == "f32" { 1e-5 } else { 8e-3 };
        check_diff(&got, &exp, tol, &format!("{}/{pre_n}", kv.name()));
    };
    let (f3, bf, fp) = (F32_FORM, BF16_FORM, FP8_FORM);
    run([24, 8, 128, 28, 16, 0, 4], Mask::Back(511), fp, f3);
    run([24, 8, 128, 524, 16, 0, 6], Mask::Back(511), fp, bf);
    run([24, 8, 128, 2225, 16, 0, 0], Mask::Causal, bf, f3);
    run([24, 8, 128, 4096, 8, 0, 3], Mask::Causal, fp, f3);
    run([16, 1, 256, 288, 6, 96, 0], Mask::Causal, fp, f3);
    run([8, 2, 64, 64, 12, 0, 1], Mask::Back(31), f3, f3);
}

#[test]
fn metal_kv_compact_parity() {
    let Some(s) = runs().into_iter().find(|x| x.gpu() == Some(Backend::Metal)) else {
        return;
    };
    let g = build(128, [8, 2, 64], Mask::Causal, 0, false);
    for (pg, rc) in [(false, 4usize), (true, 4), (false, 72)] {
        let mut d = Device::guess(&s).pinned(Pins::all(F32_FORM).kept(BF16_FORM));
        if pg {
            d.kept = &kept::PAGED16;
        }
        let n = rc + 16;
        let lp = |e, dims: &[(tessera_graph::DimName, u64)]| lower(&g, e, dims, &d).unwrap();
        let (p0, p1) = (
            lp(0, &[(Rows, n as u64), (Context, n as u64)]),
            lp(1, &[(Rows, rc as u64)]),
        );
        let p2 = lp(0, &[(Rows, 1), (Context, (rc + 1) as u64)]);
        let pm = (0..n as u32).flat_map(|i| [i + 1, 0, 0]).collect();
        let pre = mk([8, 2, 64, n, n, 0], (0..n as u32).collect(), pm, false, 11);
        let r32 = |off| Tensor::u32(vec![rc], (0..rc as u32).map(|i| i + off).collect());
        let cmp = vec![Tensor::u32(vec![rc], vec![0; rc]), r32(3), r32(0)];
        let dec = mk(
            [8, 2, 64, 1, rc + 1, 0],
            vec![rc as u32],
            vec![rc as u32, 1, 0],
            false,
            29,
        );
        let mut st = Store::default();
        let _ = run_kept(&g, &[], &mut st, 0, &pre).unwrap();
        let _ = run_kept(&g, &[], &mut st, 1, &cmp).unwrap();
        let exp = run_kept(&g, &[], &mut st, 0, &dec).unwrap();
        let got = exec_last(&s, &[(&p0, &pre), (&p1, &cmp), (&p2, &dec)], pg);
        check_diff(
            &got,
            exp[0].floats().unwrap(),
            8e-3,
            &format!("cmp/{pg}/{rc}"),
        );
    }
}
