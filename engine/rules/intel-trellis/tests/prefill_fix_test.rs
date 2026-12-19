//! Dense bf16 prefill emission, barrier, ocloc and MoE decode guards.

use tessera_engine_settings::{Backend, Settings};
use tessera_gpukit::testing;
use tessera_graph::DimName::{Experts, Ffn, Hidden, Rows, TopK};
use tessera_graph::{
    Act, DType, Dim, DimName, Entry, EntryKind, Graph, NodeId, Op, Output, PathSeg, Port, Role,
    Row, Select, Shape as GShape, Stage, TensorType, View,
};
use tessera_intel_trellis as _;
use tessera_intel_trellis::testutil as tu;
use tessera_interp::run;
use tessera_linear as _;
use tessera_lower::form::{BF16_FORM, F32_FORM, Pins, Weight, named};
use tessera_lower::{Device, Pick, lower};
use tessera_mem::{Tensor, trellis};
use tessera_run::open;
use tessera_run_device as _;
use tessera_testkit::graphs::{push_node, turned, with_bf16_x};

/// One dense prefill plan and its `intel_ptr_pre` step index.
fn pre_step(form_name: &str) -> (tessera_lower::Plan, usize) {
    let g = with_bf16_x(turned(&[Dim::bounded(Rows, 1024)]));
    let form = named(form_name).expect("form");
    let pins = Pins::default()
        .pin("w", form)
        .activations(BF16_FORM)
        .outputs(BF16_FORM);
    let dev = Device::default().on(tu::b70_preset()).pinned(pins);
    let plan = lower(&g, 0, &[(Rows, 64)], &dev).expect("plan");
    let idx = plan
        .steps
        .iter()
        .position(|s| s.kernel.name() == "intel_ptr_pre")
        .expect("intel_ptr_pre step");
    (plan, idx)
}

#[test]
fn dense_bf16_emits() {
    for form_name in ["trellis_k4_pmcgx", "trellis_k4"] {
        let (plan, idx) = pre_step(form_name);
        tu::check_bf16_emit(&plan, idx, form_name);
    }
}

#[test]
fn prefill_rot_pack_matches() {
    tu::prefill_rot_pack_matches();
}

#[test]
#[allow(clippy::disallowed_methods, reason = "scratch dir for ocloc check")]
fn prefill_wt_barrier() {
    let ok = tu::ocloc_ready();
    let dir = std::env::temp_dir().join(format!("tessera-prefill-fix-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    for form_name in ["trellis_k4_pmcgx", "trellis_k4"] {
        let (plan, idx) = pre_step(form_name);
        let src = tu::intel_src(&plan.steps[idx].kernel.source());
        tu::check_wt_barrier(src, form_name);
        if ok {
            tu::ocloc_check(&dir.join(form_name), form_name, src);
        }
    }
    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
#[allow(clippy::disallowed_methods, reason = "scratch dir for ocloc check")]
fn prefill_book_matrix() {
    if !tu::ocloc_ready() {
        return;
    }
    let dir = std::env::temp_dir().join(format!("tessera-prefill-book-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    for (k2, book, pair, plain) in [
        (4u32, 0u32, true, false),
        (4, 2, false, false),
        (4, 2, true, true),
        (4, 3, true, false),
        (4, 4, true, false),
        (6, 0, true, false),
        (6, 2, false, false),
        (6, 2, true, false),
        (6, 3, true, true),
        (6, 4, true, false),
        (8, 0, true, true),
        (8, 2, true, false),
    ] {
        let text = tu::book_pair_source(k2, book, pair, plain);
        let tag = format!("k{k2}b{book}p{}u{}", u8::from(pair), u8::from(plain));
        tu::ocloc_check(&dir.join(&tag), &tag, &text);
    }
    let _ = std::fs::remove_dir_all(&dir);
}

const MOE_KILL: &str = "TESSERA_DISABLE_MOE_DEC_V2";
static MOE_ENV: std::sync::Mutex<()> = std::sync::Mutex::new(());

fn fty<const N: usize>(d: [DimName; N]) -> TensorType {
    TensorType::new(d, DType::F32)
}

fn pn(g: &mut Graph, op: Op, args: &[NodeId], ty: TensorType) -> NodeId {
    push_node(g, op, args.to_vec(), ty)
}

fn add_w<const N: usize>(g: &mut Graph, name: &str, d: [DimName; N]) -> NodeId {
    let (id, ty) = (g.weights.len() as u32, fty(d));
    let path = vec![PathSeg::Field(name.into())];
    g.weights.push(tessera_graph::Weight {
        path,
        ty: ty.clone(),
    });
    pn(g, Op::Weight(id), &[], ty)
}

fn rot_proj(g: &mut Graph, nm: &str, x: NodeId, ids: NodeId, [k, n]: [DimName; 2]) -> NodeId {
    let (st, ot) = (fty([Rows, TopK, k]), fty([Rows, TopK, n]));
    let ga = Op::Select(Select::Gather);
    let mul = Op::Row(Row(vec![Stage::Mul]));
    let wht = Op::Row(Row(vec![Stage::Hadamard { block: 128 }]));
    let w = add_w(g, nm, [Experts, n, k]);
    let su = add_w(g, &format!("{nm}_su"), [Experts, k]);
    let sv = add_w(g, &format!("{nm}_sv"), [Experts, n]);
    let pk = pn(g, ga.clone(), &[w, ids], fty([Rows, TopK, n, k]));
    let sup = pn(g, ga.clone(), &[su, ids], st.clone());
    let xs = pn(g, mul.clone(), &[x, sup], st.clone());
    let xr = pn(g, wht.clone(), &[xs], st);
    let mm = pn(g, Op::Matmul, &[xr, pk], ot.clone());
    let yr = pn(g, wht, &[mm], ot.clone());
    let svp = pn(g, ga, &[sv, ids], ot.clone());
    pn(g, mul, &[yr, svp], ot)
}

fn moe_graph(ex: u64, tk: u64, h: u64, ffn: u64) -> Graph {
    let mut g = Graph::new(vec![
        Dim::bounded(Rows, 32),
        Dim::fixed(Experts, ex),
        Dim::fixed(TopK, tk),
        Dim::fixed(Hidden, h),
        Dim::fixed(Ffn, ffn),
    ]);
    let (xt, wt) = (fty([Rows, Hidden]), fty([Rows, TopK]));
    let it = TensorType::new([Rows, TopK], DType::U32);
    let x = pn(&mut g, Op::Input { entry: 0, port: 0 }, &[], xt.clone());
    let ids = pn(&mut g, Op::Input { entry: 0, port: 1 }, &[], it.clone());
    let wts = pn(&mut g, Op::Input { entry: 0, port: 2 }, &[], wt.clone());
    let s1 = vec![Rows.into(), 1u64.into(), Hidden.into()];
    let t1 = TensorType::new(s1.clone(), DType::F32);
    let x1 = pn(&mut g, Op::View(View::Reshape(GShape(s1))), &[x], t1);
    let exp = Op::View(View::Expand {
        axis: 1,
        to: TopK.into(),
    });
    let sl = pn(&mut g, exp, &[x1], fty([Rows, TopK, Hidden]));
    let gate = rot_proj(&mut g, "gate", sl, ids, [Hidden, Ffn]);
    let up = rot_proj(&mut g, "up", sl, ids, [Hidden, Ffn]);
    let mt = fty([Rows, TopK, Ffn]);
    let silu_op = Op::Row(Row(vec![Stage::Act(Act::Silu)]));
    let silu = pn(&mut g, silu_op, &[gate], mt.clone());
    let mid = pn(&mut g, Op::Row(Row(vec![Stage::Mul])), &[silu, up], mt);
    let dn = rot_proj(&mut g, "down", mid, ids, [Ffn, Hidden]);
    let out = pn(&mut g, Op::Mix(1), &[dn, wts], xt.clone());
    let pt = |role, ty| Port { role, ty };
    let ins = vec![
        pt(Role::Tokens, xt),
        pt(Role::Picks, it),
        pt(Role::Tokens, wt),
    ];
    let outs = vec![Output {
        role: Role::Logits,
        node: out,
    }];
    g.entries.push(Entry {
        kind: EntryKind::Forward,
        inputs: ins,
        outputs: outs,
    });
    g
}

fn moe_dev(form_name: &str) -> Device {
    let f = named(form_name).expect("form");
    let pins = Pins::default().pin("gate", f).pin("up", f).pin("down", f);
    Device::default()
        .on(tu::b70_preset())
        .pinned(pins.activations(F32_FORM).outputs(F32_FORM))
}

#[test]
#[allow(clippy::disallowed_methods, reason = "kill-switch verification")]
fn moe_dec_lower() {
    let _g = MOE_ENV.lock().unwrap_or_else(|e| e.into_inner());
    let dev = moe_dev("trellis_k4_pmcgx");
    let (gs, gf) = (moe_graph(4, 2, 512, 256), moe_graph(8, 8, 2560, 1024));
    let info = |p: &tessera_lower::Plan| -> Vec<_> {
        p.steps
            .iter()
            .map(|s| (s.kernel.name(), s.kernel.needs().group_bytes))
            .collect()
    };
    let is_v1 = |p: &tessera_lower::Plan| {
        p.steps
            .iter()
            .all(|s| tu::intel_src(&s.kernel.source()).contains("TRELLIS_MOE_V2 0u"))
    };
    let (fc, dn) = ("intel_trellis_fc1", "intel_trellis_down");
    unsafe { std::env::remove_var(MOE_KILL) };
    let v2 = lower(&gs, 0, &[(Rows, 4)], &dev).expect("v2");
    assert_eq!(
        info(&v2),
        [
            ("intel_trellis_fc1_split", 4096),
            ("intel_trellis_fc1_red", 512),
            ("intel_trellis_down_split", 4096),
            ("intel_trellis_down_red", 0),
        ]
    );
    assert!(!is_v1(&v2));
    let vf = lower(&gf, 0, &[(Rows, 1)], &dev).expect("v2 fused");
    assert_eq!(info(&vf), [(fc, 4096), (dn, 4096)]);
    assert!(!is_v1(&vf));
    unsafe { std::env::set_var(MOE_KILL, "1") };
    let v1 = lower(&gs, 0, &[(Rows, 4)], &dev).expect("v1");
    unsafe { std::env::remove_var(MOE_KILL) };
    assert_eq!(info(&v1), [(fc, 1536), (dn, 1024)]);
    assert!(is_v1(&v1));
}

fn cos_max(u: &[f32], v: &[f32]) -> (f64, f64) {
    let (mut d, mut n1, mut n2, mut mx) = (0.0f64, 0.0f64, 0.0f64, 0.0f64);
    for (&x, &y) in u.iter().zip(v) {
        let (x, y) = (x as f64, y as f64);
        (d, n1, n2, mx) = (d + x * y, n1 + x * x, n2 + y * y, mx.max((x - y).abs()));
    }
    (d / (n1 * n2).sqrt(), mx)
}

#[test]
#[allow(clippy::disallowed_methods, reason = "live Intel hardware parity")]
fn moe_dec_gpu() {
    if !testing::intel_requested() {
        return;
    }
    testing::require_gpu();
    let _g = MOE_ENV.lock().unwrap_or_else(|e| e.into_inner());
    let cfg = Settings {
        backend: Pick::Gpu(Backend::Intel),
        ..Settings::default()
    };
    let cases: [(usize, usize, usize, usize, usize, u32, &str); 4] = [
        (4, 2, 512, 256, 4, 1, "trellis_k4_pmcgx"),
        (4, 2, 512, 256, 4, trellis::INPUT_SIDE, "trellis_k2"),
        (4, 2, 512, 256, 4, 1, "trellis_k4_pmul1x_f16"),
        (8, 8, 2560, 1024, 1, trellis::INPUT_SIDE, "trellis_k4_pmcgx"),
    ];
    for (ci, (ex, tk, h, ffn, rows, side, fname)) in cases.into_iter().enumerate() {
        let g = moe_graph(ex as u64, tk as u64, h as u64, ffn as u64);
        let (form, dev) = (named(fname).unwrap(), moe_dev(fname));
        let (k2, _) = trellis::parse_form_half(fname).unwrap();
        unsafe { std::env::remove_var(MOE_KILL) };
        let p2 = lower(&g, 0, &[(Rows, rows as u64)], &dev).unwrap();
        unsafe { std::env::set_var(MOE_KILL, "1") };
        let p1 = lower(&g, 0, &[(Rows, rows as u64)], &dev).unwrap();
        unsafe { std::env::remove_var(MOE_KILL) };
        assert_eq!(p2.steps.len(), if h == 512 { 4 } else { 2 });
        assert_eq!(p1.steps.len(), 2);
        let mut st = 0x5EED_1100u64 ^ ((ci as u64) << 8) ^ (k2 as u64);
        let mut nxt = || {
            st = st.wrapping_mul(0x5851_F42D_4C95_7F2D).wrapping_add(1);
            ((st >> 40) as f32) / ((1u64 << 24) as f32) - 0.5
        };
        let (mut r_ws, mut g_ws) = (Vec::new(), Vec::new());
        for gw in &g.weights {
            let PathSeg::Field(nm) = &gw.path[0] else {
                panic!()
            };
            if matches!(nm.as_str(), "gate" | "up" | "down") {
                let (k, n) = if nm == "down" { (ffn, h) } else { (h, ffn) };
                let len = ex * n * k * k2 as usize / 16;
                let raw: Vec<u8> = (0..len).map(|_| (nxt().to_bits() >> 16) as u8).collect();
                let pk = trellis::packed(k, n, side, &raw);
                r_ws.push(Tensor::f32(vec![ex, n, k], form.unpack_all(&pk)));
                g_ws.push(Weight::Packed(form, pk));
            } else {
                let w = gw.ty.shape.0[1].value(&g.dims, &|_| None).unwrap() as usize;
                let v: Vec<f32> = (0..ex * w).map(|_| nxt() * 0.4 + 0.8).collect();
                let t = Tensor::f32(vec![ex, w], v);
                r_ws.push(t.clone());
                g_ws.push(Weight::Floats(t));
            }
        }
        let xs = 0.4 * (512.0 / (h * tk) as f32).sqrt();
        let x = Tensor::f32(vec![rows, h], (0..rows * h).map(|_| nxt() * xs).collect());
        let idv: Vec<u32> = (0..rows * tk)
            .map(|i| (((i / tk) * 3 + i % tk) % ex) as u32)
            .collect();
        let wtv: Vec<f32> = (0..rows * tk).map(|_| 0.15 + (nxt() + 0.5) * 0.7).collect();
        let (ids, wts) = (
            Tensor::u32(vec![rows, tk], idv),
            Tensor::f32(vec![rows, tk], wtv),
        );
        let ins = [x.clone(), ids.clone(), wts.clone()];
        let want = run(&g, &r_ws, 0, &ins).unwrap().remove(0);
        let views = [x.view(), ids.view(), wts.view()];
        let run_gpu = |p| {
            let mut r = open(p, &cfg).unwrap();
            for (i, w) in g_ws.iter().enumerate() {
                r.load_weight(i as u32, w).unwrap();
            }
            r.run(&views).unwrap().remove(0)
        };
        let (o2, o1) = (run_gpu(p2), run_gpu(p1));
        let o2f = o2.floats().unwrap();
        let (cv, mv) = cos_max(o2f, o1.floats().unwrap());
        let (cr, mr) = cos_max(o2f, want.floats().unwrap());
        eprintln!("hw {fname} h={h} s={side}: v2v1=({cv:.6},{mv:.3e}) cpu=({cr:.6},{mr:.3e})");
        assert!(
            cv >= 0.999_999 && mv <= 1e-4 && cr >= 0.9995,
            "{fname}: {cv} {mv:.3e} {cr}"
        );
    }
}
