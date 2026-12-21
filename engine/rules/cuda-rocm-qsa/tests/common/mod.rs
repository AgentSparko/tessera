//! Tri conv graph and run helpers for conv tests.
#![allow(dead_code)]
use tessera_gpukit::backend::{Backend, picked};
use tessera_graph::DimName::{Rows, Seqs};
use tessera_graph::{Act, DType, Dim, DimExpr, EntryKind, Graph, PathSeg, Port, Role, TensorType};
use tessera_interp::Tensor;
use tessera_lower::form::BF16_FORM;
use tessera_lower::{COMMIT, Device, PEEK, Plan, Settings, lower};
use tessera_run_device::testing::runs;
use tessera_testkit::Noise;
use tessera_trace::Model;

/// Feeds `ins`, runs forward, then commits `keep` rows.
pub fn peek_commit(r: &mut dyn tessera_run::Run, ins: &[Tensor], keep: u32) {
    let views: Vec<_> = ins.iter().map(Tensor::view).collect();
    r.feed(&views).unwrap();
    let (fwd, cmt) = (r.plan().forward(), r.plan().commit());
    r.submit(fwd).unwrap();
    r.bind(COMMIT, keep);
    r.submit(cmt).unwrap();
}

/// The live `backend` GPU settings, if `picked()` names it.
pub fn live(backend: Backend) -> Option<Settings> {
    if picked() != Some(backend) {
        return None;
    }
    runs().into_iter().find(|s| s.gpu() == Some(backend))
}

/// Three conv SiLU rows, with optional RMS and bias.
pub fn build_tri_io(
    wq: u64,
    wk: u64,
    wv: u64,
    rms: u64,
    scale_in: bool,
    kimi: bool,
    bias: bool,
) -> Graph {
    let m = Model::new(vec![Dim::bounded(Seqs, 6), Dim::bounded(Rows, 64)]);
    let r: DimExpr = Rows.into();
    let tok = |w: u64| Port {
        role: Role::Tokens,
        ty: TensorType::new(vec![r.clone(), w.into()], DType::F32),
    };
    let idx = |role| Port {
        role,
        ty: TensorType::new(vec![r.clone()], DType::U32),
    };
    let ins = m.entry_many(
        EntryKind::Step,
        &[
            tok(wq),
            tok(wk),
            tok(wv),
            idx(Role::Slots),
            idx(Role::Positions),
        ],
    );
    let mk_w = |nm: &str, sh: Vec<DimExpr>| {
        m.weight(
            &[PathSeg::Field(nm.into())],
            TensorType::new(sh, DType::F32),
        )
    };
    let mk_k = |w: u64| {
        m.kept(TensorType::new(
            vec![Seqs.into(), 3u64.into(), w.into()],
            DType::F32,
        ))
    };
    let filt = |i: usize, nm: &str, w: u64| {
        let cw = mk_w(nm, vec![w.into(), 4u64.into()]);
        let cb = bias.then(|| mk_w(&format!("{nm}_b"), vec![w.into()]));
        let k = mk_k(w);
        let x = if scale_in {
            ins[i].scale(1.0)
        } else {
            ins[i].clone()
        };
        let c = x.conv_rows_dynamic(&cw, 1, &k, [&ins[3], &ins[4]]);
        let c = cb.as_ref().map_or(c.clone(), |b| c.add(b));
        let sh = vec![r.clone(), (w / rms).into(), rms.into()];
        c.act(Act::Silu).reshape(sh)
    };
    let (eps, sc) = (1e-6 / rms as f32, (rms as f32).sqrt().recip());
    let (q, k, v) = if bias {
        (filt(0, "cq", wq), filt(1, "ck", wk), filt(2, "cv", wv))
    } else if kimi {
        let (q, k, v) = (filt(0, "cq", wq), filt(1, "ck", wk), filt(2, "cv", wv));
        (q.rms(eps), k.rms(eps).scale(sc), v)
    } else {
        let q = filt(0, "cq", wq).rms(eps);
        let k = filt(1, "ck", wk).rms(eps).scale(sc);
        (q, k, filt(2, "cv", wv))
    };
    let [oq, ok, ov] = [&q, &k, &v].map(|t| t.add(t));
    m.finish([&oq, &ok, &ov].map(|t| (Role::Logits, t)))
}

/// Tri conv plan of `g` at `rows`, PEEK if `peek`.
pub fn tri_plan(g: &Graph, seqs: u64, rows: usize, peek: bool, dev: &Device) -> Plan {
    let mut sz = vec![(Seqs, seqs), (Rows, rows as u64)];
    if peek {
        sz.push((PEEK, 1));
    }
    lower(g, 0, &sz, dev).unwrap()
}

/// Random tri conv inputs at `(slot, pos)`, BF16-rounded if `bf`.
pub fn tri_inputs(ws: [usize; 3], at: &[(u32, u32)], bf: bool, rng: &mut Noise) -> Vec<Tensor> {
    let m = at.len();
    let mut mk = |w: usize| {
        let v: Vec<f32> = (0..m * w).map(|_| rng.draw()).collect();
        Tensor::f32(vec![m, w], if bf { BF16_FORM.roundtrip(&v) } else { v })
    };
    let u = |f: fn(&(u32, u32)) -> u32| Tensor::u32(vec![m], at.iter().map(f).collect());
    vec![mk(ws[0]), mk(ws[1]), mk(ws[2]), u(|x| x.0), u(|x| x.1)]
}
