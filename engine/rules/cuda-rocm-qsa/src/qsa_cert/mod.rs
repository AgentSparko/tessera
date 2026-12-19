//! Exact Cauchy-Schwarz certificate QSA lowering rule for CUDA.

use crate::qsa_mode_drafts;
use tessera_device::{Backend, cuda_rule, needs};
use tessera_graph::{Op, Order};
use tessera_lower::form::Load as Stored;
use tessera_lower::kept::Layout;
use tessera_lower::{
    Arg, ByBackend, Draft, Extent, GUESS, Kernel, Launch, Load, Read, Shape, Source, Step, T, Term,
    Tree, qsa_screen_kept,
};

const CERT_STATE_U32: usize = 13_320;
const CERT_SCREEN_SMEM: usize = 18_464;
const CERT_RESOLVE_SMEM: usize = 33_840;

tessera_lower::knob_table! {
    kernel "fast_qsa_cert";
    min_blocks = 16_384, knob 1..=1_048_576;
    max_rows = 16, knob 0..=64;
}
tessera_device::device_module!(
    cuda_qsa_cert_source = Cuda("qsa_cert.cu", include_str!("qsa_cert.cu"))
);

fn cert_src(entry: &'static str) -> Source {
    Source::Fixed {
        text: ByBackend::from_fn(|_| cuda_qsa_cert_source()),
        entry,
    }
}
fn state_off(r: usize, m: usize) -> Option<usize> {
    r.checked_mul(m.next_multiple_of(4).max(4))?.checked_mul(2)
}
fn launch(args: Vec<Arg>, across: usize, down: usize) -> Launch {
    Launch {
        args,
        shape: Shape::Grid {
            across,
            down,
            threads: 256,
        },
    }
}
fn f32_emits<K>(_: &K, f: &dyn Stored) -> bool {
    f.name() == "f32"
}
fn u32_emits<K>(_: &K, f: &dyn Stored) -> bool {
    f.name() == "u32"
}

/// Shared launch geometry `[seqs, rows, max_blocks, picks, block_topk, context]`.
#[derive(Clone, Copy, Debug)]
struct CertSpec([usize; 6], Extent, &'static dyn Layout, bool);

impl CertSpec {
    fn key(&self) -> ([usize; 6], &'static str, bool) {
        (self.0, self.2.name(), self.3)
    }
    fn page_meta(&self) -> (usize, usize) {
        let p = self.2.page();
        let d_sh = if self.2.name() == "ring" { 32 } else { 0 };
        let sh = p.map_or(d_sh, |v| v.trailing_zeros() as usize);
        (p.map_or(self.0[5], |v| self.0[5].div_ceil(v)), sh)
    }
    fn host(&self, s: &Step, i: usize) -> Arg {
        let h = |_| Arg::KeptHost(s.reads[i]);
        self.2.page().map_or_else(|| s.read(i), h)
    }
    fn tbl(&self, s: &Step) -> Arg {
        s.kept_for(self.2, true).unwrap_or_else(|| s.read(0))
    }
    fn head_args(&self, s: &Step, tbl: Arg, mode: Option<usize>) -> Vec<Arg> {
        let ([seqs, rows, mb, picks, topk, _], c) = (self.0, Arg::count);
        let st = mb.next_multiple_of(4).max(4);
        let off = state_off(rows, mb).unwrap_or(0);
        let (ctx, sh) = self.page_meta();
        let mut a = vec![s.read(0), s.read(1), self.host(s, 1)];
        a.extend([s.read(2), s.read(3), tbl, s.read(4)]);
        if let Some(m) = mode {
            a.extend([s.out(), c(m)]);
        }
        a.extend([c(seqs), c(mb), c(st), Arg::size(self.1)]);
        if mode.is_some() {
            a.push(c(picks));
        }
        a.extend([c(topk), c(usize::from(self.3)), c(ctx), c(sh), c(off)]);
        a
    }
    fn q_ok(&self, i: usize, f: &dyn Stored, kf: &str, hi: usize) -> bool {
        match i {
            0 => f.name() == if self.3 { "bf16" } else { "f32" },
            1 => f.name() == kf,
            2 | 3 => f.name() == "u32",
            x if x >= 4 && x <= hi => f.name() == "f32",
            _ => false,
        }
    }
    fn load(th_tr: (usize, usize), rd: Vec<f64>, wr_fl: (f64, f64), sm: usize) -> Option<Load> {
        let mut l = Load::default();
        (l.threads, l.group, l.trips) = (th_tr.0, 256, th_tr.1.max(1) as f64);
        (l.reads, l.written, l.flight, l.group_bytes) = (rd, wr_fl.0, wr_fl.1, sm as f64);
        Some(l)
    }
}

/// Incremental 100B/block WHT+INT6 screen packer for QSA block keys.
#[derive(Clone, Copy, Debug, Kernel)]
#[launch(
    name = "fast_qsa_cert_pack", sizes = [self.0.0[1], self.0.0[2], usize::from(self.1)],
    work = self.0.0[1] * 128, accepts = pack_accepts, emits = f32_emits,
    needs = needs(Backend::Cuda, 0, 256), order = Order::PerConfig,
    source = cert_src("tessera_qsa_cert_pack"), launches = pack_launches, load = pack_load,
    load_key = tessera_lower::load_key((self.0.key(), self.1)), unproven,
)]
struct FastQsaCertPack(CertSpec, bool);
fn pack_accepts(_: &FastQsaCertPack, i: usize, f: &dyn Stored) -> bool {
    f.name()
        == ["bf16", "u8", "u32", "u32", "f32"]
            .get(i)
            .copied()
            .unwrap_or("")
}
fn pack_load(k: &FastQsaCertPack, _: usize) -> Option<Load> {
    let r = k.0.0[1].max(1);
    let (rd, wf) = (vec![(r * 256) as f64], ((r * 100) as f64, 256.0));
    CertSpec::load((r * 256, 1), rd, wf, 0)
}
fn pack_launches(k: &FastQsaCertPack, s: &Step) -> Vec<Launch> {
    let (sp, c, zh) = (&k.0, Arg::count, usize::from(k.1));
    let ([seqs, rows, mb, _, _, _], (ctx, sh)) = (sp.0, sp.page_meta());
    let off = zh * state_off(rows, mb).unwrap_or(0);
    let mut a = vec![s.read(0), sp.host(s, 0), s.read(1), sp.host(s, 1)];
    a.extend([s.read(2), s.read(3), sp.tbl(s), s.out()]);
    a.extend([
        c(seqs),
        c(mb),
        Arg::size(sp.1),
        c(ctx),
        c(sh),
        c(zh),
        c(off),
    ]);
    vec![launch(a, rows.max(1), 1)]
}

/// Pass 1: register-cached WHT+INT6 screen scan and 12-bit histogram.
#[derive(Clone, Copy, Debug, Kernel)]
#[launch(
    name = "fast_qsa_cert_screen", sizes = [self.0.0[1], self.0.0[2], 128],
    work = self.0.0[1] * self.0.0[2] * 512, guess = GUESS * 0.25,
    accepts = screen_accepts, emits = f32_emits, needs = needs(Backend::Cuda, CERT_SCREEN_SMEM, 256),
    order = Order::PerConfig, source = cert_src("tessera_qsa_cert_screen"),
    launches = screen_launches, load = screen_load, load_key = tessera_lower::load_key(self.0.key()),
)]
struct FastQsaCertScreen(CertSpec);
fn screen_accepts(k: &FastQsaCertScreen, i: usize, f: &dyn Stored) -> bool {
    k.0.q_ok(i, f, "u8", 4)
}
fn screen_load(k: &FastQsaCertScreen, _: usize) -> Option<Load> {
    let [_, rows, mb, _, _, _] = k.0.0;
    let gx = mb.div_ceil(16).clamp(1, 256);
    let qb = if k.0.3 { 2 } else { 4 };
    let rd = vec![(rows * 512 * qb) as f64, (rows * mb * 100) as f64];
    let th = (gx * rows.max(1) * 256, mb.div_ceil(gx * 16));
    let mut l = CertSpec::load(th, rd, (0.0, 1024.0), CERT_SCREEN_SMEM)?;
    (l.trip.loads, l.trip.fresh, l.trip.width) = (1.0, 1.0, 4.0);
    Some(l)
}
fn screen_launches(k: &FastQsaCertScreen, s: &Step) -> Vec<Launch> {
    let sp = &k.0;
    let args = sp.head_args(s, sp.tbl(s), None);
    vec![launch(
        args,
        sp.0[2].div_ceil(16).clamp(1, 256),
        sp.0[1].max(1),
    )]
}

/// Passes 2-3: seed cutoff, exact verification, and top-k output.
#[derive(Clone, Copy, Debug, Kernel)]
#[launch(
    name = "fast_qsa_cert_resolve", sizes = [self.0.0[1], self.0.0[2], self.0.0[4]],
    work = self.0.0[1] * self.0.0[4] * 512, guess = GUESS * 0.25,
    accepts = resolve_accepts, emits = u32_emits, needs = needs(Backend::Cuda, CERT_RESOLVE_SMEM, 256),
    order = Order::PerConfig, source = cert_src("tessera_qsa_cert_resolve"),
    launches = resolve_launches, load = resolve_load, load_key = tessera_lower::load_key(self.0.key()),
)]
struct FastQsaCertResolve(CertSpec);
fn resolve_accepts(k: &FastQsaCertResolve, i: usize, f: &dyn Stored) -> bool {
    k.0.q_ok(i, f, "bf16", 5)
}
fn resolve_load(k: &FastQsaCertResolve, _: usize) -> Option<Load> {
    let [_, rows, mb, picks, topk, _] = k.0.0;
    let (gx, est) = (mb.div_ceil(256).clamp(1, 128), (mb / 20).max(topk));
    let rd = vec![(rows * (topk + est) * 256) as f64];
    let th = (gx * rows.max(1) * 256, mb.div_ceil(gx * 256));
    let wf = ((rows * picks * 4) as f64, 1024.0);
    CertSpec::load(th, rd, wf, CERT_RESOLVE_SMEM)
}
fn resolve_launches(k: &FastQsaCertResolve, s: &Step) -> Vec<Launch> {
    let sp = &k.0;
    let (r, gx) = (sp.0[1].max(1), sp.0[2].div_ceil(256).clamp(1, 128));
    let tbl = sp.tbl(s);
    let mk = |(m, x, y)| launch(sp.head_args(s, tbl.clone(), Some(m)), x, y);
    let ms = [(0, r, 1), (1, gx, r), (2, r, 1), (3, gx, r), (4, r, 1)];
    ms.into_iter().map(mk).collect()
}

fn wrap_pack(mut base: Vec<Draft>, pack: FastQsaCertPack, r: [Read; 5]) -> Vec<Draft> {
    let mut batch = base.pop().expect("qsa batch draft");
    batch.reads.push(Read::Draft(1));
    base.extend([Draft::new(pack, r, 1), batch]);
    base
}
fn pick_choices(tc: Option<Vec<Draft>>, sc: Vec<Draft>) -> Vec<Draft> {
    let Some(t) = tc else { return sc };
    let t = t.into_iter().map(|d| d.choice(0));
    t.chain(sc.into_iter().map(|d| d.choice(1))).collect()
}

fn check_qsa_cert(tree: &Tree, at: T) -> Option<Result<Vec<Draft>, String>> {
    if !tree.qsa_cert_active(at) {
        return None;
    }
    let node = tree.node(at);
    let Term::Op(Op::Qsa(op)) = node.term else {
        return None;
    };
    let bk = op.block_cache?;
    let base_sc = match qsa_mode_drafts(tree, at, false)? {
        Ok(d) => d,
        Err(e) => return Some(Err(e)),
    };
    let base_tc = qsa_mode_drafts(tree, at, true).and_then(Result::ok);
    let (q, k) = (node.args[0], node.args[1]);
    let (&[seqs, _, _], &[rows, _, _]) = (&tree.node(k).shape[..], &tree.node(q).shape[..]) else {
        return Some(Ok(pick_choices(base_tc, base_sc)));
    };
    let (kept, ctx) = tree.kept_layout(bk).map(|(_, l, c)| (l, c))?;
    if base_sc.len() != 2 || base_sc[0].kernel.name() != "fast_qsa_keys_inc" {
        return Some(Ok(pick_choices(base_tc, base_sc)));
    }
    let (budget, topk) = (op.budget as usize, op.budget as usize / 4);
    let (sl, po) = (Read::Node(node.args[3]), Read::Node(node.args[4]));
    let mb = tree.node(k).extents[1].most() / 4;
    let (picks, scr) = (budget + 3, qsa_screen_kept(bk));
    let (re, qb) = (tree.node(q).extents[0], tree.node(q).form.name() == "bf16");
    let spec = CertSpec([seqs, rows, mb, picks, topk, ctx], re, kept, qb);
    let sc = state_off(rows, mb).and_then(|o| o.checked_add(rows.checked_mul(CERT_STATE_U32)?));
    let tune = Tune::at(&tree.knobs, tessera_lower::plan_target(tree, rows));
    let r_pack = [Read::Kept(bk), Read::Kept(scr), sl, po, Read::Draft(0)];
    if rows <= tune.max_rows()
        && mb > topk
        && mb >= tune.min_blocks()
        && let Some(sc_len) = sc.filter(|&n| u32::try_from(n).is_ok())
    {
        let (out_len, mut d0) = (rows.checked_mul(picks)?, base_sc.into_iter().next()?);
        d0.len = 1;
        let d1 = Draft::new(FastQsaCertPack(spec, true), r_pack, sc_len);
        let r2 = [Read::Node(q), Read::Kept(scr), sl, po, Read::Draft(1)];
        let d2 = Draft::new(FastQsaCertScreen(spec), r2, 1);
        let mut r3 = vec![Read::Node(q), Read::Kept(bk), sl, po];
        r3.extend([Read::Draft(1), Read::Draft(2)]);
        let d3 = Draft::new(FastQsaCertResolve(spec), r3, out_len);
        return Some(Ok(vec![d0, d1, d2, d3]));
    }
    let pk = FastQsaCertPack(spec, false);
    let fb = wrap_pack(base_sc, pk, r_pack);
    Some(Ok(pick_choices(
        base_tc.map(|t| wrap_pack(t, pk, r_pack)),
        fb,
    )))
}

cuda_rule!("fast_qsa_cert", check = check_qsa_cert);
