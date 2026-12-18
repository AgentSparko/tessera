//! Dynamic zero-skipping MXFP4 down+mix kernels over repacked `mxfp4_kn`.

use super::{GRP_BM, Pmx4Group, Pmx4Tune, group_sizes, mx4_ops, pmx4_source};
use crate::grouped_mx4::{MixMatch, PickSite};
use tessera_device::{Backend, form_bf16, needs};
use tessera_graph::{Act, Op, Order, Stage, View};
use tessera_lower::form::Load as Stored;
use tessera_lower::{
    Arg, Draft, Kernel, Launch, Load, Read, Shape, Source, Step, T, Term, Tree, load_key,
};

const ZSKIP_META: [(&str, usize, u32, usize, usize); 3] = [
    ("ds41_pmx4_dmix_zskip", 8, 12, 0, 96),
    ("ds41_pmx4_dgrp_zskip", 9, 6, 64, 96),
    ("ds41_pmx4_zskip_red", 10, 4, 2048, 128),
];

/// True when `x` stems from `ReLU` or squared `ReLU`.
fn is_relu_sparse(tree: &Tree, mut x: T) -> bool {
    while let Term::Op(Op::View(View::Reshape(_))) = tree.node(x).term {
        let Some(&prev) = tree.node(x).args.first() else {
            return false;
        };
        x = prev;
    }
    let (n, relu) = (tree.node(x), Term::Stage(Stage::Act(Act::Relu)));
    n.term == relu
        || (n.term == Term::Stage(Stage::Mul)
            && n.args.len() == 2
            && n.args[0] == n.args[1]
            && tree.node(n.args[0]).term == relu)
}

#[derive(Clone, Copy, Debug, Kernel)]
#[launch(
    name = ZSKIP_META[self.mode as usize].0,
    sizes = [self.x_rows, self.n, self.k, self.top_k],
    work = self.x_rows * self.top_k * self.n * if self.mode == 2 { self.ks } else { self.k },
    accepts = zskip_accepts,
    emits = form_bf16(form) == Some(self.mode == 2 && self.y_bf16),
    needs = needs(Backend::Cuda, ZSKIP_META[self.mode as usize].3, ZSKIP_META[self.mode as usize].4),
    order = Order::PerConfig,
    source = zskip_source(self),
    launches = zskip_launches,
    load = zskip_load,
    load_key = load_key((
        (self.mode, self.x_rows, self.top_k, self.n, self.k, self.count, self.last, self.ks),
        (self.x_bf16, self.g_bf16, self.y_bf16, self.mb, self.evict),
    )),
    pdl,
    unproven,
)]
struct Pmx4Zskip {
    mode: u8,
    x_rows: usize,
    top_k: usize,
    n: usize,
    k: usize,
    count: usize,
    last: usize,
    ks: usize,
    x_bf16: bool,
    g_bf16: bool,
    y_bf16: bool,
    mb: Option<u32>,
    evict: u8,
}

fn zskip_accepts(k: &Pmx4Zskip, input: usize, form: &dyn Stored) -> bool {
    match (k.mode, input) {
        (2, 0) => form_bf16(form) == Some(false),
        (0 | 1, 0) => form_bf16(form) == Some(k.x_bf16),
        (0 | 1, 1) => form.name() == "mxfp4",
        (0, 2) | (1, 3) => form.name() == "u32",
        (1, 2) | (0, 3) => form_bf16(form) == Some(k.g_bf16),
        _ => false,
    }
}

fn zskip_source(k: &Pmx4Zskip) -> Source {
    let (entry, kind, cap, _, _) = ZSKIP_META[k.mode as usize];
    let mb = (k.mode != 2).then_some(k.mb).flatten().map(|v| v.min(cap));
    let evict = if k.mode == 2 { 0 } else { k.evict };
    let (x_bf16, y_bf16) =
        [(k.x_bf16, false), (k.x_bf16, false), (false, k.y_bf16)][k.mode as usize];
    pmx4_source(entry, kind, evict, mb, x_bf16, y_bf16, 0)
}

fn zskip_launches(k: &Pmx4Zskip, step: &Step) -> Vec<Launch> {
    if k.mode == 2 {
        let g = Shape::grid((k.n.div_ceil(64), k.x_rows), 128);
        return vec![Launch::plain(step, &[k.n, k.top_k * k.ks], g)];
    }
    let s = &step.reads;
    let mut a = vec![
        step.read(0),
        Arg::Mx4Kn(s[1]),
        step.read(2),
        step.read(3),
        step.out(),
    ];
    a.extend([k.n, k.k, k.count, k.last, k.ks, usize::from(k.g_bf16)].map(Arg::count));
    let gy = [k.x_rows * k.top_k, k.last][k.mode as usize];
    vec![Launch {
        args: a,
        shape: Shape::grid((k.n.div_ceil(96 * 8) * k.ks, gy), 96),
    }]
}

fn zskip_load(k: &Pmx4Zskip, _: usize) -> Option<Load> {
    let (rows, (_, _, _, smem, thr)) = (k.x_rows * k.top_k, ZSKIP_META[k.mode as usize]);
    let part = (4 * rows * k.ks * k.n) as f64;
    if k.mode == 2 {
        let yb = if k.y_bf16 { 2 } else { 4 };
        return Some(Load {
            threads: k.n.div_ceil(64) * k.x_rows * thr,
            group: thr,
            trips: (k.top_k * k.ks).div_ceil(8) as f64,
            reads: vec![part],
            written: (yb * k.x_rows * k.n) as f64,
            flight: 64.0,
            group_bytes: smem as f64,
            ..Load::default()
        });
    }
    let (active, xb) = (rows.min(k.count), if k.x_bf16 { 2 } else { 4 });
    let tiles = [rows, rows.div_ceil(GRP_BM).max(active)][k.mode as usize];
    let w_eff = ([rows, active][k.mode as usize] * k.n * (k.k / 32) * 17) as f64 * 0.25;
    Some(Load {
        threads: k.n.div_ceil(96 * 8) * k.ks * tiles * thr,
        group: thr,
        trips: (k.k as f64 / (32.0 * k.ks as f64)).max(1.0) * 0.25,
        trip: mx4_ops(8.0),
        reads: vec![w_eff, (xb * rows * k.k) as f64, (4 * rows) as f64],
        written: part,
        flight: 256.0,
        group_bytes: smem as f64,
    })
}

/// Proposes dynamic zero-skipping `mxfp4_kn` down+mix when sparse.
pub(super) fn propose(
    tree: &Tree,
    m: &MixMatch,
    site: &PickSite,
    tune: &Pmx4Tune,
    y_bf16: bool,
) -> Option<Vec<Draft>> {
    let (count, n, k, first) = (site.count(), site.n(), site.k(), site.first());
    if tune.zskip() == 0
        || !n.is_multiple_of(8)
        || k < 1024
        || !k.is_multiple_of(32)
        || u32::try_from(site.rows | n | k).is_err()
        || u16::try_from(m.x_rows).is_err()
        || u16::try_from(count).is_err()
        || !is_relu_sparse(tree, site.x)
    {
        return None;
    }
    let cap = tune.zskip_max_layers();
    if cap > 0
        && (0..site.w.0)
            .filter(|&i| {
                let d = tree.node(T(i));
                tree.leaf(T(i)) && d.form.name() == "mxfp4" && d.shape == [count, n, k]
            })
            .count()
            >= cap
    {
        return None;
    }
    let dmix_lim = count.saturating_mul(tune.dmix_max_rpe()).max(32);
    let grp = (tune.dmix_grp() != 0
        && tune.dmix_max_rpe() > 0
        && site.rows >= tune.dmix_min_rows()
        && site.rows < dmix_lim)
        .then(|| group_sizes(site.rows, count, GRP_BM))
        .flatten()
        .filter(|&(mt, mlen)| u16::try_from(mt).is_ok() && u32::try_from(mlen).is_ok());
    if grp.is_none() && (m.x_rows > tune.down_mix_max_rows() || u16::try_from(site.rows).is_err()) {
        return None;
    }
    let ks = if grp.is_some() {
        if m.x_rows >= 32 { 1 } else { 4 }
    } else {
        tune.zskip_ks()
    }
    .clamp(1, k / 32);
    let part = site.rows.checked_mul(ks)?.checked_mul(n)?;
    if part == 0 || u32::try_from(m.top_k.checked_mul(ks)?).is_err() {
        return None;
    }
    let kern = Pmx4Zskip {
        mode: u8::from(grp.is_some()),
        x_rows: m.x_rows,
        top_k: m.top_k,
        n,
        k,
        count,
        last: grp.map_or(first, |(mt, _)| mt),
        ks,
        x_bf16: !site.x_f32,
        g_bf16: m.g_bf16,
        y_bf16: false,
        mb: tune.dmix_min_blocks().map(|v| v as u32),
        evict: tune.evict().unwrap_or(1) as u8,
    };
    let mut drafts = Vec::with_capacity(3);
    let mut r = [site.x, site.w, site.ids, m.gates].map(Read::Node);
    if let Some((_, mlen)) = grp {
        let g = Pmx4Group {
            rows: site.rows,
            count,
            first,
            bm: GRP_BM,
        };
        drafts.push(Draft::new(g, [Read::Node(site.ids)], mlen));
        (r[2], r[3]) = (Read::Node(m.gates), Read::Draft(0));
    }
    drafts.push(Draft::new(kern, r, part));
    let (red, src) = (
        Pmx4Zskip {
            mode: 2,
            y_bf16,
            ..kern
        },
        Read::Draft(drafts.len() - 1),
    );
    drafts.push(Draft::new(red, [src], m.x_rows * n));
    Some(drafts)
}
