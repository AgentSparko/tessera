//! Shared helpers for speculative decoding integration tests.

use super::build::stored;
use std::path::Path;
use tessera_engine::comm::{Sockets, Transport};
use tessera_engine::kv::KvConfig;
use tessera_engine::testing::{
    float_weights, gen_ids, loopback_links, open_ranked_target, req, two_place,
};
use tessera_engine::{Engine, PleConfig, PleRowFormat, Recipe};
use tessera_engine_hooks::sample::Weights;
use tessera_graph::Graph;
use tessera_interp::Tensor;
use tessera_lower::Settings;
use tessera_speculate::{Drafter, MtpDrafter};
use tessera_testkit::Scratch;

/// Opens a host DFlash drafter loaded with `w`.
pub fn open_drafter(
    g: &Graph,
    w: &[Tensor],
    ctx: usize,
    block: usize,
    mask: u32,
    s: &Settings,
) -> Drafter {
    let mut drafter = Drafter::open(g.clone(), ctx, block, mask, &Recipe::default(), s).unwrap();
    drafter.load(&stored(w)).unwrap();
    drafter
}

/// Opens a host MTP drafter loaded with `w`.
pub fn open_mtp(g: &Graph, w: &[Tensor], ctx: usize, s: &Settings) -> MtpDrafter {
    open_mtp_on(g, w, ctx, (&Recipe::default(), s))
}

/// Opens a host MTP drafter on `recipe`, loaded with `w`.
pub fn open_mtp_on(
    g: &Graph,
    w: &[Tensor],
    ctx: usize,
    (r, s): (&Recipe, &Settings),
) -> MtpDrafter {
    let mut drafter = MtpDrafter::open(g.clone(), ctx, r, s).unwrap();
    drafter.load(&stored(w)).unwrap();
    drafter
}

/// Paged recipe of `pool` pages, its page size, and context.
pub fn tight_paged(pool: usize, ctx: usize) -> (Recipe, usize, usize) {
    let mut paged = Recipe::default();
    paged.share_kept(1);
    let page = paged.kept.page().expect("paged layout");
    paged.share_kept(page * pool);
    (paged, page, page * ctx)
}

/// Target and MTP SSD stores in a new scratch directory.
pub fn ssd_stores(tag: &str) -> (Scratch, KvConfig, KvConfig) {
    let tmp = Scratch::new(tag);
    let at = |sub: &str| {
        let spec = format!(
            "ssd:{},size=64M,persist=off,keep=all",
            tmp.join(sub).display()
        );
        KvConfig::parse_all(&[spec], None).unwrap()
    };
    let (t_kv, m_kv) = (at("target"), at("mtp"));
    (tmp, t_kv, m_kv)
}

/// Opens a 2-rank MoE TP target and MTP drafter pair.
pub fn open_mtp_pair(
    (tg, mg, ctx): (Graph, Graph, usize),
    (r, s): (&Recipe, &Settings),
    (t_seed, m_seed): (u64, u64),
    kv: Option<(&KvConfig, &KvConfig)>,
    (sum, ctl): (Box<dyn Transport>, Box<dyn Transport>),
) -> (Engine, MtpDrafter) {
    let [ts, ms] = Drafter::share_transport(sum);
    let (tw, mw) = (float_weights(&tg, t_seed), float_weights(&mg, m_seed));
    let mut te = Engine::open_ranked(tg, ctx, (r, s), two_place(true), ts, ctl).unwrap();
    te.load(&tw).unwrap();
    let mut dr = MtpDrafter::open_ranked(mg, ctx, (r, s), two_place(true), ms).unwrap();
    dr.load(&mw).unwrap();
    if let Some((tk, mk)) = kv {
        te.set_kv_store(tk).unwrap();
        dr.set_kv_store(mk).unwrap();
    }
    (te, dr)
}

/// Writes `embed` as F32 rows and gives its PLE table.
pub fn ple_file(dir: &Path, embed: &[f32], vocab: usize, hidden: usize) -> PleConfig {
    let path = dir.join("embed.f32");
    let bytes: Vec<u8> = embed.iter().flat_map(|v| v.to_le_bytes()).collect();
    std::fs::write(&path, bytes).unwrap();
    PleConfig::direct(path, 0, PleRowFormat::F32, vocab, hidden, 64)
}

/// Opens a host DFlash drafter on `r`, loaded with `w`.
pub(super) fn open_dflash_on(
    g: &Graph,
    w: &[Tensor],
    ctx: usize,
    r: &Recipe,
    s: &Settings,
) -> Drafter {
    let mut dr = Drafter::open(g.clone(), ctx, 4, 0, r, s).unwrap();
    dr.load(&stored(w)).unwrap();
    dr
}

/// Opens a host DFlash drafter loaded with `w`.
pub fn open_dflash(g: &Graph, w: &[Tensor], ctx: usize, s: &Settings) -> Drafter {
    open_dflash_on(g, w, ctx, &Recipe::default(), s)
}

fn open_ranked_dflash(
    g: &Graph,
    seed: u64,
    ctx: usize,
    causal: bool,
    at: (&Recipe, &Settings),
    sums: Box<dyn Transport>,
) -> Drafter {
    let place = two_place(false);
    let mut dr = Drafter::open_ranked(g.clone(), ctx, 4, 0, at, place, sums, None).unwrap();
    dr.set_causal(causal);
    dr.load(&float_weights(g, seed)).unwrap();
    dr
}

fn open_ranked_mtp(
    g: &Graph,
    seed: u64,
    ctx: usize,
    moe_tp: bool,
    settings: &Settings,
    sums: Box<dyn Transport>,
) -> MtpDrafter {
    let mut dr = MtpDrafter::open_ranked(
        g.clone(),
        ctx,
        (&Recipe::default(), settings),
        two_place(moe_tp),
        sums,
    )
    .unwrap();
    dr.load(&float_weights(g, seed)).unwrap();
    dr
}

fn open_tp_with<C: Transport + 'static, R>(
    (t_graph, t_seed): (&Graph, u64),
    ctx: usize,
    moe_tp: bool,
    settings: &Settings,
    (sums, control): (Box<dyn Transport>, C),
    build: impl FnOnce(Box<dyn Transport>) -> R,
) -> (Engine, R) {
    let [ts, ds] = Drafter::share_transport(sums);
    let te = open_ranked_target(
        t_graph.clone(),
        ctx,
        settings,
        two_place(moe_tp),
        (ts, control),
        &float_weights(t_graph, t_seed),
    );
    (te, build(ds))
}

/// Opens a 2-rank TP target and DFlash drafter pair.
pub fn open_tp_dflash<C: Transport + 'static>(
    target: (&Graph, u64),
    d: (&Graph, u64),
    ctx: usize,
    causal: bool,
    settings: &Settings,
    links: (Box<dyn Transport>, C),
) -> (Engine, Drafter) {
    let at = (&Recipe::default(), settings);
    open_tp_dflash_on(target, d, ctx, causal, at, links)
}

/// Opens a 2-rank TP DFlash pair on a 48-row context.
pub fn open_tp_pair<C: Transport + 'static>(
    target: (&Graph, u64),
    d: (&Graph, u64),
    s: &Settings,
    links: (Box<dyn Transport>, C),
) -> (Engine, Drafter) {
    open_tp_dflash(target, d, 48, false, s, links)
}

/// Opens a 2-rank TP DFlash pair with drafter recipe `r`.
pub(super) fn open_tp_dflash_on<C: Transport + 'static>(
    target: (&Graph, u64),
    (d_graph, d_seed): (&Graph, u64),
    ctx: usize,
    causal: bool,
    (r, s): (&Recipe, &Settings),
    links: (Box<dyn Transport>, C),
) -> (Engine, Drafter) {
    open_tp_with(target, ctx, false, s, links, |ds| {
        open_ranked_dflash(d_graph, d_seed, ctx, causal, (r, s), ds)
    })
}

/// Opens a 2-rank TP target and MTP drafter pair.
pub(super) fn open_tp_mtp<C: Transport + 'static>(
    target: (&Graph, u64),
    (m_graph, m_seed): (&Graph, u64),
    ctx: usize,
    moe_tp: bool,
    settings: &Settings,
    links: (Box<dyn Transport>, C),
) -> (Engine, MtpDrafter) {
    open_tp_with(target, ctx, moe_tp, settings, links, |ms| {
        open_ranked_mtp(m_graph, m_seed, ctx, moe_tp, settings, ms)
    })
}

/// Opens a 2-rank TP target with DFlash and MTP drafters.
pub(super) fn open_tp_dual<C: Transport + 'static>(
    (t_graph, d_graph, m_graph): (&Graph, &Graph, &Graph),
    (t_seed, d_seed, m_seed): (u64, u64, u64),
    ctx: usize,
    settings: &Settings,
    (sums, control): (Box<dyn Transport>, C),
) -> (Engine, Drafter, MtpDrafter) {
    let [ts, ds, ms] = Drafter::share_transports(sums);
    let te = open_ranked_target(
        t_graph.clone(),
        ctx,
        settings,
        two_place(false),
        (ts, control),
        &float_weights(t_graph, t_seed),
    );
    (
        te,
        open_ranked_dflash(
            d_graph,
            d_seed,
            ctx,
            false,
            (&Recipe::default(), settings),
            ds,
        ),
        open_ranked_mtp(m_graph, m_seed, ctx, false, settings, ms),
    )
}

/// Generates greedy reference answers for each prompt.
pub fn greedy_answers<P: AsRef<[u32]>>(base: &mut Engine, prompts: &[(P, usize)]) -> Vec<Vec<u32>> {
    prompts
        .iter()
        .map(|(toks, max_tokens)| gen_ids(base, req(toks.as_ref(), *max_tokens)))
        .collect()
}

/// Exact probability mass assigned to `id` under `p`.
pub(crate) fn prob(p: &Weights, id: u32) -> f64 {
    let d = p.drawn(id, 0.0);
    d.held as f64 / d.total as f64
}

/// Checks sample counts match `p` under chi-squared.
pub(crate) fn assert_chi2(label: &str, counts: &[usize], n: usize, p: &Weights) {
    let mut chi2 = 0.0f64;
    for (id, &c) in counts.iter().enumerate() {
        let pr = prob(p, id as u32);
        if pr == 0.0 {
            assert_eq!(c, 0, "{label}: nonzero count on zero-prob token {id}");
        } else {
            let exp = pr * n as f64;
            chi2 += (c as f64 - exp).powi(2) / exp;
        }
    }
    assert!(chi2 < 24.32, "{label}: chi2={chi2:.2}");
}

/// Runs rank 1 on a thread while rank 0 leads.
pub fn ranks<R, A, B: Send>(
    open: impl Fn(u32, Sockets, Sockets) -> R + Sync,
    lead: impl FnOnce(&mut R) -> A,
    follow: impl FnOnce(&mut R) -> B + Send,
) -> (A, B) {
    let [[s0, s1], [c0, c1]] = loopback_links();
    let open = &open;
    std::thread::scope(|sc| {
        let f = sc.spawn(move || follow(&mut open(1, s1, c1)));
        let mut r = open(0, s0, c0);
        let a = lead(&mut r);
        (a, f.join().unwrap())
    })
}
