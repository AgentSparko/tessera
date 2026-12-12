//! Graphs, weights and engines for one case.

use super::case::{Case, Family, Kind, Part};
use super::{dflash_variant, target_spec};
use tessera_engine::comm::Transport;
use tessera_engine::qwen4_exp;
use tessera_engine::testing::{open_engine, ple_table, two_place, zero_last};
use tessera_engine::{Engine, PleStore, Recipe, Steps};
use tessera_graph::Graph;
use tessera_interp::Tensor;
use tessera_lower::{Settings, Weight};
use tessera_models::decoder;
use tessera_models::dflash::{self, TargetSpec};
use tessera_models::shared::Swiglu;
use tessera_models::{bailing, bailing_mtp, kimi_k31, mla, mtp};
use tessera_speculate::{Drafter, MtpDrafter};
use tessera_testkit::{Noise, weights};
use tessera_trace::Norm;

/// Graphs, weights and pool sizes for one case.
pub struct Built {
    pub tg: Graph,
    pub tw: Vec<Tensor>,
    pub dflash: Option<(Graph, Vec<Tensor>)>,
    pub mtp: Option<(Graph, Vec<Tensor>)>,
    pub recipe: Recipe,
    pub page: usize,
    pub ctx: usize,
    pub d_ctx: usize,
    pub ple: bool,
}

/// The drafters one speculator reads.
pub struct Drafters {
    pub dflash: Option<Drafter>,
    pub mtp: Option<MtpDrafter>,
}

/// A target config without taps, and how to finish it.
enum Target {
    Mla(mla::Config),
    Decoder(decoder::Config),
    Kimi(kimi_k31::Config),
    Qwen4(qwen4_exp::Config),
    Ling(bailing::Config),
}

pub fn build(case: &Case) -> Built {
    let mut recipe = Recipe::default();
    let mut page = 0;
    if let Some(pages) = case.paged {
        recipe.share_kept(1);
        page = recipe.kept.page().expect("paged layout");
        recipe.share_kept(page * pages as usize);
    }
    if let Some(name) = &case.layout {
        recipe.kept = tessera_lower::kept::named(name).expect("kept layout");
    }
    let m = &case.model;
    let ctx = m.context.of(page);
    let mut target = target_cfg(case, ctx);
    let kind = case.drafter.kind;
    let d_cfg = (kind != Kind::Mtp).then(|| draft_cfg(case, &spec_of(&target), page, ctx));
    let mut taps = Vec::new();
    if let Some(d) = &d_cfg {
        taps.extend(d.tap_layers());
    }
    if kind != Kind::Dflash {
        taps.push(mtp_tap(&target));
    }
    let taps = m.taps.clone().unwrap_or(taps);
    let (tg, mg) = finish(&mut target, taps, case);
    let mut seeds = case.seeds.iter().copied();
    let mut next = |g: &Graph, part| {
        let seed = seeds.next().expect("a seed for each graph");
        seeded(g, seed, case.zeroed.contains(&part))
    };
    let tw = next(&tg, Part::Target);
    let dflash = d_cfg.map(|d| {
        let g = match case.drafter.unnormed {
            true => dflash::stepper::<()>(&d),
            false => dflash::stepper::<Norm>(&d),
        };
        let w = next(&g, Part::Dflash);
        (g, w)
    });
    let mtp = mg.map(|g| {
        let w = next(&g, Part::Mtp);
        (g, w)
    });
    let d_ctx = case.drafter.context.map_or(ctx, |c| c.of(page));
    Built {
        tg,
        tw,
        dflash,
        mtp,
        recipe,
        page,
        ctx,
        d_ctx,
        ple: m.ple,
    }
}

fn target_cfg(case: &Case, ctx: usize) -> Target {
    let m = &case.model;
    let seqs = m.seqs.unwrap_or(1);
    match m.family {
        Family::Mla => {
            let mut cfg = mla::Config::deepseek_small();
            (cfg.stack.max_seqs, cfg.stack.max_context) = (seqs, ctx as u64);
            if let Some(ffn) = m.ffn {
                cfg.stack.ffn = ffn;
            }
            if let Some(vocab) = m.vocab {
                cfg.stack.vocab = vocab;
            }
            cfg.index = m.indexed.then_some(mla::Index {
                heads: 2,
                dim: 16,
                keep: 8,
                every: 1,
                rope_interleave: true,
            });
            if m.masked {
                cfg.stack.steps = Steps::Masked;
            }
            Target::Mla(cfg)
        }
        Family::Decoder => {
            let mut cfg = decoder::Config::toy(seqs, ctx as u64);
            if let Some(tied) = m.tied {
                cfg.tied = tied;
            }
            if let Some(layers) = m.layers {
                cfg.stack.layers = layers;
            }
            Target::Decoder(cfg)
        }
        Family::Kimi => {
            let mut cfg = kimi_k31::Config::kimi_k31_small();
            (cfg.stack.max_seqs, cfg.stack.max_context) = (seqs, ctx as u64);
            Target::Kimi(cfg)
        }
        Family::Qwen4 => {
            let mut cfg = match m.dense {
                true => qwen4_exp::Config::dense_tiny(),
                false => qwen4_exp::Config::tiny(),
            };
            (cfg.stack.max_seqs, cfg.stack.max_context) = (seqs, ctx as u64);
            if !m.ple {
                cfg.ple = None;
            }
            if m.masked {
                cfg.stack.steps = Steps::Masked;
            }
            Target::Qwen4(cfg)
        }
        Family::Ling => {
            let mut cfg = bailing::Config::small();
            let stack = &mut cfg.base.stack;
            (stack.max_seqs, stack.max_context) = (seqs, ctx as u64);
            Target::Ling(cfg)
        }
    }
}

fn spec_of(t: &Target) -> TargetSpec {
    match t {
        Target::Mla(c) => target_spec(c.stack.vocab, c.stack.hidden, c.stack.layers, false),
        Target::Decoder(c) => target_spec(c.stack.vocab, c.stack.hidden, c.stack.layers, c.tied),
        Target::Kimi(c) => target_spec(c.stack.vocab, c.stack.hidden, c.stack.layers, false),
        Target::Qwen4(c) => target_spec(c.stack.vocab, c.stack.hidden, c.stack.layers, c.tied),
        Target::Ling(c) => {
            let s = &c.base.stack;
            target_spec(s.vocab, s.hidden, s.layers, false)
        }
    }
}

fn draft_cfg(case: &Case, spec: &TargetSpec, page: usize, ctx: usize) -> dflash::Config {
    let d = &case.drafter;
    let seqs = d.seqs.or(case.model.seqs).unwrap_or(1);
    let d_ctx = d.context.map_or(ctx, |c| c.of(page));
    let mut cfg = dflash_variant(
        dflash::Config::toy(spec, 4, 0, seqs, d_ctx as u64),
        d.variant,
    );
    if d.window.is_some() {
        cfg.sliding_window = d.window;
    }
    if let Some(layers) = &d.target_layers {
        cfg.target_layers = layers.clone();
    }
    cfg
}

fn mtp_tap(t: &Target) -> u64 {
    match t {
        Target::Mla(c) => mtp::tap_layer(c),
        Target::Qwen4(c) => qwen4_exp::mtp_tap_layer(c),
        Target::Ling(c) => bailing_mtp::tap_layer(c),
        _ => panic!("no MTP head for this family"),
    }
}

/// The target graph, and any MTP graph.
fn finish(t: &mut Target, taps: Vec<u64>, case: &Case) -> (Graph, Option<Graph>) {
    let wants_mtp = case.drafter.kind != Kind::Dflash;
    let headless = case.drafter.headless;
    match t {
        Target::Mla(c) => {
            c.stack.taps = taps;
            let m = mtp::config(c, case.model.indexed);
            let mg = match headless {
                true => mtp::headless_stepper::<mla::Moe>(&m),
                false => mtp::stepper::<mla::Moe>(&m),
            };
            (mla::stepper::<mla::Moe>(c), wants_mtp.then_some(mg))
        }
        Target::Decoder(c) => {
            c.stack.taps = taps;
            (decoder::stepper::<Norm, Swiglu>(c), None)
        }
        Target::Kimi(c) => {
            c.stack.taps = taps;
            (kimi_k31::stepper::<kimi_k31::Moe>(c), None)
        }
        Target::Qwen4(c) => {
            c.stack.taps = taps;
            let m = qwen4_exp::mtp_config(c);
            match case.model.dense {
                true => (
                    qwen4_exp::stepper::<qwen4_exp::DenseMlp>(c),
                    wants_mtp.then(|| qwen4_exp::mtp_stepper::<qwen4_exp::DenseMlp>(&m)),
                ),
                false => (
                    qwen4_exp::stepper::<qwen4_exp::Moe>(c),
                    wants_mtp.then(|| qwen4_exp::mtp_stepper::<qwen4_exp::Moe>(&m)),
                ),
            }
        }
        Target::Ling(c) => {
            c.base.stack.taps = taps;
            let m = bailing_mtp::config(c);
            (
                bailing::stepper::<bailing::Moe>(c),
                wants_mtp.then(|| bailing_mtp::headless_stepper::<bailing::Moe>(&m)),
            )
        }
    }
}

pub fn seeded(g: &Graph, seed: u64, zeroed: bool) -> Vec<Tensor> {
    let mut w = weights(g, &mut Noise(seed));
    if zeroed {
        zero_last(&mut w);
    }
    w
}

pub fn stored(w: &[Tensor]) -> Vec<Weight> {
    w.iter().cloned().map(Weight::Floats).collect()
}

/// A target engine on `recipe`, with any PLE table.
pub fn open_target(built: &Built, recipe: &Recipe, s: &Settings) -> Engine {
    let mut engine = open_engine(&built.tg, &built.tw, built.ctx, recipe, s);
    if built.ple {
        engine.set_ple(PleStore::open(ple_table().1).unwrap());
    }
    engine
}

/// DFlash drafters keep rows apart. The pool is for MTP.
pub(super) fn open_drafters(case: &Case, built: &Built, s: &Settings) -> Drafters {
    let dflash = built.dflash.as_ref().map(|(g, w)| {
        let r = Recipe::default();
        let mut dr = Drafter::open(g.clone(), built.d_ctx, 4, 0, &r, s).unwrap();
        dr.load(&stored(w)).unwrap();
        dr.set_causal(case.drafter.causal);
        dr
    });
    let mtp = built.mtp.as_ref().map(|(g, w)| {
        let mut dr = MtpDrafter::open(g.clone(), built.ctx, &built.recipe, s).unwrap();
        dr.load(&stored(w)).unwrap();
        dr
    });
    Drafters { dflash, mtp }
}

/// One rank's target and drafters over shared links.
pub fn open_ranked<C: Transport + 'static>(
    case: &Case,
    built: &Built,
    s: &Settings,
    (sums, control): (Box<dyn Transport>, C),
) -> (Engine, Drafters) {
    let moe_tp = case.ranked.as_ref().expect("ranked case").moe_tp;
    let (ts, mut rest) = match case.drafter.kind {
        Kind::Dual => {
            let [ts, ds, ms] = Drafter::share_transports(sums);
            (ts, vec![ds, ms])
        }
        _ => {
            let [ts, xs] = Drafter::share_transport(sums);
            (ts, vec![xs])
        }
    };
    let at = (&built.recipe, s);
    let mut te = Engine::open_ranked(
        built.tg.clone(),
        built.ctx,
        at,
        two_place(moe_tp),
        ts,
        Box::new(control),
    )
    .unwrap();
    te.load(&stored(&built.tw)).unwrap();
    rest.reverse();
    let dflash = built.dflash.as_ref().map(|(g, w)| {
        let sums = rest.pop().unwrap();
        let plain = (&Recipe::default(), s);
        let mut dr = Drafter::open_ranked(
            g.clone(),
            built.d_ctx,
            4,
            0,
            plain,
            two_place(false),
            sums,
            None,
        )
        .unwrap();
        dr.set_causal(case.drafter.causal);
        dr.load(&stored(w)).unwrap();
        dr
    });
    let mtp = built.mtp.as_ref().map(|(g, w)| {
        let sums = rest.pop().unwrap();
        let mut dr =
            MtpDrafter::open_ranked(g.clone(), built.ctx, at, two_place(moe_tp), sums).unwrap();
        dr.load(&stored(w)).unwrap();
        dr
    });
    (te, Drafters { dflash, mtp })
}
