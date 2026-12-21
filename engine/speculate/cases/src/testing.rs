//! Runs JSON speculative decoding cases against the target's greedy answers.

mod beam;
mod build;
mod case;
pub mod d2d;
pub mod drift;
mod drive;
pub mod guided;
pub mod guided_head;
mod gumbel;
mod helpers;
pub mod mtp_reuse;
pub mod ple;
pub mod ranks_state;
pub mod sampling;
mod spec_len;
mod suffix;
pub mod tp_dfly_edge;
pub mod tp_host_kv;
pub mod tp_kv_grow;
pub mod tp_kv_proto;
pub mod tp_rank_abort;
pub mod tp_solo_edge;
mod tree;
mod ttt;
pub mod vision;

pub use beam::run_beam_checks;
pub use build::stored;
pub use drive::{Lockstep, asks, ids_of, run_all, run_each, sink};
pub use gumbel::run_gumbel_checks;
pub use helpers::{
    greedy_answers, open_dflash, open_drafter, open_mtp, open_mtp_on, open_mtp_pair,
    open_tp_dflash, open_tp_pair, ple_file, ranks, ssd_stores, tight_paged,
};
pub use sampling::shaped::{knob_off_answers, solo_sampled_launches};
pub use spec_len::run_spec_len_checks;
pub use suffix::run_suffix_checks;
pub use tree::{
    mla_tree_parity, mla_tree_shards, run_glm53f_tree, run_mistral5_tree, run_tree_checks,
    stateful_tree_verify,
};
pub use ttt::run_ttt_checks;

/// Forwards standard `Hooks` methods to `self.inner` for test wrappers.
#[macro_export]
macro_rules! fwd_hooks_common {
    (@m fn $n:ident(&self $(, $p:ident: $t:ty)*) $(-> $r:ty)?; $($rest:tt)*) => {
        fn $n(&self $(, $p: $t)*) $(-> $r)? {
            tessera_engine_hooks::Hooks::$n(self.inner $(, $p)*)
        }
        $crate::fwd_hooks_common!(@m $($rest)*);
    };
    (@m fn $n:ident(&mut self $(, $p:ident: $t:ty)*) $(-> $r:ty)?; $($rest:tt)*) => {
        fn $n(&mut self $(, $p: $t)*) $(-> $r)? {
            tessera_engine_hooks::Hooks::$n(self.inner $(, $p)*)
        }
        $crate::fwd_hooks_common!(@m $($rest)*);
    };
    (@m) => {};
    (@base) => {
        $crate::fwd_hooks_common!(@no_grow);
        $crate::fwd_hooks_common! { @m
            fn grow_kept(&mut self, k: &mut tessera_engine_hooks::Kept, r: &[tessera_engine_hooks::Row]) -> Result<(), tessera_engine_hooks::Error>;
        }
    };
    (@no_grow) => {
        $crate::fwd_hooks_common! { @m
            fn context(&self) -> usize;
            fn slots(&self) -> usize;
            fn words(&self) -> Option<usize>;
            fn edits_fit(&self, n: usize) -> bool;
            fn stateful(&self) -> bool;
            fn exact_tail_reusable(&self) -> bool;
            fn exact_tail_slack(&self) -> usize;
            fn tap_width(&self) -> Option<usize>;
            fn draft_taps(&self) -> Result<usize, tessera_engine_hooks::Error>;
            fn draft_vocab_cap(&self) -> Option<usize>;
            fn vocab_width(&self) -> Option<usize>;
            fn fill_ple_tokens(&mut self, t: &[u32], f: usize) -> Result<Option<tessera_interp::Tensor>, tessera_engine_hooks::Error>;
            fn pick_hidden_ext(&mut self, a: Option<u64>, h: Option<&[f32]>, r: usize, v: Option<usize>, lp: bool) -> Result<(Vec<u32>, Option<Vec<f32>>), tessera_engine_hooks::Error>;
            fn pick_hidden_rows(&mut self, a: &[u64], v: Option<usize>, lp: bool) -> Result<(Vec<u32>, Option<Vec<f32>>), tessera_engine_hooks::Error>;
            fn moe_shape(&self) -> Option<(usize, usize)>;
            fn has_ple(&self) -> bool;
            fn has_tree_verify(&self) -> bool;
            fn rank(&self) -> Option<u32>;
            fn lanes_mut(&mut self) -> Option<&mut tessera_engine_hooks::Lanes>;
            fn runner(&self) -> &dyn tessera_run::Run;
            fn copy_from(&mut self, d: tessera_lower::Slot, o: usize, s: u64, n: usize) -> Result<(), tessera_engine_hooks::Error>;
            fn edited(&self, a: &[&tessera_engine_hooks::Allowed], e: &[&[tessera_engine_hooks::Edit]]) -> Result<tessera_engine_hooks::Head, tessera_engine_hooks::Error>;
            fn settle(&mut self) -> Result<(), tessera_engine_hooks::Error>;
            fn told(&mut self, m: &[u8]) -> Result<Option<Vec<u8>>, tessera_engine_hooks::Error>;
            fn set_slot_visual(&mut self, s: u32, v: Option<tessera_engine_hooks::VisualPrompt>);
            fn set_slot_visual_local(&mut self, s: u32, v: Option<tessera_engine_hooks::VisualPrompt>);
            fn take_slot_visual_local(&mut self, s: u32) -> Option<tessera_engine_hooks::VisualPrompt>;
            fn clear_slot_visual_local(&mut self, s: u32);
            fn has_slot_visual(&self, s: u32) -> bool;
            fn slot_visual_cut(&self, s: u32, len: usize) -> usize;
            fn take_held(&mut self) -> Option<tessera_run::Profile>;
            fn sync(&mut self, stop: bool, h: u32) -> Result<bool, tessera_engine_hooks::Error>;
            fn commit(&mut self, rows: usize) -> Result<(), tessera_engine_hooks::Error>;
            fn commit_rows(&mut self, keep: &[bool]) -> Result<(), tessera_engine_hooks::Error>;
            fn copy_kept_pages(&mut self, p: usize, c: &[tessera_engine::kv::PageCopy], s: Option<bool>) -> Result<(), tessera_engine_hooks::Error>;
            fn restore_kv(&mut self, k: Option<&mut tessera_engine_hooks::Kept>, s: u32, t: &[u32], sk: usize, l: bool) -> Result<usize, tessera_engine_hooks::Error>;
            fn spill_kv(&mut self, k: Option<&tessera_engine_hooks::Kept>, s: u32, h: &[u32], l: bool);
            fn sync_min(&mut self, v: usize) -> Result<usize, tessera_engine_hooks::Error>;
            fn kv_prefix_local(&self, t: &[u32], sk: usize) -> Option<(usize, usize)>;
            fn prefill_pick(&mut self, r: &[tessera_engine_hooks::Row], sm: &mut tessera_engine_hooks::sample::Sampler) -> Result<(u32, tessera_engine_hooks::TapsBuf), tessera_engine_hooks::Error>;
            fn agree_sums_range(&mut self, v: u64) -> Result<(u64, u64), tessera_engine_hooks::Error>;
            fn agree_sums_bytes(&mut self, b: &[u8]) -> Result<bool, tessera_engine_hooks::Error>;
            fn agree_sums_prep(&mut self, r: Result<(), tessera_run::Error>) -> Result<(), tessera_run::Error>;
        }
    };
    () => {
        $crate::fwd_hooks_common!(@base);
        $crate::fwd_hooks_common! { @m
            fn fill_local(&mut self, r: &[tessera_engine_hooks::Row]) -> Result<(), tessera_engine_hooks::Error>;
            fn step_taps_only(&mut self, r: &[tessera_engine_hooks::Row]) -> Result<tessera_engine_hooks::TapsBuf, tessera_engine_hooks::Error>;
            fn step_verify_rows(&mut self, r: &[tessera_engine_hooks::Row], p: &[tessera_engine_hooks::Pick]) -> Result<(tessera_engine_hooks::VerifyOut, tessera_engine_hooks::TapsBuf), tessera_engine_hooks::Error>;
        }
    };
}

use build::{Built, build, open_drafters, open_ranked, open_target};
use case::{Case, GuideName, Mode, Prompt, Used, Variant};
use drive::{Got, drive, follow};
use tessera_engine::testing::{collect_ids, gen_events, gen_ids, host_settings, loopback_links};
use tessera_engine::{
    Allowed, Engine, Error, Event, Fault, Guide, Penalties, Prefix, Program, Reason, Recipe,
    Request, Scoped, Stacked, Term,
};
use tessera_graph::PathSeg;
use tessera_lower::Settings;
use tessera_models::dflash::{self, TargetSpec};
use tessera_models::{mla, mtp};
use tessera_run_device::testing::runs;
use tessera_speculate::SpecStats;

fn load(dir: &str, file: &str) -> Vec<Case> {
    let text = std::fs::read_to_string(format!("{dir}/{file}.json")).unwrap();
    serde_json::from_str(&text).unwrap()
}

/// Runs the case called `name` in `<dir>/<file>.json`.
pub fn run_named(dir: &str, file: &str, name: &str) {
    let cases = load(dir, file);
    let case = cases
        .iter()
        .find(|c| c.name == name)
        .expect("a case of that name");
    run_case(&case.expanded());
}

/// Each case file in `dir` with its case names.
pub fn listing(dir: &str) -> Vec<(String, Vec<String>)> {
    let mut out = Vec::new();
    for entry in std::fs::read_dir(dir).unwrap() {
        let path = entry.unwrap().path();
        let file = path.file_stem().unwrap().to_string_lossy().into_owned();
        let names = load(dir, &file).into_iter().map(|c| c.name).collect();
        out.push((file, names));
    }
    out.sort();
    out
}

fn run_case(case: &Case) {
    let built = build(case);
    let settings = if case.host_only || case.ranked.is_some() {
        vec![host_settings()]
    } else {
        runs()
    };
    for s in &settings {
        let mut baseline = open_target(&built, &Recipe::default(), s);
        baseline.set_knobs(&drive::spec_knobs(&case.side));
        let (asks, wants) = greedy(case, &built, &mut baseline);
        for &mode in &case.modes {
            for &depth in &case.depths {
                let at = (built.page, depth, mode);
                let got = match case.ranked {
                    None => {
                        let mut target = open_target(&built, &built.recipe, s);
                        let mut d = open_drafters(case, &built, s);
                        drive(case, at, (&mut target, &mut d), &asks)
                    }
                    Some(_) => run_ranked(case, &built, s, at, &asks),
                };
                check(case, mode, depth, &got, &wants);
            }
        }
    }
}

/// Runs `asks` on rank 0 as rank 1 follows.
fn run_ranked(
    case: &Case,
    built: &Built,
    s: &Settings,
    at: (usize, usize, Mode),
    asks: &[Request],
) -> Vec<Got> {
    let [[s0, s1], [c0, c1]] = loopback_links();
    let ranked = case.ranked.as_ref().unwrap();
    let side = ranked.follower.clone().unwrap_or_else(|| case.side.clone());
    let (case_f, s_f) = (case.clone(), s.clone());
    let thread = std::thread::spawn(move || {
        let built = build(&case_f);
        let (mut te, mut d) = open_ranked(&case_f, &built, &s_f, (Box::new(s1), c1));
        follow(&case_f, &side, at, &mut te, &mut d);
    });
    let (mut target, mut d) = open_ranked(case, built, s, (Box::new(s0), c0));
    check_shards(case, built, &d);
    let got = drive(case, at, (&mut target, &mut d), asks);
    target.dismiss().unwrap();
    thread.join().unwrap();
    got
}

fn check_shards(case: &Case, built: &Built, d: &build::Drafters) {
    let graph = built
        .dflash
        .as_ref()
        .or(built.mtp.as_ref())
        .map(|(g, _)| g)
        .unwrap();
    let at = |name: &str| {
        let field = |w: &tessera_graph::Weight| matches!(w.path.last(), Some(PathSeg::Field(f)) if f == name);
        graph.weights.iter().position(field).unwrap() as u32
    };
    let has = |name: &str| match (&d.dflash, &d.mtp) {
        (Some(dr), _) => dr.has_kernel(name),
        (None, Some(dr)) => dr.has_kernel(name),
        _ => unreachable!(),
    };
    let shared = |at: u32| match (&d.dflash, &d.mtp) {
        (Some(dr), _) => dr.share(at).is_some(),
        (None, Some(dr)) => dr.share(at).is_some(),
        _ => unreachable!(),
    };
    for name in &case.want.kernels {
        assert!(has(name), "{}: no {name}", case.name);
    }
    for name in &case.want.sharded {
        assert!(shared(at(name)), "{}: {name} should shard", case.name);
    }
    for name in &case.want.whole {
        assert!(!shared(at(name)), "{}: {name} should stay whole", case.name);
    }
}

/// Each request with its stop, and its greedy events.
fn greedy(case: &Case, built: &Built, baseline: &mut Engine) -> (Vec<Request>, Vec<Vec<Event>>) {
    let (mut asks, mut wants): (Vec<Request>, Vec<Vec<Event>>) = (Vec::new(), Vec::new());
    for ask in &case.asks {
        let mut tokens = prompt(&ask.prompt, built.page);
        if ask.extends {
            let last = asks.last().expect("an ask");
            let answer = collect_ids(wants.last().expect("a want"));
            tokens = [&last.tokens[..], &answer[..], &tokens[..]].concat();
        }
        let make = || Request {
            tokens: tokens.clone(),
            max_tokens: ask.max_tokens,
            guide: ask.guide.and_then(|g| guide(g, &tokens)),
            sampling: ask.sampling.as_ref().map(|s| s.of()).unwrap_or_default(),
            ..Request::default()
        };
        let mut request = make();
        if let Some(at) = ask.stop_at {
            let plain = gen_ids(baseline, make());
            request.stop = vec![plain[at]];
        }
        let stop = request.stop.clone();
        wants.push(gen_events(baseline, request));
        asks.push(Request {
            stop,
            guide: None,
            ..make()
        });
    }
    if case.want.distinct {
        for want in &wants[1..] {
            assert_ne!(want, &wants[0], "{}: a guide changed nothing", case.name);
        }
    }
    (asks, wants)
}

fn prompt(p: &Prompt, page: usize) -> Vec<u32> {
    match p {
        Prompt::Ids(ids) => ids.clone(),
        Prompt::Ramp(r) => {
            let len = r.len.of(page) as u32;
            let mut ids: Vec<u32> = (0..len)
                .map(|i| (i * r.mul + r.add) % r.modulo + r.base)
                .collect();
            if r.bump {
                let last = ids.last_mut().unwrap();
                *last = (*last + 1) % r.modulo;
            }
            ids.extend(&r.then);
            ids
        }
    }
}

/// Events a greedy answer and a speculative one share.
fn plain(events: &[Event]) -> Vec<&Event> {
    let mut out = Vec::new();
    for e in events {
        if !matches!(e, Event::Spec { .. } | Event::Kept(_)) {
            out.push(e);
        }
    }
    out
}

fn check(case: &Case, mode: Mode, depth: usize, got: &[Got], wants: &[Vec<Event>]) {
    let at = |i: usize| format!("{} {mode:?} depth {depth} ask {i}", case.name);
    let mut kept = Vec::new();
    let mut sum = SpecStats::default();
    let (mut same, mut seen) = (0usize, SpecStats::default());
    for (i, ((events, stats), want)) in got.iter().zip(wants).enumerate() {
        kept.push(kept_count(events));
        let st = SpecStats::from_events(events);
        (seen.steps, seen.drafted) = (seen.steps + st.steps, seen.drafted + st.drafted);
        seen.accepted += st.accepted;
        seen.emitted += collect_ids(events).len();
        same += usize::from(plain(events) == plain(want));
        if case.want.differs {
            continue;
        }
        if let Some(n) = case.asks[i].cancel_after {
            let ids = collect_ids(events);
            assert_eq!(ids[..n], collect_ids(want)[..n], "{}", at(i));
            assert_eq!(events.last(), Some(&Event::Done(Reason::Stop)), "{}", at(i));
        } else {
            assert_eq!(plain(events), plain(want), "{}", at(i));
        }
        if let Some(stats) = stats {
            assert_eq!(
                SpecStats::from_events(events).counts(),
                stats.counts(),
                "{}",
                at(i)
            );
            sum.accepted += stats.accepted;
            sum.steps += stats.steps;
            sum.emitted += stats.emitted;
            sum.dflash_steps += stats.dflash_steps;
            sum.mtp_steps += stats.mtp_steps;
            sum.switches += stats.switches;
        }
    }
    let label = format!("{} {mode:?} depth {depth}", case.name);
    if case.sampled() {
        let (n, s) = (got.len(), &seen);
        eprintln!(
            "{label}: {same}/{n} match plain, drafts held {}/{}, {} tokens in {} steps",
            s.accepted, s.drafted, s.emitted, s.steps
        );
    }
    if case.want.differs {
        assert!(same < got.len(), "{label}: the control matched plain");
    }
    if let Some(want) = case.want.kept {
        assert_eq!(kept.iter().any(|&k| k > 0), want, "{label}: kept rows");
    }
    if let Some(want) = &case.want.kept_counts {
        assert_eq!(&kept, want, "{label}: kept rows");
    }
    if case.want.accepted {
        let held = sum.accepted > 0 && sum.steps < sum.emitted;
        assert!(held, "{label}: no drafts held");
    }
    if mode == Mode::Single {
        for used in &case.want.used {
            let n = match used {
                Used::Dflash => sum.dflash_steps,
                Used::Mtp => sum.mtp_steps,
                Used::Switches => sum.switches,
            };
            assert!(n > 0, "{label}: {used:?} unused");
        }
    }
}

pub fn kept_count(events: &[Event]) -> usize {
    events
        .iter()
        .find_map(|e| match *e {
            Event::Kept(n) => Some(n),
            _ => None,
        })
        .unwrap_or(0)
}

pub fn spec_events(
    run: impl FnOnce(&mut dyn FnMut(Event) -> bool) -> Result<SpecStats, Error>,
) -> (Vec<Event>, SpecStats) {
    let mut out = Vec::new();
    let stats = run(&mut |e| {
        out.push(e);
        true
    })
    .unwrap();
    (out, stats)
}

pub fn mla_cfg(indexed: bool, ffn: u64) -> mla::Config {
    let mut cfg = mla::Config::deepseek_small();
    cfg.stack.max_seqs = 1;
    cfg.stack.max_context = 24;
    cfg.stack.ffn = ffn;
    cfg.index = indexed.then_some(mla::Index {
        heads: 2,
        dim: 16,
        keep: 8,
        every: 1,
        rope_interleave: true,
    });
    cfg.stack.taps = vec![mtp::tap_layer(&cfg)];
    cfg
}

pub fn target_spec(vocab: u64, hidden: u64, layers: u64, tied: bool) -> TargetSpec {
    TargetSpec {
        vocab,
        hidden,
        layers,
        tied,
    }
}

/// `cfg` with the parts one DFlash variant adds.
fn dflash_variant(mut cfg: dflash::Config, variant: Variant) -> dflash::Config {
    let conv = Some(dflash::ConvConfig {
        taps: 2,
        group_size: 4,
    });
    match variant {
        Variant::Toy => {}
        Variant::Dflash2 => {
            (cfg.sliding_window, cfg.conv) = (Some(16), conv);
            cfg.selector = Some(dflash::SelectorConfig {
                rank: 8,
                top_k: 4,
                svd_rank: None,
            });
        }
        Variant::Kfly => {
            (cfg.stack.layers, cfg.causal, cfg.conv) = (2, true, conv);
            cfg.bridge = Some(dflash::BridgeConfig {
                code_size: 16,
                rank: 8,
                top_k: 4,
                eps: 1e-6,
            });
        }
        Variant::Dspark => {
            (cfg.sliding_window, cfg.sample_from_anchor) = (Some(16), true);
            cfg.markov = Some(dflash::MarkovConfig {
                rank: 8,
                confidence: Some(true),
            });
        }
    }
    cfg
}

fn one_slot(spec: &TargetSpec, ctx: u64, variant: Variant) -> dflash::Config {
    dflash_variant(dflash::Config::toy(spec, 4, 0, 1, ctx), variant)
}

pub fn dflash2_cfg(spec: &TargetSpec, ctx: u64) -> dflash::Config {
    one_slot(spec, ctx, Variant::Dflash2)
}

pub fn kfly_cfg(spec: &TargetSpec, ctx: u64) -> dflash::Config {
    one_slot(spec, ctx, Variant::Kfly)
}

pub fn dspark_cfg(spec: &TargetSpec, ctx: u64) -> dflash::Config {
    one_slot(spec, ctx, Variant::Dspark)
}

fn guide(name: GuideName, prompt: &[u32]) -> Option<Box<dyn Guide>> {
    match name {
        GuideName::Thirds => Some(Box::new(Thirds(0))),
        GuideName::Unforked => Some(Box::new(Unforked(Thirds(0)))),
        GuideName::Penalties => penalties(prompt, 4.0),
        GuideName::LightPenalties => penalties(prompt, 2.0),
        GuideName::Stacked => Stacked::of(vec![
            Box::new(Prefix(vec![5, 0])),
            penalties(prompt, 4.0).unwrap(),
            Box::new(Scoped::new(sequence(), prompt, 0)),
        ]),
    }
}

/// `Thirds` guide for forced-span and mask tests.
pub(super) fn thirds_guide() -> Box<dyn Guide> {
    Box::new(Thirds(0))
}

/// Bans 0 every third token and forces 1 every fifth.
#[derive(Clone)]
struct Thirds(usize);

impl Guide for Thirds {
    fn allowed(&mut self) -> Result<Allowed, Fault> {
        match self.0 % 3 {
            2 => Ok(Allowed::Except(vec![0])),
            _ => Ok(Allowed::Any),
        }
    }

    fn forced(&mut self) -> Vec<u32> {
        if self.0 % 5 != 4 {
            return Vec::new();
        }
        self.0 += 1;
        vec![1]
    }

    fn accept(&mut self, _: u32) -> Result<(), Fault> {
        self.0 += 1;
        Ok(())
    }

    fn fork(&self) -> Option<Box<dyn Guide>> {
        Some(Box::new(self.clone()))
    }
}

/// `Thirds` with no fork.
struct Unforked(Thirds);

impl Guide for Unforked {
    fn allowed(&mut self) -> Result<Allowed, Fault> {
        self.0.allowed()
    }

    fn forced(&mut self) -> Vec<u32> {
        self.0.forced()
    }

    fn accept(&mut self, id: u32) -> Result<(), Fault> {
        self.0.accept(id)
    }
}

/// A sequence penalty from runs of one id.
fn sequence() -> Program {
    let terms = vec![Term::Sequence {
        mult: vec![2.0],
        base: vec![2.0],
        min: vec![1],
        cap: vec![8.0],
    }];
    Program {
        moves: Vec::new(),
        terms,
    }
}

fn penalties(prompt: &[u32], presence: f32) -> Option<Box<dyn Guide>> {
    let p = Penalties {
        presence,
        ..Penalties::default()
    };
    p.guide(prompt)
}
