//! Two engines as ranks against one engine alone.

use tessera_engine::comm::{Sockets, Transport};
use tessera_engine::testing::{
    collect_ids, float_weights, host_settings, loopback_links, req, row, two_place,
};
use tessera_engine::{Batch, Engine, Fair, PleConfig, PleRowFormat, PleStore};
use tessera_graph::Graph;
use tessera_lower::{Recipe, Settings, kept};
use tessera_models::decoder::{Config, stepper};
use tessera_models::mla;
use tessera_models::shared::Swiglu;
use tessera_run::Profile;
use tessera_trace::Norm;

fn opened(
    graph: fn() -> Graph,
    links: Option<[Sockets; 2]>,
    recipe: &Recipe,
    context: usize,
    moe_tp: bool,
) -> Engine {
    let settings = Settings {
        profile: Some(1),
        ..host_settings()
    };
    let g = graph();
    let stored = float_weights(&g, 3);
    let mut engine = match links {
        Some([sums, control]) => {
            let control: Box<dyn Transport> = Box::new(control);
            let cfg = (recipe, &settings);
            Engine::open_ranked(g, context, cfg, two_place(moe_tp), sums, control).unwrap()
        }
        None => Engine::open(g, context, recipe, &settings).unwrap(),
    };
    engine.load(&stored).unwrap();
    engine
}

/// Owned-row prefill scatters and gathers rows.
fn assert_owned(lead: &Engine) {
    let kernels = lead.kernels();
    for k in ["reduce_scatter", "gather_rows"] {
        assert!(kernels.contains_key(k), "missing {k}: {kernels:?}");
    }
}

/// Runs `body` on a two-rank leader and matching single engine.
fn with_ranks(
    graph: fn() -> Graph,
    recipe: &Recipe,
    context: usize,
    moe_tp: bool,
    tune: impl Fn(&mut Engine) + Send + Clone + 'static,
    body: impl FnOnce(&mut Engine, &mut Engine),
) -> Engine {
    let [[s0, s1], [c0, c1]] = loopback_links();
    let theirs = recipe.clone();
    let tune_f = tune.clone();
    let follower = std::thread::spawn(move || {
        let mut e = opened(graph, Some([s1, c1]), &theirs, context, moe_tp);
        tune_f(&mut e);
        e.follow().unwrap();
    });
    let mut lead = opened(graph, Some([s0, c0]), recipe, context, moe_tp);
    tune(&mut lead);
    let mut alone = opened(graph, None, recipe, context, false);
    body(&mut lead, &mut alone);
    lead.dismiss().unwrap();
    follower.join().unwrap();
    lead
}

fn qwen3() -> Graph {
    stepper::<Norm, Swiglu>(&Config::qwen3_small())
}

fn glm53() -> Graph {
    mla::stepper::<mla::RotatedMoe>(&mla::Config::glm53_small())
}

fn wide_glm53_cfg() -> mla::Config {
    let mut c = mla::Config::glm53_small();
    c.stack.ffn = 512;
    c
}

fn wide_glm53() -> Graph {
    mla::stepper::<mla::RotatedMoe>(&wide_glm53_cfg())
}

fn wide_glm53_ple() -> Graph {
    mla::stepper_host_embed::<mla::RotatedMoe>(&wide_glm53_cfg())
}

const MODELS: [(fn() -> Graph, bool); 3] = [(qwen3, false), (glm53, false), (wide_glm53, true)];

/// Rank 0 leads, rank 1 follows on a thread.
fn agree(graph: fn() -> Graph, moe_tp: bool) {
    let lead = with_ranks(
        graph,
        &Recipe::default(),
        16,
        moe_tp,
        |_| {},
        |lead, alone| {
            for rows in [
                vec![row(1, 5, 0), row(1, 7, 1), row(0, 9, 0)],
                vec![row(0, 4, 1), row(1, 3, 2)],
            ] {
                assert_eq!(lead.step(&rows).unwrap(), alone.step(&rows).unwrap());
                assert_eq!(lead.last(&rows).unwrap(), alone.last(&rows).unwrap());
            }
            assert!(lead.kernels().contains_key("all_reduce"));
        },
    );
    let ranks = lead.ranks().unwrap();
    let reduced = |p: &Option<Profile>| {
        p.as_ref()
            .is_some_and(|p| p.spent.contains_key("all_reduce: wait"))
    };
    assert!(ranks.profiles.len() == 2 && ranks.profiles.iter().all(reduced));
}

#[test]
fn ranks_match_one() {
    for (graph, moe_tp) in MODELS {
        agree(graph, moe_tp);
    }
}

/// Answers to a prompt, then two that continue it.
fn continued(engine: &mut Engine) -> Vec<Vec<u32>> {
    let mut batch = Batch::new(engine, Box::new(Fair));
    batch.reuse();
    batch.budget(1);
    let base: Vec<u32> = (0..20).map(|i| (i * 7 + 3) % 32).collect();
    let later = [
        [&base[..18], &[1, 2]].concat(),
        [&base[..17], &[5]].concat(),
    ];
    let mut answers = Vec::new();
    for round in [vec![base.clone()], later.to_vec()] {
        let taken: Vec<_> = round
            .into_iter()
            .map(|tokens| {
                let (tx, rx) = std::sync::mpsc::channel();
                batch.submit(req(&tokens, 3), Box::new(move |e| tx.send(e).is_ok()));
                rx
            })
            .collect();
        while batch.step().unwrap() {}
        answers.extend(
            taken
                .into_iter()
                .map(|r| collect_ids(&r.try_iter().collect::<Vec<_>>())),
        );
    }
    answers
}

#[test]
fn ranks_share_pages() {
    let recipe = Recipe {
        kept: &kept::PAGED16,
        ..Recipe::default()
    };
    let graph = || stepper::<Norm, Swiglu>(&Config::toy(2, 64));
    with_ranks(
        graph,
        &recipe,
        64,
        false,
        |_| {},
        |lead, alone| {
            assert_eq!(continued(lead), continued(alone));
        },
    );
}

/// Runs two-rank prefill, split or owned, against one rank.
fn agree_mode(graph: fn() -> Graph, moe_tp: bool, split: bool) {
    let tune = move |e: &mut Engine| {
        if split {
            e.set_split_rows(4);
        } else {
            e.set_own_rows(4);
        }
    };
    with_ranks(
        graph,
        &Recipe::default(),
        16,
        moe_tp,
        tune,
        |lead, alone| {
            let first = vec![row(0, 5, 0), row(0, 7, 1), row(0, 9, 2), row(0, 2, 3)];
            let second = vec![row(1, 3, 0), row(1, 8, 1), row(0, 4, 4), row(0, 6, 5)];
            for rows in [&first, &second] {
                assert_eq!(lead.step(rows).unwrap(), alone.step(rows).unwrap());
                assert_eq!(lead.last(rows).unwrap(), alone.last(rows).unwrap());
            }
            let kernels = lead.kernels();
            if split {
                assert!(
                    kernels.get("slice_u32").copied().unwrap_or(0) >= 2,
                    "got: {kernels:?}"
                );
                assert!(kernels.contains_key("all_reduce"), "missing all_reduce");
                return;
            }
            assert_owned(lead);
            // Odd batches and 1-row decode use all_reduce.
            let odd: Vec<_> = (1..=5).map(|i| row(0, i, i + 5)).collect();
            assert_eq!(lead.step(&odd).unwrap(), alone.step(&odd).unwrap());
            let decode = [row(0, 1, 11)];
            assert_eq!(lead.step(&decode).unwrap(), alone.step(&decode).unwrap());
            assert!(lead.kernels().contains_key("all_reduce"));
        },
    );
}

#[test]
fn split_batch_matches_one() {
    for (graph, moe_tp) in MODELS {
        agree_mode(graph, moe_tp, true);
    }
}

#[test]
fn zigzag_matches_one() {
    let raw: Vec<u8> = (0..64 * 128)
        .flat_map(|i| (((i as f32) * 0.013).sin() * 0.25).to_le_bytes())
        .collect();
    let path = tessera_testkit::stage("zigzag-ple.f32", &raw);
    let ple = PleConfig::direct(path, 0, PleRowFormat::F32, 64, 128, 16);
    for (graph, host) in [(wide_glm53 as fn() -> _, None), (wide_glm53_ple, Some(ple))] {
        let cfg = host.clone();
        let tune = move |e: &mut Engine| {
            e.set_split_rows(8);
            e.set_own_rows(4);
            if let Some(c) = &cfg {
                e.set_ple(PleStore::open(c.clone()).unwrap());
            }
        };
        with_ranks(graph, &Recipe::default(), 16, true, tune, |lead, alone| {
            if let Some(c) = &host {
                alone.set_ple(PleStore::open(c.clone()).unwrap());
            }
            // 8 rows activate zigzag across both halves and ranks.
            let first: Vec<_> = (0..8).map(|i| row(0, (i * 3 + 1) % 32, i)).collect();
            lead.fill(&first).unwrap();
            alone.fill(&first).unwrap();
            // 13 rows pad to 16 and remap every pick.
            let next: Vec<_> = (0..13).map(|i| row(1, (i * 5 + 2) % 32, i)).collect();
            assert_eq!(lead.step(&next).unwrap(), alone.step(&next).unwrap());
            let decode = [row(0, 7, 8)];
            assert_eq!(lead.last(&decode).unwrap(), alone.last(&decode).unwrap());
        });
    }
}

#[test]
fn own_rows_matches_one() {
    for (graph, moe_tp) in MODELS {
        agree_mode(graph, moe_tp, false);
    }
    let q4 = || {
        let mut c = tessera_models::qwen4_exp::Config::tiny();
        c.ple = None;
        tessera_models::qwen4_exp::stepper::<tessera_models::qwen4_exp::Moe>(&c)
    };
    let ergo = || {
        let mut c = tessera_models::ergo::Config::ergo_small();
        c.stack.ffn = 512;
        tessera_models::ergo::stepper(&c)
    };
    let ds41 = || {
        tessera_models::ds41::stepper::<tessera_models::ds41::Moe>(
            &tessera_models::ds41::Config::ds41_small(),
        )
    };
    agree_mode(q4, false, false);
    agree_mode(ergo, true, false);
    agree_mode(ds41, true, false);
}

#[test]
fn tapped_own_rows() {
    for multimodal in [false, true] {
        let mut c = mla::Config::glm53_small();
        (c.stack.taps, c.multimodal) = (vec![1, 2], multimodal);
        let g0 = tessera_graph::trim(&mla::stepper::<mla::RotatedMoe>(&c), 0).unwrap();
        let (parts, mode) = (tessera_graph::Parts::even(4), tessera_graph::MoeShard::Tp);
        let sh = tessera_graph::shard_mode(&g0, &parts, &|_, _, _, _| true, mode).unwrap();
        for g in [
            sh.graph.clone(),
            tessera_engine::split_batch(&sh.graph, 0).unwrap(),
        ] {
            tessera_graph::verify(&tessera_graph::own_rows(&g).unwrap()).unwrap();
            tessera_graph::verify(&tessera_graph::own_rows_attn(&g).unwrap()).unwrap();
        }
    }
    let graph = || {
        let mut c = mla::Config::glm53_small();
        c.stack.taps = vec![1, 2];
        mla::stepper::<mla::RotatedMoe>(&c)
    };
    with_ranks(
        graph,
        &Recipe::default(),
        16,
        true,
        |e| e.set_own_rows(4),
        |lead, alone| {
            let rows = [row(0, 5, 0), row(0, 7, 1), row(0, 9, 2), row(0, 2, 3)];
            let ((lt, lh), (at, ah)) = (
                lead.step_taps(&rows).unwrap(),
                alone.step_taps(&rows).unwrap(),
            );
            let max_diff = tessera_testkit::max_abs_diff(&lh, &ah);
            assert!(lt == at && max_diff < 1e-3, "tap max_diff={max_diff}");
            assert_owned(lead);
        },
    );
}

#[test]
fn ple_shard_and_inv() {
    use tessera_engine::testing::{pack_f32_bytes, scatter_head_shards};
    use tessera_engine::{PleConfig, PleRowFormat, PleShard, PleStore, PleTable};
    let dir = tessera_testkit::Scratch::new("ple-shard-inv");
    let (n_rows, dim) = (64usize, 32usize);
    let mut raw = vec![0u8; n_rows * (dim + 1)];
    for r in 0..n_rows {
        for d in 0..dim {
            raw[r * dim + d] = ((r * 7 + d * 3) % 120) as u8;
        }
        raw[n_rows * dim + r] = 120 + (r % 12) as u8;
    }
    let path = dir.join("e8m0.bin");
    std::fs::write(&path, &raw).unwrap();
    let shard = PleShard::new(path, 0, n_rows as u64).with_scale_offset((n_rows * dim) as u64);
    let tbl = PleTable {
        shards: vec![shard],
        format: PleRowFormat::Fp8E8m0Group32,
        multipliers: vec![101, 211, 307],
        offsets: vec![0, 16, 32, 48],
        vocab_sizes: vec![16; 4],
        token_map: None,
        row_dim: Some(dim),
        cache_rows: Some(32),
        trellis: None,
    };
    let cfg = PleConfig::single(tbl, 0, dim, 32);
    let rows: Vec<_> = (0..8).map(|p| row(0, 10 + p * 3, p)).collect();
    let want = PleStore::open(cfg.clone()).unwrap().fill(&rows, 8).unwrap();
    let mut stores: Vec<_> = (0..4)
        .map(|rk| {
            let mut s = PleStore::open(cfg.clone()).unwrap();
            s.set_rank_shard(rk, 4);
            assert!(s.can_head_shard(4));
            s
        })
        .collect();
    let parts: Vec<_> = stores
        .iter_mut()
        .enumerate()
        .map(|(rk, s)| pack_f32_bytes(&s.fill_head_shard(&rows, 8, rk, 4).unwrap()))
        .collect();
    let (meta, edim) = stores[0].shard_layout();
    let got = scatter_head_shards(meta, &parts, 8, edim, 4).unwrap();
    let wf = want.floats().unwrap();
    assert_eq!(got.floats().unwrap(), wf);
    let (perm, inv, w) = (
        [0, 1, 6, 7, 2, 3, 4, 5],
        [0, 1, 4, 5, 6, 7, 2, 3],
        wf.len() / 8,
    );
    for (rk, &(lo, hi)) in [(0, 4), (4, 8)].iter().enumerate() {
        let mut s = PleStore::open(cfg.clone()).unwrap();
        s.set_rank_shard(rk, 2);
        let t = s
            .fill_owned_inv(&rows, 8, Some((lo, hi)), Some(&inv))
            .unwrap();
        let gf = t.floats().unwrap();
        for dst in lo..hi {
            assert_eq!(
                &gf[(dst - lo) * w..(dst - lo + 1) * w],
                &wf[perm[dst] * w..(perm[dst] + 1) * w]
            );
        }
    }
}

#[test]
fn edited_launch_tp() {
    use tessera_engine::{Allowed, Edit, Steps};
    fn open(links: Option<[Sockets; 2]>) -> Engine {
        let mut c = Config::toy(2, 16);
        c.stack.steps = Steps::Masked;
        let g = stepper::<Norm, Swiglu>(&c);
        let (stored, r, s, p) = (
            float_weights(&g, 19),
            Recipe::default(),
            host_settings(),
            two_place(false),
        );
        let mut e = match links {
            Some([sm, ct]) => Engine::open_ranked(g, 16, (&r, &s), p, sm, Box::new(ct)),
            None => Engine::open(g, 16, &r, &s),
        }
        .unwrap();
        e.load(&stored).unwrap();
        e
    }
    let (rows, allow) = ([row(0, 3, 0), row(0, 7, 1)], [Allowed::Any]);
    let edit = [Edit {
        id: 5,
        add: 100.0,
        rep: 1.0,
    }];
    let edits: [&[Edit]; 1] = [&edit];
    let want = open(None).last_edited(&rows, &allow, &edits).unwrap();
    let [[s0, s1], [c0, c1]] = loopback_links();
    let peer = std::thread::spawn(move || open(Some([s1, c1])).follow().unwrap());
    let mut lead = open(Some([s0, c0]));
    assert_eq!(lead.last_edited(&rows, &allow, &edits).unwrap(), want);
    lead.dismiss().unwrap();
    peer.join().unwrap();
}

#[test]
fn ready_waits_for_ranks() {
    use std::sync::{Arc, atomic::AtomicBool, atomic::Ordering};
    let open = |links: [Sockets; 2]| {
        let g = stepper::<Norm, Swiglu>(&Config::toy(2, 16));
        let (stored, r, s, p) = (
            float_weights(&g, 3),
            Recipe::default(),
            host_settings(),
            two_place(false),
        );
        let [sm, ct] = links;
        let mut e = Engine::open_ranked(g, 16, (&r, &s), p, sm, Box::new(ct)).unwrap();
        e.load(&stored).unwrap();
        e
    };
    let [[sums, others], [control, told]] = loopback_links();
    let done = Arc::new(AtomicBool::new(false));
    let theirs = Arc::clone(&done);
    let follower = std::thread::spawn(move || {
        let mut eng = open([others, told]);
        std::thread::sleep(std::time::Duration::from_millis(80));
        theirs.store(true, Ordering::Release);
        eng.ready().unwrap();
        eng.follow().unwrap();
    });
    let mut lead = open([sums, control]);
    lead.ready().unwrap();
    assert!(done.load(Ordering::Acquire));
    lead.dismiss().unwrap();
    follower.join().unwrap();
    let [[s2, _], [c2, t2]] = loopback_links();
    drop(t2);
    assert!(open([s2, c2]).ready().is_err());
}

struct CapTransport<T>(T, usize);
impl<T: Transport> Transport for CapTransport<T> {
    fn rank(&self) -> u32 {
        self.0.rank()
    }
    fn ranks(&self) -> u32 {
        self.0.ranks()
    }
    fn exchange(&mut self, part: &[u8]) -> Result<Vec<Vec<u8>>, tessera_engine::comm::Error> {
        if part.len() > self.1 {
            return Err(tessera_engine::comm::Error::Fit("cap".into()));
        }
        self.0.exchange(part)
    }
}

struct MemGroup {
    slots: std::sync::Mutex<Vec<Vec<u8>>>,
    bar: std::sync::Barrier,
}

struct MemLink {
    rank: u32,
    ranks: u32,
    group: std::sync::Arc<MemGroup>,
}

impl MemLink {
    fn group(ranks: usize) -> Vec<Self> {
        let group = std::sync::Arc::new(MemGroup {
            slots: std::sync::Mutex::new(vec![Vec::new(); ranks]),
            bar: std::sync::Barrier::new(ranks),
        });
        (0..ranks)
            .map(|r| Self {
                rank: r as u32,
                ranks: ranks as u32,
                group: std::sync::Arc::clone(&group),
            })
            .collect()
    }
}

impl Transport for MemLink {
    fn rank(&self) -> u32 {
        self.rank
    }
    fn ranks(&self) -> u32 {
        self.ranks
    }
    fn exchange(&mut self, part: &[u8]) -> Result<Vec<Vec<u8>>, tessera_engine::comm::Error> {
        self.group.slots.lock().unwrap()[self.rank as usize] = part.to_vec();
        self.group.bar.wait();
        let out = self.group.slots.lock().unwrap().clone();
        self.group.bar.wait();
        Ok(out)
    }
}

#[test]
fn tp_ctrl_abort() {
    use tessera_engine::comm::Error as CommError;
    use tessera_engine::{Parts, Place, VisualPrompt};
    use tessera_engine_hooks::{Error as HookError, Hooks};
    use tessera_lower::{Cluster, ZoneKind};
    use tessera_run::Error as RunError;
    // TP=3 follower Fit aborts rank 0 and rank 2.
    let mut c3 = Config::toy(1, 16);
    c3.stack.layers = 1;
    (c3.stack.vocab, c3.stack.hidden, c3.stack.heads) = (36, 18, 3);
    (c3.stack.head_dim, c3.stack.ffn, c3.kv_heads) = (6, 18, 3);
    let g3 = stepper::<Norm, Swiglu>(&c3);
    let (mut sums3, mut ctl3) = (MemLink::group(3).into_iter(), MemLink::group(3).into_iter());
    let mut handles = Vec::new();
    for rank in 0..3u32 {
        let (g, s, c) = (g3.clone(), sums3.next().unwrap(), ctl3.next().unwrap());
        handles.push(std::thread::spawn(move || {
            let p = Place::new(Cluster::mesh(3, ZoneKind::Gpu), Parts::even(3));
            let (r, st) = (Recipe::default(), host_settings());
            let ctl: Box<dyn Transport> = if rank == 1 {
                Box::new(CapTransport(c, 64))
            } else {
                Box::new(c)
            };
            let mut e = Engine::open_ranked(g.clone(), 16, (&r, &st), p, Box::new(s), ctl).unwrap();
            e.load(&float_weights(&g, 211)).unwrap();
            match rank {
                0 => matches!(e.told(&[1, 2, 3, 4]), Err(HookError::Wire)),
                1 => matches!(
                    e.told(&[1u8; 80]),
                    Err(HookError::Run(RunError::Comm(CommError::Fit(_))))
                ),
                _ => matches!(e.told(&[]), Err(HookError::Wire)),
            }
        }));
    }
    for h in handles {
        assert!(h.join().unwrap());
    }
    // Oversized visual or owned-sync vote poisons control on both ranks.
    let mut mc = mla::Config::glm53_small();
    (mc.stack.ffn, mc.stack.max_context) = (256, 64);
    let g2 = mla::stepper::<mla::RotatedMoe>(&mc);
    let (r, st) = (Recipe::default(), host_settings());
    let open2 = |g: &Graph, r: &Recipe, st: &Settings, s, c: Box<dyn Transport>| {
        let mut te =
            Engine::open_ranked(g.clone(), 64, (r, st), two_place(false), Box::new(s), c).unwrap();
        te.load(&float_weights(g, 213)).unwrap();
        te
    };
    for (lcap, fcap) in [(64usize, 64usize), (16, 16), (16, 64)] {
        let [[s0, s1], [c0, c1]] = loopback_links();
        let (g2_f, r_f, st_f) = (g2.clone(), r.clone(), st.clone());
        let f = std::thread::spawn(move || {
            let mut te = open2(&g2_f, &r_f, &st_f, s1, Box::new(CapTransport(c1, fcap)));
            let r0 = te.told(&[]);
            let ok = if fcap == 16 {
                matches!(r0, Err(HookError::Run(RunError::Comm(CommError::Fit(_)))))
            } else {
                matches!(r0, Err(HookError::Wire))
            };
            ok && matches!(te.sync_min(4), Err(HookError::Wire))
                && matches!(te.ready(), Err(HookError::Wire))
        });
        let mut lead = open2(&g2, &r, &st, s0, Box::new(CapTransport(c0, lcap)));
        lead.set_slot_visual(
            0,
            Some(VisualPrompt {
                embeddings: vec![1.0; 64],
                hidden: 16,
                spans: Vec::new(),
            }),
        );
        assert!(f.join().unwrap());
        assert!(matches!(lead.told(&[1, 2, 3, 4]), Err(HookError::Wire)));
        assert!(matches!(lead.sync(false, 0), Err(HookError::Wire)));
        assert!(matches!(lead.sync_min(4), Err(HookError::Wire)));
        assert!(matches!(lead.ready(), Err(HookError::Wire)));
    }
    // Short picks slice returns Rows.
    let mut one = tessera_engine::testing::open_target(
        &g2,
        &tessera_testkit::weights(&g2, &mut tessera_testkit::Noise(215)),
        16,
        &st,
    );
    let r3 = [row(0, 1, 0), row(0, 2, 1), row(0, 3, 2)];
    let p2 = [
        tessera_engine_hooks::Pick::Top,
        tessera_engine_hooks::Pick::Host,
    ];
    assert!(matches!(
        one.step_verify_rows(&r3, &p2),
        Err(HookError::Rows)
    ));
}

fn finish_rank(mut lead: Engine, peer: std::thread::JoinHandle<()>) {
    lead.dismiss().unwrap();
    peer.join().unwrap();
}

#[test]
fn stage_owned_budget() {
    use tessera_engine::{Memory, sizer};
    let mut cfg = mla::Config::glm53_small();
    cfg.stack.layers = 2;
    cfg.stack.max_context = 4096;
    let g = mla::stepper::<mla::RotatedMoe>(&cfg);
    let mut r = Recipe::default();
    r.shape.set("ranks:own_rows", 4).unwrap();
    r.shape.set("batch:rows", 4).unwrap();
    let mem_cfg = |memory| Settings {
        memory,
        ..host_settings()
    };
    let open = |context, memory| {
        let guard = sizer::sizing();
        let [[s0, s1], [c0, c1]] = loopback_links();
        let s_cfg = mem_cfg(memory);
        let rs = (&r, &s_cfg);
        let mk = |s, c| {
            Engine::open_ranked(g.clone(), context, rs, two_place(false), s, Box::new(c)).unwrap()
        };
        let (_e0, _e1) = (mk(s0, c0), mk(s1, c1));
        let s = guard.sized();
        (
            s.weights / 2,
            s.weights / 2 + s.kept / 2 + s.scratch / 2 + s.largest,
        )
    };
    let (staged, need_16) = open(16, Memory::Off);
    let (skipped, _) = open(16, Memory::Bytes(1));
    assert!(staged > skipped);
    let (mut lo, mut hi) = (0u64, need_16 + 64 * 1024 * 1024);
    assert_eq!(open(16, Memory::Bytes(hi)).0, staged);
    while hi - lo > 32 * 1024 {
        let mid = lo + (hi - lo) / 2;
        if open(16, Memory::Bytes(mid)).0 == staged {
            hi = mid;
        } else {
            lo = mid;
        }
    }
    assert_eq!(open(16, Memory::Bytes(hi)).0, staged);
    assert_eq!(open(4096, Memory::Bytes(hi)).0, skipped);
    let tight = lo;
    assert_eq!(open(16, Memory::Bytes(tight)).0, skipped);
    let [[s0, s1], [c0, c1]] = loopback_links();
    let (stored, g1, r1) = (float_weights(&g, 5), g.clone(), r.clone());
    let peer = std::thread::spawn(move || {
        let cfg = mem_cfg(Memory::Bytes(tight));
        let (w1, p) = (float_weights(&g1, 5), two_place(false));
        let mut e1 = Engine::open_ranked(g1, 16, (&r1, &cfg), p, s1, Box::new(c1)).unwrap();
        e1.ready().unwrap();
        e1.load(&w1).unwrap();
        e1.follow().unwrap();
    });
    let cfg0 = mem_cfg(Memory::Off);
    let mut e0 =
        Engine::open_ranked(g, 16, (&r, &cfg0), two_place(false), s0, Box::new(c0)).unwrap();
    e0.ready().unwrap();
    e0.load(&stored).unwrap();
    let rows: Vec<_> = (0..4u32).map(|p| row(0, p + 1, p)).collect();
    assert!(!e0.last_logits(&rows).unwrap().0.is_empty());
    finish_rank(e0, peer);
}

#[test]
fn bounded_taps_err() {
    use tessera_engine::{BoundedKvConfig, BoundedKvMode, Error};
    use tessera_run::Error as RunError;
    fn open(links: Option<[Sockets; 2]>) -> Engine {
        let mut c = Config::qwen3_small();
        (c.stack.vocab, c.stack.max_seqs, c.stack.max_context) = (64, 1, 512);
        (c.stack.layers, c.stack.heads, c.kv_heads, c.stack.taps) = (2, 4, 2, vec![1]);
        let g = stepper::<Norm, Swiglu>(&c);
        let stored = float_weights(&g, 11);
        let bcfg = BoundedKvConfig {
            mode: BoundedKvMode::Merge,
            sinks: 64,
            pinned: 0,
            merged: 64,
            window: 64,
            slack: 64,
            ..BoundedKvConfig::default()
        };
        let (r, s, p) = (Recipe::default(), host_settings(), two_place(false));
        let mut e = match links {
            Some([sm, ct]) => {
                Engine::open_ranked_bounded(g, 512, (&r, &s), p, sm, Box::new(ct), bcfg)
            }
            None => Engine::open_bounded(g, 512, &r, &s, bcfg),
        }
        .unwrap();
        e.load(&stored).unwrap();
        e
    }
    let rows: Vec<_> = (0..300)
        .map(|i| row(0, ((i * 5 + 1) % 30 + 1) as u32, i as u32))
        .collect();
    let mut alone = open(None);
    assert!(matches!(alone.verify(&rows), Err(Error::Rows)));
    let [[s0, s1], [c0, c1]] = loopback_links();
    let peer = std::thread::spawn(move || open(Some([s1, c1])).follow().unwrap());
    let mut lead = open(Some([s0, c0]));
    let ((lt, lh), (at, ah)) = (
        lead.step_taps(&rows).unwrap(),
        alone.step_taps(&rows).unwrap(),
    );
    assert!(lt == at && tessera_testkit::max_abs_diff(&lh, &ah) < 1e-3);
    assert!(lead.bounded_stats(0).unwrap().compactions >= 1);
    finish_rank(lead, peer);
    let dir = tessera_testkit::scratch(&format!("tessera_bp_{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(dir.join("slot_0.pool")).unwrap();
    let ([[s0, s1], [c0, c1]], d1) = (loopback_links(), dir.clone());
    let peer = std::thread::spawn(move || {
        let mut e = open(Some([s1, c1]));
        e.set_bounded_pool_dir(d1).unwrap();
        e.follow()
    });
    let mut lead = open(Some([s0, c0]));
    assert!(matches!(
        lead.step_taps(&rows),
        Err(Error::Run(RunError::RankOrder))
    ));
    assert!(matches!(peer.join().unwrap(), Err(Error::Rows)));
    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn ready_rejects_guard_mismatch() {
    use tessera_engine::ds41::{Config, Moe, NonBosGuard, stepper};
    use tessera_graph::{MoeShard, Parts, shard_with};

    let base = Config::ds41_small();
    let mut g_e0 = base.clone();
    g_e0.non_bos_guard = Some(NonBosGuard {
        bos_token: 0,
        layers: vec![(1, vec![0])],
    });
    let mut g_e7 = base.clone();
    g_e7.non_bos_guard = Some(NonBosGuard {
        bos_token: 0,
        layers: vec![(1, vec![7])],
    });
    let parts = Parts::even(2);
    let any = |_: u32, _: &[usize], _: usize, _: usize| true;
    for (c0_cfg, c1_cfg) in [(&base, &g_e0), (&g_e0, &g_e7)] {
        let g0 = shard_with(
            &stepper::<Moe>(c0_cfg),
            &parts,
            &any,
            MoeShard::Tp,
            200_000_000,
        )
        .unwrap()
        .graph;
        let g1 = shard_with(
            &stepper::<Moe>(c1_cfg),
            &parts,
            &any,
            MoeShard::Tp,
            200_000_000,
        )
        .unwrap()
        .graph;
        let [[s0, s1], [c0, c1]] = loopback_links();
        let r = Recipe::default();
        let cfg = host_settings();
        let (r1, cfg1) = (r.clone(), cfg.clone());
        let peer = std::thread::spawn(move || {
            let mut e1 =
                Engine::open_ranked(g1, 16, (&r1, &cfg1), two_place(false), s1, Box::new(c1))
                    .unwrap();
            e1.ready().unwrap_err().to_string()
        });
        let mut e0 =
            Engine::open_ranked(g0, 16, (&r, &cfg), two_place(false), s0, Box::new(c0)).unwrap();
        let err0 = e0.ready().unwrap_err().to_string();
        let err1 = peer.join().unwrap();
        assert!(
            err0.contains("router guard configuration differs"),
            "{err0}"
        );
        assert!(
            err1.contains("router guard configuration differs"),
            "{err1}"
        );
    }
}
