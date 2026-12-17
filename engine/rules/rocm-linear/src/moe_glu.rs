//! Rotated PMCGX picked trellis gate, up and SwiGLU fusion.

use crate::moe::{
    GROUPED_BM, MAX_GROUP_EXPERTS, MOE_LOCAL, RocmPickPrep, RocmPickedPrefill, decode_smem,
    group_draft, max_pick_subtiles, max_pick_tiles, meta_len, parse_rocm_moe, pick_ks, prefill_bm,
    split_load, tile_shape, tile_smem,
};
use crate::{plan_target, reduce_accepts, rocm_source};
use tessera_graph::{Order, Stage};
use tessera_linear::io::{BLOCK, THREADS, rocm_needs};
use tessera_lower::form::Load as Stored;
use tessera_lower::sites::Coded;
use tessera_lower::{Arg, Draft, Kernel, Launch, Load, Read, Shape, Step, T, Term, Tree};

const ROCM_GLU: &str = include_str!("moe_glu.cu");

tessera_device::device_module!(pub(crate) rocm_glu_source = Rocm("rocm_glu.kernel", ROCM_GLU, MOE_LOCAL));

tessera_kernel_registry::knob_table! {
    kernel "rocm_picked_glu";
    group_min_rows = 16, knob 1..=256;
    waves_per_eu, knob 1..=16, unset;
    reduce_waves_per_eu, knob 1..=16, unset;
}

fn glu_name(bm: usize, ks: usize) -> &'static str {
    match (bm, ks > 1) {
        (0, false) => "rocm_picked_glu_t",
        (0, true) => "rocm_picked_glu_sk_t",
        (GROUPED_BM, false) => "rocm_picked_glu_grp_t",
        (GROUPED_BM, true) => "rocm_picked_glu_grp_sk_t",
        _ => "rocm_picked_glu_pf_t",
    }
}

fn glu_entry(bm: usize, book: u32, k2: u32) -> &'static str {
    match (book, k2, bm) {
        (1, _, 0) => "rocm_pick_glu_mul1t",
        (1, _, GROUPED_BM) => "rocm_pick_glu_grpm1",
        (1, _, 16) => "rocm_glu_pf16_mul1",
        (1, _, _) => "rocm_glu_pf32_mul1",
        (3, 9, 0) => "rocm_pick_glu_p16k9",
        (3, 9, GROUPED_BM) => "rocm_pick_glu_gk9",
        (3, 9, 16) => "rocm_glu_pf16_p16k9",
        (3, 9, _) => "rocm_glu_pf32_p16k9",
        (3, _, 0) => "rocm_pick_glu_p16t",
        (3, _, GROUPED_BM) => "rocm_pick_glu_grpp16",
        (3, _, 16) => "rocm_glu_pf16_p16",
        (3, _, _) => "rocm_glu_pf32_p16",
        (_, _, 0) => "rocm_pick_glu_pmcgxt",
        (_, _, GROUPED_BM) => "rocm_pick_glu_grpt",
        (_, _, 16) => "rocm_pick_glu_pf16_pmcgx",
        _ => "rocm_pick_glu_pf32_pmcgx",
    }
}

fn glu_smem(bm: usize, k2: u32) -> usize {
    if bm == 0 {
        decode_smem(k2)
    } else {
        tile_smem(bm, k2, false)
    }
}

/// Gate with SiLU, up, and their product per expert.
#[derive(Clone, Copy, Debug, Kernel)]
#[launch(
    name = self.gate.form.suffixed(glu_name(self.bm, self.ks)),
    sizes = [self.gate.rows, self.gate.n, self.gate.k],
    work = 2 * self.gate.rows * self.gate.n * self.gate.k,
    accepts = glu_accepts,
    emits = self.gate.emits(form),
    needs = rocm_needs(glu_smem(self.bm, self.gbits), THREADS, self.bm > GROUPED_BM),
    order = Order::PerConfig,
    source = rocm_source(
        rocm_glu_source(),
        "ROCM_GLU_WAVES",
        self.min_blocks,
        glu_entry(self.bm, self.book, self.gbits),
    ),
    launches = glu_launches,
    load = glu_load,
    load_key = tessera_lower::load_key((
        self.gate.rows,
        self.gate.n,
        self.gate.k,
        self.gate.count,
        self.gate.repeat,
        (self.gate.post, self.up.post),
        (self.gate.form.name(), self.up.form.name()),
        (self.bm, self.ks, self.book, self.has_signs),
    )),
    unproven,
)]
struct RocmPickGlu {
    gate: Coded,
    up: Coded,
    gbits: u32,
    ubits: u32,
    book: u32,
    bm: usize,
    ks: usize,
    has_signs: bool,
    min_blocks: Option<usize>,
}

fn glu_accepts(k: &RocmPickGlu, input: usize, form: &dyn Stored) -> bool {
    let want = match input {
        1 => k.gate.form.name(),
        2 => k.up.form.name(),
        3 if k.bm == 0 => "u32",
        _ => "f32",
    };
    form.name() == want
}

fn glu_load(k: &RocmPickGlu, _: usize) -> Option<Load> {
    let s = k.gate;
    let (w_elems, x_bytes) = if k.bm == 0 {
        (s.rows * s.n * s.k, 4 * (s.rows / s.repeat) * s.k)
    } else if k.bm == GROUPED_BM {
        let spread = s.rows * s.count / (s.count + s.rows / 2).max(1);
        let active = spread.max(s.rows.div_ceil(GROUPED_BM));
        (active * s.n * s.k, 4 * (s.rows / s.repeat) * s.k)
    } else {
        let passes = s.rows.div_ceil(s.count.max(1)).div_ceil(k.bm);
        (s.count * passes * s.n * s.k, 4 * s.rows * s.k)
    };
    let w_bytes = s.form.bytes(w_elems) + k.up.form.bytes(w_elems);
    let (tiles, meta) = if k.bm == 0 {
        (s.rows, s.rows)
    } else {
        let meta = meta_len(s.rows, s.count, k.bm);
        (max_pick_tiles(s.rows, s.count, k.bm), meta)
    };
    let load = Load {
        threads: (s.n / BLOCK) * tiles * THREADS,
        group: THREADS,
        reads: vec![w_bytes as f64, x_bytes as f64, (4 * meta) as f64],
        written: (8 * s.rows * s.n) as f64,
        flight: 1024.0,
        group_bytes: glu_smem(k.bm, k.gbits) as f64,
        ..Load::default()
    };
    let mut load = split_load(load, &s, k.ks);
    load.trips *= 2.0;
    load.trip.fresh = 1.0;
    Some(load)
}

fn glu_launches(k: &RocmPickGlu, step: &Step) -> Vec<Launch> {
    let (g, u) = (k.gate, k.up);
    let mut args = if k.bm > GROUPED_BM {
        let pre_len = max_pick_subtiles(g.rows, g.count) * 8 * g.k;
        vec![
            step.read(0),
            Arg::at(step.reads[0], pre_len),
            step.read(1),
            step.read(2),
            step.read(3),
            g.sv_arg(step, 4),
            u.sv_arg(step, 5),
        ]
    } else {
        vec![
            step.read(0),
            step.read(1),
            step.read(2),
            step.read(3),
            g.su_arg(step, 4),
            g.sv_arg(step, 5),
            u.su_arg(step, 6),
            u.sv_arg(step, 7),
        ]
    };
    args.extend([
        step.out(),
        Arg::count(g.rows),
        Arg::count(g.n),
        Arg::count(g.k),
    ]);
    args.push(Arg::count(g.count));
    if k.bm <= GROUPED_BM {
        args.extend([Arg::count(g.repeat), Arg::count(g.first)]);
    }
    args.extend([Arg::value(&k.gbits), Arg::value(&k.ubits)]);
    args.extend([Arg::value(&g.post), Arg::value(&g.cap)]);
    args.extend([Arg::value(&u.post), Arg::value(&u.cap)]);
    if k.bm <= GROUPED_BM {
        args.push(Arg::count(k.ks));
    }
    if k.bm == 0 {
        let (part, cnt) = if k.ks > 1 {
            (step.out_at(1), step.out_at(2))
        } else {
            (step.out(), step.out())
        };
        args.extend([part, cnt]);
    }
    if k.bm <= GROUPED_BM {
        args.extend([
            step.read(if k.has_signs { 8 } else { 0 }),
            Arg::count(usize::from(k.has_signs)),
        ]);
    }
    let down = if k.bm == 0 {
        g.rows
    } else {
        max_pick_tiles(g.rows, g.count, k.bm)
    };
    vec![Launch {
        args,
        shape: tile_shape(&g, down, k.ks),
    }]
}

/// Sums split-K gate and up partials and applies SwiGLU.
#[derive(Clone, Copy, Debug, Kernel)]
#[launch(
    name = "rocm_picked_glu_reduce",
    sizes = [self.gate.rows, self.gate.n, self.ks],
    work = 2 * self.ks * self.gate.rows * self.gate.n,
    accepts = reduce_accepts,
    emits = self.gate.emits(form),
    needs = rocm_needs(0, 32, false),
    order = Order::PerConfig,
    source = rocm_source(
        rocm_glu_source(),
        "ROCM_GLU_RED_WAVES",
        self.min_blocks,
        "rocm_pick_glu_reduce",
    ),
    launches = glu_red_launches,
    load = glu_red_load,
    unproven,
)]
struct RocmPickGluReduce {
    gate: Coded,
    up: Coded,
    ks: usize,
    min_blocks: Option<usize>,
}

fn glu_red_load(r: &RocmPickGluReduce, _: usize) -> Option<Load> {
    let s = r.gate;
    let out = s.rows * s.n;
    Some(Load {
        threads: (s.n / BLOCK) * s.rows * 32,
        group: 32,
        trips: r.ks as f64,
        reads: vec![(8 * r.ks * out) as f64, (4 * s.rows) as f64],
        written: (4 * out) as f64,
        flight: 256.0,
        ..Load::default()
    })
}

fn glu_red_launches(r: &RocmPickGluReduce, step: &Step) -> Vec<Launch> {
    let (g, u) = (r.gate, r.up);
    let mut args = vec![
        step.read(0),
        step.read(1),
        g.sv_arg(step, 2),
        u.sv_arg(step, 3),
    ];
    args.extend([step.out(), Arg::count(g.rows), Arg::count(g.n)]);
    args.extend([Arg::count(g.count), Arg::count(g.first), Arg::count(r.ks)]);
    args.extend([Arg::value(&g.post), Arg::value(&g.cap)]);
    args.extend([Arg::value(&u.post), Arg::value(&u.cap)]);
    let shape = Shape::Grid {
        across: g.n / BLOCK,
        down: g.rows,
        threads: 32,
    };
    vec![Launch { args, shape }]
}

/// The up site of `gate` with shared inputs and routing.
fn up_site(
    tree: &Tree,
    gate: &Coded,
    greads: &[T],
    gbits: u32,
    gbook: u32,
) -> Option<(Coded, Vec<T>, u32)> {
    let other = *greads.get(5)?;
    if tree.root(other) {
        return None;
    }
    let (up, ureads) = Coded::find_capped(tree, other, BLOCK)?;
    if !up.turned || up.any_bf16() || !matches!(up.post, 0 | 3 | 6) {
        return None;
    }
    let (ubits, ubook) = parse_rocm_moe(up.form.name())?;
    let same = ubook == gbook
        && (gbits == 9) == (ubits == 9)
        && greads[0] == ureads[0]
        && greads[2] == ureads[2]
        && (gate.rows, gate.n, gate.k) == (up.rows, up.n, up.k)
        && (gate.count, gate.repeat, gate.first) == (up.count, up.repeat, up.first);
    same.then_some((up, ureads, ubits))
}

/// Matches an unshared `x * signs_in` input scaling node.
fn match_signs_in(tree: &Tree, x_t: T, hidden: usize) -> Option<(T, T)> {
    if tree.root(x_t) {
        return None;
    }
    let node = tree.node(x_t);
    if node.term != Term::Stage(Stage::Mul) || node.form.name() != "f32" {
        return None;
    }
    let &[a, b] = node.args.as_slice() else {
        return None;
    };
    for (src, vec) in [(a, b), (b, a)] {
        let vn = tree.node(vec);
        let sn = tree.node(src);
        if tree.leaf(vec)
            && vn.shape == [hidden]
            && vn.form.name() == "f32"
            && sn.form.name() == "f32"
            && tree.elements(src) == tree.elements(x_t)
        {
            return Some((src, vec));
        }
    }
    None
}

/// Fuses rotated gate, SwiGLU and up matmuls.
pub(crate) fn propose_glu(
    tree: &Tree,
    gate: &Coded,
    greads: &[T],
    gbits: u32,
    gbook: u32,
) -> Option<Vec<Draft>> {
    if !gate.turned || !matches!(gbook, 1..=3) || !matches!(gate.post, 2 | 4 | 7) {
        return None;
    }
    let (up, ureads, ubits) = up_site(tree, gate, greads, gbits, gbook)?;
    let target = plan_target(tree, gate.rows);
    let tune = Tune::at(&tree.knobs, target);
    let min_blocks = tune.waves_per_eu();
    let red_blk = tune.reduce_waves_per_eu();
    let prep_blk = crate::moe::Tune::at(&tree.knobs, target).prep_waves_per_eu();
    let node = |i: &[T], at: usize| Read::Node(i[at]);
    let glu = |bm, ks, has_signs| RocmPickGlu {
        gate: *gate,
        up,
        gbits,
        ubits,
        book: gbook,
        bm,
        ks,
        has_signs,
        min_blocks,
    };
    let len = gate.rows * gate.n;
    if let Some(bm) = prefill_bm(gate) {
        let moe_tune = crate::moe::Tune::at(&tree.knobs, target);
        let a8 = bm > 32 && crate::moe::use_pf_a8(tree, &moe_tune, gate, gbook);
        let pre_len = crate::moe::pre_len(gate.rows, gate.count, gate.k, a8);
        let pair = RocmPickPrep {
            rows: gate.rows,
            k: gate.k,
            count: gate.count,
            repeat: gate.repeat,
            su_first: gate.su_first,
            su2_first: Some(up.su_first),
            bm,
            turned: true,
            min_blocks: prep_blk,
            a8,
        };
        let prep_reads = [
            node(greads, 0),
            Read::Draft(0),
            node(greads, 3),
            node(&ureads, 3),
        ];
        let prep_draft = Draft::new(pair, prep_reads, 2 * pre_len);
        if bm > 32 {
            let moe_blk = crate::moe::pf_waves(&moe_tune, a8);
            let up_pf = RocmPickedPrefill {
                site: up,
                bits: ubits,
                book: gbook,
                bm,
                min_blocks: moe_blk,
                pre_off: pre_len,
                mix_k: 0,
                a8,
            };
            let gate_pf = RocmPickedPrefill {
                site: *gate,
                bits: gbits,
                book: gbook,
                bm,
                min_blocks: moe_blk,
                pre_off: 0,
                mix_k: 0,
                a8,
            };
            let up_reads = [
                Read::Draft(1),
                node(&ureads, 1),
                Read::Draft(0),
                node(&ureads, 4),
            ];
            let gate_reads = [
                Read::Draft(1),
                node(greads, 1),
                Read::Draft(0),
                node(greads, 4),
                Read::Draft(2),
            ];
            return Some(vec![
                group_draft(gate, greads[2], bm),
                prep_draft,
                Draft::new(up_pf, up_reads, len),
                Draft::new(gate_pf, gate_reads, len),
            ]);
        }
        let reads = [
            Read::Draft(1),
            node(greads, 1),
            node(&ureads, 1),
            Read::Draft(0),
            node(greads, 4),
            node(&ureads, 4),
        ];
        return Some(vec![
            group_draft(gate, greads[2], bm),
            prep_draft,
            Draft::new(glu(bm, 1, false), reads, len),
        ]);
    }
    let grouped = gate.count <= MAX_GROUP_EXPERTS && gate.rows >= tune.group_min_rows();
    let bm = if grouped { GROUPED_BM } else { 0 };
    let ks = pick_ks(&tree.knobs, target, gate);
    let ids = if grouped {
        Read::Draft(0)
    } else {
        node(greads, 2)
    };
    let signs = match_signs_in(tree, greads[0], gate.k);
    let x_read = Read::Node(signs.map_or(greads[0], |(src, _)| src));
    let mut reads = vec![
        x_read,
        node(greads, 1),
        node(&ureads, 1),
        ids,
        node(greads, 3),
        node(greads, 4),
        node(&ureads, 3),
        node(&ureads, 4),
    ];
    if let Some((_, sg)) = signs {
        reads.push(Read::Node(sg));
    }
    let mut drafts = Vec::new();
    if grouped {
        drafts.push(group_draft(gate, greads[2], GROUPED_BM));
    }
    let fused_sk = !grouped && ks > 1;
    let part = drafts.len();
    let mut main = Draft::new(
        glu(bm, ks, signs.is_some()),
        reads,
        if grouped && ks > 1 { 2 * ks } else { 1 } * len,
    );
    if fused_sk {
        main = main
            .scratch(2 * ks * len)
            .counters(gate.rows * (gate.n / BLOCK));
    }
    drafts.push(main);
    if grouped && ks > 1 {
        let reduce = RocmPickGluReduce {
            gate: *gate,
            up,
            ks,
            min_blocks: red_blk,
        };
        let reads = [
            Read::Draft(part),
            node(greads, 2),
            node(greads, 4),
            node(&ureads, 4),
        ];
        drafts.push(Draft::new(reduce, reads, len));
    }
    Some(drafts)
}
