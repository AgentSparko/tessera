//! The fused MoE router and small-width top-k site and kernel.

use tessera_graph::{Op, Order, Select, Stage};
use tessera_lower::form::{BF16_FORM, F32_FORM, Load as Stored};
use tessera_lower::module::{LANES, Ported};
use tessera_lower::{
    Arg, Compute, Draft, GUESS, Kernel, Launch, Load, Shape, Step, T, Term, Tree, load_key, sites,
};

/// The standalone top-k declines wider rows.
const TOPK_MAX_WIDTH: usize = 2048;

tessera_lower::knob_table! {
    kernel "route" as PlanTune;
    wide4_min_rows = 0, knob 0..=4096;
    wide4_min_rows = 384, chip "sm_121";
}

tessera_lower::kernel_base! {
    kernel "route";
    abstract {
        // Kernel names for the router and the top-k.
        names: [&'static str; 2],
        // Entries: wave F32/BF16, wave512, wide F32/BF16.
        entries: [&'static str; 5],
    }
    default {
        standalone: bool = true;
        wide_block: bool = true;
    }
    concrete {
        // One lane writes each picked entry.
        max_k: ROUTE_MAX_K = 32;
        // A thread holds two registers for each slot.
        slots: ROUTE_PER_LANE = 8, knob 1..=127;
        // A group holds at most 1024 threads.
        warps: ROUTE_WIDE_WARPS = 8, knob 1..=32;
        // Warps per CTA for the 512-wide wave kernel.
        wave512_warps: ROUTE_WAVE512_WARPS = 4, knob 1..=8;
    }
}

/// The match, launch shape and shared memory read each value.
const fn required(_: &Port) -> &'static [&'static str] {
    &["max_k", "slots", "warps", "wave512_warps"]
}

#[derive(Clone, Copy, Debug, Default)]
struct RouteSpec {
    rows: usize,
    width: usize,
    k: usize,
    first: usize,
    whole: usize,
    has_bias: bool,
    bias_bf16: bool,
    add_bf16: bool,
    scores_bf16: bool,
    unit_bf16: bool,
    out_bf16: bool,
    /// 0 top-k, 1 unit-sum, 2 post-softmax, 3 pre-softmax.
    route_mode: u8,
    write_ids: bool,
    route_scale: f32,
}

impl RouteSpec {
    fn load_key(&self) -> u64 {
        let bits = [
            self.has_bias,
            self.bias_bf16,
            self.add_bf16,
            self.scores_bf16,
            self.unit_bf16,
            self.out_bf16,
            self.write_ids,
        ];
        let mut flags = u16::from(self.route_mode) << 8;
        for (i, &b) in bits.iter().enumerate() {
            flags |= u16::from(b) << i;
        }
        load_key((self.rows, self.width, self.k, flags))
    }

    /// True when BF16 I/O or rounding flags are set.
    fn extended_flags(&self) -> bool {
        self.scores_bf16 || self.out_bf16 || self.add_bf16 || self.unit_bf16
    }
}

/// Fused router or top-k in one backend's file.
#[derive(Clone, Copy, Debug, Kernel)]
#[launch(
    name = self.0.port.names[usize::from(self.0.spec.route_mode == 0)],
    sizes = [self.0.spec.rows, self.0.spec.width, self.0.spec.k],
    work = self.0.spec.rows * self.0.spec.width * self.0.spec.k,
    guess = GUESS * 0.25,
    accepts = route_accepts,
    emits = route_emits,
    needs = self.0.port.module.needs(self.group_bytes(), self.threads()),
    order = Order::PerConfig,
    source = self.0.port.source(self.0.tune, self.0.port.entries[self.entry_idx()]),
    launches = route_launches,
    load = route_load,
    load_key = load_key((self.0.spec.load_key(), self.0.port.names, self.0.tune)),
    side_route = self.0.spec.route_mode != 0,
)]
struct Route(Ported<RouteSpec, Port, Tune>);

impl Route {
    /// Width fits the register-resident 512-wide wave path.
    fn wave512(&self) -> bool {
        let cap = self.0.tune.slots() * LANES;
        self.0.spec.width > cap.max(256) && self.0.spec.width <= 512
    }

    /// Packed-u32 1-warp/row fast path for unbiased BF16 width=512.
    fn fast512_eligible(&self) -> bool {
        self.0.spec.width == 512 && self.0.spec.scores_bf16 && !self.0.spec.has_bias
    }

    /// Small-batch 4-warp single-row path for 512-wide routing.
    fn wave512_block(&self) -> bool {
        self.wave512()
            && !self.fast512_eligible()
            && self.0.spec.rows <= 32
            && self.0.tune.wave512_warps() == 4
    }

    /// The row exceeds one lane group's registers.
    fn wide(&self) -> bool {
        !self.wave512() && self.0.spec.width > self.0.tune.slots() * LANES
    }

    fn entry_idx(&self) -> usize {
        let ext = usize::from(self.0.spec.extended_flags());
        if self.wave512() {
            2
        } else if self.wide() {
            3 + ext
        } else {
            ext
        }
    }

    fn threads(&self) -> usize {
        let w = match (self.wave512(), self.wide()) {
            (true, _) => self.0.tune.wave512_warps(),
            (_, true) => self.0.tune.warps(),
            _ => 1,
        };
        w * LANES
    }

    /// Small-width wide rows fit register slots.
    fn wide_block(&self) -> bool {
        let (s, w) = (&self.0.spec, self.0.tune.warps());
        let cap = if w == 4 && (6..=16).contains(&s.k) {
            1024
        } else {
            w * LANES * 4
        };
        self.0.port.wide_block
            && self.wide()
            && w <= 32
            && s.width <= cap
            && s.k <= self.0.tune.max_k()
    }

    /// Static shared memory of the selected entry.
    fn group_bytes(&self) -> usize {
        let (max_k, warps) = (self.0.tune.max_k(), self.0.tune.warps());
        if self.wave512() {
            return 4 * max_k * 12 + 16;
        }
        if !self.wide() {
            return 0;
        }
        let stream = (12 * warps + 8 * max_k).next_multiple_of(8);
        let blk = (warps * max_k * 12 + warps * 4).next_multiple_of(8);
        if self.0.port.wide_block {
            blk.max(stream)
        } else {
            stream
        }
    }
}

fn form_name(bf16: bool) -> &'static str {
    if bf16 {
        BF16_FORM.name()
    } else {
        F32_FORM.name()
    }
}

fn route_accepts(k: &Route, input: usize, form: &dyn Stored) -> bool {
    match input {
        0 => form.name() == form_name(k.0.spec.scores_bf16),
        1 if k.0.spec.has_bias => form.name() == form_name(k.0.spec.bias_bf16),
        _ => true,
    }
}

fn route_emits(k: &Route, form: &dyn Stored) -> bool {
    let want = if k.0.spec.route_mode != 0 {
        form_name(k.0.spec.out_bf16)
    } else {
        "u32"
    };
    form.name() == want
}

fn route_load(k: &Route, _: usize) -> Option<Load> {
    let s = &k.0.spec;
    let threads = k.threads();
    let trips = if k.wide_block() {
        s.width.div_ceil(threads) + s.k
    } else if k.wide() {
        s.k * s.width.div_ceil(threads)
    } else {
        s.k
    } as f64;
    let mut reads = vec![(if s.scores_bf16 { 2 } else { 4 } * s.rows * s.width) as f64];
    if s.has_bias {
        reads.push((if s.bias_bf16 { 2 } else { 4 } * s.width) as f64);
    }
    let gate_b = if s.route_mode == 0 {
        0
    } else if s.out_bf16 {
        2
    } else {
        4
    };
    let per_row = if k.wave512() && !k.wave512_block() {
        LANES
    } else {
        threads
    };
    Some(Load {
        threads: s.rows * per_row,
        group: threads,
        trips,
        reads,
        written: ((gate_b + if s.write_ids { 4 } else { 0 }) * s.rows * s.k) as f64,
        flight: 256.0,
        group_bytes: k.group_bytes() as f64,
        ..Load::default()
    })
}

fn route_launches(k: &Route, step: &Step) -> Vec<Launch> {
    let s = &k.0.spec;
    let bias = step.read(usize::from(s.has_bias));
    let out_ids = if s.route_mode != 0 && s.write_ids {
        step.out_at(1)
    } else {
        step.out()
    };
    let mode_flags = usize::from(s.route_mode)
        | ((usize::from(s.scores_bf16)
            | (usize::from(s.out_bf16) << 1)
            | (usize::from(s.add_bf16) << 2)
            | (usize::from(s.unit_bf16) << 3))
            << 8);
    let mut args = vec![
        step.read(0),
        bias,
        step.out(),
        out_ids,
        Arg::value(&s.route_scale),
    ];
    args.extend([s.rows, s.width, s.k, s.first, s.whole].map(Arg::count));
    let flags = [
        s.has_bias.into(),
        s.bias_bf16.into(),
        mode_flags,
        s.write_ids.into(),
    ];
    args.extend(flags.map(Arg::count));
    let across = if k.wave512() && !k.wave512_block() {
        s.rows.div_ceil(k.0.tune.wave512_warps())
    } else {
        s.rows
    };
    vec![Launch {
        args,
        shape: Shape::grid((across, 1), k.threads()),
    }]
}

fn form_is_bf16(name: &str) -> Option<bool> {
    match name {
        "f32" => Some(false),
        "bf16" => Some(true),
        _ => None,
    }
}

/// Matches `scores` or unshared `scores + bias`.
pub fn match_bias(
    tree: &Tree,
    top_x: T,
    scores: T,
    width: usize,
) -> Option<Option<(T, bool, bool)>> {
    match_bias_shared(tree, top_x, scores, width, false)
}

/// Matches `scores` or `scores + bias`, even shared.
pub fn match_bias_shared(
    tree: &Tree,
    top_x: T,
    scores: T,
    width: usize,
    shared: bool,
) -> Option<Option<(T, bool, bool)>> {
    if top_x == scores {
        return Some(None);
    }
    let node = tree.node(top_x);
    if node.term != Term::Stage(Stage::Add) || (!shared && tree.root(top_x)) {
        return None;
    }
    let &[left, right] = node.args.as_slice() else {
        return None;
    };
    let add_bf16 = form_is_bf16(node.form.name())?;
    [(left, right), (right, left)]
        .into_iter()
        .find_map(|(s, b)| {
            let bn = tree.node(b);
            (s == scores && tree.elements(b) == width && bn.shape.last() == Some(&width))
                .then(|| form_is_bf16(bn.form.name()).map(|bf16| Some((b, bf16, add_bf16))))?
        })
}

/// The scale, unit-sum or softmax head of a fused router.
pub struct RouteHead {
    pub out_bf16: bool,
    pub unit_bf16: bool,
    pub scale: f32,
    pub post_softmax: bool,
    /// The `take` under the unit sum or softmax.
    pub take: T,
}

/// Matches the head of a fused router at `at`.
pub fn route_head(tree: &Tree, at: T) -> Option<RouteHead> {
    let node = tree.node(at);
    let out_bf16 = form_is_bf16(node.form.name())?;
    let (unit_id, scale) = match node.term {
        Term::Stage(Stage::Scale(scale)) if !tree.root(node.args[0]) => (node.args[0], scale),
        Term::Stage(Stage::UnitSum | Stage::Softmax) => (at, 1.0f32),
        _ => return None,
    };
    let un = tree.node(unit_id);
    let post_softmax = match un.term {
        Term::Stage(Stage::UnitSum) => false,
        Term::Stage(Stage::Softmax) => true,
        _ => return None,
    };
    let unit_bf16 = unit_id != at && form_is_bf16(un.form.name())?;
    Some(RouteHead {
        out_bf16,
        unit_bf16,
        scale,
        post_softmax,
        take: un.args[0],
    })
}

/// The `take` under a router head.
pub struct RouteTake {
    pub scores: T,
    pub ids: T,
    pub top: sites::Top,
    pub take_bf16: bool,
    pub scores_bf16: bool,
}

/// Matches the `take` under a router head.
pub fn route_take(tree: &Tree, take_id: T) -> Option<RouteTake> {
    let &[scores, ids] = tree.inner(take_id, &Term::Op(Op::Select(Select::Take)))? else {
        return None;
    };
    let take_bf16 = form_is_bf16(tree.node(take_id).form.name())?;
    let scores_bf16 = form_is_bf16(tree.node(scores).form.name())?;
    let top: sites::Top = tree.site(ids)?;
    Some(RouteTake {
        scores,
        ids,
        top,
        take_bf16,
        scores_bf16,
    })
}

fn pick_tune(tree: &Tree, port: &'static Port, s: &RouteSpec) -> Tune {
    let target = crate::plan_target(tree, s.rows);
    let mut tune = port.tune(&tree.knobs, &target);
    let wi = tessera_lower::module::at(&DEFINES, "warps");
    let set = port
        .module
        .value(&port.defines[wi], &tree.knobs, &target)
        .is_some_and(|v| v.1);
    let min = PlanTune::at(&tree.knobs, target).wide4_min_rows();
    let use_w4 = tree.chip.starts_with("sm_") && !set && min > 0 && tune.warps() == 8;
    if use_w4
        && s.rows >= min
        && (513..=1024).contains(&s.width)
        && (6..=16).contains(&s.k)
        && !s.scores_bf16
    {
        tune.0.0[wi] = Some(4);
    }
    tune
}

/// Matches fused unit-sum or softmax router patterns.
fn match_fused_route(tree: &Tree, at: T, port: &'static Port) -> Option<Vec<Draft>> {
    let h = route_head(tree, at)?;
    let t = route_take(tree, h.take)?;
    let (rows, width, k) = (t.top.rows, t.top.width, t.top.k);
    let max_k = port
        .tune(&tree.knobs, &crate::plan_target(tree, rows))
        .max_k();
    let ok = !(t.take_bf16 && !t.scores_bf16)
        && rows > 0
        && width > 0
        && k > 0
        && k <= max_k
        && k <= width
        && t.top.first == 0
        && t.top.whole == width
        && tree.elements(t.scores) == rows * width
        && tree.node(t.scores).shape.last() == Some(&width);
    ok.then_some(())?;
    let (has_bias, bias_bf16, add_bf16, reads) = match match_bias(tree, t.top.x, t.scores, width)? {
        Some((b, bf16, add_bf)) => (true, bf16, add_bf, vec![t.scores, b]),
        None => (false, false, false, vec![t.scores]),
    };
    let write_ids = tree.root(t.ids);
    let make = |spec: RouteSpec, reads: Vec<T>, choice: usize| {
        let tune = pick_tune(tree, port, &spec);
        let mut d =
            Draft::new(Route(Ported::new(spec, port, tune)), reads, rows * k).choice(choice);
        if write_ids {
            d = d.also(t.ids, rows * k);
        }
        d
    };
    let spec = RouteSpec {
        rows,
        width,
        k,
        first: t.top.first,
        whole: t.top.whole,
        has_bias,
        bias_bf16,
        add_bf16,
        scores_bf16: t.scores_bf16,
        unit_bf16: h.unit_bf16,
        out_bf16: h.out_bf16,
        route_mode: if h.post_softmax { 2 } else { 1 },
        write_ids,
        route_scale: h.scale,
    };
    let mut drafts = vec![make(spec, reads, 0)];
    // Absorb unbiased softmax before top-k under non-Exact compute.
    if !h.post_softmax
        && !has_bias
        && tree.node(t.scores).term == Term::Stage(Stage::Softmax)
        && tree.compute_at(t.scores) != Compute::Exact
        && let [logits] = tree.node(t.scores).args.as_slice()
        && let Some(logits_bf16) = form_is_bf16(tree.node(*logits).form.name())
        && tree.elements(*logits) == rows * width
        && tree.node(*logits).shape.last() == Some(&width)
    {
        let mut fused = spec;
        fused.scores_bf16 = logits_bf16;
        fused.route_mode = 3;
        drafts.push(make(fused, vec![*logits], 1));
    }
    Some(drafts)
}

/// Drafts the router or top-k with `port`'s file.
pub fn check(tree: &Tree, at: T, port: &'static Port) -> Option<Result<Vec<Draft>, String>> {
    use Term::{Op as O, Stage as S};
    if !matches!(
        tree.node(at).term,
        S(Stage::Scale(_) | Stage::UnitSum | Stage::Softmax) | O(Op::Select(Select::TopK { .. }))
    ) {
        return None;
    }
    if let Some(drafts) = match_fused_route(tree, at, port) {
        return Some(Ok(drafts));
    }
    let top: sites::Top = port.standalone.then(|| tree.site(at))??;
    if top.rows == 0 || top.width == 0 || top.k == 0 {
        return Some(Err("empty top_k dimensions".into()));
    }
    let Some(scores_bf16) = form_is_bf16(tree.node(top.x).form.name()) else {
        return Some(Err("route requires f32 or bf16 input".into()));
    };
    let spec = RouteSpec {
        rows: top.rows,
        width: top.width,
        k: top.k,
        first: top.first,
        whole: top.whole,
        scores_bf16,
        write_ids: true,
        route_scale: 1.0,
        ..Default::default()
    };
    let tune = pick_tune(tree, port, &spec);
    if top.k > tune.max_k() || top.width > TOPK_MAX_WIDTH {
        return Some(Err(format!(
            "width {} or k {} outside wave top_k",
            top.width, top.k
        )));
    }
    let r = Route(Ported::new(spec, port, tune));
    Some(Ok(vec![Draft::new(r, [top.x], top.rows * top.k)]))
}
