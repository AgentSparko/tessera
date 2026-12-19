//! The fused depth attention residual site and kernel.

use crate::mean::{peel_mix_concat, strip_reshapes};
use tessera_graph::{Op, Order, Stage, View};
use tessera_lower::form::{BF16_FORM, F32_FORM, Load as Stored, plain, writable};
use tessera_lower::module::{LANES, Ported, Target};
use tessera_lower::{
    Arg, Draft, Extent, GUESS, Kernel, Knobs, Launch, Load, Shape, Step, T, Term, Tree, load_key,
};

/// One depth per lane in the score reduction.
const MAX_PREV: usize = 31;
const WIDE: usize = 4;

tessera_lower::knob_table! {
    kernel "attn_res" as PlanTune;
    wide_warps = 16, knob 1..=32;
    wide_trips = 4, knob 1..=63;
}

tessera_lower::kernel_base! {
    kernel "attn_res";
    abstract {
        // Kernel names for one and three queries.
        names: [&'static str; 2],
        entries: [&'static str; 2],
        // Shared bytes for each query beside the reduction.
        query_bytes: usize,
    }
    concrete {
        // A group holds at most 1024 threads.
        warps: AR_WARPS = 9, knob 1..=32;
        // A thread holds four registers for each trip.
        trips: AR_TRIPS = 2, knob 1..=63;
        reg_cache: AR_REG_CACHE = 3, knob 1..=MAX_PREV as u64;
        // Unset, the text keeps its own launch bound.
        min_groups: AR_MIN_GROUPS = 0, knob 1..=32, unset;
        // The bound of the three-query entry alone.
        min_groups_n3: AR_MIN_GROUPS_N3 = 0, knob 1..=32, unset;
        min_groups_n3 = 3, chip "sm_100";
        min_groups_n3 = 3, rows 1..=64, chip "sm_121";
    }
}

/// The launch shape and wide check read warps and trips.
const fn required(_: &Port) -> &'static [&'static str] {
    &["warps", "trips"]
}

/// Picks wide warps and trips past narrow register cache.
fn pick_tune(port: &'static Port, knobs: &Knobs, target: &Target, width: usize) -> Tune {
    let mut tune = port.tune(knobs, target);
    let idx = |name| tessera_lower::module::at(&DEFINES, name);
    let set = |i| {
        port.module
            .value(&port.defines[i], knobs, target)
            .is_some_and(|(_, s)| s)
    };
    let (wi, ti, ni) = (idx("warps"), idx("trips"), idx("min_groups_n3"));
    if (0..DEFINES.len()).any(set) || width <= tune.warps() * LANES * WIDE * tune.trips() {
        return tune;
    }
    let plan = PlanTune::at(knobs, *target);
    let (w, max_t) = (plan.wide_warps(), plan.wide_trips());
    // Use 2 trips for <=4096 or fallback widths.
    let cap = w * LANES * WIDE;
    let t = match width <= cap * 2 || width > cap * max_t {
        true => 2.min(max_t),
        false => max_t,
    };
    (tune.0.0[wi], tune.0.0[ti]) = (Some(w), Some(t));
    tune.0.0[ni] = tune.0.0[ni].map(|_| 0);
    tune
}

/// Fused depth attention residual in one backend's file.
#[derive(Clone, Copy, Debug, Kernel)]
#[launch(
    name = self.0.port.names[self.pick()],
    sizes = [self.0.spec.outer.most(), self.0.spec.queries, self.0.spec.prev, self.0.spec.width],
    work = self.0.spec.work(),
    guess = GUESS * 0.5,
    order = Order::PerConfig,
    accepts = self.0.spec.accepts(input, form),
    emits = form.name() == F32_FORM.name(),
    needs = self.0.port.module.needs(self.group_bytes(), self.0.tune.warps() * LANES),
    source = self.0.port.source(self.0.tune, self.0.port.entries[self.pick()]),
    launches = attn_res_launches,
    load = attn_res_load,
    load_key = load_key((self.0.spec.load_key(), self.0.port.names, self.0.tune)),
    pdl,
)]
struct AttnRes(Ported<AttnResSpec, Port, Tune>);

impl AttnRes {
    fn pick(&self) -> usize {
        usize::from(self.0.spec.queries == 3)
    }

    /// Aligned `red`, `rms_red`, and port query bytes.
    fn group_bytes(&self) -> usize {
        let (queries, warps) = (self.0.spec.queries, self.0.tune.warps());
        let raw = 4 * (warps * LANES * queries + warps) + self.0.port.query_bytes * queries;
        raw.next_multiple_of(16)
    }
}

fn attn_res_launches(k: &AttnRes, step: &Step) -> Vec<Launch> {
    k.0.spec.launches(step, k.0.tune.warps() * LANES)
}

fn attn_res_load(k: &AttnRes, _: usize) -> Option<Load> {
    k.0.spec
        .load(k.0.tune.warps() * LANES, k.group_bytes() as f64)
}

/// Drafts the fused kernel with `port`'s file.
pub fn check(tree: &Tree, at: T, port: &'static Port) -> Option<Result<Vec<Draft>, String>> {
    let site = match_attn_res(tree, at, MAX_PREV, WIDE)?;
    let target = crate::plan_target(tree, site.outer.most());
    let tune = pick_tune(port, &tree.knobs, &target, site.width);
    Some(Ok(
        site.drafts(|spec| AttnRes(Ported::new(spec, port, tune)))
    ))
}

/// Backend-agnostic parameters for a fused depth-attention residual kernel.
#[derive(Clone, Copy, Debug)]
struct AttnResSpec {
    pub outer: Extent,
    pub queries: usize,
    pub prev: usize,
    pub width: usize,
    pub eps: f32,
    pub scale: f32,
    pub rms_last: bool,
    pub q_bf16: bool,
}

impl AttnResSpec {
    pub fn work(self) -> usize {
        self.outer.most() * self.queries * (self.prev + 1) * self.width
    }

    pub fn load_key(self) -> u64 {
        tessera_lower::load_key((
            self.outer.most(),
            self.queries,
            self.prev,
            self.width,
            self.rms_last,
            self.q_bf16,
        ))
    }

    pub fn accepts(self, input: usize, form: &dyn Stored) -> bool {
        match input {
            2 if self.q_bf16 => form.name() == BF16_FORM.name(),
            _ => form.name() == F32_FORM.name(),
        }
    }

    pub fn launches(self, step: &Step, threads: usize) -> Vec<Launch> {
        let shape = Shape::grid((self.outer.most(), 1), threads);
        let flags = usize::from(self.rms_last) | (usize::from(self.q_bf16) << 1);
        vec![Launch {
            args: vec![
                step.read(0),
                step.read(1),
                step.read(2),
                step.out(),
                Arg::size(self.outer),
                Arg::count(self.prev),
                Arg::count(self.width),
                Arg::value(&self.eps),
                Arg::value(&self.scale),
                Arg::count(flags),
            ],
            shape,
        }]
    }

    pub fn load(self, threads: usize, group_bytes: f64) -> Option<Load> {
        let outer = self.outer.most();
        let q_elem = if self.q_bf16 { 2 } else { 4 };
        Some(Load {
            threads: outer * threads,
            group: threads,
            trips: (self.prev + 1) as f64,
            reads: vec![
                (4 * outer * self.prev * self.width) as f64,
                (4 * outer * self.width) as f64,
                (q_elem * self.queries * self.width) as f64,
            ],
            written: (4 * outer * self.queries * self.width) as f64,
            flight: 64.0,
            group_bytes,
            ..Load::default()
        })
    }
}

/// Matched depth-attention residual site feeding `Op::Mix`.
struct AttnResSite {
    pub outer: Extent,
    pub queries: usize,
    pub prev: usize,
    pub width: usize,
    pub joined: T,
    pub last: T,
    pub partial: Option<(T, f32)>,
    pub query: T,
    pub scale: f32,
    pub q_bf16: bool,
}

impl AttnResSite {
    /// Builds optional fused-RMS and unfused drafts for `build`.
    fn drafts<K: Kernel + 'static>(&self, build: impl Fn(AttnResSpec) -> K) -> Vec<Draft> {
        let out_len = self.outer.most() * self.queries * self.width;
        let mut drafts = Vec::new();
        if let Some((partial, eps)) = self.partial {
            let spec = AttnResSpec {
                outer: self.outer,
                queries: self.queries,
                prev: self.prev,
                width: self.width,
                eps,
                scale: self.scale,
                rms_last: true,
                q_bf16: self.q_bf16,
            };
            drafts.push(
                Draft::new(build(spec), [self.joined, partial, self.query], out_len).choice(0),
            );
        }
        let spec = AttnResSpec {
            outer: self.outer,
            queries: self.queries,
            prev: self.prev,
            width: self.width,
            eps: 0.0,
            scale: self.scale,
            rms_last: false,
            q_bf16: self.q_bf16,
        };
        drafts
            .push(Draft::new(build(spec), [self.joined, self.last, self.query], out_len).choice(1));
        drafts
    }
}

fn peel_score_transpose(
    tree: &Tree,
    at: T,
    outer_len: usize,
    depth: usize,
    queries: usize,
) -> Option<T> {
    if !tree.root(at)
        && let Term::Op(Op::View(View::Permute(order))) = &tree.node(at).term
    {
        let src = tree.node(at).args[0];
        let shape = &tree.node(src).shape;
        let rank = shape.len();
        if rank < 2
            || order.len() != rank
            || !(0..rank - 2).all(|i| order[i] == i as u32)
            || order[rank - 2] != (rank - 1) as u32
            || order[rank - 1] != (rank - 2) as u32
            || shape[rank - 2] != depth
            || shape[rank - 1] != queries
            || shape[..rank - 2].iter().product::<usize>() != outer_len
        {
            return None;
        }
        return Some(strip_reshapes(tree, src));
    }
    if queries == 1
        && tree.node(at).shape.last() == Some(&depth)
        && tree.elements(at) == outer_len * depth
    {
        return Some(strip_reshapes(tree, at));
    }
    None
}

#[allow(clippy::too_many_arguments)]
fn match_scores(
    tree: &Tree,
    w_id: T,
    joined: T,
    last: T,
    outer_len: usize,
    prev: usize,
    inner: usize,
    queries: usize,
) -> Option<(T, f32, bool)> {
    let mut cur = strip_reshapes(tree, w_id);
    if queries == 1
        && !tree.root(cur)
        && let Term::Op(Op::View(View::Slice { axis, start, .. })) = &tree.node(cur).term
    {
        if tree.eval(start) != Some(0) || tree.node(cur).shape[*axis as usize] != 1 {
            return None;
        }
        cur = strip_reshapes(tree, tree.node(cur).args[0]);
    }
    if tree.root(cur) || tree.node(cur).term != Term::Stage(Stage::Softmax) {
        return None;
    }
    cur = tree.node(cur).args[0];
    let scale = match tree.node(cur).term {
        Term::Stage(Stage::Scale(s)) if !tree.root(cur) => s,
        _ => return None,
    };
    cur = peel_score_transpose(tree, tree.node(cur).args[0], outer_len, prev + 1, queries)?;
    if tree.root(cur) || tree.node(cur).term != Term::Op(Op::View(View::Concat)) {
        return None;
    }
    let c0 = tree.node(cur).args[0];
    let c1 = tree.node(cur).args[1];
    if tree.node(c0).shape.last() != Some(&(prev * queries))
        || tree.node(c1).shape.last() != Some(&queries)
    {
        return None;
    }
    let s_prev = strip_reshapes(tree, c0);
    let s_last = strip_reshapes(tree, c1);
    if tree.root(s_prev)
        || tree.root(s_last)
        || tree.node(s_prev).term != Term::Op(Op::Matmul)
        || tree.node(s_last).term != Term::Op(Op::Matmul)
    {
        return None;
    }
    if tree.elements(s_prev) != outer_len * prev * queries
        || tree.elements(s_last) != outer_len * queries
    {
        return None;
    }
    let query = tree.node(s_prev).args[1];
    if tree.node(s_last).args[1] != query
        || strip_reshapes(tree, tree.node(s_prev).args[0]) != joined
        || strip_reshapes(tree, tree.node(s_last).args[0]) != last
        || tree.elements(query) != queries * inner
    {
        return None;
    }
    let q_bf16 = match plain(tree.node(query).form).name() {
        "f32" => false,
        "bf16" => true,
        _ => return None,
    };
    Some((query, scale, q_bf16))
}

fn build_site(
    tree: &Tree,
    outer: Extent,
    dims: [usize; 3],
    inputs: (T, T),
    score: (T, f32, bool),
) -> AttnResSite {
    let [queries, prev, width] = dims;
    let (joined, last) = inputs;
    let (query, scale, q_bf16) = score;
    let partial = match tree.node(last).term {
        Term::Stage(Stage::Rms { eps })
            if plain(tree.node(tree.node(last).args[0]).form).name() == "f32" =>
        {
            Some((tree.node(last).args[0], eps))
        }
        _ => None,
    };
    AttnResSite {
        outer,
        queries,
        prev,
        width,
        joined,
        last,
        partial,
        query,
        scale,
        q_bf16,
    }
}

/// Matches a fused `attn_res` depth-attention residual site at `at`.
fn match_attn_res(tree: &Tree, at: T, max_prev: usize, wide: usize) -> Option<AttnResSite> {
    let node = tree.node(at);
    let Term::Op(Op::Mix(axis)) = node.term else {
        return None;
    };
    let wt = *node.args.get(1)?;
    let axis = axis as usize;
    let x = tree.node(node.args[0]);
    let Extent::Fixed(count) = x.extents[axis] else {
        return None;
    };
    let inner: usize = x.shape[axis + 1..].iter().product();
    let x_form = plain(x.form);
    if !inner.is_multiple_of(wide)
        || x_form.name() != "f32"
        || plain(tree.node(wt).form).name() != "f32"
        || writable(node.form).name() != "f32"
    {
        return None;
    }
    if axis >= 1
        && !tree.root(node.args[0])
        && let Term::Op(Op::View(View::Expand { axis: exp_axis, .. })) =
            tree.node(node.args[0]).term
        && exp_axis as usize == axis - 1
    {
        let queries = x.shape[axis - 1];
        let rows_ext = match &x.extents[..axis - 1] {
            [one] => *one,
            _ => Extent::Fixed(x.shape[..axis - 1].iter().product()),
        };
        let rows_len: usize = x.shape[..axis - 1].iter().product();
        let src = strip_reshapes(tree, tree.node(node.args[0]).args[0]);
        if queries == 3
            && tree.elements(src) == rows_len * count * inner
            && let Some((a_id, b_id, count_a, count_b)) =
                peel_mix_concat(tree, src, rows_len, count, inner, x_form)
            && count_b == 1
            && (1..=max_prev).contains(&count_a)
            && let Some(score) = match_scores(tree, wt, a_id, b_id, rows_len, count_a, inner, 3)
        {
            return Some(build_site(
                tree,
                rows_ext,
                [3, count_a, inner],
                (a_id, b_id),
                score,
            ));
        }
        return None;
    }
    let outer = match &x.extents[..axis] {
        [one] => *one,
        _ => Extent::Fixed(x.shape[..axis].iter().product()),
    };
    let outer_len: usize = x.shape[..axis].iter().product();
    let (a_id, b_id, count_a, count_b) =
        peel_mix_concat(tree, node.args[0], outer_len, count, inner, x_form)?;
    if count_b != 1 || !(1..=max_prev).contains(&count_a) {
        return None;
    }
    let score = match_scores(tree, wt, a_id, b_id, outer_len, count_a, inner, 1)?;
    Some(build_site(
        tree,
        outer,
        [1, count_a, inner],
        (a_id, b_id),
        score,
    ))
}
