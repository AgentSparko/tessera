//! Fused MoE router and small-width top-k on CUDA.

use tessera_device::cuda_rule;
use tessera_graph::{Act, Op, Order, Select, Stage, View};
use tessera_lower::form::{BF16_FORM, F32_FORM, Load as Stored};
use tessera_lower::{
    Arg, Draft, GUESS, Kernel, Launch, Load, Shape, Step, T, Term, Tree, load_key, plan_target,
    sites,
};

tessera_lower::kernel_module! {
    file = "route.cu",
    base = tessera_kernels::route,
    rule = "cuda_route",
    names = ["cuda_moe_route", "cuda_topk_small"],
    entries = [
        "rocm_route_wave",
        "rocm_route_wave_bf16",
        "rocm_route_wave512",
        "rocm_route_wide",
        "rocm_route_wide_bf16",
    ],
}

const NOAUX_ENTRY: &str = "cuda_noaux_group_route";
const NOAUX_THREADS: usize = 64;
const NOAUX_SMEM_BYTES: usize = 320;

fn form_is_bf16(name: &str) -> Option<bool> {
    match name {
        "f32" => Some(false),
        "bf16" => Some(true),
        _ => None,
    }
}

fn form_name(bf16: bool) -> &'static str {
    if bf16 {
        BF16_FORM.name()
    } else {
        F32_FORM.name()
    }
}

#[derive(Clone, Copy, Debug, Default)]
struct NoAuxGroupSpec {
    rows: usize,
    width: usize,
    groups: usize,
    group_size: usize,
    group_best: usize,
    keep_groups: usize,
    k: usize,
    flags: u32,
    mask_flags: u32,
    route_scale: f32,
    steep: f32,
    drop_val: f32,
}

impl NoAuxGroupSpec {
    fn has_bias(&self) -> bool {
        (self.flags & 1) != 0
    }
    fn bias_bf16(&self) -> bool {
        (self.flags & 2) != 0
    }
    fn in_bf16(&self) -> bool {
        (self.flags & 4) != 0
    }
    fn out_bf16(&self) -> bool {
        (self.flags & 64) != 0
    }
    fn write_ids(&self) -> bool {
        (self.flags & 128) != 0
    }
    fn load_key(&self) -> u64 {
        load_key((
            self.rows,
            self.groups,
            self.group_size,
            self.group_best,
            self.keep_groups,
            self.k,
            self.flags,
            self.mask_flags,
        ))
    }
}

/// 2-warp NoAux group-limited MoE router kernel.
#[derive(Clone, Copy, Debug, Kernel)]
#[launch(
    name = NOAUX_ENTRY,
    sizes = [self.spec.rows, self.spec.width, self.spec.k],
    work = self.spec.rows * self.spec.width * self.spec.k,
    guess = GUESS * 0.25,
    accepts = noaux_accepts,
    emits = noaux_emits,
    needs = PORT.module.needs(NOAUX_SMEM_BYTES, NOAUX_THREADS),
    order = Order::PerConfig,
    source = PORT.source(self.tune, NOAUX_ENTRY),
    launches = noaux_launches,
    load = noaux_load,
    load_key = load_key((self.spec.load_key(), self.tune)),
)]
struct NoAuxGroupRoute {
    spec: NoAuxGroupSpec,
    tune: tessera_kernels::route::Tune,
}

fn noaux_accepts(k: &NoAuxGroupRoute, input: usize, form: &dyn Stored) -> bool {
    match input {
        0 => form.name() == form_name(k.spec.in_bf16()),
        1 if k.spec.has_bias() => form.name() == form_name(k.spec.bias_bf16()),
        _ => true,
    }
}

fn noaux_emits(k: &NoAuxGroupRoute, form: &dyn Stored) -> bool {
    form.name() == form_name(k.spec.out_bf16())
}

fn noaux_load(k: &NoAuxGroupRoute, _: usize) -> Option<Load> {
    let s = &k.spec;
    let mut reads = vec![(if s.in_bf16() { 2 } else { 4 } * s.rows * s.width) as f64];
    if s.has_bias() {
        reads.push((if s.bias_bf16() { 2 } else { 4 } * s.width) as f64);
    }
    let gate_b = if s.out_bf16() { 2 } else { 4 };
    Some(Load {
        threads: s.rows * NOAUX_THREADS,
        group: NOAUX_THREADS,
        trips: (s.k + s.keep_groups) as f64,
        reads,
        written: ((gate_b + if s.write_ids() { 4 } else { 0 }) * s.rows * s.k) as f64,
        flight: 256.0,
        group_bytes: NOAUX_SMEM_BYTES as f64,
        ..Load::default()
    })
}

fn noaux_launches(k: &NoAuxGroupRoute, step: &Step) -> Vec<Launch> {
    let s = &k.spec;
    let bias = step.read(usize::from(s.has_bias()));
    let out_ids = if s.write_ids() {
        step.out_at(1)
    } else {
        step.out()
    };
    let args = vec![
        step.read(0),
        bias,
        step.out(),
        out_ids,
        Arg::value(&s.route_scale),
        Arg::value(&s.steep),
        Arg::value(&s.drop_val),
        Arg::count(s.rows),
        Arg::count(s.groups),
        Arg::count(s.group_size),
        Arg::count(s.group_best),
        Arg::count(s.keep_groups),
        Arg::count(s.k),
        Arg::count(s.flags as usize),
        Arg::count(s.mask_flags as usize),
    ];
    vec![Launch {
        args,
        shape: Shape::grid((s.rows, 1), NOAUX_THREADS),
    }]
}

struct GroupMask {
    groups: usize,
    group_size: usize,
    group_best: usize,
    keep_groups: usize,
    steep: f32,
    drop_val: f32,
    mask_flags: u32,
}

fn match_group_mask(
    tree: &Tree,
    biased: T,
    drop_flat: T,
    rows: usize,
    width: usize,
) -> Option<GroupMask> {
    let n_flat = tree.node(drop_flat);
    if !matches!(n_flat.term, Term::Op(Op::View(View::Reshape(_))))
        || tree.elements(drop_flat) != rows * width
    {
        return None;
    }
    let &[drop_exp] = n_flat.args.as_slice() else {
        return None;
    };
    let n_exp = tree.node(drop_exp);
    let Term::Op(Op::View(View::Expand { axis: exp_axis, .. })) = n_exp.term else {
        return None;
    };
    let exp_rank = n_exp.shape.len();
    if exp_rank < 2 || exp_axis as usize + 1 != exp_rank {
        return None;
    }
    let (groups, group_size) = (n_exp.shape[exp_rank - 2], n_exp.shape[exp_rank - 1]);
    let sub_lanes = if groups <= 8 {
        8
    } else if groups <= 16 {
        4
    } else {
        2
    };
    if groups == 0
        || groups > 32
        || group_size == 0
        || group_size > sub_lanes * 8
        || groups.checked_mul(group_size) != Some(width)
    {
        return None;
    }
    let &[drop_r1] = n_exp.args.as_slice() else {
        return None;
    };
    let n_r1 = tree.node(drop_r1);
    if !matches!(n_r1.term, Term::Op(Op::View(View::Reshape(_)))) || n_r1.shape.last() != Some(&1) {
        return None;
    }
    let &[drop_id] = n_r1.args.as_slice() else {
        return None;
    };
    let n_drop = tree.node(drop_id);
    let Term::Stage(Stage::Scale(drop_val)) = n_drop.term else {
        return None;
    };
    if !drop_val.is_finite() || drop_val < 0.0 {
        return None;
    }
    let drop_bf16 = form_is_bf16(n_drop.form.name())?;
    let &[drop_min] = n_drop.args.as_slice() else {
        return None;
    };
    let n_min = tree.node(drop_min);
    let Term::Stage(Stage::Min(hi)) = n_min.term else {
        return None;
    };
    if hi != 0.0 {
        return None;
    }
    let drop_min_bf16 = form_is_bf16(n_min.form.name())?;
    let &[drop_max] = n_min.args.as_slice() else {
        return None;
    };
    let n_max = tree.node(drop_max);
    let Term::Stage(Stage::Max(lo)) = n_max.term else {
        return None;
    };
    if lo != -1.0 {
        return None;
    }
    let drop_max_bf16 = form_is_bf16(n_max.form.name())?;
    let &[drop_steep] = n_max.args.as_slice() else {
        return None;
    };
    let n_steep = tree.node(drop_steep);
    let Term::Stage(Stage::Scale(steep)) = n_steep.term else {
        return None;
    };
    let drop_steep_bf16 = form_is_bf16(n_steep.form.name())?;
    if !steep.is_finite()
        || steep <= 0.0
        || drop_max_bf16 != drop_steep_bf16
        || drop_min_bf16 != drop_steep_bf16
    {
        return None;
    }
    let &[gap_id] = n_steep.args.as_slice() else {
        return None;
    };
    let n_gap = tree.node(gap_id);
    if n_gap.term != Term::Stage(Stage::Add) {
        return None;
    }
    let gap_bf16 = form_is_bf16(n_gap.form.name())?;
    let &[ga, gb] = n_gap.args.as_slice() else {
        return None;
    };
    [(ga, gb), (gb, ga)]
        .into_iter()
        .find_map(|(g_score, floor_exp)| {
            let n_fexp = tree.node(floor_exp);
            let Term::Op(Op::View(View::Expand { axis: fl_axis, .. })) = n_fexp.term else {
                return None;
            };
            if fl_axis as usize + 1 != n_fexp.shape.len() || n_fexp.shape.last() != Some(&groups) {
                return None;
            }
            let &[floor_node] = n_fexp.args.as_slice() else {
                return None;
            };
            let n_floor = tree.node(floor_node);
            if n_floor.term != Term::Op(Op::Select(Select::Take)) {
                return None;
            }
            let &[kept, floor_top] = n_floor.args.as_slice() else {
                return None;
            };
            let ftop: sites::Top = tree.site(floor_top)?;
            let keep_groups = ftop.width;
            if ftop.x != kept
                || ftop.rows != rows
                || ftop.k != 1
                || ftop.first != 0
                || ftop.whole != keep_groups
                || keep_groups == 0
                || keep_groups > groups
            {
                return None;
            }
            let n_kept = tree.node(kept);
            let Term::Stage(Stage::Scale(neg1)) = n_kept.term else {
                return None;
            };
            if neg1 != -1.0 {
                return None;
            }
            let kept_bf16 = form_is_bf16(n_kept.form.name())?;
            let &[kept_raw] = n_kept.args.as_slice() else {
                return None;
            };
            let n_kraw = tree.node(kept_raw);
            if n_kraw.term != Term::Op(Op::Select(Select::Take)) {
                return None;
            }
            let &[g_score2, k_top_ids] = n_kraw.args.as_slice() else {
                return None;
            };
            if g_score2 != g_score {
                return None;
            }
            let ktop: sites::Top = tree.site(k_top_ids)?;
            if ktop.x != g_score
                || ktop.rows != rows
                || ktop.width != groups
                || ktop.k != keep_groups
                || ktop.first != 0
                || ktop.whole != groups
            {
                return None;
            }
            let n_gscore = tree.node(g_score);
            let Term::Stage(Stage::Scale(gb_scale)) = n_gscore.term else {
                return None;
            };
            let score_bf16 = form_is_bf16(n_gscore.form.name())?;
            let &[mean_best] = n_gscore.args.as_slice() else {
                return None;
            };
            let n_mean = tree.node(mean_best);
            let Term::Op(Op::Mean(m_axis)) = n_mean.term else {
                return None;
            };
            let mean_bf16 = form_is_bf16(n_mean.form.name())?;
            let &[best_id] = n_mean.args.as_slice() else {
                return None;
            };
            let n_best = tree.node(best_id);
            if n_best.term != Term::Op(Op::Select(Select::Take))
                || m_axis as usize + 1 != n_best.shape.len()
            {
                return None;
            }
            let &[grouped, g_top_ids] = n_best.args.as_slice() else {
                return None;
            };
            let gtop: sites::Top = tree.site(g_top_ids)?;
            let group_best = gtop.k;
            if gtop.x != grouped
                || gtop.rows != rows.checked_mul(groups)?
                || gtop.width != group_size
                || gtop.first != 0
                || gtop.whole != group_size
                || (group_best != 1 && group_best != 2)
                || gb_scale != group_best as f32
            {
                return None;
            }
            let n_grouped = tree.node(grouped);
            let gr = n_grouped.shape.len();
            if !matches!(n_grouped.term, Term::Op(Op::View(View::Reshape(_))))
                || gr < 2
                || n_grouped.shape[gr - 2] != groups
                || n_grouped.shape[gr - 1] != group_size
            {
                return None;
            }
            let &[biased2] = n_grouped.args.as_slice() else {
                return None;
            };
            let mask_flags = u32::from(mean_bf16)
                | (u32::from(score_bf16) << 1)
                | (u32::from(kept_bf16) << 2)
                | (u32::from(gap_bf16) << 3)
                | (u32::from(drop_steep_bf16) << 4)
                | (u32::from(drop_bf16) << 5);
            (biased2 == biased).then_some(GroupMask {
                groups,
                group_size,
                group_best,
                keep_groups,
                steep,
                drop_val,
                mask_flags,
            })
        })
}

fn match_bias_any(
    tree: &Tree,
    biased: T,
    scores: T,
    width: usize,
) -> Option<Option<(T, bool, bool)>> {
    if biased == scores {
        return Some(None);
    }
    let bn = tree.node(biased);
    if bn.term != Term::Stage(Stage::Add) {
        return None;
    }
    let &[left, right] = bn.args.as_slice() else {
        return None;
    };
    let add_bf16 = form_is_bf16(bn.form.name())?;
    [(left, right), (right, left)]
        .into_iter()
        .find_map(|(s, b)| {
            let bnode = tree.node(b);
            (s == scores && tree.elements(b) == width && bnode.shape.last() == Some(&width))
                .then(|| form_is_bf16(bnode.form.name()).map(|bf16| Some((b, bf16, add_bf16))))?
        })
}

fn propose_noaux_group(tree: &Tree, at: T) -> Option<Vec<Draft>> {
    let node = tree.node(at);
    let out_bf16 = form_is_bf16(node.form.name())?;
    let (unit_id, route_scale) = match node.term {
        Term::Stage(Stage::Scale(scale)) => {
            let inner = node.args[0];
            if tree.root(inner) || !scale.is_finite() {
                return None;
            }
            (inner, scale)
        }
        Term::Stage(Stage::UnitSum) => (at, 1.0f32),
        _ => return None,
    };
    let un = tree.node(unit_id);
    if un.term != Term::Stage(Stage::UnitSum) {
        return None;
    }
    let unit_bf16 = unit_id != at && form_is_bf16(un.form.name())?;
    let take_id = un.args[0];
    let &[scores, ids] = tree.inner(take_id, &Term::Op(Op::Select(Select::Take)))? else {
        return None;
    };
    let take_bf16 = form_is_bf16(tree.node(take_id).form.name())?;
    let scores_bf16 = form_is_bf16(tree.node(scores).form.name())?;
    let top: sites::Top = tree.site(ids)?;
    let (rows, width, k) = (top.rows, top.width, top.k);
    let target = plan_target(tree, rows);
    let tune = PORT.tune(&tree.knobs, &target);
    if rows == 0
        || rows > (1 << 30)
        || width == 0
        || width > 512
        || k == 0
        || k > tune.max_k()
        || k > width
        || top.first != 0
        || top.whole != width
        || tree.elements(scores) != rows.checked_mul(width)?
        || tree.node(scores).shape.last() != Some(&width)
    {
        return None;
    }
    let n_masked = tree.node(top.x);
    if n_masked.term != Term::Stage(Stage::Add) {
        return None;
    }
    let mask_add_bf16 = form_is_bf16(n_masked.form.name())?;
    let &[ml, mr] = n_masked.args.as_slice() else {
        return None;
    };
    let (biased, gm) = [(ml, mr), (mr, ml)]
        .into_iter()
        .find_map(|(b, df)| match_group_mask(tree, b, df, rows, width).map(|gm| (b, gm)))?;
    let (has_bias, bias_bf16, add_bf16, bias_node) =
        match match_bias_any(tree, biased, scores, width)? {
            Some((b, bf16, add_bf)) => (true, bf16, add_bf, Some(b)),
            None => (false, false, false, None),
        };
    let write_ids = tree.root(ids);
    let base_flags = u32::from(has_bias)
        | (u32::from(bias_bf16) << 1)
        | (u32::from(scores_bf16) << 2)
        | (u32::from(scores_bf16) << 3)
        | (u32::from(add_bf16) << 4)
        | (u32::from(unit_bf16) << 5)
        | (u32::from(out_bf16) << 6)
        | (u32::from(write_ids) << 7);
    let mask_flags = gm.mask_flags
        | (u32::from(mask_add_bf16) << 6)
        | (u32::from(take_bf16 && !scores_bf16) << 7);
    let base_spec = NoAuxGroupSpec {
        rows,
        width,
        groups: gm.groups,
        group_size: gm.group_size,
        group_best: gm.group_best,
        keep_groups: gm.keep_groups,
        k,
        flags: base_flags,
        mask_flags,
        route_scale,
        steep: gm.steep,
        drop_val: gm.drop_val,
    };
    let make = |spec: NoAuxGroupSpec, input0: T, choice: usize| {
        let reads = match bias_node {
            Some(b) => vec![input0, b],
            None => vec![input0],
        };
        let mut draft = Draft::new(NoAuxGroupRoute { spec, tune }, reads, rows * k).choice(choice);
        if write_ids {
            draft = draft.also(ids, rows * k);
        }
        draft
    };
    let mut drafts = vec![make(base_spec, scores, 0)];
    if tree.node(scores).term == Term::Stage(Stage::Act(Act::Sigmoid))
        && let [logits] = tree.node(scores).args.as_slice()
        && let Some(logits_bf16) = form_is_bf16(tree.node(*logits).form.name())
        && tree.elements(*logits) == rows * width
        && tree.node(*logits).shape.last() == Some(&width)
    {
        let flags = (base_flags & !4u32) | (u32::from(logits_bf16) << 2) | (1u32 << 8);
        drafts.push(make(NoAuxGroupSpec { flags, ..base_spec }, *logits, 1));
    }
    Some(drafts)
}

cuda_rule!("cuda_noaux_group_route", propose_noaux_group);
