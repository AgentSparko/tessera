//! Fused residual add and RMS norm, per warp or block.

use crate::WIDE;
use crate::norm::lane_norm::{
    RowBase, RowCfg, RowSpec, rms_plus_one, row_body, row_launches, row_load, row_needs, row_shape,
};
use tessera_graph::{Order, Stage};
use tessera_lower::form::{F32_FORM, Load as Stored, plain, plan_entry, writable};
use tessera_lower::{Draft, Kernel, Launch, Load, Source, Step, T, Term, Tree, sites};

/// Fused add + RMS norm over `rows` of `width`, one launch.
#[derive(Clone, Copy, Debug, Kernel)]
#[launch(
    name = add_norm_name(self),
    launches = add_norm_launches,
    shape = row_shape(self.base.rows, self.base.block, self.base.warps, self.base.lanes),
    work = self.base.rows * self.base.width,
    needs = row_needs(self.base.block, self.base.warps, self.base.lanes),
    // Rows sum alike at any count. Other kernels differ.
    order = Order::PerConfig,
    accepts = add_norm_accepts,
    emits = form.name() == self.base.out_form.name(),
    emits_at = add_norm_emits_at,
    source = add_norm_source,
    source_key = add_norm_spec(self).source_key(add_norm_name(self)),
    load = add_norm_load,
    load_key = add_norm_spec(self).load_key(add_norm_name(self), self.base.rows, self.base.eps),
    unproven,
)]
pub(crate) struct AddLaneNorm {
    pub base: RowBase,
    pub add3: bool,
    pub save_sum: bool,
    pub a_form: &'static dyn Stored,
    pub b_form: &'static dyn Stored,
    pub c_form: &'static dyn Stored,
    pub sum_form: &'static dyn Stored,
}

impl AddLaneNorm {
    /// Whether pass 2 reloads the f32 sum from pass 1.
    fn reload_sum(&self) -> bool {
        self.save_sum && self.sum_form.name() == F32_FORM.name()
    }
}

fn add_norm_name(k: &AddLaneNorm) -> &'static str {
    match (
        k.base.block,
        k.add3,
        k.base.weighted,
        k.save_sum,
        k.base.plus_one,
    ) {
        (true, false, true, true, true) => "block_add_norm1_save",
        (true, false, true, true, false) => "block_add_norm_save",
        (true, false, false, true, _) => "block_add_rms_save",
        (true, false, true, false, true) => "block_add_norm1",
        (true, false, true, false, false) => "block_add_norm",
        (true, false, false, false, _) => "block_add_rms",
        (true, true, true, true, true) => "block_add3_norm1_save",
        (true, true, true, true, false) => "block_add3_norm_save",
        (true, true, false, true, _) => "block_add3_rms_save",
        (true, true, true, false, true) => "block_add3_norm1",
        (true, true, true, false, false) => "block_add3_norm",
        (true, true, false, false, _) => "block_add3_rms",
        (false, false, true, true, true) => "lane_add_norm1_save",
        (false, false, true, true, false) => "lane_add_norm_save",
        (false, false, false, true, _) => "lane_add_rms_save",
        (false, false, true, false, true) => "lane_add_norm1",
        (false, false, true, false, false) => "lane_add_norm",
        (false, false, false, false, _) => "lane_add_rms",
        (false, true, true, true, true) => "lane_add3_norm1_save",
        (false, true, true, true, false) => "lane_add3_norm_save",
        (false, true, false, true, _) => "lane_add3_rms_save",
        (false, true, true, false, true) => "lane_add3_norm1",
        (false, true, true, false, false) => "lane_add3_norm",
        (false, true, false, false, _) => "lane_add3_rms",
    }
}

fn add_norm_accepts(k: &AddLaneNorm, input: usize, form: &dyn Stored) -> bool {
    let want = match input {
        0 => k.a_form,
        1 => k.b_form,
        2 if k.add3 => k.c_form,
        2 if k.base.weighted => k.base.w_form,
        3 if k.add3 && k.base.weighted => k.base.w_form,
        _ => return !form.narrow(),
    };
    form.name() == want.name()
}

fn add_norm_emits_at(k: &AddLaneNorm, output: usize, form: &dyn Stored) -> bool {
    match output {
        0 => form.name() == k.base.out_form.name(),
        1 if k.save_sum => form.name() == k.sum_form.name(),
        _ => !form.narrow(),
    }
}

fn add_norm_spec(k: &AddLaneNorm) -> RowSpec {
    RowSpec {
        b_form: k.b_form,
        c_form: k.c_form,
        sum_form: k.sum_form,
        add2: true,
        add3: k.add3,
        plus_one: k.base.plus_one,
        w_groups: k.base.w_groups,
        save_sum: k.save_sum,
        reload_sum: k.reload_sum(),
        ..k.base.spec(k.a_form)
    }
}

fn add_norm_launches(k: &AddLaneNorm, step: &Step) -> Vec<Launch> {
    row_launches(k, add_norm_spec(k), step, k.base.rows, k.base.eps, (0, 0))
}

fn add_norm_source(k: &AddLaneNorm) -> Source {
    let body = row_body(add_norm_spec(k));
    let base = k.name();
    let tag = k.base.tag();
    let mut forms = vec![k.a_form.name(), k.b_form.name()];
    if k.add3 {
        forms.push(k.c_form.name());
    }
    if k.base.weighted {
        forms.push(k.base.w_form.name());
    }
    forms.push(k.base.out_form.name());
    if k.save_sum {
        forms.push(k.sum_form.name());
    }
    let entry = plan_entry(&format!("{base}{tag}"), &forms);
    Source::named(body, entry)
}

fn add_norm_load(k: &AddLaneNorm, _: usize) -> Option<Load> {
    row_load(&add_norm_spec(k), k.base.rows, 1)
}

/// Full-length `Stage::Add` operands of `t`, if elementwise add.
pub(crate) fn add_operands(tree: &Tree, t: T, len: usize) -> Option<(T, T)> {
    let node = tree.node(t);
    let Term::Stage(Stage::Add) = &node.term else {
        return None;
    };
    let [a, b] = node.args.as_slice() else {
        return None;
    };
    let (a, b) = (*a, *b);
    (tree.elements(a) == len && tree.elements(b) == len).then_some((a, b))
}

fn propose(tree: &Tree, at: T) -> Option<Vec<Draft>> {
    let (sum, w, eps, weighted, plus_one, w_groups, len, width) =
        if let Some((x, g, eps, len, width, groups)) = rms_plus_one(tree, at) {
            (x, Some(g), eps, true, true, groups, len, width)
        } else {
            let site: sites::Stage = tree.site(at)?;
            let (eps, weighted) = site.rms()?;
            let w = site.operand.map(|(o, _)| o);
            (site.x, w, eps, weighted, false, 1, site.len, site.width)
        };
    if !width.is_multiple_of(WIDE as usize) {
        return None;
    }
    let (a, b) = add_operands(tree, sum, len)?;
    let save_sum = tree.root(sum);
    let out_form = writable(tree.node(at).form);
    let sum_form = match save_sum {
        true => writable(tree.node(sum).form),
        false => F32_FORM,
    };
    let w_form = w.map_or(F32_FORM, |o| plain(tree.node(o).form));
    let rows = len / width;
    let cfg = RowCfg::at(&tree.knobs, "add_rms_norm", crate::plan_target(tree, rows));
    let block = cfg.use_block(rows, width);
    let warps = cfg.warps(width);
    let make = |reads: Vec<T>, forms: [&'static dyn Stored; 3], add3: bool, choice: usize| {
        let kernel = AddLaneNorm {
            base: RowBase {
                lanes: tree.lanes,
                rows,
                width,
                eps,
                weighted,
                plus_one,
                w_groups,
                block,
                warps,
                cache_trips: cfg.cache_trips,
                ahead: cfg.ahead,
                w_form,
                out_form,
            },
            add3,
            save_sum,
            a_form: forms[0],
            b_form: forms[1],
            c_form: forms[2],
            sum_form,
        };
        let mut draft = Draft::new(kernel, reads, len).choice(choice);
        if save_sum {
            draft = draft.also(sum, len);
        }
        draft
    };
    let reads2: Vec<T> = [a, b].into_iter().chain(w).collect();
    let forms2 = [plain(tree.node(a).form), plain(tree.node(b).form), F32_FORM];
    let mut drafts = vec![make(reads2, forms2, false, 0)];
    // Fuse a 3-way add (`x + (a + b)`) keeping order.
    let triple = (!tree.root(b))
        .then(|| add_operands(tree, b, len).map(|(u, v)| [u, v, a]))
        .flatten()
        .or_else(|| {
            (!tree.root(a))
                .then(|| add_operands(tree, a, len).map(|(u, v)| [u, v, b]))
                .flatten()
        });
    if let Some([x0, x1, x2]) = triple {
        let reads3: Vec<T> = [x0, x1, x2].into_iter().chain(w).collect();
        let forms3 = [
            plain(tree.node(x0).form),
            plain(tree.node(x1).form),
            plain(tree.node(x2).form),
        ];
        drafts.push(make(reads3, forms3, true, 1));
    }
    Some(drafts)
}

tessera_lower::rule!("add_rms_norm", propose);
