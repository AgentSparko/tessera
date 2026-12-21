//! Writes the chosen covers as ops over values.

use crate::Error;
use crate::Unsupported;
use crate::form::{self, Load};
use crate::kept;
use crate::kernels::{Move, Narrow, Scatter, Widen};
use crate::rule::Draft;
use crate::select::cover::{EDGE, graph_site};
use crate::select::{Home, Op, Selected, Val, Value};
use crate::tree::{T, Tree};
use crate::{KeptInfo, pack_shape};
use crate::{Kernel, KernelRef};
use std::collections::HashMap;
use tessera_graph::NodeId;
use tessera_steps::QSA_SCREEN_TAG;

/// Extra output `(len, form, packed_shape, target)` for `Emit::op`.
pub(crate) type OutputSpec = (usize, &'static dyn Load, (u8, [u32; 4]), Option<Val>);

/// The ops written, and the values they use.
#[derive(Default)]
pub(crate) struct Emit<'a> {
    pub(crate) out: Selected,
    pub(crate) labels: Option<&'a [String]>,
    /// Native results that later equal launches may reuse.
    shared: HashMap<(String, Vec<Val>), Val>,
    /// Each value's copy in another zone, once made.
    moved: HashMap<(Val, u32), Val>,
    /// Each narrow value as floats, once made.
    widened: HashMap<Val, Val>,
    /// Each f32 value narrowed to a form, once made.
    narrowed: HashMap<(Val, &'static str), Val>,
    /// Each kept index's rows, once made.
    kept: HashMap<u32, Val>,
}

impl<'a> Emit<'a> {
    pub(crate) fn with_labels(labels: Option<&'a [String]>) -> Self {
        Self {
            labels,
            ..Self::default()
        }
    }
    pub(crate) fn value(
        &mut self,
        len: usize,
        home: Home,
        zone: u32,
        form: &'static dyn Load,
        (dims, shape): (u8, [u32; 4]),
    ) -> Val {
        self.out.values.push(Value {
            len,
            home,
            zone,
            form,
            share: None,
            dims,
            shape,
            bytes: None,
        });
        Val(self.out.values.len() as u32 - 1)
    }

    /// The value in `zone`, moved there if it lies elsewhere.
    pub(crate) fn bring(&mut self, v: Val, zone: u32) -> Val {
        if self.out.values[v.0 as usize].zone == zone {
            return v;
        }
        if let Some(copy) = self.moved.get(&(v, zone)) {
            return *copy;
        }
        let form = self.out.values[v.0 as usize].form;
        let write = self.unary(v, zone, form, KernelRef::new(Move), "move");
        self.moved.insert((v, zone), write);
        write
    }

    /// One op from `v` into a new temp in `zone`.
    fn unary(
        &mut self,
        v: Val,
        zone: u32,
        form: &'static dyn Load,
        kernel: KernelRef,
        rule: &'static str,
    ) -> Val {
        let val = self.out.values[v.0 as usize];
        let write = self.value(val.len, Home::Temp, zone, form, (val.dims, val.shape));
        self.out.ops.push(Op {
            kernel,
            rule,
            site: None,
            reads: vec![v],
            write,
            also: Vec::new(),
            counters: 0,
            covers: Vec::new(),
            zone,
        });
        write
    }

    /// The value as floats, unless `k` reads it as stored.
    fn widen(&mut self, v: Val, input: usize, k: &dyn Kernel) -> Val {
        let form = self.out.values[v.0 as usize].form;
        if !form.narrow() || k.accepts(input, form) {
            return v;
        }
        self.widen_val(v)
    }

    /// `v` widened to f32, cached once per value.
    fn widen_val(&mut self, v: Val) -> Val {
        let Value {
            len, zone, form, ..
        } = self.out.values[v.0 as usize];
        if !form.narrow() {
            return v;
        }
        if let Some(wide) = self.widened.get(&v) {
            return *wide;
        }
        let kernel = KernelRef::new(Widen { len, form });
        let write = self.unary(v, zone, form::F32_FORM, kernel, "widen");
        self.widened.insert(v, write);
        write
    }

    /// `v` narrowed from f32 into `form`, cached once.
    fn narrow(&mut self, v: Val, form: &'static dyn Load) -> Val {
        let Value {
            len, home, zone, ..
        } = self.out.values[v.0 as usize];
        let cache = !matches!(home, Home::Kept { .. });
        if cache && let Some(narrow) = self.narrowed.get(&(v, form.name())) {
            return *narrow;
        }
        let write = self.unary(
            v,
            zone,
            form,
            KernelRef::new(Narrow { len, form }),
            "narrow",
        );
        if cache {
            self.narrowed.insert((v, form.name()), write);
        }
        write
    }

    /// `v` converted to `want` if its form differs.
    pub(crate) fn as_form(&mut self, v: Val, want: &'static dyn Load) -> Val {
        let have = self.out.values[v.0 as usize].form;
        if have.name() == want.name() {
            return v;
        }
        let wide = self.widen_val(v);
        match want.narrow() {
            true => self.narrow(wide, want),
            false => wide,
        }
    }

    /// Adds an op writing new, kept, or shared outputs.
    #[allow(clippy::too_many_arguments, reason = "op emission takes value shape")]
    pub(crate) fn op(
        &mut self,
        d: Draft,
        rule: &'static str,
        site: Option<&str>,
        reads: Vec<Val>,
        covers: &[NodeId],
        zone: u32,
        form: &'static dyn Load,
        shape: (u8, [u32; 4]),
        also_specs: &[OutputSpec],
        target: Option<Val>,
    ) -> (Val, Vec<Val>) {
        let mut taken = Vec::with_capacity(reads.len());
        for (i, v) in reads.into_iter().enumerate() {
            let v = self.bring(v, zone);
            taken.push(self.widen(v, i, &*d.kernel));
        }
        let reads = taken;
        self.out.counters = self.out.counters.max(d.counters);
        let scratch = (d.scratch > 0)
            .then(|| self.value(d.scratch, Home::Temp, zone, form::F32_FORM, (0, [0; 4])));
        let (write, native, key) = if let Some(write) = target {
            (write, true, None)
        } else {
            // Printing kernels is slow, so shared ones alone are keyed.
            let key = (d.kernel.shared()
                && !d.kernel.overwrites()
                && also_specs.is_empty()
                && d.scratch == 0
                && d.counters == 0)
                .then(|| (format!("{:?}", d.kernel), reads.clone()));
            if let Some(&same) = key.as_ref().and_then(|k| self.shared.get(k)) {
                let same = self.bring(same, zone);
                return (self.as_form(same, form), Vec::new());
            }
            let same_in = !d.kernel.overwrites()
                || reads
                    .first()
                    .is_some_and(|r| self.out.values[r.0 as usize].form.name() == form.name());
            let native = (!form.narrow() || d.kernel.emits_at(0, form)) && same_in;
            let out_form = if native { form } else { form::F32_FORM };
            let write = self.value(d.len, Home::Temp, zone, out_form, shape);
            (write, native, key)
        };
        let mut also = Vec::with_capacity(also_specs.len() + usize::from(scratch.is_some()));
        let mut also_native = Vec::with_capacity(also_specs.len());
        for (k, &(len, extra_form, extra_shape, extra_target)) in also_specs.iter().enumerate() {
            let ok = extra_target.is_some()
                || !extra_form.narrow()
                || d.kernel.emits_at(k + 1, extra_form);
            let stored = if ok { extra_form } else { form::F32_FORM };
            let val = extra_target
                .unwrap_or_else(|| self.value(len, Home::Temp, zone, stored, extra_shape));
            also.push(val);
            also_native.push((ok, extra_form));
        }
        let mut op_also = also.clone();
        if let Some(s) = scratch {
            op_also.push(s);
        }
        self.out.ops.push(Op {
            kernel: d.kernel,
            rule,
            site: site.map(str::to_string),
            reads,
            write,
            also: op_also,
            counters: d.counters,
            covers: covers.to_vec(),
            zone,
        });
        let result = match native {
            true => write,
            false => self.narrow(write, form),
        };
        let extras = also
            .into_iter()
            .zip(also_native)
            .map(|(v, (ok, want))| match ok {
                true => v,
                false => self.narrow(v, want),
            })
            .collect();
        if let Some(key) = key {
            self.shared.insert(key, write);
        }
        (result, extras)
    }

    /// The kept rows or state of `index`, made once.
    pub(crate) fn kept(&mut self, tree: &Tree, index: u32) -> Result<Val, Error> {
        if let Some(val) = self.kept.get(&index) {
            return Ok(*val);
        }
        let screen_base = (index & QSA_SCREEN_TAG != 0).then_some(index & !QSA_SCREEN_TAG);
        let lookup = screen_base.unwrap_or(index);
        let (len, room, info, form, packed) = match tree.kept_layout(lookup) {
            Some((t, layout, context)) => {
                let node = tree.node(t);
                let (all, kept_form) = if let Some(bk) = screen_base {
                    let mut sh = tree.fixed_kept(bk).ok_or(Unsupported::KeptRows)?;
                    sh.truncate(2);
                    sh.push(25);
                    (sh, form::U8_FORM)
                } else {
                    match &node.term {
                        crate::Term::Op(
                            tessera_graph::Op::GroupIndex(_)
                            | tessera_graph::Op::Qsa(_)
                            | tessera_graph::Op::Compact(_)
                            | tessera_graph::Op::CacheComp(_),
                        ) => {
                            let sh = tree.fixed_kept(lookup).ok_or(Unsupported::KeptRows)?;
                            (sh, tree.kept_row_form(lookup))
                        }
                        _ => (node.shape.clone(), node.form),
                    }
                };
                let width: usize = all[2..].iter().product();
                let sparse = tree.is_sparse_kept(lookup);
                let split = tree.index_rows.filter(|_| tree.has_sparse_kept());
                let split_idx = !sparse && split.is_some();
                let cap = match (split, sparse) {
                    (Some((kv_cap, _)), true) => Some(kv_cap),
                    (Some((_, idx_cap)), false) => Some(idx_cap),
                    (None, _) => tree.kept_rows,
                };
                let min_rows = if split.is_some() && sparse {
                    layout.page().unwrap_or(1) * 4
                } else {
                    context
                };
                let alloc = split.is_none().then_some(tree.kept_alloc_rows).flatten();
                let (rows, pool_pages) = match layout.page() {
                    Some(page) => {
                        let max_pages = match cap {
                            Some(cap) => cap.max(min_rows).div_ceil(page),
                            None => layout.rows(all[0], context) / page,
                        };
                        let pages =
                            alloc.map_or(max_pages, |a| a.max(page).div_ceil(page).min(max_pages));
                        (pages * page, pages)
                    }
                    None => (layout.rows(all[0], context), 0),
                };
                let room = rows * width;
                let entries = kept::entries(layout, all[0], context);
                if split_idx {
                    self.out.index_table = self.out.index_table.max(entries);
                    self.out.index_pool_pages = self.out.index_pool_pages.max(pool_pages);
                } else {
                    self.out.table = self.out.table.max(entries);
                    self.out.pool_pages = self.out.pool_pages.max(pool_pages);
                }
                let len: usize = all.iter().product();
                let interleaved = layout.name() == "interleaved";
                let page_rows = match (layout.page(), interleaved) {
                    (Some(page), _) => page as u32,
                    (None, true) => 1,
                    (None, false) => context as u32,
                };
                let info = KeptInfo {
                    slots: all[0] as u32,
                    context: context as u32,
                    width: width as u32,
                    page_rows,
                    interleaved,
                    sparse,
                    replicated: tree.kept_replicated(index),
                };
                (len, room, info, kept_form, pack_shape(&all, len))
            }
            None => {
                let all = tree.fixed_kept(index).ok_or(Unsupported::KeptRows)?;
                let len: usize = all.iter().product();
                let slots = all.first().copied().unwrap_or(1);
                let width = len / slots.max(1);
                let info = KeptInfo {
                    slots: slots as u32,
                    context: 1,
                    width: width as u32,
                    page_rows: 1,
                    interleaved: false,
                    sparse: false,
                    replicated: tree.kept_replicated(index),
                };
                (len, len, info, form::F32_FORM, pack_shape(&all, len))
            }
        };
        let val = self.value(len, Home::Kept { index, room, info }, EDGE, form, packed);
        self.kept.insert(index, val);
        Ok(val)
    }

    /// Writes new rows into kept rows by slot and position.
    pub(crate) fn append(
        &mut self,
        tree: &Tree,
        t: T,
        index: u32,
        args: [Val; 3],
    ) -> Result<Val, Error> {
        let write = self.kept(tree, index)?;
        let kernel = Scatter::at(tree, t, index).ok_or(Unsupported::KeptRows)?;
        let [rows, slots, positions] = args.map(|v| self.bring(v, EDGE));
        let rows = self.widen(rows, 0, &kernel);
        self.out.ops.push(Op {
            kernel: KernelRef::new(kernel),
            rule: "append",
            site: Some(graph_site(tree, self.labels, t)),
            reads: vec![rows, slots, positions],
            write,
            also: Vec::new(),
            counters: 0,
            covers: vec![tree.node(t).from],
            zone: EDGE,
        });
        Ok(write)
    }
}
