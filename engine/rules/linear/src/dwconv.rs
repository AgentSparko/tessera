//! Depthwise 2D convolution site matching over gathered neighbours.

use tessera_graph::{Act, DimExpr, Op, Select, Stage, View};
use tessera_lower::form::Load as Stored;
use tessera_lower::{Arg, Launch, Load, Shape, Step, T, Term, Tree};

/// Gathered-neighbour depthwise conv with optional bias, SiLU, and residual.
#[derive(Clone, Copy, Debug)]
pub struct DwConv {
    pub src: T,
    pub ids: T,
    pub w: T,
    pub bias: Option<T>,
    pub resid: Option<T>,
    pub silu: bool,
    pub batch: usize,
    pub in_pixels: usize,
    pub pixels: usize,
    pub channels: usize,
    pub taps: usize,
}

impl DwConv {
    /// Reads in kernel argument order: `src, ids, w, [bias], [resid]`.
    pub fn reads(&self) -> Vec<T> {
        [self.src, self.ids, self.w]
            .into_iter()
            .chain(self.bias)
            .chain(self.resid)
            .collect()
    }

    /// Plain float format code: 0=f32, 1=bf16, 2=f16.
    pub fn fmt(form: &dyn Stored) -> Option<u32> {
        match form.name() {
            "f32" => Some(0),
            "bf16" => Some(1),
            "f16" => Some(2),
            _ => None,
        }
    }

    /// Element byte width for plain float forms.
    pub fn elem_bytes(form: &dyn Stored) -> usize {
        if form.name() == "f32" { 4 } else { 2 }
    }
}

fn peel_view(tree: &Tree, t: T, want: &View) -> Option<T> {
    let n = tree.node(t);
    (n.term == Term::Op(Op::View(want.clone()))).then(|| n.args[0])
}

/// Peels `permute([2, 0, 1, 3])(gather(permute([1, 0, 2])(src), ids))`.
fn peel_gather(tree: &Tree, at: T) -> Option<(T, T, [usize; 5])> {
    let g_t = peel_view(tree, at, &View::Permute(vec![2, 0, 1, 3]))?;
    if tree.root(g_t) {
        return None;
    }
    let g = tree.node(g_t);
    if g.term != Term::Op(Op::Select(Select::Gather)) || tree.root(g.args[0]) {
        return None;
    }
    let src = peel_view(tree, g.args[0], &View::Permute(vec![1, 0, 2]))?;
    let mut ids = g.args[1];
    let [batch, in_pixels, channels] = tree.node(src).shape[..] else {
        return None;
    };
    let [pixels, taps] = tree.node(ids).shape[..] else {
        return None;
    };
    if !tree.root(ids)
        && matches!(
            &tree.node(ids).term,
            Term::Op(Op::View(View::Slice { axis: 0, start, .. })) if *start == DimExpr::Const(0)
        )
        && let base = tree.node(ids).args[0]
        && let [cap, bt] = tree.node(base).shape[..]
        && bt == taps
        && cap >= pixels
    {
        ids = base;
    }
    let dims = [batch, in_pixels, pixels, channels, taps];
    let form = tree.node(src).form;
    let ok = dims.iter().all(|&v| v > 0) && form.dtype().is_float() && form.block() == 1;
    ok.then_some((src, ids, dims))
}

fn peel_core(tree: &Tree, at: T) -> Option<(T, T, T, [usize; 5])> {
    let Term::Stage(Stage::Scale(factor)) = tree.node(at).term else {
        return None;
    };
    let mean_t = *tree.node(at).args.first()?;
    if tree.root(mean_t) || tree.node(mean_t).term != Term::Op(Op::Mean(2)) {
        return None;
    }
    let mul_t = *tree.node(mean_t).args.first()?;
    let mul = tree.node(mul_t);
    if tree.root(mul_t) || mul.term != Term::Stage(Stage::Mul) {
        return None;
    }
    let [a, b] = mul.args[..] else {
        return None;
    };
    for (p2, w) in [(a, b), (b, a)] {
        if p2 == w || tree.root(p2) {
            continue;
        }
        let Some((src, ids, dims)) = peel_gather(tree, p2) else {
            continue;
        };
        let [_, _, _, channels, taps] = dims;
        let wn = tree.node(w);
        if wn.shape == [taps, channels]
            && wn.form.dtype().is_float()
            && wn.form.block() == 1
            && (factor - taps as f32).abs() <= 1e-4
        {
            return Some((src, ids, w, dims));
        }
    }
    None
}

fn make_dw(
    src: T,
    ids: T,
    w: T,
    bias: Option<T>,
    resid: Option<T>,
    silu: bool,
    dims: [usize; 5],
) -> DwConv {
    let [batch, in_pixels, pixels, channels, taps] = dims;
    DwConv {
        src,
        ids,
        w,
        bias,
        resid,
        silu,
        batch,
        in_pixels,
        pixels,
        channels,
        taps,
    }
}

fn match_dw_body(tree: &Tree, at: T) -> Option<DwConv> {
    let out = tree.node(at);
    if !out.form.dtype().is_float() || out.form.block() != 1 {
        return None;
    }
    let (silu, cur) = match out.term {
        Term::Stage(Stage::Act(Act::Silu)) => {
            let inner = *out.args.first()?;
            if tree.root(inner) {
                return None;
            }
            (true, inner)
        }
        _ => (false, at),
    };
    if let Some((src, ids, w, dims)) = peel_core(tree, cur) {
        return Some(make_dw(src, ids, w, None, None, silu, dims));
    }
    let node = tree.node(cur);
    if node.term != Term::Stage(Stage::Add) {
        return None;
    }
    let [a, b] = node.args[..] else {
        return None;
    };
    for (inner, bias) in [(a, b), (b, a)] {
        if inner == bias || tree.root(inner) {
            continue;
        }
        let Some((src, ids, w, dims)) = peel_core(tree, inner) else {
            continue;
        };
        let channels = dims[3];
        let bn = tree.node(bias);
        if tree.elements(bias) == channels
            && bn.shape.last() == Some(&channels)
            && bn.form.dtype().is_float()
            && bn.form.block() == 1
        {
            return Some(make_dw(src, ids, w, Some(bias), None, silu, dims));
        }
    }
    None
}

/// Matches depthwise conv over gathered neighbours at `at`.
pub fn find_dwconv(tree: &Tree, at: T) -> Option<DwConv> {
    if let Some(dw) = match_dw_body(tree, at) {
        return Some(dw);
    }
    let out = tree.node(at);
    if out.term != Term::Stage(Stage::Add) || !out.form.dtype().is_float() || out.form.block() != 1
    {
        return None;
    }
    let [a, b] = out.args[..] else {
        return None;
    };
    let total = tree.elements(at);
    for (inner, resid) in [(a, b), (b, a)] {
        if inner == resid || tree.root(inner) {
            continue;
        }
        let rn = tree.node(resid);
        if tree.elements(resid) != total
            || rn.shape != out.shape
            || !rn.form.dtype().is_float()
            || rn.form.block() != 1
        {
            continue;
        }
        if let Some(mut dw) = match_dw_body(tree, inner) {
            dw.resid = Some(resid);
            return Some(dw);
        }
    }
    None
}

/// Shared device depthwise-conv descriptor for CUDA, Metal, and ROCm.
#[derive(Clone, Copy, Debug)]
pub struct DwSpec {
    pub batch: usize,
    pub in_pixels: usize,
    pub pixels: usize,
    pub channels: usize,
    pub taps: usize,
    pub flags: u32,
    /// `[x, w, bias_or_x, resid_or_x, y]` forms.
    pub forms: [&'static dyn Stored; 5],
}

impl DwSpec {
    pub fn total(&self) -> usize {
        self.batch * self.pixels * self.channels
    }

    pub fn out_form(&self) -> &'static dyn Stored {
        self.forms[4]
    }

    pub fn key(&self) -> (usize, usize, usize, usize, usize, u32) {
        (
            self.batch,
            self.in_pixels,
            self.pixels,
            self.channels,
            self.taps,
            self.flags,
        )
    }

    pub fn accepts(&self, input: usize, form: &dyn Stored) -> bool {
        let has_b = (self.flags & 256) != 0;
        let has_r = (self.flags & 1024) != 0;
        let r_slot = 3 + usize::from(has_b);
        match input {
            0 => form.name() == self.forms[0].name(),
            1 => !form.narrow(),
            2 => form.name() == self.forms[1].name(),
            3 if has_b => form.name() == self.forms[2].name(),
            i if has_r && i == r_slot => form.name() == self.forms[3].name(),
            _ => false,
        }
    }

    pub fn load(&self, threads: usize) -> Option<Load> {
        let total = self.total();
        let mut reads = vec![
            (DwConv::elem_bytes(self.forms[0]) * self.batch * self.in_pixels * self.channels)
                as f64,
            (4 * self.pixels * self.taps) as f64,
            (DwConv::elem_bytes(self.forms[1]) * self.taps * self.channels) as f64,
        ];
        if (self.flags & 256) != 0 {
            reads.push((DwConv::elem_bytes(self.forms[2]) * self.channels) as f64);
        }
        if (self.flags & 1024) != 0 {
            reads.push((DwConv::elem_bytes(self.forms[3]) * total) as f64);
        }
        Some(Load {
            threads: total.div_ceil(threads) * threads,
            group: threads,
            trips: self.taps as f64,
            reads,
            written: (DwConv::elem_bytes(self.forms[4]) * total) as f64,
            flight: threads as f64,
            ..Load::default()
        })
    }

    pub fn launches(&self, step: &Step, threads: usize) -> Vec<Launch> {
        let total = self.total();
        let has_b = (self.flags & 256) != 0;
        let has_r = (self.flags & 1024) != 0;
        let bias = step.read(if has_b { 3 } else { 0 });
        let resid = step.read(if has_r { 3 + usize::from(has_b) } else { 0 });
        let args = vec![
            step.read(0),
            step.read(1),
            step.read(2),
            bias,
            resid,
            step.out(),
            Arg::count(total),
            Arg::count(self.pixels),
            Arg::count(self.in_pixels),
            Arg::count(self.channels),
            Arg::count(self.taps),
            Arg::value(&self.flags),
        ];
        vec![Launch {
            args,
            shape: Shape::grid((total.div_ceil(threads), 1), threads),
        }]
    }
}

/// Matches a device-compatible depthwise conv and returns `(spec, reads)`.
pub fn dwconv_spec(tree: &Tree, at: T) -> Option<(DwSpec, Vec<T>)> {
    let dw = find_dwconv(tree, at)?;
    let total = dw.batch.checked_mul(dw.pixels)?.checked_mul(dw.channels)?;
    if u32::try_from(total).is_err()
        || u32::try_from(dw.in_pixels).is_err()
        || u32::try_from(dw.taps).is_err()
    {
        return None;
    }
    let xf = tree.node(dw.src).form;
    let wf = tree.node(dw.w).form;
    let yf = tree.node(at).form;
    let bf = dw.bias.map_or(xf, |b| tree.node(b).form);
    let rf = dw.resid.map_or(xf, |r| tree.node(r).form);
    let flags = DwConv::fmt(xf)?
        | (DwConv::fmt(wf)? << 2)
        | (DwConv::fmt(bf)? << 4)
        | (DwConv::fmt(yf)? << 6)
        | if dw.bias.is_some() { 256 } else { 0 }
        | if dw.silu { 512 } else { 0 }
        | if dw.resid.is_some() { 1024 } else { 0 }
        | (DwConv::fmt(rf)? << 11);
    let spec = DwSpec {
        batch: dw.batch,
        in_pixels: dw.in_pixels,
        pixels: dw.pixels,
        channels: dw.channels,
        taps: dw.taps,
        flags,
        forms: [xf, wf, bf, rf, yf],
    };
    Some((spec, dw.reads()))
}
