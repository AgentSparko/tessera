//! Wave32 argmax and fused norm-RoPE rules on ROCm.

use tessera_device::{Backend, cuda_prefixed, needs, rocm_rule};
use tessera_graph::{DType, Op, Order, Pairs, Stage, View};
use tessera_kernels::argmax::Entry;
use tessera_kernels::rope::{fused_norm, norm_inplace};
use tessera_lower::form::{F32_FORM, Load as Stored, plain, writable};
use tessera_lower::module::Target;
use tessera_lower::{
    Arg, Draft, GUESS, Home, Kernel, Launch, Load, Ops, Read, Shape, Source, Step, T, Term, Tree,
    load_key, sites,
};

tessera_lower::kernel_module! {
    file = "argmax.cu",
    base = tessera_kernels::argmax,
    rule = "rocm_argmax",
    row = Entry::new("rocm_argmax_row", "rocm_argmax_row"),
    part = Entry::new("rocm_argmax_part", "rocm_argmax_part"),
    fin = Entry::new("rocm_argmax_fin", "rocm_argmax_fin"),
    groups = 80,
    bf16 = true,
    guess = GUESS * 0.25,
}

tessera_device::device_module!(
    norm_rope_text = Rocm(
        "rocm_norm_rope.kernel",
        include_str!("argmax.cu"),
        &[("peaks.cuh", include_str!("peaks.cuh"))]
    )
);

tessera_kernel_registry::knob_table! {
    kernel "rocm_norm_rope" as NrTune;
    enable = 1, knob 0..=1;
    warps = 2, knob 1..=8;
    small_rows = 256, knob 0..=4096;
    min_pos_multi = 256, knob 1..=4096;
    otf_min_pos = 1024, knob 0..=65536;
    waves_per_eu, knob 1..=16, unset;
}

fn form_bf16(form: &dyn Stored) -> Option<bool> {
    match form.name() {
        "f32" => Some(false),
        "bf16" => Some(true),
        _ => None,
    }
}

fn bit_set(flags: u8, bit: u8) -> bool {
    (flags >> bit) & 1 != 0
}

fn elem_bytes(flags: u8, bit: u8) -> f64 {
    if bit_set(flags, bit) { 2.0 } else { 4.0 }
}

#[derive(Clone, Copy, Debug, Kernel)]
#[launch(
    name = "rocm_rope_angles",
    sizes = [self.positions, self.pairs, self.turned],
    work = self.positions * self.pairs,
    guess = GUESS * 0.2,
    needs = needs(Backend::Rocm, 0, 256),
    accepts = input == 0 && form.dtype() == DType::U32,
    emits = form.name() == F32_FORM.name(),
    source = angles_source(),
    launches = angles_launches,
    shape = Shape::grid(((self.positions * self.pairs).div_ceil(256), 1), 256),
    load = angles_load,
    load_key = load_key((self.positions, self.pairs, self.turned, self.freq_step.to_bits())),
    shared,
)]
struct RocmRopeAngles {
    positions: usize,
    pairs: usize,
    turned: usize,
    freq_step: f32,
}

fn angles_source() -> Source {
    Source::rocm(
        cuda_prefixed(
            norm_rope_text(),
            [("NR_ANGLES", 1usize), ("NR_ANG_THREADS", 256usize)],
        ),
        "rocm_rope_angles_k",
    )
}

fn angles_launches(k: &RocmRopeAngles, step: &Step) -> Vec<Launch> {
    vec![Launch {
        args: vec![
            step.read(0),
            step.out(),
            Arg::value(&(k.positions as u32)),
            Arg::value(&(k.pairs as u32)),
            Arg::value(&(k.turned as u32)),
            Arg::value(&k.freq_step),
        ],
        shape: Shape::grid(((k.positions * k.pairs).div_ceil(256), 1), 256),
    }]
}

fn angles_load(k: &RocmRopeAngles, _: usize) -> Option<Load> {
    let total = k.positions * k.pairs;
    Some(Load {
        threads: total.div_ceil(256) * 256,
        group: 256,
        group_bytes: 0.0,
        trips: 1.0,
        trip: Ops {
            float: 12.0,
            loads: 1.0,
            ..Ops::default()
        },
        reads: vec![(4 * k.positions) as f64],
        written: (8 * total) as f64,
        flight: 8.0,
    })
}

#[derive(Clone, Copy, Debug)]
struct NrSpec {
    positions: usize,
    heads: usize,
    width: usize,
    turned: usize,
    src_stride: usize,
    col_off: usize,
    warps: usize,
    ppl: u8,
    multi: bool,
    otf: bool,
    adjacent: bool,
    weighted: bool,
    /// Bitmask: bit0=x, bit1=w, bit2=out BF16 flags.
    flags: u8,
    eps: f32,
    freq_step: f32,
    waves: Option<usize>,
}

impl NrSpec {
    fn work_warps(self) -> usize {
        if self.multi {
            self.positions
        } else {
            self.positions * self.heads
        }
    }

    fn grid_shape(self) -> Shape {
        Shape::grid((self.work_warps().div_ceil(self.warps), 1), self.warps * 32)
    }

    fn key(self, inplace: bool) -> u64 {
        load_key((
            (
                inplace,
                self.positions,
                self.heads,
                self.width,
                self.turned,
                self.src_stride,
                self.col_off,
                self.warps,
            ),
            (
                self.ppl,
                self.multi,
                self.otf,
                self.adjacent,
                self.weighted,
                self.flags,
                self.eps.to_bits(),
                self.freq_step.to_bits(),
                self.waves,
            ),
        ))
    }

    fn accepts(self, input: usize, form: &dyn Stored) -> bool {
        match input {
            0 => form_bf16(form) == Some(bit_set(self.flags, 0)),
            1 if self.otf => form.dtype() == DType::U32,
            1 => form.name() == F32_FORM.name(),
            2 if self.weighted => form_bf16(form) == Some(bit_set(self.flags, 1)),
            _ => false,
        }
    }

    fn emits(self, form: &dyn Stored) -> bool {
        form_bf16(form) == Some(bit_set(self.flags, 2))
    }

    fn source(self, inplace: bool) -> Source {
        let defs = [
            Some(("NR_MODE", if inplace { 2 } else { 1 })),
            Some(("NR_WARPS", self.warps)),
            Some(("NR_MULTI", usize::from(self.multi))),
            Some(("NR_OTF", usize::from(self.otf))),
            Some(("NR_PPL", usize::from(self.ppl))),
            Some(("NR_ADJ", usize::from(self.adjacent))),
            Some(("NR_WGT", usize::from(self.weighted))),
            Some(("NR_X_BF16", usize::from(bit_set(self.flags, 0)))),
            Some(("NR_W_BF16", usize::from(bit_set(self.flags, 1)))),
            Some(("NR_Y_BF16", usize::from(bit_set(self.flags, 2)))),
            self.waves.map(|w| ("NR_WAVES", w)),
        ];
        Source::rocm(
            cuda_prefixed(norm_rope_text(), defs.into_iter().flatten()),
            "rocm_norm_rope_k",
        )
    }

    fn launches(self, step: &Step, inplace: bool) -> Vec<Launch> {
        let x = if inplace { step.out() } else { step.read(0) };
        let aux = step.read(1);
        let w = if self.weighted {
            step.read(2)
        } else {
            x.clone()
        };
        vec![Launch {
            args: vec![
                x,
                aux,
                w,
                step.out(),
                Arg::value(&(self.positions as u32)),
                Arg::value(&(self.heads as u32)),
                Arg::value(&(self.width as u32)),
                Arg::value(&(self.turned as u32)),
                Arg::value(&(self.src_stride as u32)),
                Arg::value(&(self.col_off as u32)),
                Arg::value(&self.eps),
                Arg::value(&self.freq_step),
            ],
            shape: self.grid_shape(),
        }]
    }

    fn load(self) -> Option<Load> {
        let elems = (self.positions * self.heads * self.width) as f64;
        let aux_bytes = if self.otf {
            (4 * self.positions) as f64
        } else {
            (4 * self.positions * self.width) as f64
        };
        let mut reads = vec![elems * elem_bytes(self.flags, 0), aux_bytes];
        if self.weighted {
            reads.push(self.width as f64 * elem_bytes(self.flags, 1));
        }
        let trips = if self.ppl > 0 {
            if self.multi { self.heads as f64 } else { 1.0 }
        } else {
            (self.width as f64 / 32.0).ceil().max(1.0)
        };
        Some(Load {
            threads: self.work_warps().div_ceil(self.warps) * self.warps * 32,
            group: self.warps * 32,
            group_bytes: 0.0,
            trips,
            trip: Ops {
                float: 6.0,
                loads: if self.weighted { 3.0 } else { 2.0 },
                ..Ops::default()
            },
            reads,
            written: elems * elem_bytes(self.flags, 2),
            flight: 16.0,
        })
    }
}

#[derive(Clone, Copy, Debug, Kernel)]
#[launch(
    name = if self.0.weighted { "rocm_norm_rope" } else { "rocm_rms_rope" },
    sizes = [self.0.positions, self.0.heads, self.0.width, usize::from(self.0.ppl)],
    work = self.0.positions * self.0.heads * self.0.width,
    guess = GUESS * 0.2,
    order = Order::PerConfig,
    needs = needs(Backend::Rocm, 0, self.0.warps * 32),
    accepts = self.0.accepts(input, form),
    emits = self.0.emits(form),
    source = self.0.source(false),
    launches = nr_launches_oob,
    shape = self.0.grid_shape(),
    load = nr_load_oob,
    load_key = self.0.key(false),
)]
struct RocmNormRope(NrSpec);

#[derive(Clone, Copy, Debug, Kernel)]
#[launch(
    name = if self.0.weighted { "rocm_norm_rope_ip" } else { "rocm_rms_rope_ip" },
    sizes = [self.0.positions, self.0.heads, self.0.width, usize::from(self.0.ppl)],
    work = self.0.positions * self.0.heads * self.0.width,
    guess = GUESS * 0.2,
    order = Order::PerConfig,
    needs = needs(Backend::Rocm, 0, self.0.warps * 32),
    accepts = self.0.accepts(input, form),
    emits = self.0.emits(form),
    source = self.0.source(true),
    launches = nr_launches_ip,
    shape = self.0.grid_shape(),
    load = nr_load_ip,
    load_key = self.0.key(true),
    overwrites,
)]
struct RocmNormRopeInplace(NrSpec);

fn nr_launches_oob(k: &RocmNormRope, step: &Step) -> Vec<Launch> {
    k.0.launches(step, false)
}

fn nr_launches_ip(k: &RocmNormRopeInplace, step: &Step) -> Vec<Launch> {
    k.0.launches(step, true)
}

fn nr_load_oob(k: &RocmNormRope, _: usize) -> Option<Load> {
    k.0.load()
}

fn nr_load_ip(k: &RocmNormRopeInplace, _: usize) -> Option<Load> {
    k.0.load()
}

fn peel_row_slice(
    tree: &Tree,
    mut cur: T,
    positions: usize,
    row_elems: usize,
) -> Option<(T, usize, usize)> {
    while !tree.root(cur) && matches!(tree.node(cur).term, Term::Op(Op::View(View::Reshape(_)))) {
        cur = tree.node(cur).args[0];
    }
    if tree.root(cur) {
        return None;
    }
    let Term::Op(Op::View(View::Slice { axis, start, .. })) = &tree.node(cur).term else {
        return None;
    };
    let src = tree.node(cur).args[0];
    let src_node = tree.node(src);
    if !src_node.form.dtype().is_float()
        || matches!(src_node.term, Term::Leaf(Home::Weight(_) | Home::Part(..)))
    {
        return None;
    }
    let ax = *axis as usize;
    let outer: usize = src_node.shape[..ax].iter().product();
    let inner: usize = src_node.shape[ax + 1..].iter().product();
    let start = tree.eval(start)? as usize;
    if outer != positions || tree.elements(cur) != positions * row_elems {
        return None;
    }
    Some((src, src_node.shape[ax] * inner, start * inner))
}

fn pick_ppl(adjacent: bool, width: usize, src_stride: usize, col_off: usize) -> u8 {
    if adjacent {
        return 0;
    }
    let ppl = match width {
        128 => 2usize,
        256 => 4,
        512 => 8,
        _ => return 0,
    };
    if src_stride.is_multiple_of(ppl) && col_off.is_multiple_of(ppl) {
        ppl as u8
    } else {
        0
    }
}

fn eval_rocm_norm_rope(tree: &Tree, at: T) -> Option<Result<Vec<Draft>, String>> {
    let sites::Stage {
        stage: Stage::Rope {
            theta,
            pairs,
            turned,
        },
        x,
        operand: Some((pos, positions)),
        len,
        width,
    } = tree.site(at)?
    else {
        return None;
    };
    if positions == 0 || width == 0 || !width.is_multiple_of(2) {
        return None;
    }
    if tree.node(pos).form.dtype() != DType::U32
        || tree.readers_of(x).len() != 1
        || tree.compute_at(x) != tree.compute_at(at)
    {
        return None;
    }
    let heads = len / (positions * width);
    if heads == 0 || positions * heads > (u32::MAX as usize) - 8 || width > u32::MAX as usize {
        return None;
    }
    let (normed, weight, eps) = fused_norm(tree, x, width)?;
    let target = Target {
        rows: (positions * heads) as u64,
        chip: &tree.chip,
    };
    let tune = NrTune::at(&tree.knobs, target);
    if tune.enable() == 0 {
        return None;
    }
    let out_form = writable(tree.node(at).form);
    let normed_form = plain(tree.node(normed).form);
    let inplace = norm_inplace(tree, normed, normed_form, out_form);
    let row_elems = heads * width;
    let (src, src_stride, col_off) = if inplace {
        (normed, row_elems, 0)
    } else {
        peel_row_slice(tree, normed, positions, row_elems).unwrap_or((normed, row_elems, 0))
    };
    if src_stride > u32::MAX as usize || col_off > u32::MAX as usize {
        return None;
    }
    let x_bf = form_bf16(plain(tree.node(src).form))?;
    let w_bf = match weight {
        Some(w) => form_bf16(plain(tree.node(w).form))?,
        None => false,
    };
    let y_bf = form_bf16(out_form)?;
    let flags = u8::from(x_bf) | (u8::from(w_bf) << 1) | (u8::from(y_bf) << 2);
    let adjacent = pairs == Pairs::Adjacent;
    let ppl = pick_ppl(adjacent, width, src_stride, col_off);
    let multi = ppl > 0 && heads > 1 && positions >= tune.min_pos_multi();
    let work_warps = if multi { positions } else { positions * heads };
    let warps = if work_warps <= tune.small_rows() {
        1
    } else {
        tune.warps()
    };
    let half = width / 2;
    let turned = turned.map_or(half, |t| (t as usize).min(half));
    let freq_step = (-2.0 * f64::from(theta).log2() / width as f64) as f32;
    let otf = positions >= tune.otf_min_pos();
    let spec = NrSpec {
        positions,
        heads,
        width,
        turned,
        src_stride,
        col_off,
        warps,
        ppl,
        multi,
        otf,
        adjacent,
        weighted: weight.is_some(),
        flags,
        eps,
        freq_step,
        waves: tune.waves_per_eu(),
    };
    let aux_read = if otf { Read::Node(pos) } else { Read::Draft(0) };
    let mut reads = vec![Read::Node(src), aux_read];
    reads.extend(weight.map(Read::Node));
    let norm_rope = if inplace {
        Draft::new(RocmNormRopeInplace(spec), reads, len)
    } else {
        Draft::new(RocmNormRope(spec), reads, len)
    };
    if otf {
        return Some(Ok(vec![norm_rope]));
    }
    let angles = RocmRopeAngles {
        positions,
        pairs: half,
        turned,
        freq_step,
    };
    Some(Ok(vec![
        Draft::new(angles, [Read::Node(pos)], positions * width),
        norm_rope,
    ]))
}

rocm_rule!("rocm_norm_rope", check = eval_rocm_norm_rope);
