//! Vectorized multi-head CUDA RMSNorm + half-split RoPE.

use tessera_device::{Backend, cuda_prefixed, cuda_rule, io_defs, needs};
use tessera_graph::{DType, Op, Order, Pairs, Stage, View};
use tessera_lower::form::{Load as Stored, plain, writable};
use tessera_lower::{
    Arg, ByBackend, Draft, Kernel, Launch, Load, Needs, Ops, Read, Shape, Source, Step, T, Term,
    Tree, load_key, sites,
};

const ENTRY: &str = "norm_rope_cuda_v2";

tessera_device::device_module!(norm_rope_text = Cuda("norm_rope.cu", include_str!("norm_rope.cu")));

tessera_lower::knob_table! {
    kernel "norm_rope_cuda" as NormRopeTune;
    enable = 1, knob 0..=1;
    warps = 8, knob 1..=16;
    min_pos_multi = 64, knob 1..=4096;
    min_blocks, knob 1..=12, unset;
    warps = 4, rows 1..=256;
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
struct Spec {
    positions: usize,
    heads: usize,
    width: usize,
    turned: usize,
    h_per_warp: usize,
    warps: usize,
    eps_bits: u32,
    theta_bits: u32,
    scale_bits: u32,
    weighted: bool,
    x_bf16: bool,
    w_bf16: bool,
    y_bf16: bool,
    min_blocks: Option<u32>,
}

impl Spec {
    fn chunks(self) -> usize {
        match self.width {
            256 => 1,
            512 => 2,
            _ => 0,
        }
    }

    fn log2_step(self) -> f32 {
        let theta = f32::from_bits(self.theta_bits) as f64;
        (-2.0 * theta.log2() / self.width as f64) as f32
    }

    fn needs(self) -> Needs {
        needs(Backend::Cuda, 0, 32 * self.warps)
    }

    fn source(self) -> Source {
        let chunks = self.chunks();
        let default_blk = if chunks == 2 { 4 } else { 6 };
        let blk = self.min_blocks.map_or(default_blk, |v| v as usize);
        let defs = [
            ("NR_CHUNKS", chunks),
            ("NR_WEIGHTED", usize::from(self.weighted)),
            ("NR_W_BF16", usize::from(self.w_bf16)),
            ("NR_WARPS", self.warps),
            ("NR_MIN_BLOCKS", blk),
        ];
        let text = cuda_prefixed(
            norm_rope_text(),
            io_defs(defs, self.x_bf16, self.y_bf16, false),
        );
        Source::Fixed {
            text: ByBackend::from_fn(|_| text),
            entry: ENTRY,
        }
    }

    fn accepts(self, input: usize, form: &dyn Stored) -> bool {
        let io = |bf16| if bf16 { "bf16" } else { "f32" };
        match input {
            0 => form.name() == io(self.x_bf16),
            1 => form.dtype() == DType::U32,
            2 if self.weighted => form.name() == io(self.w_bf16),
            _ => false,
        }
    }

    fn emits(self, form: &dyn Stored) -> bool {
        form.name() == if self.y_bf16 { "bf16" } else { "f32" }
    }

    fn launches(self, step: &Step, in_place: bool) -> Vec<Launch> {
        let groups = self.heads.div_ceil(self.h_per_warp);
        let total_warps = self.positions * groups;
        let blocks = total_warps.div_ceil(self.warps);
        let x_arg = if in_place { step.out() } else { step.read(0) };
        let w_arg = if self.weighted {
            step.read(2)
        } else {
            step.read(0)
        };
        let eps = f32::from_bits(self.eps_bits);
        let step_f = self.log2_step();
        let args = vec![
            x_arg,
            step.read(1),
            w_arg,
            step.out(),
            Arg::count(self.positions),
            Arg::count(self.heads),
            Arg::count(self.width),
            Arg::count(self.turned),
            Arg::count(self.h_per_warp),
            Arg::value(&eps),
            Arg::value(&step_f),
            Arg::value(&f32::from_bits(self.scale_bits)),
        ];
        vec![Launch {
            args,
            shape: Shape::grid((blocks, 1), 32 * self.warps),
        }]
    }

    fn load(self) -> Option<Load> {
        let groups = self.heads.div_ceil(self.h_per_warp);
        let threads = self.positions * groups * 32;
        let elems = self.positions * self.heads * self.width;
        let x_bytes = (if self.x_bf16 { 2 } else { 4 } * elems) as f64;
        let y_bytes = (if self.y_bf16 { 2 } else { 4 } * elems) as f64;
        let mut reads = vec![x_bytes, (4 * self.positions) as f64];
        if self.weighted {
            reads.push((if self.w_bf16 { 2 } else { 4 } * self.width) as f64);
        }
        Some(Load {
            threads,
            group: 32 * self.warps,
            trips: self.h_per_warp as f64,
            trip: Ops {
                float: (4 * self.width / 32) as f64,
                special: 4.0,
                loads: 2.0,
                ..Ops::default()
            },
            reads,
            written: y_bytes,
            flight: 64.0,
            ..Load::default()
        })
    }
}

#[derive(Clone, Copy, Debug, Kernel)]
#[launch(
    name = if self.0.weighted { "norm_rope_cuda" } else { "rms_rope_cuda" },
    sizes = [self.0.positions, self.0.heads, self.0.width, self.0.turned],
    work = self.0.positions * self.0.heads * self.0.width,
    accepts = self.0.accepts(input, form),
    emits = self.0.emits(form),
    needs = self.0.needs(),
    order = Order::PerConfig,
    source = self.0.source(),
    launches = self.0.launches(step, true),
    load = self.0.load(),
    load_key = load_key((self.0, true)),
    overwrites,
    unproven,
)]
struct NormRopeInplace(Spec);

#[derive(Clone, Copy, Debug, Kernel)]
#[launch(
    name = if self.0.weighted { "norm_rope_cuda_out" } else { "rms_rope_cuda_out" },
    sizes = [self.0.positions, self.0.heads, self.0.width, self.0.turned],
    work = self.0.positions * self.0.heads * self.0.width,
    accepts = self.0.accepts(input, form),
    emits = self.0.emits(form),
    needs = self.0.needs(),
    order = Order::PerConfig,
    source = self.0.source(),
    launches = self.0.launches(step, false),
    load = self.0.load(),
    load_key = load_key((self.0, false)),
    unproven,
)]
struct NormRopeOut(Spec);

fn is_io_bf16(form: &dyn Stored) -> Option<bool> {
    match form.name() {
        "bf16" => Some(true),
        "f32" => Some(false),
        _ => None,
    }
}

fn can_inplace(tree: &Tree, mut base: T, x_bf16: bool, y_bf16: bool) -> bool {
    if x_bf16 != y_bf16 || tree.root(base) {
        return false;
    }
    while !tree.root(base) && matches!(tree.node(base).term, Term::Op(Op::View(View::Reshape(_)))) {
        base = tree.node(base).args[0];
    }
    !tree.root(base) && !matches!(tree.node(base).term, Term::Leaf(_))
}

fn check(tree: &Tree, at: T) -> Option<Result<Vec<Draft>, String>> {
    let sites::Stage {
        stage:
            Stage::Rope {
                theta,
                pairs: Pairs::Halves,
                turned,
            },
        x,
        operand: Some((op, positions)),
        len,
        width,
    } = tree.site(at)?
    else {
        return None;
    };
    if positions == 0 || width == 0 || !width.is_multiple_of(8) || tree.root(x) {
        return None;
    }
    let (norm_id, scale) = match tree.node(x).term {
        Term::Stage(Stage::Scale(s)) if s.is_finite() && !tree.root(tree.node(x).args[0]) => {
            (tree.node(x).args[0], s)
        }
        _ => (x, 1.0),
    };
    let norm = tree.node(norm_id);
    if norm.shape.last() != Some(&width) {
        return None;
    }
    let (src, weight, eps) = match norm.term {
        Term::Stage(Stage::RmsNorm { eps }) => (norm.args[0], Some(norm.args[1]), eps),
        Term::Stage(Stage::Rms { eps }) => (norm.args[0], None, eps),
        _ => return None,
    };
    let x_bf16 = is_io_bf16(plain(tree.node(src).form))?;
    let y_bf16 = is_io_bf16(writable(tree.node(at).form))?;
    let w_bf16 = match weight {
        Some(w) => is_io_bf16(plain(tree.node(w).form))?,
        None => false,
    };
    let tune = NormRopeTune::at(&tree.knobs, tessera_lower::plan_target(tree, positions));
    if tune.enable() == 0 {
        return None;
    }
    let heads = len / (positions * width);
    if heads == 0 || heads * positions * width != len {
        return None;
    }
    let h_per_warp = if positions >= tune.min_pos_multi() {
        heads
    } else {
        1
    };
    let spec = Spec {
        positions,
        heads,
        width,
        turned: turned.map_or(width / 2, |t| t as usize),
        h_per_warp,
        warps: tune.warps(),
        eps_bits: eps.to_bits(),
        theta_bits: theta.to_bits(),
        scale_bits: scale.to_bits(),
        weighted: weight.is_some(),
        x_bf16,
        w_bf16,
        y_bf16,
        min_blocks: tune.min_blocks().map(|v| v as u32),
    };
    let mut reads = vec![Read::Node(src), Read::Node(op)];
    reads.extend(weight.map(Read::Node));
    let draft = if can_inplace(tree, src, x_bf16, y_bf16) {
        Draft::new(NormRopeInplace(spec), reads, len)
    } else {
        Draft::new(NormRopeOut(spec), reads, len)
    };
    Some(Ok(vec![draft]))
}

cuda_rule!("norm_rope_cuda", check = check);
