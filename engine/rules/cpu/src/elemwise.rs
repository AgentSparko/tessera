//! Native SIMD CPU elementwise rule (`Add`, `Scale`, `MulScalar`, `Add+MulScalar`).

use tessera_codegen::prelude::*;
use tessera_graph::Stage;
use tessera_lower::{
    Arg, Draft, GUESS, Kernel, Launch, Shape, Source, Step, T, Term, Tree, ZoneKind,
};

const MODE_ADD: u32 = 0;
const MODE_SCALE: u32 = 1;
const MODE_MUL_SCALAR: u32 = 2;
const MODE_ADD_MUL_SCALAR: u32 = 3;

/// Native CPU entry signature for vector elementwise ops.
#[kernel]
fn cpu_elemwise(
    a: Buf<F32>,
    b: Buf<F32>,
    s: Buf<F32>,
    out: BufMut<F32>,
    len: u32,
    strip: u32,
    scale: f32,
    mode: u32,
) {
    if gid() >= len + strip + mode + (a[0] + b[0] + s[0] + out[0] + scale) as u32 {
        return;
    }
}

tessera_lower::knob_table! {
    kernel "cpu_elemwise" as ElemTune;
    par_elems = 524_288, knob 16_384..=4_194_304;
    chunk_elems = 65_536, knob 1_024..=262_144;
}

/// Vector `Add`, `Scale`, `MulScalar`, or fused `Add + MulScalar` on CPU.
#[derive(Clone, Copy, Debug, Kernel)]
#[launch(
    crate = tessera_lower,
    name = "cpu_elemwise",
    sizes = [self.len],
    work = self.len * if self.mode == MODE_ADD_MUL_SCALAR { 2 } else { 1 },
    guess = GUESS / 8.0,
    runs_on = ZoneKind::Cpu,
    accepts = form.name() == "f32",
    source = Source::named(cpu_elemwise_ir(), "cpu_elemwise"),
    launches = elem_launches,
)]
struct CpuElemwise {
    len: usize,
    strip: usize,
    scale: f32,
    mode: u32,
}

fn elem_launches(k: &CpuElemwise, step: &Step) -> Vec<Launch> {
    let strip = k.strip.max(1);
    let shape = Shape::Grid {
        across: k.len.div_ceil(strip),
        down: 1,
        threads: 1,
    };
    let (b, s) = match k.mode {
        MODE_ADD => (step.read(1), step.read(0)),
        MODE_SCALE => (step.read(0), step.read(0)),
        MODE_MUL_SCALAR => (step.read(0), step.read(1)),
        _ => (step.read(1), step.read(2)),
    };
    let args = vec![
        step.read(0),
        b,
        s,
        step.out(),
        Arg::count(k.len),
        Arg::count(strip),
        Arg::value(&k.scale),
        Arg::count(k.mode as usize),
    ];
    vec![Launch { args, shape }]
}

fn f32_len(tree: &Tree, id: T, len: usize) -> bool {
    tree.elements(id) == len && tree.node(id).form.name() == "f32"
}

fn propose(tree: &Tree, at: T) -> Option<Vec<Draft>> {
    let node = tree.node(at);
    if node.form.name() != "f32" {
        return None;
    }
    let len = tree.elements(at);
    if len == 0 {
        return None;
    }
    let target = tessera_lower::module::Target {
        rows: len as u64,
        chip: &tree.chip,
    };
    let tune = ElemTune::at(&tree.knobs, target);
    let strip = if len < tune.par_elems() {
        len.max(1)
    } else {
        tune.chunk_elems().max(1024)
    };
    let mk = |reads: Vec<T>, scale: f32, mode: u32| {
        let kernel = CpuElemwise {
            len,
            strip,
            scale,
            mode,
        };
        Some(vec![Draft::new(kernel, reads, len)])
    };
    match node.term {
        Term::Stage(Stage::Add) => {
            let &[a, b] = node.args.as_slice() else {
                return None;
            };
            (f32_len(tree, a, len) && f32_len(tree, b, len))
                .then(|| mk(vec![a, b], 1.0, MODE_ADD))?
        }
        Term::Stage(Stage::Scale(c)) => {
            let &[a] = node.args.as_slice() else {
                return None;
            };
            f32_len(tree, a, len).then(|| mk(vec![a], c, MODE_SCALE))?
        }
        Term::Stage(Stage::Mul) => {
            let &[x, y] = node.args.as_slice() else {
                return None;
            };
            let (vec_in, sc) = if f32_len(tree, x, len) && f32_len(tree, y, 1) {
                (x, y)
            } else if f32_len(tree, y, len) && f32_len(tree, x, 1) {
                (y, x)
            } else {
                return None;
            };
            let vn = tree.node(vec_in);
            if !tree.root(vec_in)
                && vn.term == Term::Stage(Stage::Add)
                && let &[a, b] = vn.args.as_slice()
                && f32_len(tree, a, len)
                && f32_len(tree, b, len)
            {
                return mk(vec![a, b, sc], 1.0, MODE_ADD_MUL_SCALAR);
            }
            mk(vec![vec_in, sc], 1.0, MODE_MUL_SCALAR)
        }
        _ => None,
    }
}

tessera_lower::rule!("cpu_elemwise", propose);
