//! Native SIMD CPU gated activation rule (`GeGLU` and `SwiGLU`).

use tessera_codegen::prelude::*;
use tessera_graph::{Act, Stage};
use tessera_lower::{
    Arg, Draft, GUESS, Kernel, Launch, Shape, Source, Step, T, Term, Tree, ZoneKind,
};

/// Native CPU entry signature for gated activations.
#[kernel]
fn cpu_gated_act(
    gate: Buf<F32>,
    up: Buf<F32>,
    out: BufMut<F32>,
    len: u32,
    strip: u32,
    is_silu: u32,
) {
    if gid() >= len + strip + is_silu + (gate[0] + up[0] + out[0]) as u32 {
        return;
    }
}

tessera_lower::knob_table! {
    kernel "cpu_gated_act" as GatedActTune;
    par_elems = 131_072, knob 16_384..=4_194_304;
    chunk_elems = 16_384, knob 1_024..=262_144;
}

/// Elementwise `GeluTanh(gate) * up` or `Silu(gate) * up`.
#[derive(Clone, Copy, Debug, Kernel)]
#[launch(
    crate = tessera_lower,
    name = "cpu_gated_act",
    sizes = [self.len],
    work = self.len * 2,
    guess = GUESS / 8.0,
    runs_on = ZoneKind::Cpu,
    accepts = form.name() == "f32",
    source = Source::named(cpu_gated_act_ir(), "cpu_gated_act"),
    launches = gated_launches,
)]
struct GatedAct {
    len: usize,
    strip: usize,
    is_silu: bool,
}

fn gated_launches(k: &GatedAct, step: &Step) -> Vec<Launch> {
    let strip = k.strip.max(1);
    let shape = Shape::Grid {
        across: k.len.div_ceil(strip),
        down: 1,
        threads: 1,
    };
    let args = vec![
        step.read(0),
        step.read(1),
        step.out(),
        Arg::count(k.len),
        Arg::count(strip),
        Arg::count(usize::from(k.is_silu)),
    ];
    vec![Launch { args, shape }]
}

fn match_act(tree: &Tree, id: T, len: usize) -> Option<(T, bool)> {
    if tree.root(id) {
        return None;
    }
    let node = tree.node(id);
    let is_silu = match node.term {
        Term::Stage(Stage::Act(Act::GeluTanh)) => false,
        Term::Stage(Stage::Act(Act::Silu)) => true,
        _ => return None,
    };
    let [gate] = node.args.as_slice() else {
        return None;
    };
    let gate = *gate;
    if tree.elements(gate) != len || tree.node(gate).form.name() != "f32" {
        return None;
    }
    Some((gate, is_silu))
}

fn propose(tree: &Tree, at: T) -> Option<Vec<Draft>> {
    let node = tree.node(at);
    if node.term != Term::Stage(Stage::Mul) || node.form.name() != "f32" {
        return None;
    }
    let [lhs, rhs] = node.args.as_slice() else {
        return None;
    };
    let (lhs, rhs) = (*lhs, *rhs);
    let len = tree.elements(at);
    if len == 0 {
        return None;
    }
    let (gate, up, is_silu) = if let Some((g, s)) = match_act(tree, lhs, len) {
        (g, rhs, s)
    } else if let Some((g, s)) = match_act(tree, rhs, len) {
        (g, lhs, s)
    } else {
        return None;
    };
    if tree.elements(up) != len || tree.node(up).form.name() != "f32" {
        return None;
    }
    let target = tessera_lower::module::Target {
        rows: len as u64,
        chip: &tree.chip,
    };
    let tune = GatedActTune::at(&tree.knobs, target);
    let strip = if len < tune.par_elems() {
        len.max(1)
    } else {
        tune.chunk_elems().max(1024)
    };
    let kernel = GatedAct {
        len,
        strip,
        is_silu,
    };
    Some(vec![Draft::new(kernel, [gate, up], len)])
}

tessera_lower::rule!("cpu_gated_act", propose);
