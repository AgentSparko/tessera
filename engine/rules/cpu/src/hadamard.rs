//! SIMD 128-point Walsh-Hadamard and scaled Hadamard on CPU.

use tessera_codegen::prelude::*;
use tessera_graph::Stage;
use tessera_lower::{
    Draft, GUESS, Kernel, Launch, Shape, Source, Step, T, Term, Tree, ZoneKind, sites,
};

const BLOCK: usize = 128;
const TARGET_TASKS: usize = 48;

/// Native SIMD entry stub for 128-point Walsh-Hadamard blocks.
#[kernel]
fn cpu_hadamard(
    x: Buf<F32>,
    s: Buf<F32>,
    out: BufMut<F32>,
    blocks: u32,
    bpr: u32,
    strip: u32,
    mode: u32,
) {
    if gid() >= blocks {
        return;
    }
    let _g = bpr + strip + mode;
    let _v = x[0] + s[0] + out[0];
}

/// CPU 128-point Walsh-Hadamard with optional channel scaling.
#[derive(Clone, Copy, Debug, Kernel)]
#[launch(
    crate = tessera_lower,
    name = "cpu_hadamard",
    sizes = [self.blocks, self.bpr],
    work = self.blocks * BLOCK,
    guess = GUESS / 8.0,
    runs_on = ZoneKind::Cpu,
    source = Source::named(cpu_hadamard_ir(), "cpu_hadamard"),
    launches = hadamard_launches,
)]
struct CpuHadamard {
    blocks: usize,
    bpr: usize,
    /// `0` plain, `1` pre-scale, `2` post-scale.
    mode: u32,
}

fn hadamard_launches(k: &CpuHadamard, step: &Step) -> Vec<Launch> {
    let stripes = if k.blocks < 1024 {
        1
    } else {
        TARGET_TASKS.min((k.blocks / 256).max(1))
    };
    let strip = k.blocks.div_ceil(stripes);
    let groups = k.blocks.div_ceil(strip);
    let s = step.read(usize::from(k.mode != 0));
    let args = vec![
        step.read(0),
        s,
        step.out(),
        tessera_lower::Arg::count(k.blocks),
        tessera_lower::Arg::count(k.bpr),
        tessera_lower::Arg::count(strip),
        tessera_lower::Arg::value(&k.mode),
    ];
    let shape = Shape::Grid {
        across: groups,
        down: 1,
        threads: 1,
    };
    vec![Launch { args, shape }]
}

fn propose_plain(tree: &Tree, at: T) -> Option<Vec<Draft>> {
    let site: sites::Stage = tree.site(at)?;
    let Stage::Hadamard { block } = site.stage else {
        return None;
    };
    if block as usize != BLOCK
        || tree.node(site.x).form.name() != "f32"
        || tree.node(at).form.name() != "f32"
    {
        return None;
    }
    let blocks = site.len / BLOCK;
    if blocks == 0 || !site.len.is_multiple_of(BLOCK) || u32::try_from(blocks).is_err() {
        return None;
    }
    let bpr = (*tree.node(at).shape.last()? / BLOCK).max(1);
    let k = CpuHadamard {
        blocks,
        bpr,
        mode: 0,
    };
    Some(vec![Draft::new(k, [site.x], site.len)])
}

fn build_scaled(tree: &Tree, at: T, x: T, s: T, mid: T, mode: u32) -> Option<Draft> {
    let len = tree.elements(at);
    let width = *tree.node(at).shape.last()?;
    if width == 0
        || !width.is_multiple_of(BLOCK)
        || len == 0
        || !len.is_multiple_of(width)
        || tree.elements(x) != len
        || tree.node(s).shape.as_slice() != [width]
    {
        return None;
    }
    if tree.node(x).form.name() != "f32"
        || tree.node(s).form.name() != "f32"
        || tree.node(mid).form.name() != "f32"
        || tree.node(at).form.name() != "f32"
    {
        return None;
    }
    let blocks = len / BLOCK;
    let bpr = width / BLOCK;
    u32::try_from(blocks).ok()?;
    u32::try_from(bpr).ok()?;
    let k = CpuHadamard { blocks, bpr, mode };
    Some(Draft::new(k, [x, s], len))
}

fn propose_scale(tree: &Tree, at: T) -> Option<Vec<Draft>> {
    let node = tree.node(at);
    let wht = Term::Stage(Stage::Hadamard {
        block: BLOCK as u32,
    });
    if node.term == Term::Stage(Stage::Mul) {
        let [a, b] = node.args[..] else { return None };
        for (had, s) in [(a, b), (b, a)] {
            if !tree.root(had)
                && tree.node(had).term == wht
                && let Some(d) = build_scaled(tree, at, tree.node(had).args[0], s, had, 2)
            {
                return Some(vec![d]);
            }
        }
        return None;
    }
    if node.term == wht {
        let mid = node.args[0];
        if !tree.root(mid) && tree.node(mid).term == Term::Stage(Stage::Mul) {
            let [a, b] = tree.node(mid).args[..] else {
                return None;
            };
            for (x, s) in [(a, b), (b, a)] {
                if let Some(d) = build_scaled(tree, at, x, s, mid, 1) {
                    return Some(vec![d]);
                }
            }
        }
    }
    None
}

tessera_lower::rule!("cpu_hadamard", propose_plain);
tessera_lower::rule!("cpu_hadamard_scale", propose_scale);
