//! Native SIMD CPU rotary position embedding rule.

use tessera_codegen::prelude::*;
use tessera_graph::{DType, Pairs, Stage};
use tessera_lower::form::Load as Stored;
use tessera_lower::{
    Arg, Draft, GUESS, Kernel, Launch, Shape, Source, Step, T, Tree, ZoneKind, sites,
};

/// Native CPU entry signature for in-place RoPE.
#[kernel]
fn cpu_rope(
    out: BufMut<F32>,
    pos: Buf<U32>,
    positions: u32,
    heads: u32,
    width: u32,
    turned: u32,
    strip: u32,
    theta: f32,
    adjacent: u32,
) {
    if gid()
        >= positions * heads * width
            + turned
            + strip
            + adjacent
            + (out[0] + pos[0] as f32 + theta) as u32
    {
        return;
    }
}

tessera_lower::knob_table! {
    kernel "cpu_rope" as RopeTune;
    par_elems = 262_144, knob 16_384..=4_194_304;
    groups = 16, knob 1..=64;
}

/// In-place SIMD rotary position embedding on CPU.
#[derive(Clone, Copy, Debug, Kernel)]
#[launch(
    crate = tessera_lower,
    name = "cpu_rope",
    sizes = [self.positions, self.heads, self.width, self.turned],
    work = self.positions * self.heads * self.turned.max(1),
    guess = GUESS / 8.0,
    runs_on = ZoneKind::Cpu,
    accepts = rope_accepts(input, form),
    source = Source::named(cpu_rope_ir(), "cpu_rope"),
    launches = rope_launches,
    overwrites,
)]
struct CpuRope {
    positions: usize,
    heads: usize,
    width: usize,
    turned: usize,
    strip: usize,
    theta: f32,
    adjacent: bool,
}

fn rope_accepts(input: usize, form: &dyn Stored) -> bool {
    match input {
        0 => form.name() == "f32",
        1 => form.dtype() == DType::U32,
        _ => false,
    }
}

fn rope_launches(k: &CpuRope, step: &Step) -> Vec<Launch> {
    let strip = k.strip.max(1);
    let shape = Shape::Grid {
        across: k.positions.div_ceil(strip),
        down: 1,
        threads: 1,
    };
    let args = vec![
        step.out(),
        step.read(1),
        Arg::count(k.positions),
        Arg::count(k.heads),
        Arg::count(k.width),
        Arg::count(k.turned),
        Arg::count(strip),
        Arg::value(&k.theta),
        Arg::count(usize::from(k.adjacent)),
    ];
    vec![Launch { args, shape }]
}

fn propose(tree: &Tree, at: T) -> Option<Vec<Draft>> {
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
    if tree.node(at).form.name() != "f32" || tree.node(x).form.name() != "f32" {
        return None;
    }
    let heads = len / (positions * width);
    if heads == 0 {
        return None;
    }
    let target = tessera_lower::module::Target {
        rows: positions as u64,
        chip: &tree.chip,
    };
    let tune = RopeTune::at(&tree.knobs, target);
    let strip = if len < tune.par_elems() {
        positions.max(1)
    } else {
        positions.div_ceil(tune.groups().max(1)).clamp(1, 32)
    };
    let kernel = CpuRope {
        positions,
        heads,
        width,
        turned: turned.map_or(width / 2, |t| (t as usize).min(width / 2)),
        strip,
        theta,
        adjacent: pairs == Pairs::Adjacent,
    };
    Some(vec![Draft::new(kernel, [x, pos], len)])
}

tessera_lower::rule!("cpu_rope", propose);
