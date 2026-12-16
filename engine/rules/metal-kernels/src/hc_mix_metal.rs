//! Fused Metal HyperConn up-mix and down+inject decode kernels.

use tessera_graph::Order;
use tessera_lower::form::{BF16_FORM, F32_FORM, Load as Stored};
use tessera_lower::{
    Arg, Backend, Draft, GUESS, Kernel, Launch, Load, Needs, Shape, Step, T, Tree, load_key,
    plan_target,
};

const HC_STREAMS: usize = 4;
const THREADS: usize = 128;
const SIMDS: usize = 4;
const DI_THREADS: usize = 256;
const DI_SIMDS: usize = 8;
const MAX_ROWS: usize = 8;
const LACKS: &[Backend] = Backend::Metal.others();

crate::metal_module! {
    kernel = "hc_mix_metal",
    file = "hc_mix_metal.metal",
    rule = "metal_hc_up_mix",
    check = propose_up_mix,
    define = threads: MHCM_THREADS = 128,
}

fn is_f32(f: &dyn Stored) -> bool {
    f.name() == F32_FORM.name()
}

fn is_bf16(f: &dyn Stored) -> bool {
    f.name() == BF16_FORM.name()
}

fn entry_for_rows(prefix: &str, rows: usize) -> &'static str {
    match (prefix, rows) {
        ("up", 1) => "mhcm_up_mix_m1",
        ("up", 2) => "mhcm_up_mix_m2",
        ("up", 4) => "mhcm_up_mix_m4",
        ("up", _) => "mhcm_up_mix_gen",
        (_, 1) => "mhcm_down_inj_m1",
        (_, 2) => "mhcm_down_inj_m2",
        (_, 4) => "mhcm_down_inj_m4",
        (_, _) => "mhcm_down_inj_gen",
    }
}

/// Rows, width and depth of F32 `x` by BF16 `w`.
fn gemv_sizes(tree: &Tree, x: T, w: T, out: T) -> Option<[usize; 3]> {
    if !tree.leaf(w) || !is_bf16(tree.node(w).form) || !is_f32(tree.node(x).form) {
        return None;
    }
    let [n, k] = tree.node(w).shape[..] else {
        return None;
    };
    if n == 0 || k == 0 || !k.is_multiple_of(8) || tree.node(x).shape.last() != Some(&k) {
        return None;
    }
    let x_elems = tree.elements(x);
    if x_elems == 0 || !x_elems.is_multiple_of(k) {
        return None;
    }
    let rows = x_elems / k;
    let fits = (1..=MAX_ROWS).contains(&rows) && tree.elements(out) == rows * n;
    fits.then_some([rows, n, k])
}

/// Single-launch Metal 4-stream HyperConn up-projection and stream collapse.
#[derive(Clone, Copy, Debug, Kernel)]
#[launch(
    name = "metal_hc_up_mix",
    order = Order::PerConfig,
    guess = GUESS * 0.2,
    needs = Needs::metal(THREADS, 0),
    sizes = [self.rows, self.width, self.rank],
    work = self.rows * HC_STREAMS * self.width * self.rank,
    accepts = self.accepts_input(input, form),
    emits = is_f32(form),
    source = PORT.source(self.tune, self.entry()),
    launches = UpMixMetal::emit_launch,
    load = UpMixMetal::estimate_load,
    load_key = load_key((self.rows, self.width, self.rank, self.tune)),
)]
struct UpMixMetal {
    rows: usize,
    width: usize,
    rank: usize,
    tune: base::Tune,
}

impl UpMixMetal {
    fn entry(&self) -> &'static str {
        entry_for_rows("up", self.rows)
    }

    fn accepts_input(&self, idx: usize, form: &dyn Stored) -> bool {
        match idx {
            0 | 2 => is_f32(form),
            1 => is_bf16(form),
            _ => false,
        }
    }

    fn emit_launch(&self, step: &Step) -> Vec<Launch> {
        vec![Launch {
            args: vec![
                step.read(0),
                step.read(1),
                step.read(2),
                step.out(),
                Arg::count(self.rows),
                Arg::count(self.width),
                Arg::count(self.rank),
            ],
            shape: Shape::Grid {
                across: self.width.div_ceil(SIMDS),
                down: 1,
                threads: THREADS,
            },
        }]
    }

    fn estimate_load(&self, _: usize) -> Option<Load> {
        let groups = self.width.div_ceil(SIMDS);
        let weights = HC_STREAMS * self.width * self.rank;
        Some(Load {
            threads: groups * THREADS,
            group: THREADS,
            trips: self.rank.div_ceil(256) as f64,
            reads: vec![
                (4 * self.rows * self.rank) as f64,
                (2 * weights) as f64,
                (4 * self.rows * HC_STREAMS * self.width) as f64,
            ],
            written: (4 * self.rows * self.width) as f64,
            flight: 512.0,
            ..Load::default()
        })
    }
}

tessera_composites::want! {
    /// The gated mean of HyperConn streams.
    const UP_MIX = "metal_hc_up_mix" reads "hc_up_mix" {
        inputs: ["down", "up", "x"],
        outputs: ["mix"],
        values: [],
        bodies: [0x0dc2_72b6_2fbf_eb5a, 0x8425_74fb_4c54_a4d4],
    }
}

fn propose_up_mix(tree: &Tree, at: T, port: &'static base::Port) -> Option<Vec<Draft>> {
    let tessera_composites::Named {
        inputs: [down, w, hn],
        outputs: [mix],
        ..
    } = tessera_composites::Named::<3, 1, 0, 0, 0>::find(tree, at, &UP_MIX)?;
    let &hidden = tree.node(mix).shape.last()?;
    let [rows, n, k] = gemv_sizes(tree, down, w, hn)?;
    let plain = is_f32(tree.node(mix).form) && is_f32(tree.node(hn).form);
    if !plain || n != HC_STREAMS * hidden || tree.elements(mix) != rows * hidden {
        return None;
    }
    u32::try_from(hidden).ok()?;
    u32::try_from(k).ok()?;
    let kernel = UpMixMetal {
        rows,
        width: hidden,
        rank: k,
        tune: port.tune(&tree.knobs, &plan_target(tree, rows)),
    };
    Some(vec![Draft::new(kernel, [down, w, hn], rows * hidden)])
}

/// Fused HyperConn down (`scale+silu`) and inject (`scale+sigmoid+scale`) GEMV.
#[derive(Clone, Copy, Debug, Kernel)]
#[launch(
    name = "metal_hc_down_inject",
    sizes = [self.rows, self.k, self.n_dn, self.n_inj],
    work = self.rows * (self.n_dn + self.n_inj) * self.k,
    guess = GUESS * 0.2,
    order = Order::PerConfig,
    accepts = di_accepts,
    emits = is_f32(form),
    emits_at = is_f32(form),
    needs = Needs::metal(DI_THREADS, di_smem(self.rows)),
    source = PORT.source(self.tune, entry_for_rows("di", self.rows)),
    launches = di_launches,
    load = di_load,
    load_key = load_key((self.rows, self.k, self.n_dn, self.n_inj, self.down_first, self.tune)),
)]
struct MetalHcDownInject {
    rows: usize,
    k: usize,
    n_dn: usize,
    n_inj: usize,
    s1_dn: f32,
    s1_inj: f32,
    s2_inj: f32,
    down_first: bool,
    tune: base::Tune,
}

fn di_smem(rows: usize) -> usize {
    let cap = match rows {
        1 | 2 | 4 => rows,
        _ => MAX_ROWS,
    };
    cap * DI_SIMDS * 4
}

fn di_accepts(_: &MetalHcDownInject, i: usize, f: &dyn Stored) -> bool {
    match i {
        0 => is_f32(f),
        1 | 2 => is_bf16(f),
        _ => false,
    }
}

fn di_launches(k: &MetalHcDownInject, step: &Step) -> Vec<Launch> {
    let (out_inj, out_dn) = if k.down_first {
        (step.out_at(1), step.out_at(0))
    } else {
        (step.out_at(0), step.out_at(1))
    };
    let args = vec![
        step.read(0),
        step.read(1),
        step.read(2),
        out_inj,
        out_dn,
        Arg::count(k.rows),
        Arg::count(k.k),
        Arg::count(k.n_dn),
        Arg::count(k.n_inj),
        Arg::value(&k.s1_dn),
        Arg::value(&k.s1_inj),
        Arg::value(&k.s2_inj),
    ];
    vec![Launch {
        args,
        shape: Shape::Grid {
            across: k.n_dn + k.n_inj,
            down: 1,
            threads: DI_THREADS,
        },
    }]
}

fn di_load(k: &MetalHcDownInject, _: usize) -> Option<Load> {
    let cols = k.n_dn + k.n_inj;
    Some(Load {
        threads: cols * DI_THREADS,
        group: DI_THREADS,
        trips: k.k.div_ceil(DI_THREADS * 8) as f64,
        reads: vec![
            (4 * k.rows * k.k) as f64,
            (2 * k.n_dn * k.k) as f64,
            (2 * k.n_inj * k.k) as f64,
        ],
        written: (4 * k.rows * cols) as f64,
        flight: 512.0,
        group_bytes: di_smem(k.rows) as f64,
        ..Load::default()
    })
}

tessera_composites::want! {
    /// HyperConn down rows and inject gates of one input.
    const DOWN_INJECT = "metal_hc_down_inject" reads "hc_down_inject" {
        inputs: ["x", "down", "inject"],
        outputs: ["down", "inject"],
        values: ["down_scale", "inject_scale", "inject_gain"],
        bodies: [0x475b_f638_685d_629b],
    }
}

fn propose_down_inject(tree: &Tree, at: T) -> Option<Vec<Draft>> {
    let tessera_composites::Named {
        inputs: [x, w_dn, w_inj],
        outputs: [down, inject],
        values: [s1_dn, s1_inj, s2_inj],
        counts: [],
        taps: [],
        ..
    } = tessera_composites::Named::find(tree, at, &DOWN_INJECT)?;
    let [rows, n_dn, k] = gemv_sizes(tree, x, w_dn, down)?;
    let [_, n_inj, k_inj] = gemv_sizes(tree, x, w_inj, inject)?;
    let f32_out = is_f32(tree.node(down).form) && is_f32(tree.node(inject).form);
    if k != k_inj || !f32_out || u32::try_from(k).is_err() {
        return None;
    }
    u32::try_from(n_dn.checked_add(n_inj)?).ok()?;
    let down_first = down == at;
    let (main, partner, aux) = if down_first {
        (rows * n_dn, inject, rows * n_inj)
    } else {
        (rows * n_inj, down, rows * n_dn)
    };
    let kernel = MetalHcDownInject {
        rows,
        k,
        n_dn,
        n_inj,
        s1_dn,
        s1_inj,
        s2_inj,
        down_first,
        tune: PORT.tune(&tree.knobs, &plan_target(tree, rows)),
    };
    Some(vec![
        Draft::new(kernel, [x, w_dn, w_inj], main).also(partner, aux),
    ])
}

fn why(_: &Tree, _: T) -> Option<String> {
    None
}

tessera_lower::rule!(
    "metal_hc_down_inject",
    propose_down_inject,
    why = why,
    lacks = LACKS
);

mod mhc;
