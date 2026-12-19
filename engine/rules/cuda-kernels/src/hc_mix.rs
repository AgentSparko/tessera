//! Fused CUDA HyperConn pre-mix kernels: down+inject and up-mix.

use crate::kit::{flag_bf16, flag_bytes, form_bf16, kernel_file, plan_target};
use tessera_device::{Backend, needs};
use tessera_graph::Order;
use tessera_lower::form::{BF16_FORM, Load as Stored};
use tessera_lower::{
    Arg, Compute, Draft, GUESS, Kernel, Launch, Load, Needs, Ops, Shape, Step, T, Tree, load_key,
};

mod up_mix;

const THREADS: usize = 256;
const DOWN_INJ_SMEM: usize = 3 * (128 + 128) * 32 * 2;
const UP_MIX_SMEM: usize = 2 * (128 + 64) * 32 * 4;
const HC_STREAMS: usize = 4;
const MIN_ROWS: usize = 32;
const MAX_ROWS: usize = 1 << 24;
const MAX_DIM: usize = 1 << 20;

kernel_file! {
    kernel = "hc_mix",
    file = "hc_mix.cu",
    rule = "cuda_hc_down_inject",
    check = check_hc_down_inject,
    concrete {
        hcm_threads: HCM_THREADS = 256;
        hcm_groups: HCM_GROUPS = 2, knob 1..=2;
        hcm_dec_groups: HCM_DEC_GROUPS = 2, knob 1..=5;
    }
    entries {
        hcm_dec_groups = 4, chip "sm_70";
    }
}

/// Fused CUDA HyperConn down and inject projections.
#[derive(Clone, Copy, Debug, Kernel)]
#[launch(
    name = "cuda_hc_down_inject",
    sizes = [self.rows, self.k, self.n_dn, self.n_inj],
    work = self.rows * (self.n_dn + self.n_inj) * self.k,
    guess = GUESS * 0.25,
    order = Order::PerConfig,
    accepts = hc_di_accepts,
    emits = hc_di_emits,
    emits_at = hc_di_emits_at,
    needs = Needs { fp16_tile: true, ..needs(Backend::Cuda, DOWN_INJ_SMEM, THREADS) },
    source = PORT.source(
        self.tune,
        if flag_bf16(self.flags, 0) {
            "cuda_hc_down_inject_bf16"
        } else {
            "cuda_hc_down_inject_f32"
        },
    ),
    launches = hc_di_launches,
    load = hc_di_load,
    load_key = load_key((self.rows, self.k, self.n_dn, self.n_inj, self.flags, self.down_main, self.tune)),
    pdl,
)]
struct HcDownInject {
    rows: usize,
    k: usize,
    n_dn: usize,
    n_inj: usize,
    s1_dn: f32,
    s1_inj: f32,
    s2_inj: f32,
    /// Bitmask: bit0=hn_bf16, bit1=inj_bf16, bit2=down_bf16.
    flags: u8,
    /// Whether the step's first output is the down rows.
    down_main: bool,
    tune: base::Tune,
}

impl HcDownInject {
    /// The flag bit of output `output`'s form.
    fn out_bit(&self, output: usize) -> u8 {
        if (output == 0) == self.down_main {
            2
        } else {
            1
        }
    }
}

fn hc_di_accepts(k: &HcDownInject, i: usize, f: &dyn Stored) -> bool {
    match i {
        0 => form_bf16(f) == Some(flag_bf16(k.flags, 0)),
        1 | 2 => f.name() == BF16_FORM.name(),
        _ => false,
    }
}

fn hc_di_emits(k: &HcDownInject, f: &dyn Stored) -> bool {
    hc_di_emits_at(k, 0, f)
}

fn hc_di_emits_at(k: &HcDownInject, output: usize, f: &dyn Stored) -> bool {
    output < 2 && form_bf16(f) == Some(flag_bf16(k.flags, k.out_bit(output)))
}

fn hc_di_launches(k: &HcDownInject, step: &Step) -> Vec<Launch> {
    let shape = Shape::Grid {
        across: (k.n_dn + k.n_inj).div_ceil(128),
        down: k.rows.div_ceil(128),
        threads: THREADS,
    };
    let args = vec![
        step.read(0),
        step.read(1),
        step.read(2),
        step.out_at(usize::from(k.down_main)),
        step.out_at(usize::from(!k.down_main)),
        Arg::count(k.rows),
        Arg::count(k.k),
        Arg::count(k.n_dn),
        Arg::count(k.n_inj),
        Arg::value(&k.s1_dn),
        Arg::value(&k.s1_inj),
        Arg::value(&k.s2_inj),
        Arg::count(usize::from(k.flags)),
    ];
    vec![Launch { args, shape }]
}

fn hc_di_load(k: &HcDownInject, _: usize) -> Option<Load> {
    let n_tiles = (k.n_dn + k.n_inj).div_ceil(128);
    let groups = n_tiles * k.rows.div_ceil(128);
    let trips = k.k.div_ceil(32) as f64;
    Some(Load {
        threads: groups * THREADS,
        group: THREADS,
        trips,
        reads: vec![
            flag_bytes(k.flags, 0, k.rows * k.k),
            (2 * k.n_dn * k.k) as f64,
            (2 * k.n_inj * k.k) as f64,
        ],
        written: flag_bytes(k.flags, 1, k.rows * k.n_inj) + flag_bytes(k.flags, 2, k.rows * k.n_dn),
        flight: 512.0,
        group_bytes: DOWN_INJ_SMEM as f64,
        trip: Ops {
            bf16_flops: (2 * 128 * 128 * 32 / THREADS) as f64,
            ..Ops::default()
        },
    })
}

tessera_composites::want! {
    /// HyperConn down rows and inject gates of one input.
    const DOWN_INJECT = "cuda_hc_down_inject" reads "hc_down_inject" {
        inputs: ["x", "down", "inject"],
        outputs: ["down", "inject"],
        values: ["down_scale", "inject_scale", "inject_gain"],
        bodies: [0x475b_f638_685d_629b],
    }
}

/// Rows, width and depth of `x` by BF16 leaf `w`.
fn sizes(tree: &Tree, x: T, w: T, at: T) -> Option<[usize; 3]> {
    if !tree.leaf(w) || tree.node(w).form.name() != BF16_FORM.name() {
        return None;
    }
    let [n, k] = tree.node(w).shape[..] else {
        return None;
    };
    if n == 0 || k == 0 || k > MAX_DIM || !k.is_multiple_of(32) {
        return None;
    }
    if tree.node(x).shape.last() != Some(&k) || tree.node(at).shape.last() != Some(&n) {
        return None;
    }
    let total_x = tree.elements(x);
    if !total_x.is_multiple_of(k) {
        return None;
    }
    let rows = total_x / k;
    let fits = (MIN_ROWS..=MAX_ROWS).contains(&rows) && tree.elements(at) == rows * n;
    fits.then_some([rows, n, k])
}

fn check_hc_down_inject(
    tree: &Tree,
    at: T,
    port: &'static base::Port,
) -> Option<Result<Vec<Draft>, String>> {
    let tessera_composites::Named {
        inputs: [x, w_dn, w_inj],
        outputs: [down, inject],
        values: [s1_dn, s1_inj, s2_inj],
        counts: [],
        taps: [],
        compute,
        body: _,
    } = tessera_composites::Named::find(tree, at, &DOWN_INJECT)?;
    let hn_bf16 = form_bf16(tree.node(x).form)?;
    if !hn_bf16 && compute != Some(Compute::Bf16) {
        return None;
    }
    let [rows, n_dn, k] = sizes(tree, x, w_dn, down)?;
    let [_, n_inj, k_inj] = sizes(tree, x, w_inj, inject)?;
    let (dn_bf16, inj_bf16) = (
        form_bf16(tree.node(down).form)?,
        form_bf16(tree.node(inject).form)?,
    );
    let down_main = down == at;
    let (main, other) = if down_main {
        (n_dn, (inject, rows * n_inj))
    } else {
        (n_inj, (down, rows * n_dn))
    };
    if n_dn < 32
        || n_inj > 64
        || k != k_inj
        || u32::try_from(n_dn + n_inj).is_err()
        || tree.outputs.iter().any(|(o, _)| *o == other.0)
    {
        return None;
    }
    let kernel = HcDownInject {
        rows,
        k,
        n_dn,
        n_inj,
        s1_dn,
        s1_inj,
        s2_inj,
        flags: u8::from(hn_bf16) | (u8::from(inj_bf16) << 1) | (u8::from(dn_bf16) << 2),
        down_main,
        tune: port.tune(&tree.knobs, &plan_target(tree, rows)),
    };
    let draft = Draft::new(kernel, [x, w_dn, w_inj], rows * main).also(other.0, other.1);
    Some(Ok(vec![draft]))
}
