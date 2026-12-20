//! Blackwell fused M=5..16 MXFP8 down + BF16 inject HyperConn pre-mix kernel.

use super::{
    BLK_DEFS, BN, MAX_M, MIN_M, THREADS, VerifyTune, check_bounds, is_mx8_form, mv_load, one_chunk,
    pick_ks, pick_min_blocks, plain_bf16, smem_bytes, variant,
};
use crate::kit::plan_target;
use tessera_device::{Backend, cuda_rule, io_defs, needs};
use tessera_graph::Order;
use tessera_lower::form::{BF16_FORM, Load as Stored, writable};
use tessera_lower::{
    Arg, Compute, Draft, Kernel, Launch, Load, Needs, Shape, Source, Step, T, Tree, load_key,
};

pub const SRC: &str = include_str!("hc_di.cu");
const VERIFY_INC: &[(&str, &str)] = &[("verify.cu", super::SRC)];

tessera_device::device_module!(
    hc_di_source,
    hc_di_source_with = Cuda("mxfp8_verify_hc_di.kernel", SRC, VERIFY_INC)
);

/// Blackwell MXFP8 down + BF16 inject kernel for `M = 5..16`.
#[derive(Clone, Copy, Debug, Kernel)]
#[launch(
    name = "cuda_hc_down_inject_mxfp8_verify",
    sizes = [self.m, self.n_dn + self.n_inj, self.k],
    work = self.m * (self.n_dn + self.n_inj) * self.k,
    accepts = hc_di_accepts,
    emits = hc_di_emits_at(self, 0, form),
    emits_at = hc_di_emits_at,
    needs = Needs {
        mxfp8_tile: true,
        ..needs(Backend::Cuda, smem_bytes(self.k, self.ks, self.form.name() == "mxfp8p"), THREADS)
    },
    order = Order::PerConfig,
    source = hc_di_src(self),
    launches = hc_di_launches,
    shape = Shape::grid((self.nb_all() * self.ks, 1), THREADS),
    load = hc_di_load,
    load_key = load_key((
        (self.m, self.n_dn, self.n_inj, self.k, self.ks),
        (
            self.x_bf16,
            self.dn_bf16,
            self.inj_bf16,
            self.down_main,
            self.form.name(),
            self.evict,
            self.min_blocks,
            self.early,
        ),
    )),
    pdl,
    unproven,
)]
struct HcDownInjectVerify {
    m: usize,
    n_dn: usize,
    n_inj: usize,
    k: usize,
    ks: usize,
    s1_dn: f32,
    s1_inj: f32,
    s2_inj: f32,
    x_bf16: bool,
    dn_bf16: bool,
    inj_bf16: bool,
    down_main: bool,
    form: &'static dyn Stored,
    evict: Option<u32>,
    min_blocks: Option<u32>,
    early: bool,
}

impl HcDownInjectVerify {
    fn nb_all(&self) -> usize {
        self.n_dn.div_ceil(BN) + self.n_inj.div_ceil(BN)
    }
}

const HC_DI_ENTRIES: [[&str; 4]; 2] = [
    [
        "cuda_hc_down_inject_mxfp8_m8",
        "cuda_hc_down_inject_mxfp8_m16",
        "cuda_hc_down_inject_mxfp8_m8_sk",
        "cuda_hc_down_inject_mxfp8_m16_sk",
    ],
    [
        "cuda_hc_down_inject_mxfp8p_m8",
        "cuda_hc_down_inject_mxfp8p_m16",
        "cuda_hc_down_inject_mxfp8p_m8_sk",
        "cuda_hc_down_inject_mxfp8p_m16_sk",
    ],
];

fn hc_di_src(k: &HcDownInjectVerify) -> Source {
    let planar = k.form.name() == "mxfp8p";
    let mut defs = Vec::new();
    for (on, name) in [
        (true, "MV_NO_ENTRIES"),
        (true, "MV_PLAIN"),
        (k.k.is_multiple_of(512), "MV_K512"),
        (one_chunk(k.k, k.ks), "MV_ONE_CHUNK"),
        (k.dn_bf16, "DN_BF16"),
        (k.inj_bf16, "INJ_BF16"),
        (k.early, "MV_EARLY"),
        (planar, "MV_PLANAR"),
    ] {
        defs.extend(on.then_some((name, 1)));
    }
    defs.extend(k.evict.map(|v| ("MV_EVICT", v as usize)));
    let v = variant(k.m, k.ks);
    defs.extend(k.min_blocks.map(|blk| (BLK_DEFS[v], blk as usize)));
    let io = io_defs(defs, k.x_bf16, false, false);
    hc_di_source_with(HC_DI_ENTRIES[usize::from(planar)][v], io)
}

fn hc_di_accepts(k: &HcDownInjectVerify, input: usize, form: &dyn Stored) -> bool {
    match input {
        0 => plain_bf16(form) == Some(k.x_bf16),
        1 => form.name() == k.form.name(),
        2 => form.name() == BF16_FORM.name(),
        _ => false,
    }
}

fn hc_di_emits_at(k: &HcDownInjectVerify, output: usize, form: &dyn Stored) -> bool {
    output < 2
        && plain_bf16(form)
            == Some(if (output == 0) == k.down_main {
                k.dn_bf16
            } else {
                k.inj_bf16
            })
}

fn hc_di_launches(k: &HcDownInjectVerify, step: &Step) -> Vec<Launch> {
    let mut args = vec![
        step.read(0),
        step.read(1),
        step.read(2),
        step.out_at(usize::from(!k.down_main)),
        step.out_at(usize::from(k.down_main)),
        Arg::count(k.m),
        Arg::count(k.n_dn),
        Arg::count(k.n_inj),
        Arg::count(k.k),
        Arg::value(&k.s1_dn),
        Arg::value(&k.s1_inj),
        Arg::value(&k.s2_inj),
    ];
    if k.ks > 1 {
        args.extend([Arg::count(k.ks), step.out_at(2), step.out_at(3)]);
    }
    vec![Launch {
        args,
        shape: k.shape().expect("a grid"),
    }]
}

fn hc_di_load(k: &HcDownInjectVerify, _: usize) -> Option<Load> {
    let (m, n_dn, n_inj, kk) = (k.m, k.n_dn, k.n_inj, k.k);
    let nb = k.nb_all();
    let x_e = if k.x_bf16 { 2 } else { 4 };
    let dn_e = if k.dn_bf16 { 2 } else { 4 };
    let inj_e = if k.inj_bf16 { 2 } else { 4 };
    let mut reads = vec![
        (x_e * m * kk) as f64,
        k.form.bytes(n_dn * kk) as f64,
        (2 * n_inj * kk) as f64,
    ];
    let mut written = (dn_e * m * n_dn + inj_e * m * n_inj) as f64;
    if k.ks > 1 {
        let sk_bytes = (4 * k.ks * m * nb * BN) as f64;
        reads.push(sk_bytes);
        written += sk_bytes;
    }
    mv_load(
        m,
        kk,
        k.ks,
        nb * k.ks,
        [k.x_bf16, k.form.name() == "mxfp8p"],
        reads,
        written,
    )
}

tessera_composites::want! {
    /// MXFP8 down rows and BF16 inject gates for verify.
    const DOWN_INJECT = "cuda_hc_down_inject_mxfp8_verify" reads "hc_down_inject" {
        inputs: ["x", "down", "inject"],
        outputs: ["down", "inject"],
        values: ["down_scale", "inject_scale", "inject_gain"],
        bodies: [0x475b_f638_685d_629b],
    }
}

fn check_hc_bounds(m: usize, n_dn: usize, n_inj: usize, k: usize, ks: usize) -> Option<()> {
    check_bounds(m, n_dn, k, ks)?;
    if n_inj == 0 || n_inj > super::MAX_N {
        return None;
    }
    let nb_all = n_dn.div_ceil(BN).checked_add(n_inj.div_ceil(BN))?;
    i32::try_from(nb_all.checked_mul(ks)?).ok()?;
    n_inj.checked_mul(k)?.checked_mul(2)?;
    m.checked_mul(n_inj)?.checked_mul(4)?;
    if ks > 1 {
        ks.checked_mul(m)?
            .checked_mul(nb_all)?
            .checked_mul(BN)?
            .checked_mul(4)?;
    }
    u32::try_from(n_inj).ok()?;
    Some(())
}

fn hc_dims(tree: &Tree, x: T, w_dn: T, w_inj: T, down: T, inject: T) -> Option<[usize; 4]> {
    if !tree.leaf(w_dn) || !tree.leaf(w_inj) {
        return None;
    }
    let (dn, inj) = (tree.node(w_dn), tree.node(w_inj));
    let (&[n_dn, k], &[n_inj, k_inj]) = (dn.shape.as_slice(), inj.shape.as_slice()) else {
        return None;
    };
    if n_dn == 0
        || n_inj == 0
        || k == 0
        || k != k_inj
        || !k.is_multiple_of(32)
        || !is_mx8_form(dn.form, k)
        || inj.form.name() != BF16_FORM.name()
    {
        return None;
    }
    let m = tree.elements(x).checked_div(k)?;
    let ok = tree.elements(x) == m.checked_mul(k)?
        && (MIN_M..=MAX_M).contains(&m)
        && tree.elements(down) == m.checked_mul(n_dn)?
        && tree.elements(inject) == m.checked_mul(n_inj)?;
    ok.then_some([m, n_dn, n_inj, k])
}

fn propose_hc_down_inject(tree: &Tree, at: T) -> Option<Vec<Draft>> {
    if tree.compute_at(at) != Compute::Bf16 {
        return None;
    }
    let hit = tessera_composites::Named::<3, 2, 3, 0, 0>::find(tree, at, &DOWN_INJECT)?;
    let ([x, w_dn, w_inj], [down, inject], [s1_dn, s1_inj, s2_inj]) =
        (hit.inputs, hit.outputs, hit.values);
    let [m, n_dn, n_inj, k] = hc_dims(tree, x, w_dn, w_inj, down, inject)?;
    let [x_bf16, dn_bf16, inj_bf16] = [
        plain_bf16(tree.node(x).form)?,
        plain_bf16(writable(tree.node(down).form))?,
        plain_bf16(writable(tree.node(inject).form))?,
    ];
    let down_main = down == at;
    let (main, other_t, other_n) = if down_main {
        (m * n_dn, inject, m * n_inj)
    } else {
        (m * n_inj, down, m * n_dn)
    };
    if tree.outputs.iter().any(|&(o, _)| o == other_t) {
        return None;
    }
    let form = tree.node(w_dn).form;
    let tune = VerifyTune::at(&tree.knobs, plan_target(tree, m));
    let ks = pick_ks(n_dn, k, &tune);
    check_hc_bounds(m, n_dn, n_inj, k, ks)?;
    let min_blocks = pick_min_blocks(&tune, m, k, ks, form.bytes(n_dn * k));
    let kernel = HcDownInjectVerify {
        m,
        n_dn,
        n_inj,
        k,
        ks,
        s1_dn,
        s1_inj,
        s2_inj,
        x_bf16,
        dn_bf16,
        inj_bf16,
        down_main,
        form,
        evict: tune.evict().map(|v| v as u32),
        min_blocks,
        early: tree.weighed(w_dn) && tree.weighed(w_inj),
    };
    let mut draft = Draft::new(kernel, [x, w_dn, w_inj], main).also(other_t, other_n);
    if ks > 1 {
        let nb = kernel.nb_all();
        draft = draft.scratch(ks * m * nb * BN).counters(nb);
    }
    Some(vec![draft])
}

cuda_rule!("cuda_hc_down_inject_mxfp8_verify", propose_hc_down_inject);
