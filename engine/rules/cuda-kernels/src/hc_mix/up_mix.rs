//! Fused CUDA/ROCm HyperConn up-mix projection kernel rule.

use super::{HC_STREAMS, MAX_DIM, MAX_ROWS, PORT, THREADS, UP_MIX_SMEM, base};
use crate::kit::{flag_bf16, flag_bytes, form_bf16, plan_target};
use tessera_composites::{Named, Want};
use tessera_device::{Backend, cuda_prefixed, cuda_rule, needs, rocm_rule};
use tessera_graph::Order;
use tessera_lower::form::{BF16_FORM, Load as Stored};
use tessera_lower::{
    Arg, Compute, Draft, GUESS, Kernel, Launch, Load, Needs, Ops, Shape, Source, Step, T, Tree,
    load_key,
};

const UP_MIX_Q8: (&str, &str) = ("hc_mix/up_mix_q8.cuh", include_str!("up_mix_q8.cuh"));

tessera_device::device_module!(
    rocm_text = Rocm("hc_mix.kernel", include_str!("../hc_mix.cu"), &[UP_MIX_Q8])
);

tessera_lower::knob_table! {
    kernel "rocm_hc_up_mix" as RocmTune;
    wmma_min_m = 3, knob 1..=64;
    wmma_max_m = 16, knob 0..=64;
    waves_per_eu, knob 1..=16, unset;
    pf_waves = 0, knob 0..=16;
    pf_waves = 8, chip "gfx1151";
    nt_hn = 1, knob 0..=1;
    fast_sig = 1, knob 0..=1;
}

const DEF_NT_HN: usize = 1;
const DEF_FAST_SIG: usize = 1;

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
struct RocmPfTune {
    nt_hn: usize,
    fast_sig: usize,
    pf_waves: usize,
}

impl Default for RocmPfTune {
    fn default() -> Self {
        Self {
            nt_hn: DEF_NT_HN,
            fast_sig: DEF_FAST_SIG,
            pf_waves: 0,
        }
    }
}

const DEC_M1_COL_TILE: usize = 2;
const DEC_COL_TILE: usize = 8;
const ROCM_UP_MIX_SMEM: usize = (64 + 128) * 64 * 2;
const ROCM_Q8_DEC_THREADS: usize = 64;
const ROCM_Q8_DEC_SMEM: usize = 2 * HC_STREAMS * 72 * 4;
const ROCM_Q8_R16_SMEM: usize = (16 + 64) * 64 * 2;

fn dec_col_tile(mr: usize, w_q8: bool) -> usize {
    if w_q8 {
        if mr == 1 {
            DEC_COL_TILE
        } else {
            DEC_M1_COL_TILE
        }
    } else if mr == 1 {
        DEC_M1_COL_TILE
    } else {
        DEC_COL_TILE
    }
}

fn up_mix_threads(k: &HcUpMix) -> usize {
    if k.w_q8 && (k.rocm_r16 || dec_mr(k.rows, flag_bf16(k.flags, 0), true, false).is_some()) {
        ROCM_Q8_DEC_THREADS
    } else {
        THREADS
    }
}

fn dec_mr(rows: usize, down_bf16: bool, w_q8: bool, sm70: bool) -> Option<usize> {
    if w_q8 || sm70 {
        return match rows {
            1 => Some(1),
            2 => Some(2),
            3..=4 => Some(4),
            5..=8 => Some(8),
            9..=16 if !w_q8 && down_bf16 => Some(16),
            _ => None,
        };
    }
    match rows {
        1 => Some(1),
        2..=8 => Some(8),
        9..=16 if down_bf16 => Some(16),
        _ => None,
    }
}

/// Fused `mean_hc(hn * sigmoid(down @ w_up))` for 4-stream HyperConn.
#[derive(Clone, Copy, Debug, Kernel)]
#[launch(
    name = if self.rocm { "rocm_hc_up_mix" } else { "cuda_hc_up_mix" },
    sizes = [self.rows, self.hidden, self.k],
    work = self.rows * HC_STREAMS * self.hidden * self.k,
    guess = GUESS * 0.25,
    order = Order::PerConfig,
    accepts = hc_up_mix_accepts,
    emits = hc_up_mix_emits,
    needs = hc_up_mix_needs(self),
    source = hc_up_mix_source(self),
    launches = hc_up_mix_launches,
    load = hc_up_mix_load,
    load_key = load_key((self.rows, self.hidden, self.k, self.flags, self.w_q8, self.rocm_r16, self.tune, (self.rocm, self.sm70, self.rocm_waves, self.rocm_pf))),
    pdl,
)]
struct HcUpMix {
    rows: usize,
    hidden: usize,
    k: usize,
    /// Bitmask: bit0=down_bf16, bit1=hn_bf16, bit2=out_bf16.
    flags: u8,
    w_q8: bool,
    rocm_r16: bool,
    tune: Option<base::Tune>,
    rocm: bool,
    sm70: bool,
    rocm_waves: Option<usize>,
    rocm_pf: RocmPfTune,
}

fn hc_up_mix_needs(k: &HcUpMix) -> Needs {
    let dec = dec_mr(k.rows, flag_bf16(k.flags, 0), k.w_q8, k.sm70);
    let smem = match (k.rocm_r16, dec, k.rocm, k.w_q8) {
        (true, _, true, true) => ROCM_Q8_R16_SMEM,
        (false, Some(_), true, true) => ROCM_Q8_DEC_SMEM,
        (false, Some(mr), _, false) => mr * HC_STREAMS * dec_col_tile(mr, false) * 4,
        (false, None, true, _) => ROCM_UP_MIX_SMEM,
        _ => UP_MIX_SMEM,
    };
    let backend = if k.rocm { Backend::Rocm } else { Backend::Cuda };
    Needs {
        tile: k.rocm && (k.rocm_r16 || dec.is_none()),
        fp16_tile: !k.rocm,
        ..needs(backend, smem, up_mix_threads(k))
    }
}

fn rocm_source(k: &HcUpMix, sym: &'static str) -> Source {
    let mut defs: Vec<(&'static str, usize)> = Vec::new();
    if let Some(v) = k.rocm_waves {
        defs.push(("HCM_DEC_WAVES", v));
    }
    if k.rocm_pf.nt_hn != DEF_NT_HN {
        defs.push(("HCM_NT_HN", k.rocm_pf.nt_hn));
    }
    if k.rocm_pf.fast_sig != DEF_FAST_SIG {
        defs.push(("HCM_FAST_SIG", k.rocm_pf.fast_sig));
    }
    if k.rocm_pf.pf_waves > 0 {
        defs.push(("HCM_PF_WAVES", k.rocm_pf.pf_waves));
    }
    Source::rocm(cuda_prefixed(rocm_text(), defs), sym)
}

fn hc_up_mix_source(k: &HcUpMix) -> Source {
    let down_bf16 = flag_bf16(k.flags, 0);
    if k.w_q8 {
        let dec = dec_mr(k.rows, down_bf16, true, false);
        let sym = if k.rocm_r16 {
            if down_bf16 {
                "rocm_hc_up_mix_q8_r16x16_bf16"
            } else {
                "rocm_hc_up_mix_q8_r16x16_f32"
            }
        } else {
            match (dec, down_bf16) {
                (Some(1), true) => "rocm_hc_up_mix_q8_dec_bf16_m1",
                (Some(2), true) => "rocm_hc_up_mix_q8_dec_bf16_m2",
                (Some(4), true) => "rocm_hc_up_mix_q8_dec_bf16_m4",
                (Some(_), true) => "rocm_hc_up_mix_q8_dec_bf16_m8",
                (Some(1), false) => "rocm_hc_up_mix_q8_dec_f32_m1",
                (Some(2), false) => "rocm_hc_up_mix_q8_dec_f32_m2",
                (Some(4), false) => "rocm_hc_up_mix_q8_dec_f32_m4",
                (Some(_), false) => "rocm_hc_up_mix_q8_dec_f32_m8",
                (None, true) => "rocm_hc_up_mix_q8_bf16",
                (None, false) => "rocm_hc_up_mix_q8_f32",
            }
        };
        return rocm_source(k, sym);
    }
    let dec = dec_mr(k.rows, down_bf16, false, k.sm70);
    let sym = match (dec, down_bf16) {
        (Some(1), true) => "cuda_hc_up_mix_dec_bf16_m1",
        (Some(2), true) => "cuda_hc_up_mix_dec_bf16_m2",
        (Some(4), true) => "cuda_hc_up_mix_dec_bf16_m4",
        (Some(8), true) => "cuda_hc_up_mix_dec_bf16_m8",
        (Some(_), true) => "cuda_hc_up_mix_dec_bf16_m16",
        (Some(1), false) => "cuda_hc_up_mix_dec_f32_m1",
        (Some(2), false) => "cuda_hc_up_mix_dec_f32_m2",
        (Some(4), false) => "cuda_hc_up_mix_dec_f32_m4",
        (Some(_), false) => "cuda_hc_up_mix_dec_f32_m8",
        (None, true) => "cuda_hc_up_mix_bf16",
        (None, false) => "cuda_hc_up_mix_f32",
    };
    match k.tune {
        Some(t) => PORT.source(t, sym),
        None => rocm_source(k, sym),
    }
}

fn hc_up_mix_accepts(k: &HcUpMix, i: usize, f: &dyn Stored) -> bool {
    match i {
        0 => form_bf16(f) == Some(flag_bf16(k.flags, 0)),
        1 => f.name() == if k.w_q8 { "q8_0" } else { BF16_FORM.name() },
        2 => form_bf16(f) == Some(flag_bf16(k.flags, 1)),
        _ => false,
    }
}

fn hc_up_mix_emits(k: &HcUpMix, f: &dyn Stored) -> bool {
    form_bf16(f) == Some(flag_bf16(k.flags, 2))
}

fn hc_up_mix_launches(k: &HcUpMix, step: &Step) -> Vec<Launch> {
    let (across, down) = if k.rocm_r16 {
        (k.hidden / 16, k.rows.div_ceil(16))
    } else if let Some(mr) = dec_mr(k.rows, flag_bf16(k.flags, 0), k.w_q8, k.sm70) {
        (k.hidden / dec_col_tile(mr, k.w_q8), 1)
    } else {
        (k.hidden / 32, k.rows.div_ceil(64))
    };
    let shape = Shape::Grid {
        across,
        down,
        threads: up_mix_threads(k),
    };
    let args = vec![
        step.read(0),
        step.read(1),
        step.read(2),
        step.out(),
        Arg::count(k.rows),
        Arg::count(k.hidden),
        Arg::count(k.k),
        Arg::count(usize::from(k.flags)),
    ];
    vec![Launch { args, shape }]
}

fn hc_up_mix_load(k: &HcUpMix, _: usize) -> Option<Load> {
    let w_elems = HC_STREAMS * k.hidden * k.k;
    let w_bytes = if k.w_q8 {
        (w_elems / 32 * 34) as f64
    } else {
        (2 * w_elems) as f64
    };
    let reads = vec![
        flag_bytes(k.flags, 0, k.rows * k.k),
        w_bytes,
        flag_bytes(k.flags, 1, k.rows * HC_STREAMS * k.hidden),
    ];
    let written = flag_bytes(k.flags, 2, k.rows * k.hidden);
    let trips = k.k.div_ceil(64) as f64;
    if k.rocm_r16 {
        let groups = (k.hidden / 16) * k.rows.div_ceil(16);
        return Some(Load {
            threads: groups * ROCM_Q8_DEC_THREADS,
            group: ROCM_Q8_DEC_THREADS,
            trips,
            reads,
            written,
            flight: 512.0,
            group_bytes: ROCM_Q8_R16_SMEM as f64,
            trip: Ops {
                bf16_flops: (2 * 16 * 64 * 64 / ROCM_Q8_DEC_THREADS) as f64,
                ..Ops::default()
            },
        });
    }
    if let Some(mr) = dec_mr(k.rows, flag_bf16(k.flags, 0), k.w_q8, k.sm70) {
        let tile = dec_col_tile(mr, k.w_q8);
        let groups = k.hidden / tile;
        let dec_trips = if k.w_q8 || mr == 1 {
            k.k.div_ceil(256) as f64
        } else {
            trips
        };
        let group_bytes = if k.w_q8 {
            ROCM_Q8_DEC_SMEM
        } else {
            mr * HC_STREAMS * tile * 4
        } as f64;
        let threads = up_mix_threads(k);
        return Some(Load {
            threads: groups * threads,
            group: threads,
            trips: dec_trips,
            reads,
            written,
            flight: 512.0,
            group_bytes,
            trip: Ops {
                float: (8 * k.rows) as f64,
                loads: 1.0,
                width: 16.0,
                fresh: 1.0,
                ..Ops::default()
            },
        });
    }
    let groups = (k.hidden / 32) * k.rows.div_ceil(64);
    Some(Load {
        threads: groups * THREADS,
        group: THREADS,
        trips,
        reads,
        written,
        flight: 512.0,
        group_bytes: if k.rocm {
            ROCM_UP_MIX_SMEM
        } else {
            UP_MIX_SMEM
        } as f64,
        trip: Ops {
            bf16_flops: (2 * 64 * 128 * 64 / THREADS) as f64,
            ..Ops::default()
        },
    })
}

/// One up-mix site.
struct Site {
    /// Down rows, the up weight and `hn`.
    reads: [T; 3],
    /// Rows, hidden width and rank.
    sizes: [usize; 3],
    /// BF16 forms of down, `hn` and the output.
    bf16: [bool; 3],
    /// Whether the weight uses `q8_0`.
    w_q8: bool,
    /// Whether the matmul may compute in BF16.
    tiled: bool,
}

/// The kernel for `site`, if one fits.
fn fused(tree: &Tree, site: &Site, rocm: bool) -> Option<Draft> {
    let ([rows, hidden, k], [d_bf16, h_bf16, o_bf16]) = (site.sizes, site.bf16);
    let sm70 = !rocm && tree.chip == "sm_70";
    if !rocm && dec_mr(rows, d_bf16, false, sm70).is_none() && !d_bf16 && !site.tiled {
        return None;
    }
    let flags = u8::from(d_bf16) | (u8::from(h_bf16) << 1) | (u8::from(o_bf16) << 2);
    let target = plan_target(tree, rows);
    let (tune, rocm_waves, rocm_r16, rocm_pf) = if rocm {
        let rt = RocmTune::at(&tree.knobs, target);
        let r16 = site.w_q8 && rows >= rt.wmma_min_m() && rows <= rt.wmma_max_m();
        let prefill = !r16 && dec_mr(rows, d_bf16, site.w_q8, false).is_none();
        let pf = RocmPfTune {
            nt_hn: if prefill { rt.nt_hn() } else { DEF_NT_HN },
            fast_sig: rt.fast_sig(),
            pf_waves: if prefill { rt.pf_waves() } else { 0 },
        };
        (None, rt.waves_per_eu(), r16, pf)
    } else {
        (
            Some(PORT.tune(&tree.knobs, &target)),
            None,
            false,
            RocmPfTune::default(),
        )
    };
    let kernel = HcUpMix {
        rows,
        hidden,
        k,
        flags,
        w_q8: site.w_q8,
        rocm_r16,
        tune,
        rocm,
        sm70,
        rocm_waves,
        rocm_pf,
    };
    Some(Draft::new(kernel, site.reads, rows * hidden))
}

/// Declares what one backend's up-mix rule reads.
macro_rules! up_mix_want {
    ($id:ident, $rule:literal) => {
        tessera_composites::want! {
            /// The gated mean of HyperConn streams.
            const $id = $rule reads "hc_up_mix" {
                inputs: ["down", "up", "x"],
                outputs: ["mix"],
                values: [],
                bodies: [0x0dc2_72b6_2fbf_eb5a, 0x8425_74fb_4c54_a4d4],
            }
        }
    };
}
up_mix_want!(UP_MIX, "cuda_hc_up_mix");
up_mix_want!(ROCM_UP_MIX, "rocm_hc_up_mix");

fn check_named(tree: &Tree, at: T, want: &Want, rocm: bool) -> Option<Vec<Draft>> {
    let Named {
        inputs: [down, w, hn],
        outputs: [mix],
        values: [],
        counts: [],
        taps: [],
        compute,
        body: _,
    } = Named::find(tree, at, want)?;
    let &hidden = tree.node(mix).shape.last()?;
    let w_name = tree.node(w).form.name();
    let w_q8 = rocm && w_name == "q8_0";
    if !tree.leaf(w) || (!w_q8 && w_name != BF16_FORM.name()) {
        return None;
    }
    let [n, k] = tree.node(w).shape[..] else {
        return None;
    };
    let k_align = if w_q8 { 32 } else { 16 };
    let widths = [hidden, k].iter().all(|&d| d > 0 && d <= MAX_DIM);
    if !widths
        || !hidden.is_multiple_of(32)
        || !k.is_multiple_of(k_align)
        || n != HC_STREAMS * hidden
    {
        return None;
    }
    let rows = tree.elements(mix) / hidden;
    if rows == 0
        || rows > MAX_ROWS
        || tree.node(down).shape.last() != Some(&k)
        || tree.elements(down) != rows * k
        || tree.elements(hn) != rows * n
    {
        return None;
    }
    let forms = [down, hn, mix].map(|t| form_bf16(tree.node(t).form));
    let site = Site {
        reads: [down, w, hn],
        sizes: [rows, hidden, k],
        bf16: [forms[0]?, forms[1]?, forms[2]?],
        w_q8,
        tiled: compute == Some(Compute::Bf16),
    };
    Some(vec![fused(tree, &site, rocm)?])
}

fn check_hc_up_mix(tree: &Tree, at: T) -> Option<Result<Vec<Draft>, String>> {
    check_named(tree, at, &UP_MIX, false).map(Ok)
}

fn check_rocm(tree: &Tree, at: T) -> Option<Result<Vec<Draft>, String>> {
    check_named(tree, at, &ROCM_UP_MIX, true).map(Ok)
}

cuda_rule!("cuda_hc_up_mix", check = check_hc_up_mix);
rocm_rule!("rocm_hc_up_mix", check = check_rocm);
