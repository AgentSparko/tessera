//! Trellis MMA kernels: small-batch and prefill from pre-rotated blocks.

use super::{
    DTR_SMEM, DTR_WIDE_SMEM, dtr_needs, elem, is_k2_form, is_mul1_f16, is_q7x, prefill_defs,
    prefill_source_with, trellis_source_with,
};
use crate::io_defs;
use tessera_device::cuda_prefixed;
use tessera_graph::Order;
use tessera_linear::io::{
    BLOCK, RocmSource, THREADS, epi_accepts, epi_args, push_epi_reads, rocm_needs,
    weight_x_accepts, x_accepts,
};
use tessera_linear::launch_args;
use tessera_lower::form::Load as Stored;
use tessera_lower::{Arg, Kernel, Launch, Load, Needs, Shape, Source, Step};

const ROCM_SMEM_T1: usize = 24 * 1024;
const ROCM_SMEM_T2: usize = 32 * 1024;
const ROCM_SMEM_PRE: usize = 21_504;
/// x rows the ROCm `_v1`, `_v3`, `_n1`, `_n2` entries stage.
const ROCM_NARROW_ROWS: [usize; 4] = [1, 3, 4, 8];

/// Plain and split entry names per x-row staging.
macro_rules! entry_set {
    ($base:literal, $($rows:literal),*) => {
        [$(concat!($base, $rows), concat!($base, $rows, "s")),*]
    };
}

/// A dense entry, its block define tiling and its only-define.
#[derive(Clone, Copy)]
struct DtrPick {
    entry: &'static str,
    /// Uses the per-tile block define, not `DTR_GEN_BLK`.
    tiled: bool,
    /// Defaults its block count to the resident `dtr_gen1` groups.
    fit: bool,
    only: Option<&'static str>,
}

/// Turned k4 sets for books 0, 1, 2 and 4.
const DTR_K4: [[&str; 6]; 4] = [
    entry_set!("dtr_k4_", "t1", "t2", "t4"),
    entry_set!("dtr_k4_mul1_", "t1", "t2", "t4"),
    entry_set!("dtr_k4_pmcgx_", "t1", "t2", "t4"),
    entry_set!("dtr_k4_pmul1x_", "t1", "t2", "t4"),
];

fn dtr_pick(t: &TrellisMma) -> DtrPick {
    let ti = usize::from(t.tile > 8) + usize::from(t.tile > 16);
    let s = usize::from(t.ks > 1);
    let one = |entry, tiled, only| DtrPick {
        entry,
        tiled,
        fit: false,
        only,
    };
    let k4 = Some("MMA_ONLY_DTR_K4");
    let (names, tiled) = match (t.bits, t.book, t.turned) {
        _ if is_q7x(t.book) => (["dtr_q7x_1", "dtr_q7x_2", "dtr_q7x_4"], true),
        _ if is_mul1_f16(t.book) => (["dtr_m1f1", "dtr_m1f2", "dtr_m1f4"], true),
        (9, ..) => (["dtr_k4p5_gen1", "dtr_k4p5_gen2", "dtr_k4p5_gen4"], false),
        (8, 0, false) if t.tile == 8 => return one(["dtr_k4_p1", "dtr_k4_p1s"][s], true, k4),
        (8, 0 | 1, true) => return one(DTR_K4[t.book as usize][2 * ti + s], true, k4),
        (8, 2, true) => return one(DTR_K4[2][2 * ti + s], true, Some("MMA_ONLY_DTR_PMCGX")),
        (8, 4, true) => return one(DTR_K4[3][2 * ti + s], true, Some("MMA_ONLY_DTR_PMUL1X")),
        (k2, book, _) if is_k2_form(k2, book) || is_dtr_spec(k2, book) => {
            (["dtr_k2_gen1", "dtr_k2_gen2", "dtr_k2_gen4"], is_dtr_spec(k2, book))
        }
        _ => {
            let entry = ["dtr_gen1", "dtr_gen2", "dtr_gen4"][ti];
            return DtrPick {
                fit: ti == 0,
                ..one(entry, false, None)
            };
        }
    };
    one(names[ti], tiled, None)
}

macro_rules! rocm_dec {
    ($a:literal, $b:literal, $c:literal; $($r:literal),*) => { [$(concat!($a, $b, $c, $r), concat!($a, $b, $c, $r, "s")),*] };
    (@pair $k:literal) => { rocm_dec!("rocm_dtr_pmul_k", $k, "_"; "t1", "v1", "v3", "n1", "n2", "t2") };
    ($k:literal, $b:literal) => { rocm_dec!("rocm_dtr_k", $k, $b; "t1", "v1", "v3", "n1", "n2", "t2") };
}
macro_rules! rocm_books {
    ($m:ident; $($b:literal),*) => { [$([$m!("2", $b), $m!("3", $b), $m!("4", $b)]),*] };
    ($m:ident) => { rocm_books!($m; "_mul1_", "_pmcgx_") };
}
/// pmul1x-f16 sets for `k2` 3 to 8, with 7 unused.
macro_rules! rocm_pairs {
    ($m:ident) => { [$m!(@pair "3"), $m!(@pair "4"), $m!(@pair "5"), $m!(@pair "6"), $m!(@pair "7"), $m!(@pair "8")] };
}
fn rocm_small_entry(t: &TrellisMma) -> &'static str {
    const BOOKS: [[[&str; 12]; 3]; 2] = rocm_books!(rocm_dec);
    const PAIRS: [[&str; 12]; 6] = rocm_pairs!(rocm_dec);
    let generic = ["rocm_dtr_gen2", "rocm_dtr_gen1"][usize::from(t.tile == 16)];
    let set = match (t.bits, t.book, t.turned) {
        (8, 0, true) => rocm_dec!("4", "_"),
        (8, 0, false) => rocm_dec!("rocm_dtr_k", "4", "_"; "p1", "p1", "p1", "p1", "p1", "t2"),
        (4 | 6 | 8, 1 | 2, true) => BOOKS[t.book as usize - 1][t.bits as usize / 2 - 2],
        (3..=8, 3, true) => PAIRS[t.bits as usize - 3],
        _ => return generic,
    };
    let s = usize::from(t.ks > 1);
    let i = ROCM_NARROW_ROWS.iter().position(|&m| t.m <= m);
    match (t.tile, t.bits, t.book, t.turned) {
        (16, ..) => set[s + i.map_or(0, |a| 2 * a + 2)],
        (32, 8, 0..=2, true) => set[10 + s],
        _ => generic,
    }
}

fn rocm_small_needs(tile: usize) -> Needs {
    let smem = [ROCM_SMEM_T2, ROCM_SMEM_T1][usize::from(tile == 16)];
    rocm_needs(smem, THREADS, true)
}

/// 32-bit registers in one SM, sm_50 through sm_12x.
const SM_REGISTERS: usize = 64 * 1024;

/// The fewest resident threads of any SM from sm_80 on.
const SM_THREADS: usize = 1536;

/// The fewest shared bytes of any SM from sm_80 on.
const SM_SHARED: usize = 100 * 1024;

/// Registers per thread `dtr_gen1` holds without spills.
const GEN1_REGISTERS: usize = 80;

/// Groups of `dtr_gen1` one SM keeps resident.
fn gen1_groups() -> usize {
    let by_registers = SM_REGISTERS / (THREADS * GEN1_REGISTERS);
    by_registers
        .min(SM_THREADS / THREADS)
        .min(SM_SHARED / DTR_SMEM)
}

fn is_dtr_spec(bits: u32, book: u32) -> bool {
    !is_mul1_f16(book) && !is_q7x(book) && matches!(bits, 3 | 4 | 5 | 6 | 8)
}

pub(crate) fn is_k2_spec(bits: u32, book: u32) -> bool {
    is_k2_form(bits, book) && is_dtr_spec(bits, book)
}

fn dtr_source(t: &TrellisMma) -> Source {
    let p = dtr_pick(t);
    let spec_k2 = p.only.is_none() && is_dtr_spec(t.bits, t.book);
    let def = if p.tiled {
        ["DTR_T1_BLK", "DTR_T2_BLK", "DTR_T4_BLK"]
            [usize::from(t.tile > 8) + usize::from(t.tile > 16)]
    } else {
        "DTR_GEN_BLK"
    };
    let fit = p.fit.then(gen1_groups);
    let mut defs = vec![("MMA_ONLY_KIND", 1)];
    defs.extend(t.min_blocks.map(|v| v as usize).or(fit).map(|v| (def, v)));
    if is_mul1_f16(t.book) || is_q7x(t.book) {
        let [k_def, t_def, s_def] = if is_mul1_f16(t.book) {
            ["MMA_ONLY_M1F", "MMA_M1F_TURNED", "MMA_M1F_SPLIT"]
        } else {
            ["MMA_ONLY_Q7X", "MMA_Q7X_TURNED", "MMA_Q7X_SPLIT"]
        };
        defs.extend([
            (k_def, t.bits as usize),
            (t_def, usize::from(t.turned)),
            (s_def, usize::from(t.ks > 1)),
        ]);
    } else if let Some(only) = p.only {
        defs.push((only, 1));
    } else if is_k2_form(t.bits, t.book) || spec_k2 {
        defs.push(("MMA_ONLY_K2_GEN", 1));
        if t.bits == 9 {
            defs.push(("TRELLIS_K4P5", 1));
        } else if spec_k2 {
            defs.extend([
                ("MMA_K2_BOOK", t.book as usize),
                ("MMA_K2_BITS", t.bits as usize),
                ("MMA_K2_TURNED", usize::from(t.turned)),
                ("MMA_K2_SPLIT", usize::from(t.ks > 1)),
            ]);
        }
    }
    defs.extend((t.epi != 0).then_some(("DTR_EPI", (t.epi & 15) as usize)));
    trellis_source_with(p.entry, io_defs(defs, t.x_bf16, t.y_bf16, t.o_bf16))
}

/// Kernel name. `pre`: 0 fp16, 1 MXFP8, 2 int8.
fn trellis_name(form: &dyn Stored, rocm: bool, turned: bool, pre: Option<u32>) -> &'static str {
    let [plain, rotated] = match (rocm, pre) {
        (true, None) => ["rocm_trellis_mma", "rocm_trellis_turned"],
        (true, Some(_)) => ["rocm_trellis_plain_pf", "rocm_trellis_pf"],
        (false, None) => ["trellis_mma", "trellis_turned"],
        (false, Some(0)) => ["trellis_mma_f16", "trellis_turned_f16"],
        (false, Some(1)) => ["trellis_mma_pf", "trellis_turned_pf"],
        (false, Some(_)) => ["trellis_mma_a8", "trellis_turned_a8"],
    };
    form.suffixed(if turned { rotated } else { plain })
}

macro_rules! dtr_mma_kernel {
    (
        $(#[$meta:meta])*
        struct $name:ident {
            name: $kname:expr,
            accepts: $accepts:ident,
            emits: $emits:ident,
            rocm_needs: $rneeds:expr,
            cuda_smem: $csmem:expr,
            rocm_entry: $rentry:path,
            rocm_x_bf16: $rx:expr,
            cuda_source: $csource:ident,
            launches: $launches:ident,
            load: $load:ident,
            extra: { $($field:ident : $fty:ty,)* }
        }
    ) => {
        $(#[$meta])*
        #[derive(Clone, Debug, Kernel)]
        #[launch(
            name = ($kname)(self),
            sizes = [self.m, self.n, self.k],
            work = self.m * self.n * self.k,
            accepts = $accepts,
            emits = $emits,
            needs = if self.rocm.is_some() { ($rneeds)(self) } else { dtr_needs(($csmem)(self)) },
            order = Order::PerConfig,
            source = if let Some(src) = self.rocm.0 {
                tessera_lower::Source::rocm(
                    cuda_prefixed(src, io_defs([], ($rx)(self), self.y_bf16, self.o_bf16)),
                    $rentry(self),
                )
            } else {
                $csource(self)
            },
            launches = $launches,
            load = $load,
            load_key = tessera_lower::load_key((
                (self.m, self.n, self.k, self.ks, self.tile, self.min_blocks),
                (self.bits, self.book, self.turned, self.y_bf16, self.rocm.is_some()),
                ($(self.$field,)*),
                self.form.name(),
            )),
            unproven,
        )]
        pub struct $name {
            pub m: usize,
            pub n: usize,
            pub k: usize,
            pub ks: usize,
            pub tile: usize,
            pub min_blocks: Option<u32>,
            pub bits: u32,
            pub book: u32,
            pub turned: bool,
            pub y_bf16: bool,
            pub rocm: RocmSource,
            $(pub $field: $fty,)*
            pub form: &'static dyn Stored,
        }

        fn $emits(k: &$name, form: &dyn Stored) -> bool {
            x_accepts(k.y_bf16, form)
        }
    };
}

dtr_mma_kernel! {
    /// Dense trellis matmul with warp-per-tile MMA and split-K.
    struct TrellisMma {
        name: |t: &TrellisMma| trellis_name(t.form, t.rocm.is_some(), t.turned, None),
        accepts: mma_accepts,
        emits: mma_emits,
        rocm_needs: |t: &TrellisMma| rocm_small_needs(t.tile),
        cuda_smem: |t: &TrellisMma| {
            let base = if is_mul1_f16(t.book) {
                DTR_WIDE_SMEM
            } else if is_q7x(t.book) && t.tile < 32 {
                (2048 + 2 * 128 * t.bits as usize) * 4
            } else if t.bits == 9 {
                DTR_SMEM + 1024
            } else if dtr_pick(t).only.is_none() && is_dtr_spec(t.bits, t.book) && t.tile < 32 {
                (2048 + 2 * 256 * t.bits as usize) * 4
            } else {
                DTR_SMEM
            };
            base + usize::from(t.ks > 1) * 4
        },
        rocm_entry: rocm_small_entry,
        rocm_x_bf16: |t: &TrellisMma| t.x_bf16,
        cuda_source: dtr_source,
        launches: mma_launches,
        load: mma_load,
        extra: {
            x_bf16: bool,
            epi: u32,
            o_bf16: bool,
        }
    }
}

fn trellis_accepts(
    input: usize,
    other_at: usize,
    has_epi: bool,
    mode: u32,
    io: [bool; 2],
    weight: &dyn Stored,
    form: &dyn Stored,
) -> bool {
    if has_epi && input >= other_at {
        return epi_accepts(mode, input, other_at, io[1], form);
    }
    weight_x_accepts(input, io[0], weight, form)
}

fn mma_accepts(k: &TrellisMma, input: usize, form: &dyn Stored) -> bool {
    let other_at = 2 + usize::from(k.turned) * 2;
    trellis_accepts(
        input,
        other_at,
        true,
        k.epi,
        [k.x_bf16, k.o_bf16],
        k.form,
        form,
    )
}

fn trellis_mma_load(
    form: &dyn Stored,
    dims: [usize; 4],
    tile: usize,
    x_elem: usize,
    y_elem: usize,
    scales: &[usize],
) -> Option<Load> {
    let [m, n, k, ks] = dims;
    let groups = (n / BLOCK) * ks * m.div_ceil(tile);
    let mut reads = vec![form.bytes(n * k) as f64, (x_elem * m * k) as f64];
    reads.extend(scales.iter().map(|&len| (4 * len) as f64));
    Some(Load {
        threads: groups * THREADS,
        group: THREADS,
        trips: (k / BLOCK / ks) as f64,
        reads,
        written: (y_elem * ks * m * n) as f64,
        flight: 1024.0,
        ..Load::default()
    })
}

fn kernel_bits(rocm: bool, bits: u32, book: u32) -> u32 {
    if rocm || is_k2_form(bits, book) || is_q7x(book) {
        bits
    } else {
        bits / 2
    }
}

fn mma_load(t: &TrellisMma, _: usize) -> Option<Load> {
    let scales: &[usize] = if t.turned { &[t.k, t.n] } else { &[] };
    let (xe, ye) = (elem(t.x_bf16), elem(t.y_bf16));
    let mut load = trellis_mma_load(t.form, [t.m, t.n, t.k, t.ks], t.tile, xe, ye, scales)?;
    push_epi_reads(&mut load.reads, t.epi, t.o_bf16, t.m, t.n);
    Some(load)
}

fn mma_launches(t: &TrellisMma, step: &Step) -> Vec<Launch> {
    let shape = Shape::grid(((t.n / BLOCK) * t.ks, t.m.div_ceil(t.tile)), THREADS);
    let sizes = [t.m, t.n, t.k, t.ks];
    let arg_bits = kernel_bits(t.rocm.is_some(), t.bits, t.book);
    let mut args = launch_args(step, sizes, arg_bits, t.book, t.turned);
    if t.turned && t.ks > 1 {
        args[3] = step.read(3);
    }
    let (part, cnt) = if t.ks > 1 {
        (step.out_at(1), step.out_at(2))
    } else {
        (step.out(), step.out())
    };
    args.extend([part, cnt]);
    let other_at = 2 + usize::from(t.turned) * 2;
    let (other, bias) = epi_args(step, other_at, t.epi, t.epi != 0, false);
    args.extend([other, bias, Arg::value(&t.epi)]);
    crate::one_launch(args, shape)
}

/// K2-form entry names in `prefill.cu` for `$nt` tile rows.
macro_rules! pre_k2_entry {
    (@pair $name:literal, $nt:literal, $split:expr) => {
        [concat!($name, $nt), concat!($name, $nt, "s")][usize::from($split)]
    };
    ($nt:literal, $t:expr) => {{
        let s = $t.ks > 1;
        match ($t.book, $t.bits) {
            (5, _) => pre_k2_entry!(@pair "dtr_pre_m1f_", $nt, s),
            (3, k2) if $t.a8 != 0 => tessera_cuda_trellis_a8::pre_entry($nt, k2, s),
            (3, 3) => pre_k2_entry!(@pair "dtr_pre_pmul_k3_", $nt, s),
            (3, 4) => pre_k2_entry!(@pair "dtr_pre_pmul_k4_", $nt, s),
            (3, 5) => pre_k2_entry!(@pair "dtr_pre_pmul_k5_", $nt, s),
            (3, 6) => pre_k2_entry!(@pair "dtr_pre_pmul_k6_", $nt, s),
            (3, 9) => pre_k2_entry!(@pair "dtr_pre_pmul_k9_", $nt, s),
            (3, _) => pre_k2_entry!(@pair "dtr_pre_pmul_k8_", $nt, s),
            (4, 3) => pre_k2_entry!(@pair "dtr_pre_pmul1x_k3_", $nt, s),
            (4, _) => pre_k2_entry!(@pair "dtr_pre_pmul1x_k5_", $nt, s),
            (_, 3) => pre_k2_entry!(@pair "dtr_pre_pmcgx_k3_", $nt, s),
            (_, _) => pre_k2_entry!(@pair "dtr_pre_pmcgx_k5_", $nt, s),
        }
    }};
}

macro_rules! q7x_names {
    ($sfx:literal; $($nt:literal),*) => { [$([concat!("dtr_pre_gen", $nt, "_k3_b6", $sfx), concat!("dtr_pre_gen", $nt, "_k4_b6", $sfx), concat!("dtr_pre_gen", $nt, "_k5_b6", $sfx)]),*] };
}

/// A prefill entry, and true for a hand k4 entry.
fn dtr_pre_entry(t: &TrellisPreMma) -> (&'static str, bool) {
    let ni = pre_nt(t.tile) / 4 - 1;
    if is_q7x(t.book) {
        const Q7X: [[[&str; 3]; 4]; 2] =
            [q7x_names!(""; 4, 8, 12, 16), q7x_names!("s"; 4, 8, 12, 16)];
        let ki = (t.bits as usize).saturating_sub(3).min(2);
        return (Q7X[usize::from(t.ks > 1)][ni][ki], false);
    }
    if is_k2_form(t.bits, t.book) {
        let entry = match t.tile {
            128 => pre_k2_entry!(16, t),
            96 => pre_k2_entry!(12, t),
            64 => pre_k2_entry!(8, t),
            _ => pre_k2_entry!(4, t),
        };
        return (entry, false);
    }
    if (t.bits, t.book, t.turned) == (8, 0, true) && matches!(t.tile, 32 | 64 | 96 | 128) {
        let names = [
            ["dtr_pre_k4_t4", "dtr_pre_k4_t4s", "dtr_pre_k4_t4r"],
            ["dtr_pre_k4_t8", "dtr_pre_k4_t8s", "dtr_pre_k4_t8r"],
            ["dtr_pre_k4_t12", "dtr_pre_k4_t12s", "dtr_pre_k4_t12r"],
            ["dtr_pre_k4_t16", "dtr_pre_k4_t16s", "dtr_pre_k4_t16r"],
        ];
        let si = usize::from(t.ks > 1) + 2 * usize::from(t.ks <= 1 && t.rot_out);
        return (names[ni][si], true);
    }
    let (k2, book) = pgen_branch(t);
    let at = PGEN_BOOKS
        .iter()
        .position(|&b| b == book)
        .expect("gen book");
    let si = usize::from(t.ks > 1) + 2 * usize::from(t.ks <= 1 && t.rot_out);
    (PGEN[si][ni][k2 as usize / 2 - 2][at], false)
}

/// Rows of one prefill tile thread group.
fn pre_nt(tile: usize) -> usize {
    match tile {
        128 => 16,
        96 => 12,
        64 => 8,
        _ => 4,
    }
}

/// The `k2` and `book` gen branch for `t`.
fn pgen_branch(t: &TrellisPreMma) -> (u32, u32) {
    if is_q7x(t.book) {
        return (t.bits.clamp(3, 5), t.book);
    }
    let k2 = if matches!(t.bits, 4 | 6) { t.bits } else { 8 };
    let book = if matches!(t.book, 1 | 2 | 4) {
        t.book
    } else {
        0
    };
    (k2, book)
}

/// Gen entry names in `prefill.cu`, by `nt`, `k2` and `book`.
macro_rules! pgen_names {
    ($sfx:literal; $($nt:literal),*) => { [$(pgen_names!(@k2 $sfx; $nt, 4, 6, 8)),*] };
    (@k2 $sfx:literal; $nt:literal, $($k:literal),*) => { [$(pgen_names!(@book $sfx; $nt, $k, 0, 1, 2, 4)),*] };
    (@book $sfx:literal; $nt:literal, $k:literal, $($b:literal),*) => {
        [$(concat!("dtr_pre_gen", $nt, "_k", $k, "_b", $b, $sfx)),*]
    };
}

const PGEN: [[[[&str; 4]; 3]; 4]; 3] = [
    pgen_names!(""; 4, 8, 12, 16),
    pgen_names!("s"; 4, 8, 12, 16),
    pgen_names!("r"; 4, 8, 12, 16),
];

/// The books of `PGEN`'s last index.
const PGEN_BOOKS: [u32; 4] = [0, 1, 2, 4];

macro_rules! rocm_pre_set {
    (@gen $($n:literal),*) => { [$(concat!("rocm_dtr_pre_gen", $n)),*] };
    (@pair $k:literal) => { rocm_pre_set!("rocm_dtr_pre_pmul_k", $k, "_"; "t4", "t4s", "t4r", "t8", "t8s", "t8r", "t16") };
    ($a:literal, $b:literal, $c:literal; $($s:literal),*) => { [$(concat!($a, $b, $c, $s)),*, "rocm_dtr_pre_gen16", concat!($a, $b, $c, "t16r")] };
    ($k:literal, $b:literal) => { rocm_pre_set!("rocm_dtr_pre_k", $k, $b; "t4", "t4s", "t4r", "t8", "t8s", "t8r", "t16") };
}
fn rocm_pre_entry(t: &TrellisPreMma) -> &'static str {
    const BOOKS: [[[&str; 9]; 3]; 2] = rocm_books!(rocm_pre_set);
    const PAIRS: [[&str; 9]; 6] = rocm_pairs!(rocm_pre_set);
    let ti = usize::from(t.tile == 128) + 2 * usize::from(t.tile == 256);
    let set = match (t.bits, t.book, t.turned && matches!(t.tile, 64 | 128 | 256)) {
        (8, 0, true) => rocm_pre_set!("4", "_"),
        (4 | 6 | 8, 1 | 2, true) => BOOKS[t.book as usize - 1][t.bits as usize / 2 - 2],
        (3..=8, 3, true) => PAIRS[t.bits as usize - 3],
        _ => return rocm_pre_set!(@gen 4, 8, 16)[ti],
    };
    set[3 * ti + usize::from(t.ks > 1) + 2 * usize::from(t.ks <= 1 && t.rot_out)]
}

fn dtr_pre_source(t: &TrellisPreMma) -> Source {
    let (entry, only_k4) = dtr_pre_entry(t);
    let k2 = is_k2_form(t.bits, t.book);
    let ti = pre_nt(t.tile) / 4 - 1;
    let def = [
        [
            "DTR_GEN4_BLK",
            "DTR_GEN8_BLK",
            "DTR_GEN12_BLK",
            "DTR_GEN16_BLK",
        ],
        ["DTR_T4_BLK", "DTR_T8_BLK", "DTR_T12_BLK", "DTR_T16_BLK"],
    ][usize::from(only_k4)][ti];
    let blk = t.min_blocks.map(|v| (def, v));
    let mut defs = prefill_defs(false, t.mx8, only_k4, blk, [false, t.y_bf16, t.o_bf16]);
    defs.extend((t.swizzle != 16).then_some(("DTR_PRE_SWIZZLE", t.swizzle)));
    defs.extend((t.out_stream_mb != 8).then_some(("DTR_OUT_STREAM_MB", t.out_stream_mb)));
    defs.extend((t.w_keep_l2 != 0).then_some(("DTR_W_KEEP_L2", t.w_keep_l2)));
    defs.extend((t.a8 != 0).then_some(("DTR_A8", t.a8 as usize)));
    if !only_k4 {
        let (bits, book) = if k2 { (t.bits, t.book) } else { pgen_branch(t) };
        defs.extend([
            ("PRE_ONLY_DTR_GEN", 1),
            ("PRE_ONLY_NT", pre_nt(t.tile)),
            ("PRE_ONLY_BOOK", book as usize),
            ("PRE_ONLY_K2", bits as usize),
        ]);
        defs.extend((t.ks > 1).then_some(("PRE_ONLY_SPLIT", 1)));
        defs.extend((t.ks <= 1 && t.rot_out).then_some(("PRE_ONLY_ROT", 1)));
        defs.extend(k2.then_some(("PRE_ONLY_K2_GEN", 1)));
        let k2_t = t.ks == 1;
        defs.extend(k2_t.then_some(("PRE_ONLY_TURNED", usize::from(t.turned))));
    }
    prefill_source_with(entry, defs)
}

fn pre_cuda_smem(t: &TrellisPreMma) -> usize {
    if t.a8 != 0 {
        return tessera_cuda_trellis_a8::mma_smem(pre_nt(t.tile), t.bits, t.a8 == 1);
    }
    let (ti, w) = (pre_nt(t.tile) / 4 - 1, t.bits as usize);
    if is_q7x(t.book) {
        return if t.mx8 {
            [
                20_736,
                ((4352 + 256 * w) * 4).max(20_736),
                (6528 + 256 * w) * 4,
                (8704 + 256 * w) * 4,
            ][ti]
        } else if t.tile == 32 {
            24_576
        } else if t.tile == 96 {
            24_576 + 1024 * w
        } else {
            32_768 + 1024 * w
        };
    }
    if t.bits > 8 {
        return [
            [40_960, 28_672, 36_864, 45_056],
            [33_280, 20_736, 26_128, 34_832],
        ][usize::from(t.mx8)][ti];
    }
    let pmcgx_fast = t.mx8 && t.ks == 1 && !t.rot_out && t.bits == 8 && t.book == 2;
    let small_k2 = is_k2_form(t.bits, t.book) && matches!(t.bits, 3 | 4);
    match (t.tile, t.mx8, small_k2) {
        (32, true, _) => 20_736,
        (64, true, true) => (4352 + 512 * w) * 4,
        (64, true, false) if pmcgx_fast => 17_408,
        (64, true, false) => 20_736,
        (96, true, true) => (6528 + 512 * w) * 4,
        (96, true, false) => 26_128,
        (128, true, true) => (8704 + 512 * w) * 4,
        (128, true, false) if pmcgx_fast => 34_816,
        (128, true, false) => 34_832,
        (_, true, _) => 20_736,
        (32, false, true) => 24_576,
        (32, false, false) => 32_768,
        (96, false, true) => 24_576 + 2048 * w,
        (96, false, false) => 40_960,
        (_, false, true) => 32_768 + 2048 * w,
        (_, false, false) => 49_152,
    }
}

dtr_mma_kernel! {
    /// Prefill dense trellis matmul from pre-rotated input blocks.
    struct TrellisPreMma {
        name: |t: &TrellisPreMma| {
            trellis_name(t.form, t.rocm.is_some(), t.turned, Some(u32::from(t.mx8) + 2 * t.a8.min(1)))
        },
        accepts: pre_mma_accepts,
        emits: pre_mma_emits,
        rocm_needs: |_: &TrellisPreMma| rocm_needs(ROCM_SMEM_PRE, THREADS, true),
        cuda_smem: pre_cuda_smem,
        rocm_entry: rocm_pre_entry,
        rocm_x_bf16: |_: &TrellisPreMma| false,
        cuda_source: dtr_pre_source,
        launches: pre_mma_launches,
        load: pre_mma_load,
        extra: {
            mx8: bool,
            mode: u32,
            o_bf16: bool,
            rot_out: bool,
            swizzle: usize,
            a8: u32,
            out_stream_mb: usize,
            w_keep_l2: usize,
        }
    }
}

fn pre_mma_accepts(k: &TrellisPreMma, input: usize, form: &dyn Stored) -> bool {
    let other_at = 2 + usize::from(k.turned && k.ks == 1);
    trellis_accepts(
        input,
        other_at,
        k.ks == 1,
        k.mode,
        [false, k.o_bf16],
        k.form,
        form,
    )
}

fn pre_mma_load(t: &TrellisPreMma, _: usize) -> Option<Load> {
    let scales: &[usize] = if t.turned && t.ks == 1 { &[t.n] } else { &[] };
    let x_elem = if t.mx8 || t.a8 != 0 { 1 } else { 2 };
    let y_elem = if t.rot_out { x_elem } else { elem(t.y_bf16) };
    let mut load = trellis_mma_load(
        t.form,
        [t.m, t.n, t.k, t.ks],
        t.tile,
        x_elem,
        y_elem,
        scales,
    )?;
    if t.ks == 1 {
        push_epi_reads(&mut load.reads, t.mode, t.o_bf16, t.m, t.n);
        if t.rot_out {
            load.reads.push((4 * t.n) as f64);
        }
    }
    Some(load)
}

fn pre_mma_launches(t: &TrellisPreMma, step: &Step) -> Vec<Launch> {
    let shape = Shape::grid(((t.n / BLOCK) * t.ks, t.m.div_ceil(t.tile)), THREADS);
    let has_svh = t.turned && t.ks == 1;
    let svh = if has_svh { step.read(2) } else { step.read(0) };
    let (other, bias) = epi_args(step, 2 + usize::from(has_svh), t.mode, t.ks == 1, t.rot_out);
    let arg_bits = kernel_bits(t.rocm.is_some(), t.bits, t.book);
    let mut args = vec![step.read(0), step.read(1), svh, other, bias, step.out()];
    args.extend([t.m, t.n, t.k].map(Arg::count));
    args.extend([
        Arg::value(&arg_bits),
        Arg::value(&t.book),
        Arg::count(usize::from(t.turned)),
        Arg::value(&t.mode),
        Arg::count(t.ks),
    ]);
    crate::one_launch(args, shape)
}
