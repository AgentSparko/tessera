//! Warp-parallel entropy-coded MXFP8 (`ec_mxfp8`) CUDA matmul rule.

use tessera_device::epilogue::{
    self, EPI_BIAS_ADD, EPI_BIAS_SILU, EPI_GELU, EPI_GELU_TANH, EPI_ROW_SCALE_ADD, has_bias2,
    has_other,
};
use tessera_device::{Backend, cuda_rule, f32_only, io_defs, needs};
use tessera_graph::{Op, Order};
use tessera_linear::io::{epi_accepts, push_epi_reads, weight_x_accepts, x_accepts};
use tessera_linear::{
    Epi, MatmulBase, MmDims, check_mm_base_with, epi_mid_bf16, is_io, match_cuda_site,
    match_mm_site,
};
use tessera_lower::form::Load as Stored;
use tessera_lower::module::Target;
use tessera_lower::{
    Arg, Compute, Draft, Kernel, Launch, Load, Needs, Ops, Platform, Read, Shape, Source, Step, T,
    Term, Tree, load_key,
};
use tessera_mem::ec_mxfp8::{CHUNK, NAME as EC_NAME, decode_smem, exp_stride};

const SRC: &str = include_str!("ec_mxfp8.cu");
const WARPS: usize = 4;
const THREADS: usize = WARPS * 32;
const TC_WARPS: usize = 8;
const TC_THREADS: usize = TC_WARPS * 32;
const TC_SMEM_FIXED: usize = 256 + TC_WARPS * 272 + 8 * 8 * 12 * 4 + 64;
const MAX_N: usize = (u32::MAX as usize) - 16;
const MAX_K: usize = (u32::MAX as usize) - 1024;
const MAX_M: usize = (u32::MAX as usize) - 16;

tessera_device::device_module!(
    ec_mxfp8_source,
    ec_mxfp8_source_with = Cuda("ec_mxfp8.kernel", SRC)
);

const EC_M8_BASE_BLK: usize = 3;
const EC_MN_BASE_BLK: usize = 4;

tessera_lower::knob_table! {
    kernel "cuda_ec_mxfp8" as EcTune;
    evict, knob 0..=1, unset;
    m1_min_blocks, knob 1..=12, unset;
    mn_min_blocks, knob 1..=7, unset;
    mn_min_blocks = 6, rows 9..=65536, chip "sm_121";
    m8_min_blocks, knob 1..=6, unset;
    m8_min_blocks = 4, chip "sm_121";
    occ_wave_sms = 0, knob 0..=512;
    occ_wave_sms = 48, chip "sm_121";
    prefill_min_rows = 32, knob 9..=4096;
    prefill_min_rows = 17, chip "sm_121";
    tc = 1, knob 0..=1;
    tc_min_n = 1024, knob 1..=65536;
    tc_min_rows = 9, knob 1..=4096;
    tc_min_rows = 5, chip "sm_121";
    tc_max_rows = 31, knob 0..=4096;
    tc_max_rows = 64, chip "sm_121";
    tc_min_blocks, knob 1..=6, unset;
}

fn pick_min_blocks(groups: usize, sms: usize, base: usize, want: Option<usize>) -> Option<u32> {
    let hi = want?;
    let use_hi = sms == 0 || hi <= base || groups.div_ceil(sms * hi) < groups.div_ceil(sms * base);
    use_hi.then_some(hi as u32)
}

/// Matched `ec_mxfp8` matmul site.
struct EcSite {
    x: T,
    w: T,
    m: usize,
    n: usize,
    k: usize,
    x_bf16: bool,
    form: &'static dyn Stored,
}

impl MmDims for EcSite {
    fn dims(&self) -> (usize, usize) {
        (self.m, self.n)
    }
}

fn check_bounds(m: usize, n: usize, k: usize) -> Option<()> {
    let ok = (1..=MAX_M).contains(&m) && (1..=MAX_N).contains(&n);
    if !ok || !(CHUNK..=MAX_K).contains(&k) || !k.is_multiple_of(CHUNK) {
        return None;
    }
    u32::try_from(m).ok()?;
    u32::try_from(n).ok()?;
    u32::try_from(k).ok()?;
    u32::try_from(n.div_ceil(WARPS)).ok()?;
    u32::try_from(m.div_ceil(4)).ok()?;
    u32::try_from(exp_stride(k)).ok()?;
    m.checked_mul(k)?.checked_mul(4)?;
    m.checked_mul(n)?.checked_mul(4)?;
    Some(())
}

fn pick_site(tree: &Tree, mat: T) -> Option<EcSite> {
    let node = tree.node(mat);
    if node.term != Term::Op(Op::Matmul) {
        return None;
    }
    let (x, w) = (node.args[0], node.args[1]);
    let [n, k] = tree.node(w).shape[..] else {
        return None;
    };
    let form = tree.node(w).form;
    if form.name() != EC_NAME || !tree.leaf(w) {
        return None;
    }
    if n == 0 || k == 0 || !is_io(node.form, true) {
        return None;
    }
    let x_name = tree.node(x).form.name();
    let x_bf16 = match x_name {
        "f32" => false,
        "bf16" => true,
        _ => return None,
    };
    let elems = tree.elements(x);
    if !elems.is_multiple_of(k) {
        return None;
    }
    let m = elems / k;
    check_bounds(m, n, k)?;
    Some(EcSite {
        x,
        w,
        m,
        n,
        k,
        x_bf16,
        form,
    })
}

fn entry_name(m: usize) -> &'static str {
    match m {
        1 => "cuda_ec_mxfp8_m1",
        2 => "cuda_ec_mxfp8_m2",
        3 => "cuda_ec_mxfp8_m3",
        4 => "cuda_ec_mxfp8_m4",
        5 => "cuda_ec_mxfp8_m5",
        6 => "cuda_ec_mxfp8_m6",
        7 | 8 => "cuda_ec_mxfp8_m8",
        _ => "cuda_ec_mxfp8_mt",
    }
}

/// Warp-parallel canonical Huffman `ec_mxfp8` CUDA matmul kernel.
#[derive(Clone, Copy, Debug, Kernel)]
#[launch(
    name = if self.tc { "cuda_ec_mxfp8_tc" } else { "cuda_ec_mxfp8" },
    sizes = [self.dims[0], self.dims[1], self.dims[2]],
    work = self.dims[0] * self.dims[1] * self.dims[2],
    accepts = ec_accepts(self, input, form),
    emits = x_accepts(self.y_bf16, form),
    needs = ec_needs(self),
    order = Order::PerConfig,
    source = ec_source(self),
    launches = ec_launches,
    shape = ec_shape(self),
    load = ec_load,
    load_key = load_key((
        self.dims, self.mode, self.tc, self.x_bf16, self.y_bf16, self.o_bf16,
        self.mid_bf16, self.evict, self.min_blocks, self.form.name(),
    )),
    unproven,
)]
struct CudaEcMxfp8 {
    dims: [usize; 3],
    mode: u32,
    tc: bool,
    x_bf16: bool,
    y_bf16: bool,
    o_bf16: bool,
    mid_bf16: bool,
    evict: Option<u32>,
    min_blocks: Option<u32>,
    form: &'static dyn Stored,
}

fn ec_needs(k: &CudaEcMxfp8) -> Needs {
    if k.tc {
        let smem = tc_smem(k.dims[2]);
        Needs {
            mxfp8_tile: true,
            dynamic_shared: smem,
            ..needs(Backend::Cuda, smem, TC_THREADS)
        }
    } else {
        let smem = decode_smem(k.dims[2]);
        Needs {
            dynamic_shared: smem,
            ..needs(Backend::Cuda, smem, THREADS)
        }
    }
}

fn ec_source(k: &CudaEcMxfp8) -> Source {
    let m = k.dims[0];
    let mut defs = Vec::new();
    if let Some(ev) = k.evict {
        defs.push(("EC_EVICT", ev as usize));
    }
    if let Some(mb) = k.min_blocks {
        let key = if k.tc {
            "EC_TC_BLK"
        } else {
            match m {
                1 => "EC_M1_BLK",
                5..=8 => "EC_M8_BLK",
                _ => "EC_MN_BLK",
            }
        };
        defs.push((key, mb as usize));
    }
    if k.mode == 0 {
        defs.push(("EC_PLAIN", 1));
    }
    if k.mid_bf16 {
        defs.push(("EC_MID_BF16", 1));
    }
    let mut io = io_defs(None, !k.tc && k.x_bf16, k.y_bf16, k.o_bf16);
    io.extend(defs);
    let entry = if k.tc { tc_entry(m) } else { entry_name(m) };
    ec_mxfp8_source_with(entry, io)
}

fn ec_accepts(k: &CudaEcMxfp8, input: usize, form: &dyn Stored) -> bool {
    if input >= 2 {
        return epi_accepts(k.mode, input, 2, k.o_bf16, form);
    }
    if k.tc && input == 0 {
        return form.name() == "u32";
    }
    weight_x_accepts(input, k.x_bf16, k.form, form)
}

fn ec_shape(k: &CudaEcMxfp8) -> Shape {
    let [m, n, _] = k.dims;
    if k.tc {
        return Shape::Grid {
            across: n.div_ceil(TC_WARPS),
            down: m.div_ceil(tc_bm(m)),
            threads: TC_THREADS,
        };
    }
    let down = if m <= 8 { 1 } else { m.div_ceil(4) };
    Shape::Grid {
        across: n.div_ceil(WARPS),
        down,
        threads: THREADS,
    }
}

fn ec_launches(k: &CudaEcMxfp8, step: &Step) -> Vec<Launch> {
    let [m, n, kk] = k.dims;
    let other = if has_other(k.mode) {
        step.read(2)
    } else {
        step.read(0)
    };
    vec![Launch {
        args: vec![
            step.read(0),
            step.read(1),
            other,
            step.out(),
            Arg::count(m),
            Arg::count(n),
            Arg::count(kk),
            Arg::value(&k.mode),
            Arg::count(exp_stride(kk)),
        ],
        shape: ec_shape(k),
    }]
}

fn ec_load(k: &CudaEcMxfp8, _: usize) -> Option<Load> {
    let [m, n, kk] = k.dims;
    let y_e = if k.y_bf16 { 2 } else { 4 };
    let (warps, threads, down, x_bytes, trip, smem) = if k.tc {
        let trip = Ops {
            float: 8.0,
            int: 32.0,
            loads: 1.5,
            width: 16.0,
            fresh: 1.0,
            shared: 2.0,
            held: 64.0,
            ..Ops::default()
        };
        (
            TC_WARPS,
            TC_THREADS,
            m.div_ceil(tc_bm(m)),
            (m * (kk + kk / 32)) as f64,
            trip,
            tc_smem(kk),
        )
    } else {
        let x_e = if k.x_bf16 { 2 } else { 4 };
        let m_tile = if m <= 8 { m } else { 4 };
        let trip = Ops {
            float: (20 * m_tile) as f64,
            int: 36.0,
            loads: 1.0 + 0.03125 * m_tile as f64,
            width: 16.0,
            fresh: 1.0,
            shared: 1.0,
            held: if m_tile == 1 { 59.0 } else { 80.0 },
            e4m3: 16.0,
            ..Ops::default()
        };
        (
            WARPS,
            THREADS,
            if m <= 8 { 1 } else { m.div_ceil(4) },
            (x_e * m * kk) as f64,
            trip,
            decode_smem(kk),
        )
    };
    let groups = n.div_ceil(warps) * down;
    let w_bytes = (n * kk) as f64 * k.form.element_bytes() * down as f64;
    let mut reads = vec![w_bytes, x_bytes];
    push_epi_reads(&mut reads, k.mode, k.o_bf16, m, n);
    Some(Load {
        threads: groups * threads,
        group: threads,
        trips: (kk / CHUNK) as f64,
        trip,
        reads,
        written: (y_e * m * n) as f64,
        flight: 256.0,
        group_bytes: smem as f64,
    })
}

fn ec_epi_ok(epi: &Epi) -> bool {
    let bad = matches!(
        epilogue::code(epi.mode),
        EPI_BIAS_ADD | EPI_BIAS_SILU | EPI_GELU | EPI_GELU_TANH | EPI_ROW_SCALE_ADD
    );
    !epi.y_mx8 && !epi.o_mx8 && !has_bias2(epi.mode) && !bad
}

fn draft_ec(tree: &Tree, at: T, site: EcSite, epi: Epi, tune: EcTune<'_>) -> Option<Vec<Draft>> {
    if !ec_epi_ok(&epi) {
        return None;
    }
    let mid_bf16 =
        epi.mode != 0 && epi_mid_bf16(tree, at, [Some(site.x), Some(site.w), epi.other])?;
    let down = if site.m <= 8 { 1 } else { site.m.div_ceil(4) };
    let groups = site.n.div_ceil(WARPS) * down;
    let sms = tune.occ_wave_sms();
    let min_blocks = match site.m {
        1 => tune.m1_min_blocks().map(|v| v as u32),
        5..=8 => pick_min_blocks(groups, sms, EC_M8_BASE_BLK, tune.m8_min_blocks()),
        _ => pick_min_blocks(groups, sms, EC_MN_BASE_BLK, tune.mn_min_blocks()),
    };
    let kernel = CudaEcMxfp8 {
        dims: [site.m, site.n, site.k],
        mode: epi.mode,
        tc: false,
        x_bf16: site.x_bf16,
        y_bf16: epi.y_bf16,
        o_bf16: epi.o_bf16,
        mid_bf16,
        evict: tune.evict().map(|v| v as u32),
        min_blocks,
        form: site.form,
    };
    let reads = [site.x, site.w].into_iter().chain(epi.other);
    Some(vec![Draft::new(kernel, reads, site.m * site.n)])
}

fn tc_supported(tree: &Tree, at: T, site: &EcSite, epi: &Epi, tune: &EcTune<'_>) -> bool {
    Platform::preset("cuda", &tree.chip).is_some_and(|p| p.mxfp8_tile().is_some())
        && tree.compute_at(at) == Compute::Bf16
        && tune.tc() != 0
        && site.n >= tune.tc_min_n()
        && site.m >= tune.tc_min_rows()
        && (tune.tc_max_rows() == 0 || site.m <= tune.tc_max_rows())
        && ec_epi_ok(epi)
        && u32::try_from(site.n.div_ceil(TC_WARPS)).is_ok()
        && u32::try_from(site.m.div_ceil(tc_bm(site.m))).is_ok()
}

fn propose(tree: &Tree, at: T) -> Option<Vec<Draft>> {
    let (site, epi) = match_cuda_site(tree, at, pick_site)?;
    let t = Target {
        rows: site.m as u64,
        chip: &tree.chip,
    };
    let tune = EcTune::at(&tree.knobs, t);
    if tc_supported(tree, at, &site, &epi, &tune) {
        return None;
    }
    draft_ec(tree, at, site, epi, tune)
}

/// Unpacks `ec_mxfp8` weight rows into raw OCP `mxfp8` scratch.
#[derive(Clone, Copy, Debug, Kernel)]
#[launch(
    name = "cuda_ec_mxfp8_unpack",
    sizes = [self.n, self.k],
    work = self.n * self.k,
    accepts = form.name() == EC_NAME,
    emits = f32_only,
    needs = unpack_needs(self),
    order = Order::PerConfig,
    source = unpack_source(self),
    launches = unpack_launches,
    shape = Shape::grid((self.n.div_ceil(WARPS), 1), THREADS),
    load = unpack_load,
    load_key = load_key((self.n, self.k, self.evict)),
    shared,
    unproven,
)]
struct CudaEcMxfp8Unpack {
    n: usize,
    k: usize,
    evict: Option<u32>,
    form: &'static dyn Stored,
}

fn unpack_smem(k: usize) -> usize {
    decode_smem(k) + WARPS * 528
}

fn unpack_needs(u: &CudaEcMxfp8Unpack) -> Needs {
    let smem = unpack_smem(u.k);
    Needs {
        dynamic_shared: smem,
        ..needs(Backend::Cuda, smem, THREADS)
    }
}

fn unpack_source(u: &CudaEcMxfp8Unpack) -> Source {
    let defs: Vec<(&str, usize)> = u
        .evict
        .map(|ev| ("EC_EVICT", ev as usize))
        .into_iter()
        .collect();
    ec_mxfp8_source_with("cuda_ec_mxfp8_unpack", defs)
}

fn unpack_launches(u: &CudaEcMxfp8Unpack, step: &Step) -> Vec<Launch> {
    vec![Launch {
        args: vec![
            step.read(0),
            step.out(),
            Arg::count(u.n),
            Arg::count(u.k),
            Arg::count(exp_stride(u.k)),
        ],
        shape: Shape::grid((u.n.div_ceil(WARPS), 1), THREADS),
    }]
}

fn unpack_load(u: &CudaEcMxfp8Unpack, _: usize) -> Option<Load> {
    let groups = u.n.div_ceil(WARPS);
    let r_bytes = (u.n * u.k) as f64 * u.form.element_bytes();
    let w_bytes = (u.n * (u.k / 32) * 33) as f64;
    let trip = Ops {
        int: 40.0,
        loads: 1.0,
        width: 16.0,
        fresh: 1.0,
        shared: 2.0,
        held: 44.0,
        ..Ops::default()
    };
    Some(Load {
        threads: groups * THREADS,
        group: THREADS,
        trips: (u.k / CHUNK) as f64,
        trip,
        reads: vec![r_bytes],
        written: w_bytes,
        flight: 256.0,
        group_bytes: unpack_smem(u.k) as f64,
    })
}

fn unpack_draft(
    w: T,
    n: usize,
    k: usize,
    evict: Option<u32>,
    form: &'static dyn Stored,
) -> Option<Draft> {
    if !(CHUNK..=MAX_K).contains(&k) || !k.is_multiple_of(CHUNK) || !(1..=MAX_N).contains(&n) {
        return None;
    }
    let out_f32 = n.checked_mul((k / CHUNK).checked_mul(132)?)?;
    u32::try_from(exp_stride(k)).ok()?;
    let k_u = CudaEcMxfp8Unpack { n, k, evict, form };
    Some(Draft::new(k_u, [Read::Node(w)], out_f32))
}

struct PrefillRaw(T, MatmulBase);

impl MmDims for PrefillRaw {
    fn dims(&self) -> (usize, usize) {
        (self.1.m, self.1.n)
    }
}

fn pick_prefill_base(tree: &Tree, mat: T) -> Option<PrefillRaw> {
    if tree.compute_at(mat) != Compute::Bf16 {
        return None;
    }
    let b = check_mm_base_with(tree, mat, true, false)?.ok()?;
    (!b.x_mx8 && b.form.name() == EC_NAME).then_some(PrefillRaw(mat, b))
}

fn propose_prefill(tree: &Tree, at: T, big: bool) -> Option<Vec<Draft>> {
    use tessera_cuda_linear::mxfp8_prefill as pf;
    let (PrefillRaw(mat, b), epi) = match_mm_site(tree, at, pick_prefill_base)?;
    if b.n < if big { 256 } else { 128 } || !pf::epi_supported(tree, at, mat, &epi) {
        return None;
    }
    let t = Target {
        rows: b.m as u64,
        chip: &tree.chip,
    };
    let min_rows = if big {
        256
    } else {
        EcTune::at(&tree.knobs, t).prefill_min_rows()
    };
    let knobs = pf::prefill_knobs(tree, b.m);
    if b.m < min_rows || (big && b.m.div_ceil(256) * b.n.div_ceil(128) < knobs.min_groups_128) {
        return None;
    }
    let ks = if big {
        1
    } else {
        let base = b.m.div_ceil(128) * b.n.div_ceil(128);
        pf::pick_split_k(
            base,
            knobs.min_groups_128,
            knobs.target_sk_groups,
            b.k / 128,
            4,
            8,
            b.m,
            b.n,
        )
    };
    pf::check_bounds(b.m, b.n, b.k, ks)?;
    let strip = [min_rows.max(256), (b.k / 512).min(8).max(ks)];
    let u = unpack_draft(b.w, b.n, b.k, knobs.evict, b.form)?;
    let prep = pf::prep_draft_for(b.x, b.m, b.k, b.x_bf16, knobs.evict, knobs.prep_blk);
    let mxfp8 = tessera_lower::form::named("mxfp8")?;
    let mm_blk = (!big).then_some(knobs.mm_blk).flatten();
    let mk_mm = |ks, e: Option<&Epi>| pf::CudaMxfp8Mm {
        big,
        m: b.m,
        n: b.n,
        k: b.k,
        ks,
        strip,
        mode: e.map_or(0, |x| x.mode),
        y_bf16: e.is_some_and(|x| x.y_bf16),
        o_bf16: e.is_some_and(|x| x.o_bf16),
        w_f32: true,
        inline_x: false,
        x_bf16: false,
        evict: None,
        form: mxfp8,
        min_blocks: mm_blk,
    };
    if !big && ks > 1 {
        let mm = Draft::new(
            mk_mm(ks, None),
            [Read::Draft(1), Read::Draft(0)],
            ks * b.m * b.n,
        );
        let red = pf::split_red_draft(true, b.m, b.n, [ks, strip[1]], &epi, 2, knobs.red_blk);
        return Some(vec![u, prep, mm, red]);
    }
    let reads = [Read::Draft(1), Read::Draft(0)]
        .into_iter()
        .chain(epi.other.map(Read::Node))
        .chain(epi.bias2.map(Read::Node));
    Some(vec![
        u,
        prep,
        Draft::new(mk_mm(1, Some(&epi)), reads, b.m * b.n),
    ])
}

fn propose_prefill_128(tree: &Tree, at: T) -> Option<Vec<Draft>> {
    propose_prefill(tree, at, false)
}

fn propose_prefill_256(tree: &Tree, at: T) -> Option<Vec<Draft>> {
    propose_prefill(tree, at, true)
}

fn tc_bm(m: usize) -> usize {
    match m {
        ..=16 => 16,
        17..=32 => 32,
        33..=64 => 64,
        _ => 128,
    }
}

fn tc_entry(m: usize) -> &'static str {
    match m {
        ..=16 => "cuda_ec_mxfp8_tc16",
        17..=32 => "cuda_ec_mxfp8_tc32",
        33..=64 => "cuda_ec_mxfp8_tc64",
        _ => "cuda_ec_mxfp8_tc128",
    }
}

fn tc_smem(k: usize) -> usize {
    TC_SMEM_FIXED + TC_WARPS * exp_stride(k)
}

fn propose_tc(tree: &Tree, at: T) -> Option<Vec<Draft>> {
    use tessera_cuda_linear::mxfp8_prefill as pf;
    let (site, epi) = match_cuda_site(tree, at, pick_site)?;
    let t = Target {
        rows: site.m as u64,
        chip: &tree.chip,
    };
    let tune = EcTune::at(&tree.knobs, t);
    if !tc_supported(tree, at, &site, &epi, &tune) {
        return None;
    }
    let mid_bf16 =
        epi.mode != 0 && epi_mid_bf16(tree, at, [Some(site.x), Some(site.w), epi.other])?;
    let knobs = pf::prefill_knobs(tree, site.m);
    let prep = pf::flat_prep_draft_for(
        site.x,
        site.m,
        site.k,
        site.x_bf16,
        knobs.evict,
        knobs.prep_blk,
    );
    let kernel = CudaEcMxfp8 {
        dims: [site.m, site.n, site.k],
        mode: epi.mode,
        tc: true,
        x_bf16: false,
        y_bf16: epi.y_bf16,
        o_bf16: epi.o_bf16,
        mid_bf16,
        evict: tune.evict().map(|v| v as u32),
        min_blocks: tune.tc_min_blocks().map(|v| v as u32),
        form: site.form,
    };
    let reads = [Read::Draft(0), Read::Node(site.w)]
        .into_iter()
        .chain(epi.other.map(Read::Node));
    Some(vec![prep, Draft::new(kernel, reads, site.m * site.n)])
}

cuda_rule!("cuda_ec_mxfp8", propose);
cuda_rule!("cuda_ec_mxfp8_tc", propose_tc);
cuda_rule!("cuda_ec_mxfp8_prefill_128", propose_prefill_128);
cuda_rule!("cuda_ec_mxfp8_prefill_256", propose_prefill_256);
