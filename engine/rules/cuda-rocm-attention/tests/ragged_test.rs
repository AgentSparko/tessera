//! Table-driven selection and GPU parity for the ragged family.
use tessera_attention as _;
use tessera_cuda_rocm_attention as _;
use tessera_kernels as _;
mod common;
use common::{RaggedCase as Case, f32_port, u32_port};
use tessera_gpukit::backend::Backend;
use tessera_gpukit::platform::Platform;
use tessera_graph::DimName::{self, Context, HeadDim, Heads, KvHeads, Rows, Segments, Seqs};
use tessera_graph::Mask::{self, Back, Causal};
use tessera_graph::{Act, Dim, EntryKind, Graph, Role};
use tessera_interp::{Store, Tensor, run_kept};
use tessera_lower::form::{BF16_FORM, F32_FORM, FP8_FORM, INT4_FORM, Load, NVFP4_FORM};
use tessera_lower::{Compute, Device, Pins, Plan, Settings, Step, lower};
use tessera_run::open;
use tessera_testkit::{Noise, cosine_f32, fill, max_abs_diff, weights_with};
use tessera_trace::Model;

/// Test GPU: CUDA arch and KiB, ROCm arch, or GB10.
#[derive(Clone, Copy)]
enum Gpu {
    Cu(&'static str, usize),
    Rc(&'static str),
    Igpu,
}
use Gpu::{Cu, Igpu, Rc};

impl Gpu {
    fn platform(self) -> Platform {
        match self {
            Cu(arch, kib) => common::test_platform("cuda", arch, kib << 10),
            Rc(arch) => common::test_platform("rocm", arch, 64 << 10),
            Igpu => common::igpu(),
        }
    }
}

/// A test graph and its sizes.
#[derive(Clone, Copy, Debug)]
enum G {
    /// Ragged case, kept KV, rows cap.
    Rag(Case, bool, u64),
    /// Kept KV: seqs, mask, context, rows, width, sinks.
    Kept(u64, Mask, u64, u64, u64, bool),
    /// Kept KV over `2 * Rows`: seqs, context, rows, width.
    Twice(u64, u64, u64, u64),
    /// Gated decode: context, heads, KV heads, width, sliced sigmoid.
    Gate(u64, u64, u64, u64, bool),
    /// Picked kept KV: seqs, context, heads, KV heads, width, picks.
    Pick(u64, u64, u64, u64, u64, u64),
}

impl G {
    fn build(self) -> Graph {
        match self {
            G::Rag(c, kept, cap) => common::ragged_graph(c, kept, cap),
            G::Kept(s, m, c, r, d, sunk) => common::kept_graph_seqs(s, m, c, r, d, sunk),
            G::Twice(s, c, r, d) => common::doubled_kept_graph(s, c, r, d),
            G::Gate(c, h, kh, w, sliced) => gated_graph(c, h, kh, w, sliced),
            G::Pick(s, c, h, kh, d, p) => common::picked_graph(s, c, h, kh, d, p),
        }
    }
    fn seqs(self) -> usize {
        let s = match self {
            G::Rag(c, ..) => c.0,
            G::Kept(s, ..) | G::Twice(s, ..) | G::Pick(s, ..) => s,
            G::Gate(..) => 2,
        };
        s as usize
    }
}

fn gated_graph(ctx: u64, heads: u64, kv_heads: u64, width: u64, sliced_sig: bool) -> Graph {
    const DOUBLE_HEAD: DimName = DimName::named("DoubleHead");
    let mut dims = vec![
        Dim::fixed(Seqs, 2),
        Dim::bounded(Context, ctx),
        Dim::bounded(Rows, 16),
        Dim::fixed(Heads, heads),
        Dim::fixed(KvHeads, kv_heads),
        Dim::fixed(HeadDim, width),
    ];
    if sliced_sig {
        dims.push(Dim::fixed(DOUBLE_HEAD, width * 2));
    }
    let m = Model::new(dims);
    let kv_p = f32_port(&[Seqs, Context, KvHeads, HeadDim]);
    let g_p = f32_port(&[Rows, Heads, if sliced_sig { DOUBLE_HEAD } else { HeadDim }]);
    let ports = vec![
        f32_port(&[Rows, Heads, HeadDim]),
        kv_p.clone(),
        kv_p,
        u32_port(Role::Slots, &[Rows]),
        u32_port(Role::Positions, &[Rows]),
        g_p,
    ];
    let ins = m.entry_many(EntryKind::Step, &ports);
    let gate = if sliced_sig {
        ins[5].slice(2, width, width).act(Act::Sigmoid)
    } else {
        ins[5].clone()
    };
    let scale = (width as f32).sqrt().recip();
    let by = [&ins[3], &ins[4]];
    let out = m.attend_rows(Causal, scale, [&ins[0], &ins[1], &ins[2]], by, None);
    m.finish([(Role::Logits, &out.mul(&gate))])
}

/// Device changes: compute, KV form, weight form, paged pool, knobs.
#[derive(Clone, Copy)]
struct Mods {
    compute: Option<Compute>,
    kv: Option<&'static dyn Load>,
    all: Option<&'static dyn Load>,
    paged: bool,
    knobs: &'static [&'static str],
}

impl Mods {
    fn on(self, mut d: Device) -> Device {
        if let Some(c) = self.compute {
            d = d.with_compute(c);
        }
        if self.kv.is_some() || self.all.is_some() {
            let pins = self.all.map_or_else(Pins::default, Pins::all);
            d = d.pinned(self.kv.map_or(pins.clone(), |form| pins.kept(form)));
        }
        if self.paged {
            d.kept = tessera_lower::kept::named("paged").unwrap();
        }
        common::with_knobs(&d, self.knobs)
    }
    const fn kv(mut self, form: &'static dyn Load) -> Self {
        self.kv = Some(form);
        self
    }
    const fn knobs(self, knobs: &'static [&'static str]) -> Self {
        Mods { knobs, ..self }
    }
    const fn compute(mut self, c: Compute) -> Self {
        self.compute = Some(c);
        self
    }
}

const M0: Mods = Mods {
    compute: None,
    kv: None,
    all: None,
    paged: false,
    knobs: &[],
};
const FP8: Mods = M0.kv(FP8_FORM);
const TCM: Mods = FP8.compute(Compute::Bf16);
const EX: Mods = M0.compute(Compute::Exact);
const BF: Mods = M0.compute(Compute::Bf16);

/// Rule, kernel name, or prefix. `*` is the backend name.
#[derive(Clone, Copy)]
enum K {
    Rule(&'static str),
    Name(&'static str),
    Pre(&'static str),
}
use K::{Name, Pre, Rule};

fn hit(k: K, s: &Step, be: &str) -> bool {
    match k {
        Rule(r) => s.rule == r.replace('*', be),
        Name(n) => s.kernel.name() == n.replace('*', be),
        Pre(p) => {
            let p = p.replace('*', be);
            s.rule.starts_with(&p) || s.kernel.name().starts_with(&p)
        }
    }
}

/// Expected plan contents.
#[derive(Clone, Copy)]
enum W {
    /// The kernel names of all steps, in order.
    Names(&'static [&'static str]),
    /// The first step matches.
    Lead(K),
    Has(K),
    Lacks(K),
    /// The first matching step has this entry.
    Entry(K, &'static str),
    /// Some step has this entry.
    Uses(&'static str),
    /// The step of this rule has this split count.
    Splits(&'static str, usize),
}
use W::{Entry, Has, Lacks, Lead, Names, Splits, Uses};

fn check(plan: &Plan, wants: &[W], be: &str, tag: &str) {
    let names: Vec<_> = plan.steps.iter().map(|s| s.kernel.name()).collect();
    let find = |k| plan.steps.iter().find(|s| hit(k, s, be));
    for &w in wants {
        let ok = match w {
            Names(want) => names
                .iter()
                .copied()
                .eq(want.iter().map(|n| n.replace('*', be))),
            Lead(k) => hit(k, &plan.steps[0], be),
            Has(k) => find(k).is_some(),
            Lacks(k) => find(k).is_none(),
            Entry(k, e) => find(k).is_some_and(|s| *s.kernel.entry() == *e),
            Uses(e) => plan.steps.iter().any(|s| *s.kernel.entry() == *e),
            Splits(r, n) => find(Rule(r)).is_some_and(|s| s.kernel.sizes()[4] == n),
        };
        assert!(ok, "{tag}: {names:?}");
    }
}

/// Lowers `g` on each GPU and row count, checks `wants`.
fn check_rows(on: &[Gpu], g: G, m: Mods, at: (u64, &[u64], Option<u64>), wants: &[W], tag: &str) {
    let (graph, (ctx, counts, seg)) = (g.build(), at);
    for &gpu in on {
        let p = gpu.platform();
        let dev = m.on(Device::guess(&Settings::default()).on(p.clone()));
        for &r in counts {
            let mut sizes = vec![(Context, ctx), (Rows, r)];
            sizes.extend(seg.map(|s| (Segments, s)));
            let plan = lower(&graph, 0, &sizes, &dev).unwrap();
            let tag = format!("{} rows={r}: {tag}", p.arch);
            check(&plan, wants, &p.backend, &tag);
        }
    }
}

/// Rows of `gpus, graph, mods, context, [rows], segments => [wants];`.
macro_rules! sel {
    ($($on:expr, $g:expr, $m:expr, $ctx:expr, $n:expr, $seg:expr => $w:expr;)*) => {
        $(check_rows($on, $g, $m, ($ctx, &$n, $seg), &$w, stringify!($g, $m, $ctx, $seg => $w));)*
    };
}

const ALL: &[Gpu] = &[Cu("sm_120", 48), Rc("gfx1151"), Rc("gfx1201")];
const CU: &[Gpu] = &[Cu("sm_120", 48)];
const RC: &[Gpu] = &[Rc("gfx1151"), Rc("gfx1201")];
const R11: &[Gpu] = &[Rc("gfx1151")];
const IG: &[Gpu] = &[Igpu];
const LEAD: [W; 1] = [Lead(Pre("*_decode"))];
const DEC: &str = "cuda_decode_sunk";
const TC: &str = "cuda_decode_verify_tc";
const RDEC: &str = "rocm_decode_sunk";
const FLASH: &str = "flash_sunk_cuda";
const FB: &str = "flash_sunk_cuda_fallback";
const ROCM_SUNK: &str = "flash_sunk_rocm";

#[test]
fn decode_selects() {
    let c = |ctx, mask, rw, fr| G::Rag(Case(2, ctx, 24, 8, 128, mask, 2, rw, fr), false, 128);
    let d = |c| G::Rag(c, false, 128);
    let split = [Names(&["*_decode_split", "*_decode_merge"])];
    let no_dec = [Lacks(Pre("*_decode"))];
    let pf = c(2048, Back(1023), 1024, false);
    sel! {
        ALL, c(128, Causal, 1024, true), M0, 64, [1], None => [Names(&["*_decode_sunk"])];
        ALL, c(2048, Back(1023), 1024, true), M0, 1024, [1, 2, 4], None => split;
        CU, pf, M0, 1024, [65], None => no_dec;
        RC, pf, M0, 1024, [33], None => no_dec;
        RC, pf, M0, 512, [16], None => no_dec;
        CU, pf, M0, 1024, [16, 32, 48, 64], None => LEAD;
        RC, pf, M0, 1024, [16, 32], None => LEAD;
        CU, c(8192, Causal, 1024, false), M0, 8192, [64], None => [Lead(Name(FLASH))];
        CU, c(8192, Causal, 1024, false), M0, 8192, [8], None => LEAD;
        ALL, c(512, Causal, 128, false), M0, 512, [2], None => LEAD;
        ALL, d(Case(2, 300, 12, 2, 64, Causal, 1, 0, false)), M0, 300, [2], None => LEAD;
        ALL, d(Case(2, 300, 8, 2, 256, Back(127), 0, 0, false)), M0, 300, [1], None => LEAD;
        ALL, d(Case(2, 512, 24, 2, 256, Causal, 0, 0, false)), M0, 512, [8], None => LEAD;
    }
    let e = |entry| [Entry(Pre("*_decode"), entry)];
    for mask in [Back(63), Causal] {
        let k = G::Kept(2, mask, 512, 16, 128, false);
        sel! {
            ALL, k, M0, 512, [1], None => e("rocm_dec_sunk_v2_128_f32");
            ALL, k, FP8, 512, [1], None => e("rocm_dec_sunk_v2_128_fp8");
            CU, k, FP8, 512, [8], None => e("rocm_dec_verify_v2_128_fp8");
            CU, k, TCM, 512, [8], None => e("cuda_dec_verify_tc_v2_128_fp8");
            CU, k, M0, 512, [8], None => e("rocm_dec_verify_v2_128_f32");
            RC, k, FP8, 512, [8], None => e("rocm_dec_grp_v2_128_fp8");
            RC, k, TCM, 512, [8], None => e("rocm_dec_grp_v2_128_fp8");
            RC, k, M0, 512, [8], None => e("rocm_dec_grp_v2_128_f32");
            &[Cu("sm_61", 48)], k, TCM, 512, [8], None => e("rocm_dec_verify_v2_128_fp8");
            &[Cu("sm_70", 48), Cu("sm_75", 48)], k, TCM, 512, [8], None => e("cuda_dec_verify_tc_v2_128_fp8");
        }
    }
    let k = G::Kept(2, Causal, 64, 16, 128, false);
    sel! {
        CU, k, EX.kv(FP8_FORM), 64, [2], None => [Uses("rocm_dec_sunk_v2_128_fp8")];
        CU, k, EX.kv(FP8_FORM), 64, [8], None => [Uses("rocm_dec_verify_v2_128_fp8")];
    }
    // Gated split-K decode fuses gate slice, sigmoid and mul.
    let fused = [
        Has(Name("*_decode_split")),
        Has(Name("*_decode_merge")),
        Lacks(Name("map")),
    ];
    for sliced in [true, false] {
        sel! {
            ALL, G::Gate(1024, 16, 2, 256, sliced), M0, 1024, [1], None => fused;
            ALL, G::Gate(1024, 16, 2, 256, sliced), M0, 64, [1], None => [Has(Name("*_decode_sunk"))];
        }
    }
}

#[test]
fn sunk_selects() {
    let s = |c, h, kh, w, m, rw, fr| G::Rag(Case(2, c, h, kh, w, m, 2, rw, fr), false, 512);
    let fused = s(512, 24, 8, 128, Back(1023), 1024, true);
    let one = [Names(&[ROCM_SUNK])];
    let (g128, g256) = (
        G::Kept(2, Back(127), 256, 256, 128, true),
        G::Kept(2, Causal, 256, 256, 256, true),
    );
    let (s120, s80, s89, s90) = (
        &[Cu("sm_120", 96)],
        &[Cu("sm_80", 96)],
        &[Cu("sm_89", 96)],
        &[Cu("sm_90", 96)],
    );
    let e = |rule, entry| [Entry(Rule(rule), entry)];
    sel! {
        R11, fused, M0, 512, [16, 64, 384], None => [one[0], Entry(Name(ROCM_SUNK), "rocm_flash_sunk_v2_128_f32_rel")];
        R11, s(128, 12, 4, 64, Back(31), 64, false), M0, 128, [36], None => one;
        R11, s(64, 8, 2, 128, Causal, 0, false), M0, 64, [20], None => one;
        R11, s(256, 24, 2, 256, Causal, 0, false), M0, 256, [64], None => one;
        R11, g128, FP8, 256, [128], None => e(ROCM_SUNK, "rocm_flash_sunk_v2_128_fp8");
        R11, fused, M0, 512, [4], None => [Lacks(Name(ROCM_SUNK))];
        s120, g128, EX.kv(F32_FORM), 256, [128], None => e(FLASH, "cuda_flash_sunk_v2_128_f32");
        s120, g128, EX.kv(BF16_FORM), 256, [128], None => e(FLASH, "cuda_flash_sunk_v2_128_bf16");
        s120, g128, EX.kv(FP8_FORM), 256, [128], None => e(FLASH, "cuda_flash_sunk_v2_128_fp8");
        s120, g128, EX.kv(NVFP4_FORM), 256, [128], None => e(FLASH, "cuda_flash_sunk_v2_128_nvfp4");
        s80, g128, EX.kv(BF16_FORM), 256, [128], None => e(FLASH, "cuda_flash_sunk_v2_128_bf16");
        s120, g256, BF.kv(F32_FORM), 256, [128], None => e(FLASH, "cuda_flash_sunk_v2_256_f32");
        s120, g256, BF.kv(BF16_FORM), 256, [128], None => e(FLASH, "cuda_flash_sunk_v2_256_bf16");
        s120, g256, BF.kv(FP8_FORM), 256, [128], None => e(FLASH, "cuda_flash_sunk_v2_256_fp8");
        s120, g256, BF.kv(NVFP4_FORM), 256, [128], None => e(FLASH, "cuda_flash_sunk_v2_256_nvfp4");
        s80, g256, BF.kv(FP8_FORM), 256, [128], None => e(FB, "cuda_flash_sunk_v2_256_fp8_bf16");
        s89, g256, BF.kv(FP8_FORM), 256, [128], None => e(FB, "cuda_flash_sunk_v2_256_fp8_bf16");
        s90, g256, BF.kv(FP8_FORM), 256, [128], None => e(FB, "cuda_flash_sunk_v2_256_fp8_bf16");
        // sm_61 lacks FP16 MMA tiles while sm_70 and sm_75 select.
        &[Cu("sm_61", 96)], g128, EX.kv(BF16_FORM), 256, [128], None => [Lacks(Rule(FLASH))];
        &[Cu("sm_70", 96), Cu("sm_75", 96)], g128, EX.kv(BF16_FORM), 256, [128], None => e(FLASH, "cuda_flash_sunk_v2_128_bf16");
    }
    // D=256 CUDA falls back under Compute::Exact.
    for form in [F32_FORM, BF16_FORM, FP8_FORM] {
        sel! { s120, g256, EX.kv(form), 256, [128], None => [Lacks(Name(FLASH))]; }
    }
}

#[test]
fn slot_selects() {
    let g = G::Kept(64, Causal, 8192, 64, 128, false);
    let (dec, flash) = ([Has(Rule(DEC))], [Has(Rule(FLASH))]);
    let long = G::Kept(64, Causal, 65_536, 64, 128, false);
    sel! {
        // Single-row slots keep Path::Single past 4096 keys.
        IG, g, M0, 4096, [8], Some(8) => [Entry(Rule(DEC), "rocm_dec_sunk_v2_128_f32")];
        IG, g, M0, 8192, [64], Some(64) => [Splits(DEC, 8)];
        IG, g, M0, 8192, [64], Some(32) => flash;
        IG, g, M0.knobs(&["cuda_decode_sunk:slot_rows=2"]), 8192, [64], Some(32) => dec;
        // Paged pools and tensor-core verify shapes keep flash.
        IG, g, Mods { paged: true, ..M0 }, 8192, [64], Some(64) => flash;
        IG, g, FP8, 8192, [64], Some(64) => flash;
        // Exact D=256 keeps listed attention.
        IG, G::Kept(64, Causal, 8192, 64, 256, false), M0, 8192, [64], Some(64) => [Lacks(Rule(DEC)), Has(Pre("listed"))];
        // 32 splits of 1024 keys reach 32768 keys.
        IG, long, M0, 32_768, [64], Some(64) => [Splits(DEC, 32)];
        IG, long, M0, 65_536, [64], Some(64) => [Lacks(Rule(DEC)), flash[0]];
        // Tensor-core verify keeps its own split count.
        IG, G::Kept(64, Causal, 32_768, 32, 128, false), TCM, 32_768, [32], Some(32) => [Splits(TC, 3)];
    }
}

#[test]
fn knob_selects() {
    assert!(tessera_lower::knob_faults().is_empty());
    let g = G::Kept(64, Causal, 32_768, 64, 128, false);
    let (dec, flash, tc) = ([Has(Rule(DEC))], [Has(Rule(FLASH))], [Has(Rule(TC))]);
    let (rc, no_rc, no_dec) = ([Has(Rule(RDEC))], [Lacks(Rule(RDEC))], [Lacks(Rule(DEC))]);
    let (one, all) = (Some(1), Some(64));
    let sk = M0.knobs(&["cuda_decode_sunk:split_keys=512"]);
    // max_rows, long_keys, grp_max_rows and long_verify_seen move the handoff.
    sel! {
        IG, g, M0, 8192, [20], one => flash;
        IG, g, M0.knobs(&["cuda_decode_sunk:max_rows=24"]), 8192, [20], one => dec;
        IG, g, M0, 8192, [12], one => dec;
        IG, g, M0.knobs(&["cuda_decode_sunk:max_rows=8"]), 8192, [12], one => flash;
        IG, g, M0, 2048, [20], one => dec;
        IG, g, M0.knobs(&["cuda_decode_sunk:long_keys=0"]), 2048, [20], one => flash;
        IG, g, TCM, 8192, [40], one => flash;
        IG, g, TCM.knobs(&["cuda_decode_sunk:grp_max_rows=48"]), 8192, [40], one => tc;
        IG, g, TCM, 8192, [20], one => tc;
        IG, g, TCM.knobs(&["cuda_decode_sunk:grp_max_rows=16"]), 8192, [20], one => flash;
        IG, g, TCM.knobs(&["cuda_decode_sunk:long_verify_seen=8192"]), 8192, [20], one => flash;
        // split_keys scales slot-decode split count and max supported keys.
        IG, g, M0, 8192, [64], all => [Splits(DEC, 8)];
        IG, g, sk, 8192, [64], all => [Splits(DEC, 16)];
        IG, g, M0, 20_480, [64], all => dec;
        IG, g, sk, 20_480, [64], all => flash;
    }
    let gr = G::Kept(2, Causal, 2048, 64, 128, false);
    sel! {
        R11, gr, M0, 256, [20], one => no_rc;
        R11, gr, M0.knobs(&["rocm_decode_sunk:max_rows=24"]), 256, [20], one => rc;
        R11, gr, M0.knobs(&["rocm_decode_sunk:long_verify_seen=128"]), 256, [20], one => rc;
        R11, gr, M0, 1024, [40], one => no_rc;
        R11, gr, M0.knobs(&["rocm_decode_sunk:grp_max_rows=48"]), 1024, [40], one => rc;
        R11, gr, M0, 1024, [20], one => rc;
        R11, gr, M0.knobs(&["rocm_decode_sunk:long_verify_seen=2048"]), 1024, [20], one => no_rc;
    }
    // Plan Rows=10 drives rows= and chip= on 20 rows.
    let g2 = G::Twice(2, 8192, 64, 128);
    let k = |s| M0.knobs(s);
    sel! {
        IG, g2, k(&["cuda_decode_sunk:max_rows=24,rows=10..10,chip=sm_121"]), 8192, [10], one => dec;
        IG, g2, k(&["cuda_decode_sunk:max_rows=24,rows=20..20,chip=sm_121"]), 8192, [10], one => no_dec;
        IG, g2, k(&["cuda_decode_sunk:max_rows=24,rows=10..10,chip=sm_89"]), 8192, [10], one => no_dec;
        IG, g2, k(&["cuda_decode_sunk:max_rows=24,rows=10..10", "cuda_decode_sunk:splits=3,rows=10..10"]),
            8192, [10], one => [Splits(DEC, 3)];
        R11, g2, k(&["rocm_decode_sunk:max_rows=24,rows=10..10,chip=gfx1151"]), 256, [10], one => rc;
        R11, g2, k(&["rocm_decode_sunk:max_rows=24,rows=20..20,chip=gfx1151"]), 256, [10], one => no_rc;
    }
}

#[test]
fn picked_selects() {
    let g = G::Pick(2, 8192, 16, 2, 256, 2048);
    let picked = [Has(Rule(DEC)), Lacks(Rule("listed_attend"))];
    sel! {
        CU, g, M0.kv(F32_FORM), 4096, [1, 4], None => picked;
        CU, g, M0.kv(BF16_FORM), 4096, [1], None => picked;
        CU, g, FP8, 4096, [1], None => picked;
        CU, g, M0, 1024, [8], None => [Has(Rule(DEC))];
        CU, g, M0.knobs(&["cuda_decode_sunk:max_rows=4"]), 1024, [8], None => [Lacks(Rule(DEC))];
    }
}

/// Slot and position of each row at a step.
#[derive(Clone, Copy)]
enum At {
    /// Distinct slots, positions back from the end.
    Tail,
    /// Blocks of 8 rows share a slot.
    Block,
    /// Slot 0, positions run on.
    Run,
    /// Slots 0 and 1 in turn, positions run on.
    Pair,
}
use At::{Block, Pair, Run, Tail};

/// Input scale, sink scale, last sink -inf, quantized KV.
#[derive(Clone, Copy)]
struct Feed(f32, f32, bool, bool, At);

/// A tile shape a row needs on the live GPU.
type Tile = Option<fn(&Platform) -> Option<[usize; 3]>>;

/// A live run: graph, device, sizes, inputs, bounds, plan.
struct Par {
    g: G,
    m: Mods,
    ctx: u64,
    rows: usize,
    steps: u32,
    feed: Feed,
    tol: (f32, f32),
    tile: Tile,
    want: Vec<W>,
}

/// Rows: `g, mods, ctx, rows, steps, feed, tol, tile => wants;`.
macro_rules! par {
    ($($g:expr, $m:expr, $ctx:expr, $rows:expr, $steps:expr, $f:expr, $tol:expr, $tile:expr => $w:expr;)*) => {
        vec![$(Par { g: $g, m: $m, ctx: $ctx, rows: $rows, steps: $steps, feed: $f, tol: $tol, tile: $tile, want: $w.to_vec() }),*]
    };
}

fn place(p: &Par, step: u32) -> (Vec<u32>, Vec<u32>) {
    let (seqs, ctx, rows, step) = (p.g.seqs(), p.ctx as usize, p.rows, step as usize);
    let mut out = (Vec::new(), Vec::new());
    for r in 0..rows {
        let (slot, pos) = match p.feed.4 {
            Tail => (r % seqs, (ctx - 1).saturating_sub(r * 17)),
            Block => ((r / 8) % seqs, ctx - 10 + r % 8),
            Run => (0, (step * rows + r) % ctx),
            Pair => (r % 2, (step * (rows / 2) + r / 2) % ctx),
        };
        out.0.push(slot as u32);
        out.1.push(pos as u32);
    }
    out
}

/// Every other key, or all keys at the last step.
fn pick_ids(pos: &[u32], width: usize, last: bool) -> Tensor {
    let mut ids = vec![u32::MAX; pos.len() * width];
    for (r, &cur) in pos.iter().enumerate() {
        let cur = cur as usize;
        let (count, stride) = if cur + 1 >= width && last {
            (width, 1)
        } else {
            ((cur / 2 + 1).min(width), 2)
        };
        for i in 0..count {
            ids[r * width + i] = (i * stride) as u32;
        }
    }
    Tensor::u32(vec![pos.len(), width], ids)
}

fn step_inputs(g: &Graph, p: &Par, step: u32, rng: &mut Noise) -> Vec<Tensor> {
    let ((slots, pos), last) = (place(p, step), step + 1 == p.steps);
    let Feed(scale, sink, cut, quant, _) = p.feed;
    let sizes = [(Context, p.ctx), (Rows, p.rows as u64)];
    let mut out = Vec::new();
    for (i, port) in g.entries[0].inputs.iter().enumerate() {
        let t = match (port.role, p.g) {
            (Role::Slots, _) => Tensor::u32(vec![p.rows], slots.clone()),
            (Role::Positions, _) => Tensor::u32(vec![p.rows], pos.clone()),
            (Role::Picks, G::Pick(.., width)) => pick_ids(&pos, width as usize, last),
            _ => {
                let t = fill(g, &port.ty, &sizes, rng).unwrap();
                // Sinks are the only ports of rank 1 or 2.
                let is_sink = t.shape.len() <= 2;
                let gain = if is_sink { sink } else { scale };
                let mut v: Vec<f32> = t.floats().unwrap().iter().map(|x| x * gain).collect();
                if is_sink && cut {
                    *v.last_mut().unwrap() = f32::NEG_INFINITY;
                }
                if quant && (i == 1 || i == 2) {
                    let form = p.m.kv.expect("quantized KV needs a KV form");
                    v = form.unpack_all(&form.pack(&v));
                }
                Tensor::f32(t.shape.to_vec(), v)
            }
        };
        out.push(t);
    }
    out
}

fn run_par(settings: &Settings, platform: &Platform, be: &str, p: &Par, rng: &mut Noise) {
    let g = p.g.build();
    let dev = p.m.on(Device::guess(settings).on(platform.clone()));
    let plan = lower(&g, 0, &[(Context, p.ctx), (Rows, p.rows as u64)], &dev).unwrap();
    let kv = p.m.kv.map_or("-", |f| f.name());
    let tag = format!("{be} {:?} kv={kv} rows={}", p.g, p.rows);
    check(&plan, &p.want, be, &tag);
    let weights = weights_with(&g, rng, |_| (0.0, 0.4));
    let mut runner = open(plan, settings).unwrap();
    for (i, w) in weights.iter().enumerate() {
        runner.load(i as u32, w.view()).unwrap();
    }
    let mut store = Store::default();
    for step in 0..p.steps {
        let inputs = step_inputs(&g, p, step, rng);
        let want = run_kept(&g, &weights, &mut store, 0, &inputs).unwrap();
        let got = common::run_step(runner.as_mut(), &inputs);
        let (gv, wv) = (got.floats().unwrap(), want[0].floats().unwrap());
        let (cos, diff) = (cosine_f32(gv, wv), max_abs_diff(gv, wv));
        assert!(
            cos >= p.tol.0 && diff < p.tol.1,
            "{tag} step={step}: cos={cos:.6} diff={diff:.3e}"
        );
    }
}

/// Runs `table` live. Skips rows that need a missing tile.
fn parity(backend: Backend, seed: u64, table: Vec<Par>) {
    let Some(settings) = common::live(backend) else {
        return;
    };
    let probe = G::Rag(Case(1, 64, 4, 2, 64, Causal, 0, 0, false), false, 128).build();
    let platform = common::live_platform(&settings, &probe, &[(Context, 64), (Rows, 1)]);
    let be = backend.name();
    let mut rng = Noise(seed);
    for p in &table {
        if p.tile.is_none_or(|tile| tile(&platform).is_some()) {
            run_par(&settings, &platform, be, p, &mut rng);
        }
    }
}

const TAIL: Feed = Feed(0.4, 2.0, true, false, Tail);
/// `rows=8` / `rows=48` test shared-slot verify.
const BLOCK: Feed = Feed(0.4, 2.0, true, false, Block);
const EXACT: (f32, f32) = (0.99999, 1e-4);

fn decode_table(rocm: bool) -> Vec<Par> {
    let c = |ctx, mask, rw, fr| G::Rag(Case(2, ctx, 24, 8, 128, mask, 2, rw, fr), false, 128);
    let d = |c| G::Rag(c, false, 128);
    // ROCm verify rows run f16 WMMA tiles.
    let f16 = if rocm { (0.9999, 2e-3) } else { EXACT };
    let mut t = par! {
        c(64, Causal, 1024, true), M0, 64, 1, 1, TAIL, EXACT, None => LEAD;
        c(512, Back(255), 1024, true), M0, 512, 4, 1, TAIL, EXACT, None => LEAD;
        c(512, Causal, 128, false), M0, 512, 2, 1, TAIL, EXACT, None => LEAD;
        d(Case(2, 300, 12, 2, 64, Causal, 1, 0, false)), M0, 300, 2, 1, TAIL, EXACT, None => LEAD;
        d(Case(2, 300, 8, 2, 256, Back(127), 0, 0, false)), M0, 300, 1, 1, TAIL, EXACT, None => LEAD;
        c(512, Back(255), 1024, true), M0, 512, 8, 1, BLOCK, f16, None => LEAD;
        // Mixed slots.
        c(512, Causal, 128, false), M0, 512, 6, 1, TAIL, f16, None => LEAD;
        d(Case(2, 512, 24, 2, 256, Causal, 0, 0, false)), M0, 512, 8, 1, BLOCK, EXACT, None => LEAD;
        // Gated split-K decode: sliced sigmoid and plain mul.
        G::Gate(512, 16, 2, 256, true), M0, 512, 1, 1, TAIL, EXACT, None => GATED;
        G::Gate(512, 16, 2, 256, false), M0, 512, 2, 1, TAIL, EXACT, None => GATED;
    };
    t.extend(match rocm {
        true => par! { d(Case(6, 1024, 24, 8, 128, Back(767), 2, 1024, true)), M0, 1024, 32, 1, TAIL, f16, None => LEAD; },
        false => par! { d(Case(6, 512, 24, 8, 128, Back(255), 2, 1024, true)), M0, 512, 48, 1, BLOCK, EXACT, None => LEAD; },
    });
    // Multi-step kept KV on ring and causal layouts.
    let [pair, run] = [Pair, Run].map(|at| Feed(0.4, 0.0, false, false, at));
    for mask in [Back(63), Causal] {
        let k = G::Kept(2, mask, 512, 16, 128, false);
        t.extend(par! {
            k, M0, 512, 2, 8, pair, (-1.0, 1e-4), None => [];
            k, FP8, 512, 8, 4, run, (-1.0, 6e-2), None => [];
            k, M0.kv(INT4_FORM), 512, 2, 8, pair, (-1.0, 0.15), None => [];
            k, M0.kv(INT4_FORM), 512, 8, 4, run, (-1.0, 0.15), None => [];
            k, M0.kv(NVFP4_FORM), 512, 2, 8, pair, (-1.0, 0.2), None => [];
        });
    }
    t
}

const GATED: [W; 2] = [Has(Name("*_decode_merge")), Lacks(Name("map"))];

#[test]
fn cuda_decode_parity() {
    parity(Backend::Cuda, 9012, decode_table(false));
}

#[test]
fn rocm_decode_parity() {
    parity(Backend::Rocm, 9012, decode_table(true));
}

#[test]
fn cuda_verify_tc_parity() {
    let c = |ctx, mask, rw, fr| G::Rag(Case(2, ctx, 24, 8, 128, mask, 2, rw, fr), true, 16);
    let w = Mods {
        all: Some(BF16_FORM),
        ..TCM
    };
    let f = |at| Feed(1.5, 4.0, false, true, at);
    let (tol, tc) = ((0.999, 2e-2), [Uses("cuda_dec_verify_tc_v2_128_fp8")]);
    let fp16 = Some(Platform::fp16_tile as _);
    let t = par! {
        c(128, Causal, 1024, true), w, 128, 8, 12, f(Run), tol, fp16 => tc;
        c(512, Causal, 1024, true), w, 512, 8, 16, f(Run), tol, fp16 => tc;
        c(2048, Back(1023), 1024, true), w, 2048, 8, 16, f(Run), tol, fp16 => tc;
        c(512, Causal, 1024, true), w, 512, 5, 16, f(Run), tol, fp16 => tc;
        c(512, Causal, 1024, true), w, 512, 2, 16, f(Run), tol, fp16 => tc;
        c(2048, Causal, 1024, false), w, 2048, 8, 16, f(Run), tol, fp16 => tc;
        c(512, Causal, 1024, true), w, 512, 8, 16, f(Pair), tol, fp16 => tc;
        G::Rag(Case(2, 512, 16, 2, 128, Causal, 2, 0, false), true, 16), TCM, 512, 6, 16, f(Run), tol, fp16 => tc;
    };
    parity(Backend::Cuda, 12345, t);
}

fn sunk_table(cuda: bool) -> Vec<Par> {
    let s = |c, h, kh, w, m, rw, fr| G::Rag(Case(2, c, h, kh, w, m, 2, rw, fr), false, 512);
    let (tol, name, one, bf) = match cuda {
        true => ((0.9995, 2e-2), FLASH, [Names(&[FLASH])], BF),
        false => ((0.9999, 2e-3), ROCM_SUNK, [Names(&[ROCM_SUNK])], M0),
    };
    let (off, tile) = if cuda {
        (48, Some(Platform::fp16_tile as _))
    } else {
        (0, None)
    };
    let [run, pair] = [Run, Pair].map(|at| Feed(0.35, 2.0, true, false, at));
    let mut t = par! {
        s(128, 24, 8, 128, Causal, 1024, true), M0, 128, 80, 1, run, tol, tile => one;
        s(256, 24, 8, 128, Back(63), 1024, true), M0, 256, 130, 1, run, tol, tile => one;
        s(128, 24, 8, 128, Causal, 128, true), M0, 128, 48 + off, 1, pair, tol, tile => one;
        s(128, 12, 4, 64, Back(31), 64, false), M0, 128, 36 + off, 1, pair, tol, tile => one;
        s(128, 8, 2, 128, Causal, 0, false), M0, 128, 20 + off, 1, run, tol, tile => one;
        s(128, 24, 2, 256, Causal, 0, false), bf, 128, 48 + off, 1, run, tol, tile => one;
    };
    if cuda {
        t.extend(par! {
            s(128, 8, 2, 256, Back(63), 128, true), BF, 128, 80, 1, run, tol, tile => one;
            s(128, 8, 2, 256, Causal, 64, false), BF, 128, 72, 1, pair, tol, tile => one;
        });
    }
    // Kept KV prefill on ring and causal layouts.
    let dims = &[(128, M0), (256, BF)][..1 + usize::from(cuda)];
    let (rows, ctx) = if cuda { (72, 160) } else { (40, 128) };
    let forms: &[(&'static dyn Load, (f32, f32))] = match cuda {
        true => &[
            (BF16_FORM, (0.9995, 2e-2)),
            (FP8_FORM, (0.995, 8e-2)),
            (NVFP4_FORM, (0.97, 2e-1)),
        ],
        false => &[
            (F32_FORM, (0.9999, 2e-3)),
            (INT4_FORM, (0.98, 1.5e-1)),
            (NVFP4_FORM, (0.97, 2e-1)),
        ],
    };
    let (feed, has) = (Feed(0.35, 0.35, false, false, Run), [Has(Name(name))]);
    for &(d, m) in dims {
        for &(form, tol) in forms {
            for mask in [Back(31), Causal] {
                let g = G::Kept(2, mask, ctx, rows as u64, d, cuda);
                t.extend(par! { g, m.kv(form), ctx, rows, 2, feed, tol, tile => has; });
            }
        }
    }
    t
}

#[test]
fn rocm_sunk_parity() {
    parity(Backend::Rocm, 4242, sunk_table(false));
}

#[test]
fn cuda_sunk_parity() {
    parity(Backend::Cuda, 4242, sunk_table(true));
}

#[test]
fn picked_decode_cuda_parity() {
    let (one, four) = (
        &["cuda_decode_sunk:splits=1"],
        &["cuda_decode_sunk:splits=4"],
    );
    let [run, pair] = [Run, Pair].map(|at| Feed(0.4, 0.0, false, true, at));
    let g = G::Pick(2, 256, 16, 2, 256, 32);
    let mut t = Vec::new();
    for (form, diff) in [(F32_FORM, 1e-4), (BF16_FORM, 2e-2), (FP8_FORM, 6e-2)] {
        let (m, tol, dec) = (M0.kv(form), (0.999, diff), [Has(Rule(DEC))]);
        t.extend(par! {
            g, m.knobs(one), 128, 1, 36, run, tol, None => dec;
            g, m.knobs(four), 128, 1, 36, run, tol, None => dec;
            g, m.knobs(one), 128, 4, 18, pair, tol, None => dec;
            g, m.knobs(four), 128, 4, 18, pair, tol, None => dec;
        });
    }
    parity(Backend::Cuda, 0x95A0_D256, t);
}

#[test]
fn packed_prefill() {
    let raw = common::kept_graph_seqs(2, Causal, 256, 128, 128, false);
    let g = tessera_testkit::graphs::with_bf16_x(raw);
    let pins = Pins::default().kept(NVFP4_FORM).outputs(BF16_FORM);
    let d = Device::default()
        .on(Igpu.platform())
        .with_compute(Compute::Bf16)
        .pinned(pins);
    let plan = lower(&g, 0, &[(Context, 256), (Rows, 128)], &d).unwrap();
    check(
        &plan,
        &[Uses("cuda_flash_sunk_v2_128_nvfp4_xbf16_ybf16")],
        "cuda",
        "NVFP4",
    );
}
