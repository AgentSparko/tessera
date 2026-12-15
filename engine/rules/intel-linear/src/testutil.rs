//! Shared builders for Intel Xe2 rule and parity tests.

use tessera_device::epilogue::EPI_RELU2;
use tessera_gpukit::backend::Backend;
use tessera_gpukit::platform::{Asked, Platform};
use tessera_graph::DimName::{self, Context, Hidden, Rows, Seqs};
use tessera_graph::{Act, DType, Dim, DimExpr, Graph, Op, PathSeg, Role, Row, Stage};
use tessera_interp::{Store, Tensor, run, run_kept};
use tessera_kernels as _;
pub use tessera_lower::form::named;
pub use tessera_lower::{Device, Pins};
use tessera_lower::{Limits, Pick, Settings, Shape, Source, View, lower};
use tessera_run::{Run, open};
use tessera_run_device as _;
use tessera_testkit::Noise;
use tessera_testkit::graphs::gqa_attend_rows;
use tessera_testkit::graphs::linear;
use tessera_testkit::graphs::push_node;
pub use tessera_testkit::graphs::ragged_delta;
use tessera_testkit::{cosine_f32, delta_inputs, max_abs_diff};
use tessera_trace::{EntryKind, Model, Port, Taps, TensorType, Weights};

fn b70_limits(group_bytes: usize) -> Platform {
    let mut limits = Limits::assumed();
    limits.lanes = 32;
    limits.group_bytes = group_bytes;
    Platform::new(Asked {
        backend: "intel",
        arch: "0xe223".into(),
        name: "Intel(R) Arc(TM) Pro B70 Graphics".into(),
        driver: String::new(),
        limits,
        units: 32,
        bandwidth: 608e9,
        integrated: false,
        memory: 30 << 30,
    })
}

fn b70() -> Platform {
    b70_limits(64 << 10)
}

pub fn b70_platform() -> Platform {
    b70_limits(128 * 1024)
}

fn plan_of(g: &Graph, rows: u64) -> tessera_lower::Plan {
    let dev = Device::default().on(b70());
    lower(g, 0, &[(Rows, rows)], &dev).unwrap()
}

pub fn picks(g: &Graph, rows: u64) -> Vec<String> {
    plan_of(g, rows)
        .steps
        .iter()
        .map(|s| s.kernel.entry().to_string())
        .collect()
}

pub fn across(g: &Graph, rows: u64) -> usize {
    match plan_of(g, rows).steps[0].launches()[0].shape {
        Shape::Grid { across, .. } => across,
        _ => panic!("delta runs a grid"),
    }
}

/// `x.relu()` squared on `g`'s output: the relu^2 epilogue (`EPI_RELU2`).
fn with_relu2(mut g: Graph) -> Graph {
    let mat = g.entries[0].outputs[0].node;
    let ty = g.nodes[mat.0 as usize].ty.clone();
    let relu = push_node(
        &mut g,
        Op::Row(Row(vec![Stage::Act(Act::Relu)])),
        vec![mat],
        ty.clone(),
    );
    let square = push_node(&mut g, Op::Row(Row(vec![Stage::Mul])), vec![relu, relu], ty);
    g.entries[0].outputs[0].node = square;
    g
}

/// True when a `g` kernel name starts with `pfx`.
pub(crate) fn has_prefix(g: &Graph, dims: &[(DimName, u64)], dev: &Device, pfx: &str) -> bool {
    lower(g, 0, dims, dev)
        .unwrap()
        .steps
        .iter()
        .any(|s| s.kernel.name().starts_with(pfx))
}

/// relu^2 text: `fmax` clamps, then the value squares itself.
fn relu2_text(src: &str, where_: &str) {
    assert!(
        src.contains("#define EPI_RELU2 14u")
            && src.contains("float r = fmax(v, 0.0f);")
            && src.contains("return r * r;")
            && !src.contains("fmaxf("),
        "{where_} lacks the relu^2 branch"
    );
}

/// relu^2 on the CPU reference, both signs.
pub fn check_relu2_cpu() {
    relu2_text(include_str!("common.kernel"), "common.kernel");
    let g = with_relu2(linear(&[Dim::bounded(Rows, 1)], 1, 1));
    let w = Tensor::f32(vec![1, 1], vec![1.0]);
    let at = |v: f32| {
        run(
            &g,
            std::slice::from_ref(&w),
            0,
            &[Tensor::f32(vec![1, 1], vec![v])],
        )
        .unwrap()[0]
            .floats()
            .unwrap()[0]
    };
    assert_eq!((at(3.0), at(-2.0)), (9.0, 0.0), "relu^2 of 3.0 and -2.0");
}

/// relu^2 fuses into `pfx` with no operand read.
pub fn check_relu2_fuses(dev: &Device, rows: u64, pfx: &str) {
    let g = with_relu2(linear(&[Dim::bounded(Rows, 256)], 128, 128));
    let plan = lower(&g, 0, &[(Rows, rows)], dev).unwrap();
    assert_eq!(plan.steps.len(), 1, "{pfx} fuses relu^2 into the matmul");
    let step = &plan.steps[0];
    let name = step.kernel.name();
    assert!(name.starts_with(pfx), "got {name}, want {pfx}");
    let args = &step.launches()[0].args;
    assert_eq!(args[8].u32(), Some(EPI_RELU2), "{pfx} epi code");
    assert_eq!(args[2], args[0], "{pfx} must not read an other operand");
    assert_eq!(args[3], args[0], "{pfx} must not read a bias operand");
    let Source::Fixed { text, .. } = step.kernel.source() else {
        panic!("{pfx} is hand-written");
    };
    relu2_text(text[Backend::Intel], name);
}

pub fn conv_graph(seqs: u64, width: u64, taps: u64, dilation: u64, max_rows: u64) -> Graph {
    let dims = vec![
        Dim::fixed(Seqs, seqs),
        Dim::fixed(Hidden, width),
        Dim::bounded(Rows, max_rows),
    ];
    let m = Model::new(dims);
    let ids = TensorType::new([Rows], DType::U32);
    let tok = TensorType::new([Rows, Hidden], DType::F32);
    let [x, slots, pos] = m.entry(
        EntryKind::Step,
        [
            Port {
                role: Role::Tokens,
                ty: tok,
            },
            Port {
                role: Role::Slots,
                ty: ids.clone(),
            },
            Port {
                role: Role::Positions,
                ty: ids,
            },
        ],
    );
    let mut path = vec![PathSeg::Field("taps".into())];
    let w = Taps::declare(&m, &mut path, &[width.into(), taps.into()]);
    let hist = (taps - 1) * dilation;
    let state = m.kept(TensorType::new(
        vec![
            DimExpr::from(Seqs),
            DimExpr::Const(hist),
            DimExpr::from(Hidden),
        ],
        DType::F32,
    ));
    let out = x.conv_rows(&w, dilation as u32, &state, [&slots, &pos]);
    m.finish([(Role::Logits, &out)])
}

pub fn intel_gpu() -> (Settings, tessera_gpukit::LowerPlatform) {
    let settings = Settings {
        backend: Pick::Gpu(Backend::Intel),
        ..Settings::default()
    };
    let plat = Device::guess(&settings).platform;
    (settings, plat)
}

pub(crate) fn check_linear_parity(
    dev: &Device,
    settings: &Settings,
    prefix: &str,
    forms: &[(&str, f32)],
    shapes: &[(u64, usize, usize)],
    seed: u64,
    max_rows: u64,
) {
    let rows = [Dim::bounded(Rows, max_rows)];
    let mut draws = Noise(seed);
    for &(fname, tol) in forms {
        let form = named(fname).unwrap();
        let dev = dev.clone().pinned(Pins::all(form));
        for &(m, n, k) in shapes {
            let g = linear(&rows, k as u64, n as u64);
            let plan = lower(&g, 0, &[(Rows, m)], &dev).unwrap();
            assert!(
                plan.steps
                    .iter()
                    .any(|s| s.kernel.name().starts_with(prefix)),
                "{fname} {m}x{n}x{k} got {:?}",
                plan.steps
                    .iter()
                    .map(|s| s.kernel.name())
                    .collect::<Vec<_>>()
            );
            let x = Tensor::f32(
                vec![m as usize, k],
                (0..m as usize * k).map(|_| draws.draw()).collect(),
            );
            let raw: Vec<f32> = (0..n * k).map(|_| draws.draw() * 0.5).collect();
            let w = Tensor::f32(vec![n, k], form.roundtrip(&raw));
            let want = run(&g, std::slice::from_ref(&w), 0, std::slice::from_ref(&x)).unwrap();
            let mut runner = open(plan, settings).unwrap();
            runner.load(0, w.view()).unwrap();
            let got = runner.run(&[x.view()]).unwrap().remove(0);
            let cos = cosine_f32(got.floats().unwrap(), want[0].floats().unwrap());
            let diff = max_abs_diff(got.floats().unwrap(), want[0].floats().unwrap());
            println!("{prefix} {fname:9} {m:3}x{n:4}x{k:3} cos={cos:.6} max_abs={diff:.3e}");
            assert!(
                cos >= tol,
                "{prefix} {fname} {m}x{n}x{k}: cos={cos} max_abs={diff}"
            );
        }
    }
}

/// Runs ragged GDN batches against the exact CPU recurrence.
pub fn check_delta_parity(
    dev: &Device,
    settings: &Settings,
    seqs: u64,
    dims: [u64; 4],
    batches: &[(Vec<u32>, Vec<u32>)],
    seed: u64,
    tol: f32,
) {
    let [_, _, dk, _] = dims;
    let g = ragged_delta(seqs, dims, 32);
    let mut draws = Noise(seed);
    let mut store = Store::default();
    let mut runner: Option<Box<dyn Run>> = None;
    for (slots, pos) in batches {
        let n = slots.len();
        let inputs = delta_inputs(dims, slots.clone(), pos.clone(), &mut draws);
        let want = run_kept(&g, &[], &mut store, 0, &inputs).unwrap();
        let plan = lower(&g, 0, &[(Seqs, seqs), (Rows, n as u64)], dev).unwrap();
        let want_entry = match (dk, n as u64) {
            (64, _) => "intel_delta_64",
            (_, rows) if rows <= 16 => "intel_delta_dec_128",
            _ => "intel_delta_128",
        };
        assert!(
            plan.steps.iter().any(|s| &*s.kernel.entry() == want_entry),
            "{want_entry} at rows {n}"
        );
        let r = match runner.as_mut() {
            Some(r) => {
                r.replan(&plan).unwrap();
                r
            }
            None => runner.insert(open(plan, settings).unwrap()),
        };
        let views: Vec<View> = inputs.iter().map(Tensor::view).collect();
        let got = r.run(&views).unwrap().remove(0);
        let off = max_abs_diff(got.floats().unwrap(), want[0].floats().unwrap());
        assert!(off < tol, "delta {dk} n={n}: off {off:e}");
    }
}

const STEP4_HEAD: &str = r#"
#include <math.h>
#include <pthread.h>
#include <stdio.h>
typedef float float4 __attribute__((ext_vector_type(4)));
typedef unsigned uint;
#define local
static inline float4 vload4(int o, const float *p) {
    float4 v = {p[4 * o], p[4 * o + 1], p[4 * o + 2], p[4 * o + 3]};
    return v;
}
static inline float4 fma4(float4 a, float4 b, float4 c) {
    return a * b + c;
}
#define fma(a, b, c) fma4((a), (b), (c))
static float g_lane_val[16];
static pthread_mutex_t g_bar_mu = PTHREAD_MUTEX_INITIALIZER;
static pthread_cond_t g_bar_cv = PTHREAD_COND_INITIALIZER;
static int g_bar_cnt = 0, g_bar_gen = 0;
static inline void lane_bar_wait(void) {
    pthread_mutex_lock(&g_bar_mu);
    int gen = g_bar_gen;
    if (++g_bar_cnt == 16) {
        g_bar_cnt = 0;
        g_bar_gen++;
        pthread_cond_broadcast(&g_bar_cv);
    } else {
        while (gen == g_bar_gen) {
            pthread_cond_wait(&g_bar_cv, &g_bar_mu);
        }
    }
    pthread_mutex_unlock(&g_bar_mu);
}
static __thread int g_lane = -1;
static inline float sub_group_shuffle_xor(float x, unsigned m) {
    g_lane_val[g_lane] = x;
    lane_bar_wait();
    float r = g_lane_val[g_lane ^ (int)m];
    lane_bar_wait();
    return r;
}
"#;

const STEP4_DRIVER: &str = r#"
#define LANES 16
#define I_PER 8
#define DK 128
#define COLS 4
typedef struct {
    int id;
    float4 s[I_PER];
    float k[I_PER];
    float q[I_PER];
} Lane;
static float4 g_v;
static float g_fade, g_beta, g_scale;
static float4 g_out[LANES];
static void *lane_run(void *arg) {
    Lane *lane = arg;
    g_lane = lane->id;
    g_out[g_lane] = idl_step4(lane->s, lane->k, lane->q, g_v, g_fade, g_beta, g_scale, I_PER);
    return 0;
}
static unsigned rng = 12345u;
static float frand(void) {
    rng = rng * 1103515245u + 12345u;
    return (float)(rng >> 8) / 16777216.0f - 0.5f;
}
static double span_diff(double a, double b) {
    return a > b ? a - b : b - a;
}
int main(void) {
    static float sg[DK][COLS];
    static double ref[DK][COLS];
    float k[DK], q[DK], v[COLS];
    float fade = 0.9f + 0.05f * frand();
    float beta = 0.5f + 0.25f * (frand() + 1.0f);
    float scale = 0.088f;
    for (int i = 0; i < DK; i++) {
        k[i] = frand();
        q[i] = frand();
        for (int c = 0; c < COLS; c++) {
            sg[i][c] = frand();
            ref[i][c] = (double)sg[i][c];
        }
    }
    for (int c = 0; c < COLS; c++) {
        v[c] = frand();
    }
    g_v = (float4){v[0], v[1], v[2], v[3]};
    g_fade = fade;
    g_beta = beta;
    g_scale = scale;
    double chg[COLS], want[COLS];
    for (int c = 0; c < COLS; c++) {
        double p = 0.0;
        for (int i = 0; i < DK; i++) {
            ref[i][c] *= (double)fade;
            p += ref[i][c] * (double)k[i];
        }
        chg[c] = ((double)v[c] - p) * (double)beta;
    }
    for (int i = 0; i < DK; i++) {
        for (int c = 0; c < COLS; c++) {
            ref[i][c] += (double)k[i] * chg[c];
        }
    }
    for (int c = 0; c < COLS; c++) {
        double r = 0.0;
        for (int i = 0; i < DK; i++) {
            r += ref[i][c] * (double)q[i];
        }
        want[c] = r * (double)scale;
    }
    Lane lanes[LANES];
    pthread_t th[LANES];
    for (int l = 0; l < LANES; l++) {
        lanes[l].id = l;
        for (int u = 0; u < I_PER; u++) {
            float *srow = sg[l * I_PER + u];
            lanes[l].s[u] = (float4){srow[0], srow[1], srow[2], srow[3]};
            lanes[l].k[u] = k[l * I_PER + u];
            lanes[l].q[u] = q[l * I_PER + u];
        }
    }
    for (int l = 0; l < LANES; l++) {
        pthread_create(&th[l], 0, lane_run, &lanes[l]);
    }
    for (int l = 0; l < LANES; l++) {
        pthread_join(th[l], 0);
    }
    float got[COLS];
    got[0] = g_out[0].x;
    got[1] = g_out[0].y;
    got[2] = g_out[0].z;
    got[3] = g_out[0].w;
    double worst_out = 0.0, worst_state = 0.0;
    for (int c = 0; c < COLS; c++) {
        double d = span_diff((double)got[c], want[c]);
        if (d > worst_out) {
            worst_out = d;
        }
    }
    for (int l = 0; l < LANES; l++) {
        for (int u = 0; u < I_PER; u++) {
            float *srow = (float *)&lanes[l].s[u];
            for (int c = 0; c < COLS; c++) {
                double d = span_diff((double)srow[c], ref[l * I_PER + u][c]);
                if (d > worst_state) {
                    worst_state = d;
                }
            }
        }
    }
    printf("step4 cpu out_max_abs=%.3e state_max_abs=%.3e\n", worst_out, worst_state);
    if (worst_out > 1e-3 || worst_state > 1e-3) {
        return 1;
    }
    return 0;
}
"#;

/// Rewrites multi-arg vector constructors into compound literals.
fn fix_constructors(body: &str) -> String {
    let b = body.as_bytes();
    let mut out = String::new();
    let mut i = 0;
    while i < b.len() {
        if b[i..].starts_with(b"(float4)(") {
            let open = i + 8;
            let (mut depth, mut comma, mut j) = (0, false, open);
            while j < b.len() {
                match b[j] {
                    b'(' => depth += 1,
                    b')' => {
                        depth -= 1;
                        if depth == 0 {
                            break;
                        }
                    }
                    b',' if depth == 1 => comma = true,
                    _ => {}
                }
                j += 1;
            }
            if comma {
                out.push_str("(float4){");
                out.push_str(&body[open + 1..j]);
                out.push('}');
                i = j + 1;
                continue;
            }
        }
        out.push(b[i] as char);
        i += 1;
    }
    out
}

/// Guards the loop 4 swizzle pairing in `idl_step4`.
fn check_step4_swizzles() {
    let step = include_str!("delta.kernel")
        .split("#define IDL_SIG")
        .next()
        .unwrap();
    let lanes = ["x", "y", "z", "w"];
    let mut pairs = 0usize;
    for line in step
        .lines()
        .filter(|l| l.contains("k4.") || l.contains("q4."))
    {
        for (at, _) in line.match_indices("S[g + ") {
            if !line[at..].contains("4.") {
                continue;
            }
            let idx: usize = line[at + 6..]
                .split_once('u')
                .map(|(n, _)| n.parse().unwrap())
                .unwrap();
            let letter = line[at..].split_once("4.").map(|(_, r)| &r[..1]).unwrap();
            assert_eq!(
                lanes.iter().position(|s| *s == letter).unwrap(),
                idx % 4,
                "{line}"
            );
            pairs += 1;
        }
    }
    assert!(pairs >= 12, "step4 swizzle pairs {pairs}");
}

/// Compiles `idl_step4` and runs it on the CPU.
pub fn check_step4_cpu(dir: &std::path::Path) {
    let src = include_str!("delta.kernel");
    let start = src
        .find("static inline float idl_grp_sum")
        .expect("grp sum");
    let end = src.find("#define IDL_SIG").expect("sig macro");
    let body = fix_constructors(&src[start..end]);
    let dir = dir.join(format!("tessera-step4-{}", std::process::id()));
    std::fs::create_dir_all(&dir).unwrap();
    let c = dir.join("step4.c");
    std::fs::write(&c, format!("{STEP4_HEAD}{body}{STEP4_DRIVER}")).unwrap();
    let bin = dir.join("step4");
    let mut built = false;
    for cc in ["clang", "icx", "/opt/intel/oneapi/compiler/latest/bin/icx"] {
        if let Ok(out) = std::process::Command::new(cc)
            .arg(&c)
            .arg("-O2")
            .arg("-o")
            .arg(&bin)
            .arg("-lm")
            .arg("-lpthread")
            .output()
            && out.status.success()
        {
            built = true;
            break;
        }
    }
    assert!(built, "clang builds the step4 harness");
    let run = std::process::Command::new(&bin).output().unwrap();
    let text = String::from_utf8_lossy(&run.stdout);
    let _ = std::fs::remove_dir_all(&dir);
    println!("{text}");
    assert!(
        run.status.success(),
        "step4 diverged: {text}{}",
        String::from_utf8_lossy(&run.stderr)
    );
    check_step4_swizzles();
}

/// Entry names and `IA_KPF` defines for each `kpf` distance.
pub fn check_attn_kpf() {
    let graph = gqa_attend_rows(&[Dim::bounded(Rows, 64)], [8, 2, 64], 512, 2);
    let decode = [(Seqs, 2u64), (Rows, 2), (Context, 512)];
    let prefill = [(Seqs, 2u64), (Rows, 16), (Context, 512)];
    let mut texts = Vec::new();
    for kpf in 0..=4u64 {
        let dev = attn_device(kpf);
        let plan = lower(&graph, 0, &decode, &dev).unwrap();
        let step = plan
            .steps
            .iter()
            .find(|s| s.kernel.name().starts_with("intel_attn_dec"))
            .expect("a decode step");
        let want = format!("intel_attn_dec_64_f32_k{kpf}");
        assert_eq!(&*step.kernel.entry(), want.as_str(), "kpf {kpf} entry");
        let text = attn_text(step);
        assert!(
            text.contains(&format!("#define IA_KPF {kpf}u")),
            "kpf {kpf} define"
        );
        texts.push(text);
    }
    assert_eq!(
        texts.iter().collect::<std::collections::HashSet<_>>().len(),
        5,
        "each distance gets its own source"
    );
    let plan = lower(&graph, 0, &prefill, &attn_device(3)).unwrap();
    let step = plan
        .steps
        .iter()
        .find(|s| s.kernel.name().starts_with("intel_attn_pf"))
        .expect("a prefill step");
    assert_eq!(
        &*step.kernel.entry(),
        "intel_attn_pf_64_f32",
        "prefill entry"
    );
    assert!(
        !attn_text(step).contains("#define IA_KPF 3u"),
        "prefill ignores the prefetch distance"
    );
    let over = attn_device(0);
    assert!(
        over.clone().knobs.parse("intel_attn:kpf=5").is_err(),
        "kpf stops at four"
    );
}

/// A B70 device asking for `kpf` K prefetch lines.
fn attn_device(kpf: u64) -> Device {
    let mut dev = Device::default().on(b70());
    if kpf > 0 {
        dev.knobs
            .parse(&format!("intel_attn:kpf={kpf},rows=1..15,chip=0xe223"))
            .unwrap();
    }
    dev
}

/// The Intel source a step compiles.
fn attn_text(step: &tessera_lower::Step) -> &'static str {
    match step.kernel.source() {
        Source::Fixed { text, .. } => text[Backend::Intel],
        Source::Made(_) => panic!("intel_attn ships hand-written text"),
    }
}

/// C that stands in for the OpenCL runtime.
const DECODE_HEAD: &str = r##"
#include <math.h>
#include <pthread.h>
#include <stdatomic.h>
#include <stdio.h>
#include <string.h>
typedef unsigned char uchar;
typedef unsigned short ushort;
typedef unsigned int uint;
typedef unsigned long ulong;
typedef float half;
#define kernel
#define global
#define __global
#define local static
#define CLK_LOCAL_MEM_FENCE 1
#define intel_reqd_sub_group_size(x)
#define INTEL_ATTN_ENTRY ia_decode_run
#define min(a, b) ((a) < (b) ? (a) : (b))
#define max(a, b) ((a) > (b) ? (a) : (b))
#define fma(a, b, c) fmaf((a), (b), (c))
#define exp2(x) exp2f(x)
#define barrier(flag) bar_go(&g_grp)
#define prefetch(line, count) ia_probe((const unsigned char *)(line), 64L * (count))
static float bf2f(ushort bits) {
    union { unsigned int u; float f; } cast;
    cast.u = (unsigned int)bits << 16;
    return cast.f;
}
static float e4m3_f32(uchar byte) {
    int biased = (byte >> 3) & 15;
    float unit = (float)(byte & 7) / 8.0f + (biased ? 1.0f : 0.0f);
    float value = unit * ldexpf(1.0f, biased ? biased - 7 : -6);
    return (byte & 0x80u) ? -value : value;
}
typedef struct {
    pthread_mutex_t mu;
    pthread_cond_t cv;
    int arrived;
    int round;
    int members;
} Bar;
static Bar g_grp, g_sub[8];
static float g_part[8][16];
static void bar_go(Bar *bar) {
    pthread_mutex_lock(&bar->mu);
    int seen = bar->round;
    if (++bar->arrived == bar->members) {
        bar->arrived = 0;
        bar->round++;
        pthread_cond_broadcast(&bar->cv);
    } else {
        while (seen == bar->round) {
            pthread_cond_wait(&bar->cv, &bar->mu);
        }
    }
    pthread_mutex_unlock(&bar->mu);
}
static void bar_open(Bar *bar, int members) {
    pthread_mutex_init(&bar->mu, 0);
    pthread_cond_init(&bar->cv, 0);
    bar->arrived = 0;
    bar->round = 0;
    bar->members = members;
}
static __thread uint g_tid, g_sg, g_lane;
static uint g_group;
static inline uint get_group_id(uint dim) { (void)dim; return g_group; }
static inline uint get_local_id(uint dim) { (void)dim; return g_tid; }
static inline uint get_sub_group_id(void) { return g_sg; }
static inline uint get_sub_group_local_id(void) { return g_lane; }
static float sub_group_reduce_add(float x) {
    float total = 0.0f;
    g_part[g_sg][g_lane] = x;
    bar_go(&g_sub[g_sg]);
    for (int at = 0; at < 16; at++) {
        total += g_part[g_sg][at];
    }
    bar_go(&g_sub[g_sg]);
    return total;
}
static const unsigned char *g_kbase, *g_klive;
static long g_kspan, g_block;
static _Atomic long g_probes, g_faults;
static void ia_probe(const unsigned char *line, long bytes) {
    long off = line - g_kbase, cut;
    g_probes++;
    if (off < 0 || off + bytes > g_kspan) {
        g_faults++;
        return;
    }
    if ((off % g_block) + bytes > g_block || !g_klive[off / g_block]) {
        g_faults++;
    }
    for (cut = 0; cut + 4 <= bytes; cut += 4) {
        unsigned int word;
        memcpy(&word, line + cut, 4);
        g_faults += word == 0xA5A5A5A5u;
    }
}
"##;

/// A two-row, two-KV-head decode against an exact f64 softmax.
const DECODE_MAIN: &str = r##"
#define DK_ROWS 2u
#define DK_HEADS 4u
#define DK_KVH 2u
#define DK_CTX 64u
#define DK_SLOTS 4u
#define DK_SPLIT 1u
#if IA_FMT == IA_F32
#define DK_EB 4
#elif IA_FMT == IA_BF16
#define DK_EB 2
#else
#error "the CPU decode harness covers f32 and bf16 keys"
#endif
#define DK_BLOCK ((long)IA_D * DK_EB)
static _Alignas(64) unsigned char kb[DK_SLOTS * DK_CTX * DK_KVH * IA_D * DK_EB];
static _Alignas(64) unsigned char vb[DK_SLOTS * DK_CTX * DK_KVH * IA_D * DK_EB];
static unsigned char live[DK_SLOTS * DK_CTX * DK_KVH];
static float qb[DK_ROWS * DK_HEADS * IA_D], ob[DK_ROWS * DK_HEADS * IA_D];
static uint slot_of[DK_ROWS], pos_of[DK_ROWS], page[1];
static unsigned dice = 0x2545F491u;
static double drand(void) {
    dice = dice * 1103515245u + 12345u;
    return (double)(dice >> 9) / 8388608.0 - 1.0;
}
static unsigned bits_of(float f) {
    unsigned bits;
    memcpy(&bits, &f, 4);
    return bits;
}
static void kv_put(unsigned char *buf, long block, uint d, double x) {
    unsigned char *at = buf + block * DK_BLOCK + (long)d * DK_EB;
    float f = (float)x;
#if IA_FMT == IA_F32
    memcpy(at, &f, 4);
#else
    ushort cut = (ushort)((bits_of(f) + 0x8000u) >> 16);
    memcpy(at, &cut, 2);
#endif
}
static double kv_at(const unsigned char *buf, long block, uint d) {
    const unsigned char *at = buf + block * DK_BLOCK + (long)d * DK_EB;
#if IA_FMT == IA_F32
    float f;
    memcpy(&f, at, 4);
    return (double)f;
#else
    ushort cut;
    memcpy(&cut, at, 2);
    return (double)bf2f(cut);
#endif
}
static void *lane_main(void *arg) {
    uint tid = *(const uint *)arg;
    g_tid = tid;
    g_sg = tid / 16u;
    g_lane = tid % 16u;
    ia_decode_run(qb, kb, vb, slot_of, pos_of, page, ob, 0.125f, DK_ROWS, DK_CTX, DK_HEADS,
                  DK_KVH, DK_SPLIT, 0u, DK_CTX, 0u, 0u, 1u);
    return 0;
}
static double worst_out(void) {
    double score[DK_CTX], weight[DK_CTX], worst = 0.0;
    for (uint row = 0; row < DK_ROWS; row++) {
        for (uint head = 0; head < DK_HEADS; head++) {
            uint kvh = head / (DK_HEADS / DK_KVH);
            uint lim = min(pos_of[row] + 1u, DK_CTX);
            double top = -INFINITY, denom = 0.0;
            for (uint key = 0; key < lim; key++) {
                long block = ((long)slot_of[row] * DK_CTX + key) * DK_KVH + kvh;
                double dot = 0.0;
                for (uint d = 0; d < IA_D; d++) {
                    dot += (double)qb[(size_t)row * DK_HEADS * IA_D + (size_t)head * IA_D + d]
                        * kv_at(kb, block, d);
                }
                score[key] = dot * 0.18033688011112043;
                top = max(top, score[key]);
            }
            for (uint key = 0; key < lim; key++) {
                weight[key] = pow(2.0, score[key] - top);
                denom += weight[key];
            }
            for (uint d = 0; d < IA_D; d++) {
                double numer = 0.0;
                for (uint key = 0; key < lim; key++) {
                    long block = ((long)slot_of[row] * DK_CTX + key) * DK_KVH + kvh;
                    numer += weight[key] * kv_at(vb, block, d);
                }
                double gap = fabs((double)ob[(size_t)row * DK_HEADS * IA_D + (size_t)head * IA_D + d]
                    - numer / denom);
                worst = max(worst, gap);
            }
        }
    }
    return worst;
}
int main(void) {
    _Static_assert(IA_THREADS == 128u, "one decode group is 128 threads");
    _Static_assert(IA_SGS == 8u, "one decode group is eight sub groups");
    _Static_assert(IA_D == 64u, "the harness decodes width 64");
    _Static_assert(DK_BLOCK % 64 == 0, "prefetch lines tile each K row");
    bar_open(&g_grp, 128);
    for (int at = 0; at < 8; at++) {
        bar_open(&g_sub[at], 16);
    }
    memset(kb, 0xA5, sizeof kb);
    memset(vb, 0xA5, sizeof vb);
    slot_of[0] = 0u;
    slot_of[1] = 3u;
    pos_of[0] = 36u;
    pos_of[1] = 63u;
    for (uint row = 0; row < DK_ROWS; row++) {
        for (uint key = 0; key <= pos_of[row]; key++) {
            long base = ((long)slot_of[row] * DK_CTX + key) * DK_KVH;
            for (uint kvh = 0; kvh < DK_KVH; kvh++) {
                live[base + kvh] = 1;
                for (uint d = 0; d < IA_D; d++) {
                    kv_put(kb, base + (long)kvh, d, drand() * 0.7);
                    kv_put(vb, base + (long)kvh, d, drand() * 0.7);
                }
            }
        }
    }
    for (size_t at = 0; at < sizeof qb / sizeof qb[0]; at++) {
        qb[at] = (float)(drand() * 0.9);
    }
    g_kbase = kb;
    g_klive = live;
    g_kspan = (long)sizeof kb;
    g_block = DK_BLOCK;
    for (uint grp = 0; grp < DK_ROWS * DK_KVH * DK_SPLIT; grp++) {
        pthread_t th[128];
        uint ids[128];
        g_group = grp;
        for (int at = 0; at < 128; at++) {
            ids[at] = (uint)at;
            pthread_create(&th[at], 0, lane_main, &ids[at]);
        }
        for (int at = 0; at < 128; at++) {
            pthread_join(th[at], 0);
        }
    }
    unsigned long long fold = 0xcbf29ce484222325ULL;
    const unsigned char *raw = (const unsigned char *)ob;
    for (size_t at = 0; at < sizeof ob; at++) {
        fold = (fold ^ raw[at]) * 0x100000001b3ULL;
    }
    double worst = worst_out();
    long probes = atomic_load(&g_probes), faults = atomic_load(&g_faults);
    printf("fmt=%u kpf=%u out_max_abs=%.3e probes=%ld faults=%ld fold=%016llx\n",
           (unsigned)IA_FMT, (unsigned)IA_KPF, worst, probes, faults, fold);
    return worst > 1e-3 || faults != 0 || (probes > 0) != (IA_KPF > 0u);
}
"##;

/// Runs the decode body on CPU at each `kpf` distance.
pub fn check_attn_cpu(dir: &std::path::Path) {
    let kernel = include_str!("attend.kernel");
    let helpers = kernel
        .find("static inline float4 ia_load_kv4")
        .expect("kv4 loader");
    kernel
        .find("#if defined(IA_REDUCE)")
        .expect("reduce branch");
    let sig = kernel.find("#define IA_ATTN_SIG").expect("signature macro");
    let prefill = kernel.find("#define IA_DBLKS").expect("prefill branch");
    let decode = kernel[..prefill].rfind("#else").expect("decode tail");
    let body = format!(
        "{}{}\n#endif\n{DECODE_MAIN}",
        &kernel[..helpers],
        &kernel[sig..decode]
    );
    let dir = dir.join(format!("tessera-attn-{}", std::process::id()));
    std::fs::create_dir_all(&dir).unwrap();
    for fmt in [0u32, 1] {
        let folds: Vec<String> = [0u32, 1, 2, 4]
            .iter()
            .map(|kpf| run_decode_cpu(&dir, fmt, *kpf, &body))
            .collect();
        assert!(
            folds.windows(2).all(|pair| pair[0] == pair[1]),
            "prefetch distance moved the {fmt} decode output: {folds:?}"
        );
    }
    let _ = std::fs::remove_dir_all(&dir);
}

/// Compiles and runs one decode build.
fn run_decode_cpu(dir: &std::path::Path, fmt: u32, kpf: u32, body: &str) -> String {
    let stem = format!("dec_{fmt}_{kpf}");
    let c = dir.join(format!("{stem}.c"));
    let bin = dir.join(&stem);
    std::fs::write(&c, format!("{DECODE_HEAD}{body}")).unwrap();
    let built = ["clang", "cc"]
        .iter()
        .filter_map(|cc| {
            std::process::Command::new(cc)
                .arg(&c)
                .arg("-O2")
                .arg("-std=gnu11")
                .args(["-DIA_DECODE=1", "-DIA_D=64"])
                .arg(format!("-DIA_FMT={fmt}"))
                .arg(format!("-DIA_KPF={kpf}"))
                .args(["-Wno-unknown-attributes", "-Wno-unknown-pragmas"])
                .arg("-o")
                .arg(&bin)
                .arg("-lm")
                .arg("-lpthread")
                .output()
                .ok()
        })
        .find(|out| out.status.success())
        .unwrap_or_else(|| panic!("clang builds the {stem} harness"));
    let log = String::from_utf8_lossy(&built.stderr).to_string();
    if let Some(err) = log.split_once("error:") {
        panic!("{stem}{} did not compile", err.1);
    }
    let ran = std::process::Command::new(&bin).output().unwrap();
    let text = String::from_utf8_lossy(&ran.stdout).trim().to_string();
    println!("{text}");
    assert!(ran.status.success(), "{stem} diverged: {text}");
    text.split("fold=")
        .last()
        .unwrap_or_default()
        .trim()
        .to_string()
}

mod gemv_harness;
mod gemv_mxfp8_v2;
mod mm_harness;
mod mm_splitk_harness;
pub mod picked;
mod qsa_keys_gpu;
mod qsa_keys_harness;
pub use gemv_harness::{
    gemv_epi_accepts, gemv_rowchunk_gate, mxfp4_off, mxfp8_v2_gpu_parity, narrow_bf16_checks,
    parity, picked_size_gate, xe2_gemv_dispatch,
};
pub use gemv_mxfp8_v2::{
    mxfp8_v2_compile_gate, mxfp8_v2_cpu_gate, mxfp8_v2_kill_gate, mxfp8_v2_plan_gate,
    mxfp8_v2_probe_gate,
};
pub use mm_harness::{
    bf16_floor_gap, dpas_hardware_parity, gemv_hardware_parity, gemv_narrow_coop_lowering,
    mm_smem_bounds_hold, mxfp8_prefill_dense_tile, mxfp8_scale_fold_exact, n24_picks_narrow_tiles,
    n24_tile_parity, narrow_tiles_compile_gate, xe2_plan_rows_scope, xe2_selection,
};
pub use mm_splitk_harness::{
    reduce_matches_cpu, splitk_compile_gate, splitk_covers_narrow_tiles, splitk_fills_low_m,
    splitk_hardware_parity, splitk_leaves_prefill_alone, splitk_strips,
};
pub use qsa_keys_gpu::{intel_settings, keys_parity_ragged, keys_parity_whole};
pub use qsa_keys_harness::{
    emits_slm_tables, prepares_exlr8_keys, prepares_expand_short_context, prepares_ragged_keys,
    prepares_split_mrope, prepares_whole_keys, runs_bf16_pinned, table_port_bits,
};
