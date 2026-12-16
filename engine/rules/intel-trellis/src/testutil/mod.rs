//! Shared harness for decode parity and XMX prefill checks.

mod decode_r1;
pub mod multi_host;
mod picked;
mod picked_fold;
mod picked_fold_host;
mod route;

pub use decode_r1::*;
pub use multi_host::ocloc_multi_gate;
pub use picked::*;
pub use picked_fold::*;
use route::ze_field;
pub use route::*;

use std::path::{Path, PathBuf};
use std::process::Command;

use tessera_lower::{Arg, Launch, Limits, Platform};

use crate::COMMON;

/// Fiber walk of one work-group, with sub-group shuffles.
const FIBER_WALK: &str = r#"
enum { F_RUN = 0, F_WG_BAR = 1, F_SG_BAR = 2, F_DONE = 3 };

static ucontext_t g_ctx[MAX_WG_N];
static unsigned char g_stack[MAX_WG_N][FIBER_STACK];
static int g_state[MAX_WG_N];
// Switches use _setjmp, as swapcontext makes a syscall each.
static jmp_buf g_sched_jb;
static jmp_buf g_jb[MAX_WG_N];
static int g_fresh[MAX_WG_N];
static int g_made[MAX_WG_N];
static uint g_wg_n = 128u;
static uint g_sg_n = 16u;
static uint g_cur_tid;
static uint g_gid0, g_gid1;
// One ring slot per sub-group exchange, own counter.
#define SG_RING 4
static uint g_sg_u32[16][SG_RING][32];
static float g_sg_f32[16][SG_RING][32];
static uint g_exch[MAX_WG_N];
static void (*g_cur_fn)(void);

static void fiber_trampoline(void) {
    g_cur_fn();
    g_state[g_cur_tid] = F_DONE;
    _longjmp(g_sched_jb, 1);
}

// Runs fiber `i` until it yields or finishes.
static void fiber_enter(uint i) {
    g_cur_tid = i;
    if (_setjmp(g_sched_jb)) return;
    if (g_fresh[i]) {
        g_fresh[i] = 0;
        setcontext(&g_ctx[i]);
    }
    _longjmp(g_jb[i], 1);
}

static void fiber_yield(void) {
    if (!_setjmp(g_jb[g_cur_tid])) _longjmp(g_sched_jb, 1);
}

static void run_wg_ex(void (*fn)(void), uint wg_n, uint sg_n, uint gx, uint gy) {
    g_cur_fn = fn;
    g_wg_n = wg_n;
    g_sg_n = sg_n;
    g_gid0 = gx;
    g_gid1 = gy;
    for (uint i = 0u; i < wg_n; i++) {
        g_state[i] = F_RUN;
        g_exch[i] = 0u;
        if (!g_made[i]) {
            getcontext(&g_ctx[i]);
            g_made[i] = 1;
        }
        g_ctx[i].uc_stack.ss_sp = g_stack[i];
        g_ctx[i].uc_stack.ss_size = FIBER_STACK;
        g_ctx[i].uc_link = NULL;
        g_ctx[i].uc_stack.ss_flags = 0;
        makecontext(&g_ctx[i], fiber_trampoline, 0);
        g_fresh[i] = 1;
    }
    uint epoch = 0u;
    for (;;) {
        int any_run = 0;
        uint done_cnt = 0u;
        uint n_sg = wg_n / sg_n;
        // Drain one sub-group at a time, alternating the order.
        for (uint k = 0u; k < n_sg; k++) {
            uint sg = (epoch & 1u) ? (n_sg - 1u - k) : k;
            int sg_prog;
            do {
                sg_prog = 0;
                for (uint l = 0u; l < sg_n; l++) {
                    uint i = sg * sg_n + l;
                    if (g_state[i] == F_RUN) {
                        any_run = 1;
                        sg_prog = 1;
                        fiber_enter(i);
                    }
                }
            } while (sg_prog);
        }
        epoch++;
        for (uint i = 0u; i < g_wg_n; i++) {
            if (g_state[i] == F_DONE) done_cnt++;
        }
        if (done_cnt == g_wg_n) break;
        if (!any_run) {
            fprintf(stderr, "barrier deadlock at wg=(%u,%u) done=%u/%u\n",
                    gx, gy, done_cnt, g_wg_n);
            exit(4);
        }
    }
}

static inline void barrier(int flags) {
    (void)flags;
    g_state[g_cur_tid] = F_WG_BAR;
    int all = 1;
    for (uint i = 0u; i < g_wg_n; i++) {
        if (g_state[i] != F_WG_BAR) { all = 0; break; }
    }
    if (all) {
        for (uint i = 0u; i < g_wg_n; i++) g_state[i] = F_RUN;
    }
    fiber_yield();
}

static inline uint get_local_id(uint d) { return d == 0u ? g_cur_tid : 0u; }
static inline uint get_group_id(uint d) {
    return d == 0u ? g_gid0 : (d == 1u ? g_gid1 : 0u);
}
static inline uint get_sub_group_id(void) { return g_cur_tid / g_sg_n; }
static inline uint get_sub_group_local_id(void) { return g_cur_tid % g_sg_n; }

static inline void sg_sync(void) {
    uint sg = get_sub_group_id();
    uint base = sg * g_sg_n;
    g_state[g_cur_tid] = F_SG_BAR;
    int all = 1;
    for (uint i = 0u; i < g_sg_n; i++) {
        if (g_state[base + i] != F_SG_BAR) { all = 0; break; }
    }
    if (all) {
        for (uint i = 0u; i < g_sg_n; i++) g_state[base + i] = F_RUN;
    }
    fiber_yield();
}

static inline uint intel_sub_group_block_read(const uint *p) {
    return p[get_sub_group_local_id()];
}
static inline uint sg_shfl_u32(uint v, uint src) {
    uint sg = get_sub_group_id(), lane = get_sub_group_local_id();
    uint sl = g_exch[g_cur_tid]++ % SG_RING;
    g_sg_u32[sg][sl][lane] = v;
    sg_sync();
    return g_sg_u32[sg][sl][src % g_sg_n];
}
static inline float sg_shfl_f32(float v, uint src) {
    uint sg = get_sub_group_id(), lane = get_sub_group_local_id();
    uint sl = g_exch[g_cur_tid]++ % SG_RING;
    g_sg_f32[sg][sl][lane] = v;
    sg_sync();
    return g_sg_f32[sg][sl][src % g_sg_n];
}
static inline float intel_sub_group_shuffle_xor(float v, uint mask) {
    uint sg = get_sub_group_id(), lane = get_sub_group_local_id();
    uint sl = g_exch[g_cur_tid]++ % SG_RING;
    g_sg_f32[sg][sl][lane] = v;
    sg_sync();
    return g_sg_f32[sg][sl][lane ^ mask];
}
static inline float sub_group_broadcast(float v, uint src) { return sg_shfl_f32(v, src); }
#define sub_group_shuffle(V, SRC) _Generic((V), float: sg_shfl_f32, default: sg_shfl_u32)((V), (SRC))
#define intel_sub_group_shuffle(V, SRC) sub_group_shuffle((V), (SRC))
#define sub_group_shuffle_xor intel_sub_group_shuffle_xor
"#;

const PRE_FRAG_SLOTS: usize = 4096;
/// One A fragment holds this many `u32` words.
const PRE_FRAG: usize = 4096;
/// Threads one prefill group schedules.
const PRE_THREADS: usize = 256;
/// K subtiles packed into one fragment.
const KS_STEPS: usize = 8;
/// Rows per fragment.
const FRAG_ROWS: usize = 64;
/// Ushorts staged per row.
const ROW_USHORTS: usize = 128;

/// A hand-built B70 platform with the given memory.
pub fn b70(memory: u64) -> Platform {
    let mut limits = Limits::assumed();
    limits.lanes = 32;
    limits.group_bytes = 128 << 10;
    Platform {
        backend: "intel".into(),
        arch: "0xe223".into(),
        name: "Intel(R) Arc(TM) Pro B70 Graphics".into(),
        driver: String::new(),
        limits,
        units: 32,
        bandwidth: 608e9,
        integrated: false,
        memory,
        row: None,
    }
}

/// The B70 preset platform.
pub fn b70_preset() -> Platform {
    Platform::preset("intel", "0xe223").expect("B70 preset")
}

/// The B70 preset under another chip id.
pub(crate) fn other_intel() -> Platform {
    let mut plat = b70_preset();
    plat.arch = "0xe20b".into();
    plat
}

/// The Intel OpenCL text of a fixed kernel source.
pub fn intel_src(src: &tessera_lower::Source) -> &'static str {
    match src {
        tessera_lower::Source::Fixed { text, .. } => text[tessera_lower::Backend::Intel],
        tessera_lower::Source::Made(_) => panic!("expected fixed OpenCL source"),
    }
}

/// Coverage of one pack formula in a 4,096-word fragment.
#[derive(Debug, Default, PartialEq, Eq)]
struct Census {
    covered: usize,
    collisions: usize,
    oob: usize,
}

/// Words one thread writes per `ks`: the shipped pack.
fn quad_words(sg: usize, lane: usize, ks: usize) -> [usize; 2] {
    let row = sg * 4 + (lane >> 2);
    let quad = (lane & 3) << 1;
    let woff = (ks * 64 + row) * 8 + quad;
    [woff, woff + 1]
}

/// Words the old `sg & 7u` split writes.
fn old_words(sg: usize, lane: usize, ks: usize) -> [usize; 4] {
    let g = sg & 7;
    let h = sg >> 3;
    let row = g * 8 + (lane >> 1);
    let kk = ks * 16 + h * 8 + (lane & 1) * 8;
    let at = (ks * 64 + row) * 8 + (kk >> 1);
    [at, at + 1, at + 2, at + 3]
}

/// Counts one formula's words: covered, collisions, out of range.
fn pack_census<F, I>(words: F) -> Census
where
    F: Fn(usize, usize, usize) -> I,
    I: IntoIterator<Item = usize>,
{
    let mut hits = vec![0u8; PRE_FRAG_SLOTS];
    let mut census = Census::default();
    for sg in 0..16 {
        for lane in 0..16 {
            for ks in 0..8 {
                for w in words(sg, lane, ks) {
                    match hits.get_mut(w) {
                        Some(slot) => *slot += 1,
                        None => census.oob += 1,
                    }
                }
            }
        }
    }
    census.collisions = hits.iter().filter(|&&c| c > 1).count();
    census.covered = hits.iter().filter(|&&c| c > 0).count();
    census
}

/// Checks the rot-out quad pack tiles the fragment exactly once.
pub fn prefill_rot_pack() {
    for want in [
        "#define PREP_ROWS 64u",
        "#define PRE_FRAG 4096u",
        "uint row = sg * 4u + (lane >> 2u);",
        "uint quad = (lane & 3u) << 1u;",
        "ulong woff = ((ulong)ks * 64u + row_base + row) * 8u + quad;",
        "ulong off = ((ulong)ks * 64u + row) * 8u + ((lane & 3u) << 1u);",
        "(lane & 3u) * 4u",
        "dstp[woff] = (uint)sp[0] | ((uint)sp[1] << 16u);",
        "dstp[woff + 1u] = (uint)sp[2] | ((uint)sp[3] << 16u);",
    ] {
        assert!(PRE.contains(want), "prefill.kernel lost `{want}`");
    }
    // The aliasing `sg & 7u` row split is gone.
    assert!(!PRE.contains("uint g = sg & 7u"));
    assert!(!PRE.contains("sg >> 3"));
    // Every quad lands once, inside the fragment.
    let shipped = pack_census(quad_words);
    assert_eq!(
        shipped,
        Census {
            covered: PRE_FRAG_SLOTS,
            collisions: 0,
            oob: 0,
        },
        "the quad pack must tile the fragment exactly once"
    );
    // The old split aliases and overruns.
    let old = pack_census(old_words);
    assert!(
        old.collisions > 0 && old.oob > 0,
        "the old split must alias: {old:?}"
    );
    // Local reads stay inside the 64-row, 128-channel staging tile.
    let mut top = 0usize;
    for sg in 0..16 {
        for lane in 0..16 {
            let row = sg * 4 + (lane >> 2);
            for ks in 0..8 {
                top = top.max(row * 128 + ks * 16 + (lane & 3) * 4 + 3);
            }
        }
    }
    assert_eq!(top, 8191, "the pack must read the whole staging tile");
}

/// Decoder E4M3 narrowing on f16 bits.
fn te4m3(h: u32) -> u32 {
    let sgn = (h & 0x8000) << 16;
    let ae = (h >> 10) & 31;
    let am = h & 1023;
    if ae == 31 {
        return if am != 0 {
            0x7FC0_0000
        } else {
            sgn | 0x43E0_0000
        };
    }
    if ae == 0 {
        return sgn;
    }
    let mut ee = ae as i32 - 15;
    if ae < 9 {
        let m = 1024 + am;
        let sh = 16 - ae;
        let mut n = m >> sh;
        let rem = m & ((1u32 << sh) - 1);
        let hmid = 1u32 << (sh - 1);
        if rem > hmid || (rem == hmid && (n & 1) != 0) {
            n += 1;
        }
        if n == 8 {
            return sgn | 0x3C80_0000;
        }
        return ((n as f32) * 0.001953125f32).to_bits() | sgn;
    }
    let mut mant = am >> 7;
    let rem = am & 0x7F;
    if rem > 0x40 || (rem == 0x40 && (mant & 1) != 0) {
        mant += 1;
        if mant == 8 {
            mant = 0;
            ee += 1;
        }
    }
    if ee > 8 || (ee == 8 && mant > 6) {
        return sgn | 0x43E0_0000;
    }
    sgn | (((ee + 127) as u32) << 23) | (mant << 20)
}

/// `pre_te4m3_fast_f16`, transcribed.
fn pre_fast(h: u32) -> u32 {
    let sgn = (h & 0x8000) << 16;
    let ae = (h >> 10) & 31;
    let am = h & 1023;
    let mant = (h >> 7) & 7;
    let m2 = mant + (((h & 127) + 63 + (mant & 1)) >> 7);
    let ee = ae as i32 - 15 + (m2 >> 3) as i32;
    let mut nb = sgn | (((ee + 127) as u32) << 23) | ((m2 & 7) << 20);
    if ee > 8 || (ee == 8 && (m2 & 7) > 6) {
        nb = sgn | 0x43E0_0000;
    }
    // The subnormal leg only exists below the smallest normal exponent.
    let mut sb = sgn;
    if ae > 0 && ae < 9 {
        let m = 1024 + am;
        let sh = 16 - ae;
        let mut q = m >> sh;
        let rem = m & ((1u32 << sh) - 1);
        let hmid = 1u32 << (sh - 1);
        if rem > hmid || (rem == hmid && (q & 1) != 0) {
            q += 1;
        }
        sb = if q == 8 {
            sgn | 0x3C80_0000
        } else {
            ((q as f32) * 0.001953125f32).to_bits() | sgn
        };
    }
    if ae == 0 {
        sgn
    } else if ae >= 9 {
        nb
    } else {
        sb
    }
}

/// Checks the fast narrow guards its subnormal shifts.
pub fn prefill_te4m3_guarded() {
    let body = span(
        PRE,
        "static inline float pre_te4m3_fast_f16(",
        "static inline float pre_narrow(",
    );
    let at = body.find("if (ae < 9u) {").expect("a subnormal guard");
    assert!(
        !body[..at].contains("1u <<"),
        "a shift runs before the guard"
    );
    assert!(body[at..].contains("uint sh = 16u - ae;"));
    // ae 1..8 leaves the shift amount in 7..=14.
    for ae in 1u32..9 {
        assert!((7..=14).contains(&(16 - ae - 1)), "ae={ae}");
    }
    assert!(COMMON.contains("if (ae < 9u) {"));
    assert!(!PRE.contains("(ae >= 9u) ? nb : sb"));
}

/// Checks the fast narrow matches the decoder on halves.
pub fn prefill_te4m3_parity() {
    let mut seen = 0usize;
    for h in 0u32..=0xFFFF {
        // Inf/NaN saturate in the decoder, not a codebook value.
        if (h >> 10) & 31 == 31 {
            continue;
        }
        seen += 1;
        assert_eq!(pre_fast(h), te4m3(h), "h=0x{h:04X}");
    }
    assert_eq!(seen, 63488, "every finite half must be covered");
}

/// Compiles one prefill variant through `ocloc`.
fn ocloc_prefill(k2: u32, book: u32, mix: u32) -> Option<(PathBuf, PathBuf)> {
    let dir = Path::new("/tmp").join(format!(
        "tessera-pre-{k2}-{book}-{mix}-{}",
        std::process::id()
    ));
    std::fs::create_dir_all(&dir).ok()?;
    let file = dir.join("kernel.cl");
    let src =
        format!("#define TRELLIS_K2 {k2}\n#define TRELLIS_BOOK {book}\n#define PRE_MIX {mix}\n");
    std::fs::write(&file, format!("{src}{COMMON}{ROUTE}{PRE}")).ok()?;
    let out = dir.join("out");
    let _ = std::fs::remove_dir_all(&out);
    std::fs::create_dir_all(&out).ok()?;
    let run = Command::new("ocloc")
        .args(["compile", "-file"])
        .arg(&file)
        .args(["-device", "0xe223", "-out_dir"])
        .arg(&out)
        .args(["-options", "-cl-std=CL2.0"])
        .output();
    let Ok(run) = run else {
        return None;
    };
    let log = format!(
        "{}{}",
        String::from_utf8_lossy(&run.stdout),
        String::from_utf8_lossy(&run.stderr)
    );
    assert!(
        log.contains("Build succeeded"),
        "k2={k2} book={book} mix={mix}:\n{log}"
    );
    for line in log.lines() {
        assert!(
            !line.contains("warning:") && !line.contains("error:"),
            "k2={k2} book={book} mix={mix}: ocloc diagnostic:\n{log}"
        );
    }
    let bin = std::fs::read_dir(&out)
        .ok()?
        .flatten()
        .map(|e| e.path())
        .find(|p| p.extension().is_some_and(|x| x == "bin"))?;
    Some((bin, dir))
}

/// Compiles one `(k2, book, pair, plain)` prefill module.
pub fn book_pair_source(k2: u32, book: u32, pair: bool, plain: bool) -> String {
    format!(
        "#define TRELLIS_K2 {k2}\n#define TRELLIS_BOOK {book}\n\
         #define PRE_PAIR {}\n#define PRE_PLAIN {}\n{COMMON}{ROUTE}{PRE}",
        usize::from(pair),
        usize::from(plain),
    )
}

/// One kernel's `(slm_size, grf_count)` from `.ze_info`.
fn ze_kernel(text: &str, want: &str) -> Option<(u32, u32)> {
    let at = text.find(&format!("name:            {want}"))?;
    let rest = &text[at..];
    let slm = ze_field(rest, "slm_size")?;
    let grf = ze_field(rest, "grf_count")?;
    Some((slm, grf))
}

/// Compiles every half-width and book, checking for spills.
pub fn prefill_build_fits() {
    for k2 in [4u32, 6, 8] {
        for book in [0u32, 1, 2, 3, 4] {
            let Some((bin, dir)) = ocloc_prefill(k2, book, 1) else {
                return;
            };
            let read = Command::new("readelf")
                .args(["-p", ".ze_info"])
                .arg(&bin)
                .output()
                .expect("readelf");
            assert!(read.status.success(), "readelf failed on {}", bin.display());
            let text = String::from_utf8_lossy(&read.stdout);
            let (slm, grf) = ze_kernel(&text, "intel_ptr_pre")
                .unwrap_or_else(|| panic!("k2={k2} book={book}: no intel_ptr_pre record"));
            assert!(slm <= 32768, "k2={k2} book={book}: slm_size={slm}");
            assert!(grf <= 128, "k2={k2} book={book}: grf_count={grf}");
            let dump = dir.join("dump");
            let _ = std::fs::remove_dir_all(&dump);
            let dis = Command::new("ocloc")
                .args(["disasm", "-file"])
                .arg(&bin)
                .args(["-dump"])
                .arg(&dump)
                .output()
                .expect("ocloc disasm");
            assert!(dis.status.success(), "k2={k2} book={book}: disasm failed");
            let asm = std::fs::read_dir(&dump)
                .expect("dump dir")
                .flatten()
                .map(|e| e.path())
                .find(|p| {
                    p.file_name()
                        .and_then(|n| n.to_str())
                        .is_some_and(|n| n.contains("ptr_pre.") && n.ends_with(".asm"))
                })
                .expect("prefill asm");
            let text = std::fs::read_to_string(&asm).expect("asm text");
            assert!(
                !text.to_lowercase().contains("scratch"),
                "k2={k2} book={book}: prefill spills"
            );
            assert!(
                !text.contains("call"),
                "k2={k2} book={book}: prefill calls a helper"
            );
            let _ = std::fs::remove_dir_all(&dir);
        }
    }
}

/// Compiles the mix-off prefill and checks the record.
pub fn prefill_plain_mix_off() {
    let Some((bin, dir)) = ocloc_prefill(6, 2, 0) else {
        return;
    };
    let read = Command::new("readelf")
        .args(["-p", ".ze_info"])
        .arg(&bin)
        .output()
        .expect("readelf");
    let text = String::from_utf8_lossy(&read.stdout);
    let (slm, grf) = ze_kernel(&text, "intel_ptr_pre").expect("record");
    assert!(slm <= 32768 && grf <= 128);
    let _ = std::fs::remove_dir_all(&dir);
}

/// Checks the single-slot prep and tile fit every half-width.
pub fn prefill_prep1_fits() {
    for (k2, book) in [(4u32, 0u32), (6, 2), (8, 0), (8, 2)] {
        let Some((bin, dir)) = ocloc_prefill(k2, book, 1) else {
            return;
        };
        let read = Command::new("readelf")
            .args(["-p", ".ze_info"])
            .arg(&bin)
            .output()
            .expect("readelf");
        assert!(read.status.success(), "readelf failed on {}", bin.display());
        let text = String::from_utf8_lossy(&read.stdout);
        for want in ["intel_ptr_prep1", "intel_ptr_pre"] {
            let at = text
                .find(&format!("name:            {want}"))
                .unwrap_or_else(|| panic!("k2={k2} book={book}: no {want} record"));
            let rest = &text[at..];
            let grf = ze_field(rest, "grf_count").expect("grf_count");
            let slm = ze_field(rest, "slm_size").expect("slm_size");
            assert!(grf <= 128, "k2={k2} book={book} {want}: grf_count={grf}");
            assert!(slm <= 65536, "k2={k2} book={book} {want}: slm_size={slm}");
            for field in ["spill_size", "spill_mem_size", "scratch_mem_size"] {
                assert_eq!(
                    ze_field(rest, field).unwrap_or(0),
                    0,
                    "k2={k2} book={book} {want}: {field}"
                );
            }
        }
        // Disassemble and check the register file never spills.
        let dump = dir.join("dump");
        let _ = std::fs::remove_dir_all(&dump);
        let dis = Command::new("ocloc")
            .args(["disasm", "-file"])
            .arg(&bin)
            .args(["-dump"])
            .arg(&dump)
            .output()
            .expect("ocloc disasm");
        assert!(dis.status.success(), "k2={k2} book={book}: disasm failed");
        let mut asm = String::new();
        for entry in std::fs::read_dir(&dump).expect("dump dir").flatten() {
            let path = entry.path();
            if path.extension().is_some_and(|e| e == "asm") {
                asm.push_str(&std::fs::read_to_string(&path).unwrap_or_default());
                asm.push('\n');
            }
        }
        assert!(!asm.is_empty(), "k2={k2} book={book}: no disassembly");
        assert!(
            !asm.to_lowercase().contains("scratch"),
            "k2={k2} book={book}: a kernel spills to scratch"
        );
        assert!(
            !asm.contains("call"),
            "k2={k2} book={book}: a kernel calls a helper"
        );
        let _ = std::fs::remove_dir_all(&dir);
    }
}

/// Checks a dense unturned plan preps past its row floor.
pub fn check_dense_unturned(names: &[&str], rows: u64, want: bool) {
    let prepped = names.contains(&"intel_dtr_prep") && names.contains(&"intel_ptr_pre");
    assert_eq!(prepped, want, "rows={rows}: {names:?}");
}

/// Names of every step of a plan, in order.
pub fn names_of(plan: &tessera_lower::Plan) -> Vec<&'static str> {
    plan.steps.iter().map(|s| s.kernel.name()).collect()
}

/// One scalar argument of a launch.
fn arg_u32(launch: &Launch, i: usize) -> u32 {
    match &launch.args[i] {
        Arg::Value(bytes) => u32::from_le_bytes(bytes.as_slice().try_into().expect("four bytes")),
        _ => panic!("arg {i} is not a scalar"),
    }
}

/// Checks a GLM prefill plan routes into DPAS tiles.
pub fn check_glm_prefill(plan: &tessera_lower::Plan, form: &str, post: u32) {
    let names = names_of(plan);
    let tag = format!("{form} post={post}");
    assert!(names.contains(&"intel_ptr_group"), "{tag}: {names:?}");
    assert!(names.contains(&"intel_ptr_prep1"), "{tag}: {names:?}");
    assert!(names.contains(&"intel_ptr_pre"), "{tag}: {names:?}");
    assert!(
        !names.iter().any(|n| n.starts_with("intel_trellis_picked")),
        "{tag}: picked survived: {names:?}"
    );
    assert!(
        !names.contains(&"intel_trellis_mix"),
        "{tag}: bucketed mix survived: {names:?}"
    );
    assert!(
        !names.contains(&"intel_ptr_prep"),
        "{tag}: two-slot prep survived: {names:?}"
    );
    assert!(
        !names.iter().any(|n| n.contains("cast")),
        "{tag}: a cast widened an operand: {names:?}"
    );
    let preps = names.iter().filter(|n| **n == "intel_ptr_prep1").count();
    let tiles = names.iter().filter(|n| **n == "intel_ptr_pre").count();
    assert_eq!(preps, tiles, "{tag}: prep/tile pairing: {names:?}");
    assert_eq!(tiles, 1, "{tag}: one DPAS tile per projection: {names:?}");

    // The route covers every slot: 512 tokens times top_k 8.
    let group = plan
        .steps
        .iter()
        .find(|s| s.kernel.name() == "intel_ptr_group")
        .expect("a route step");
    assert_eq!(group.kernel.sizes()[0], 512 * 8, "{tag}");

    // x, meta, su, out, rows, k, count, repeat, bm, turned.
    let prep = plan
        .steps
        .iter()
        .find(|s| s.kernel.name() == "intel_ptr_prep1")
        .expect("a prep step");
    let launch = &prep.launches()[0];
    assert_eq!(launch.args.len(), 11, "{tag}");
    assert_eq!(arg_u32(launch, 8), 64, "{tag}: bm");
    assert_eq!(arg_u32(launch, 10), 0, "{tag}: unturned prep");
    // Paired prefill stages two 64-row id windows.
    assert_eq!(prep.kernel.needs().group_bytes, 16896, "{tag}");
    assert!(
        intel_src(&prep.kernel.source()).contains("#define PRE_PAIR 1"),
        "{tag}"
    );

    // A mix book passes 0 and rides the widest half-width.
    let (bits, k2) = if form.starts_with("trellis_mix") {
        (0, 8)
    } else {
        (4, 4)
    };
    for tile in plan
        .steps
        .iter()
        .filter(|s| s.kernel.name() == "intel_ptr_pre")
    {
        assert_eq!(tile.kernel.needs().group_bytes, 32768, "{tag}");
        let tsrc = intel_src(&tile.kernel.source());
        assert!(tsrc.contains("#define PRE_PAIR 1"), "{tag}");
        assert!(tsrc.contains("#define PRE_PLAIN 1"), "{tag}");
        let launch = &tile.launches()[0];
        assert_eq!(launch.args.len(), 17, "{tag}");
        assert_eq!(arg_u32(launch, 12), bits, "{tag}: bits");
        assert_eq!(arg_u32(launch, 13), k2, "{tag}: k2");
        assert_eq!(arg_u32(launch, 14), 0, "{tag}: unturned tile");
        // No rotation, mix-out, tile or xslot epilogue, no k_top.
        let post_arg = arg_u32(launch, 15);
        assert_eq!(
            post_arg & (8 | 16 | 32 | 64 | 128),
            0,
            "{tag}: post={post_arg:#x}"
        );
        assert_eq!(post_arg >> 8, 0, "{tag}: post={post_arg:#x}");
    }
}

/// bf16 round-to-nearest-even of an f32, matching `tloadf`.
fn bf16_round(x: f32) -> f32 {
    let b = x.to_bits();
    let rne = b.wrapping_add(0x7FFF + ((b >> 16) & 1)) >> 16;
    f32::from_bits(rne << 16)
}

/// Checks the unturned post-1 epilogue numerically.
pub fn unturned_scale_parity() {
    let (k, n) = (256usize, 512usize);
    let a: Vec<f32> = (0..k)
        .map(|i| ((i * 37 % 211) as f32 - 105.0) / 64.0)
        .collect();
    let other: Vec<f32> = (0..n)
        .map(|c| ((c * 29 % 97) as f32 - 48.0) / 32.0)
        .collect();
    // bf16 keeps eight mantissa bits and no low half-word.
    for x in &other {
        assert_eq!(bf16_round(*x).to_bits() & 0xFFFF, 0, "{x}");
    }
    for (c, &other_c) in other.iter().enumerate() {
        let b: Vec<f32> = (0..k)
            .map(|i| (((i + c) * 13 % 127) as f32 - 63.0) / 32.0)
            .collect();
        // The DPAS tile: bf16 operands, f32 accumulation.
        let acc: f32 = (0..k).map(|i| bf16_round(a[i]) * bf16_round(b[i])).sum();
        let exact: f64 = (0..k).map(|i| f64::from(a[i]) * f64::from(b[i])).sum();
        let mass: f64 = (0..k).map(|i| f64::from(a[i] * b[i]).abs()).sum();
        // Operand rounding bounds the tile error against the exact sum.
        assert!(
            (f64::from(acc) - exact).abs() <= mass / 128.0 + 1e-6,
            "col={c}: acc={acc} exact={exact} mass={mass}"
        );
        // The epilogue scales each column at its stored width.
        let out = acc * other_c;
        let out_bf = acc * bf16_round(other_c);
        assert!(
            (out_bf - out).abs() <= out.abs() / 128.0 + 1e-6,
            "col={c}: bf16 {out_bf} against f32 {out}"
        );
        // The scale is a broadcast: same column, same factor.
        assert_eq!(out, acc * other[c]);
    }
}

/// Kernel text between two anchors, first included.
fn span<'a>(src: &'a str, from: &str, to: &str) -> &'a str {
    let a = src
        .find(from)
        .unwrap_or_else(|| panic!("missing anchor {from}"));
    let rest = &src[a..];
    let b = rest
        .find(to)
        .unwrap_or_else(|| panic!("missing anchor {to}"));
    &rest[..b]
}

/// Fragment row one thread packs, matching `prep_pack`.
fn frag_row(sg: usize, lane: usize) -> usize {
    sg * 4 + (lane >> 2)
}

/// First staged ushort one thread reads for a K subtile.
fn frag_col(ks: usize, lane: usize) -> usize {
    ks * 16 + (lane & 3) * 4
}

/// First fragment word one thread writes for a K subtile.
fn frag_word(ks: usize, row: usize, lane: usize) -> usize {
    (ks * FRAG_ROWS + row) * 8 + ((lane & 3) << 1)
}

/// Checks the prep and rot-out pack formulas still agree.
pub fn prefill_rot_pack_matches() {
    let prep = span(
        PRE,
        "static inline void prep_pack",
        "static inline void prep_body",
    );
    let rot = span(PRE, "pre_rot_repack(", "// Run one tile");
    let row = "uint row = sg * 4u + (lane >> 2u);";
    assert!(prep.contains(row) && rot.contains(row), "row drifted");
    let col = "ks * 16u + (lane & 3u) * 4u";
    assert!(prep.contains(col) && rot.contains(col), "column drifted");
    assert!(
        prep.contains("((ulong)ks * 64u + row) * 8u")
            && rot.contains("((ulong)ks * 64u + row_base + row) * 8u"),
        "word drifted"
    );
    assert!(
        prep.contains("((lane & 3u) << 1u)") && rot.contains("uint quad = (lane & 3u) << 1u;"),
        "quad drifted"
    );

    let mut words = vec![0u16; PRE_FRAG];
    let mut ushorts = vec![0u16; FRAG_ROWS * ROW_USHORTS];
    for tid in 0..PRE_THREADS {
        let sg = tid / 16;
        let lane = tid % 16;
        let row = frag_row(sg, lane);
        assert!(row < FRAG_ROWS, "thread {tid} row {row} out of range");
        for ks in 0..KS_STEPS {
            let col = frag_col(ks, lane);
            let word = frag_word(ks, row, lane);
            for i in 0..4 {
                ushorts[row * ROW_USHORTS + col + i] += 1;
            }
            for i in 0..2 {
                assert!(word + i < PRE_FRAG, "thread {tid} word out of range");
                words[word + i] += 1;
            }
        }
    }
    assert!(words.iter().all(|&c| c == 1), "fragment word collision");
    assert!(ushorts.iter().all(|&c| c == 1), "staged ushort collision");
}

/// Checks a dense prefill step writes bf16 with no casts.
pub fn check_bf16_emit(plan: &tessera_lower::Plan, idx: usize, form: &str) {
    assert_eq!(plan.steps[idx].write.form.name(), "bf16", "{form}");
    let casts = plan
        .steps
        .iter()
        .filter(|s| s.kernel.name().contains("cast"))
        .count();
    assert_eq!(casts, 0, "{form}: unexpected cast");
}

/// Checks that a barrier fences the weight-init publish.
pub fn check_wt_barrier(src: &str, form: &str) {
    let init = src.find("blk_store_k2(nw, tid, ek, wt);").expect("wt init");
    let body = src[init..].find("for (uint c0 = 0u;").expect("c0 loop");
    assert!(
        src[init..init + body].contains("barrier(CLK_LOCAL_MEM_FENCE);"),
        "{form}: missing wt init barrier"
    );
}

/// Rule, entry, grid and module text of every step.
pub(crate) fn shipped(plan: &tessera_lower::Plan) -> Vec<(String, String, String, String)> {
    plan.steps
        .iter()
        .map(|s| {
            let grid = s
                .launches()
                .iter()
                .map(|l| format!("{:?}", l.shape))
                .collect::<Vec<_>>()
                .join("+");
            let text = match s.kernel.source() {
                tessera_lower::Source::Fixed { text, .. } => {
                    text[tessera_lower::Backend::Intel].to_string()
                }
                tessera_lower::Source::Made(body) => format!("{body:?}"),
            };
            (s.rule.to_string(), s.kernel.name().to_string(), grid, text)
        })
        .collect()
}

/// The steps this rule shipped into a plan.
pub(crate) fn walked(plan: &tessera_lower::Plan) -> Vec<String> {
    plan.steps
        .iter()
        .filter(|s| {
            s.rule == crate::PICKED_ENTRY || s.kernel.name().starts_with(crate::PICKED_ENTRY)
        })
        .map(|s| format!("{}:{}", s.rule, s.kernel.name()))
        .collect()
}

/// Refuses any step of the picked rule.
pub(crate) fn no_walk(plan: &tessera_lower::Plan, tag: &str) {
    let taken = walked(plan);
    assert!(taken.is_empty(), "{tag}: the picked walk shipped {taken:?}");
}
