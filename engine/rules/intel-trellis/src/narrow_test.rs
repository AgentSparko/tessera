use crate::testutil::{b70_preset, other_intel, picked_plan};
use crate::{COMMON, PICKED_ENTRY};
use std::process::Command;
use tessera_lower::{Backend, Plan, Source};
use tessera_testkit::graphs::picked_ffn;

/// Host names for the kernel's half arithmetic.
const HOST: &str = r#"#include <stdio.h>
#include <string.h>
typedef unsigned uint;
typedef unsigned short ushort;
typedef _Float16 half;
typedef float float2 __attribute__((ext_vector_type(2)));
static inline half as_half(ushort u) { half h; memcpy(&h, &u, 2); return h; }
static inline ushort as_ushort(half h) { ushort u; memcpy(&u, &h, 2); return u; }
static inline uint as_uint(float f) { uint u; memcpy(&u, &f, 4); return u; }
static inline float2 pair2(float a, float b) { return (float2){a, b}; }
static inline half h_abs(half x) { return as_half(as_ushort(x) & 0x7FFFu); }
static inline half h_sign(half m, half s) {
    return as_half((as_ushort(m) & 0x7FFFu) | (as_ushort(s) & 0x8000u));
}
static inline half h_fma(half a, half b, half c) {
    return (half)((double)a * (double)b + (double)c);
}
static inline ushort h_max(ushort a, ushort b) { return a > b ? a : b; }
#define fabs h_abs
#define copysign h_sign
#define fma h_fma
#define max h_max
"#;

/// Sweeps every f16 below 128, then every state.
const SWEEP: &str = r#"
int main(void) {
    uint seen = 0u, bad = 0u, hash = 2166136261u;
    for (uint h = 0u; h < 65536u; h++) {
        if ((h & 0x7FFFu) >= 0x5800u) continue;
        float two = te4m3_fast_f16(h), one = te4m3_short(as_half((ushort)h));
        seen++;
        bad += as_uint(two) != as_uint(one);
    }
    for (uint st = 0u; st < (1u << 20u); st++) {
        float v0 = 0.0f, v1 = 0.0f;
        TRELLIS_TWO_PMCGX(v0, v1, st, st);
        hash = (hash ^ as_uint(v0)) * 16777619u;
        hash = (hash ^ as_uint(v1)) * 16777619u;
    }
    printf("%u %u %08x\n", seen, bad, hash);
    return 0;
}
"#;

/// One line of the shared kernel text.
fn line_of(key: &str) -> &'static str {
    COMMON
        .lines()
        .find(|l| l.starts_with(key))
        .unwrap_or_else(|| panic!("no line {key}"))
}

/// The shared kernel text between two markers.
fn span(from: &str, to: &str) -> &'static str {
    let a = COMMON.find(from).unwrap_or_else(|| panic!("no {from}"));
    let b = COMMON[a..].find(to).unwrap_or_else(|| panic!("no {to}")) + a;
    &COMMON[a..b]
}

/// The sweep program for one narrow switch.
fn program(narrow: u32) -> String {
    let consts = [
        line_of("#define TRELLIS_MCG "),
        line_of("#define TRELLIS_PMCG2 "),
        line_of("#define TRELLIS_HADD("),
    ]
    .join("\n");
    let narrows = span("// e4m3 narrow of one f16 pattern", "// MCG weights of two");
    let pair = span(
        "// `TRELLIS_NARROW_SHORT == 1`",
        "// mul1's narrowed weight",
    );
    format!("#define TRELLIS_NARROW_SHORT {narrow}u\n{HOST}\n{consts}\n{narrows}\n{pair}\n{SWEEP}")
        .replace("(float2)(", "pair2(")
}

/// Builds and runs one sweep, `None` without clang.
fn sweep(narrow: u32) -> Option<String> {
    let dir = tessera_testkit::scratch(&format!("narrow{narrow}-{}", std::process::id()));
    std::fs::create_dir_all(&dir).expect("scratch dir");
    let (src, bin) = (dir.join("sweep.c"), dir.join("sweep"));
    std::fs::write(&src, program(narrow)).expect("write the sweep");
    let mut cc = Command::new("clang");
    cc.args(["-O2", "-ffp-contract=off"]);
    // AArch64 rounds each half op already and rejects this flag.
    if cfg!(target_arch = "x86_64") {
        cc.arg("-fexcess-precision=16");
    }
    let built = cc.arg("-o").args([&bin, &src]).output();
    let Ok(built) = built else {
        eprintln!("clang unavailable, skipping the narrow sweep");
        return None;
    };
    assert!(
        built.status.success(),
        "narrow {narrow}: {}",
        String::from_utf8_lossy(&built.stderr)
    );
    let out = Command::new(&bin).output().expect("run the sweep");
    assert!(out.status.success(), "narrow {narrow}: the sweep failed");
    let _ = std::fs::remove_dir_all(&dir);
    Some(String::from_utf8_lossy(&out.stdout).trim().to_owned())
}

/// Both narrows agree on every input and state.
#[test]
fn narrow_short_bit_identical() {
    let (Some(two), Some(one)) = (sweep(0), sweep(1)) else {
        return;
    };
    let head: Vec<&str> = one.split(' ').collect();
    assert_eq!(head[..2], ["45056", "0"], "f16 sweep: {one}");
    assert_eq!(two, one, "the state sweeps differ");
}

/// The narrow switch every picked step compiles with.
fn switches(plan: &Plan) -> Vec<bool> {
    let picked = plan
        .steps
        .iter()
        .filter(|s| s.kernel.name().starts_with(PICKED_ENTRY));
    picked
        .map(|s| {
            let Source::Fixed { text, .. } = s.kernel.source() else {
                panic!("a picked step is a fixed source");
            };
            text[Backend::Intel].contains("#define TRELLIS_NARROW_SHORT 1u")
        })
        .collect()
}

/// Only the `0xe223` entry ships the single-path narrow.
#[test]
fn narrow_chip_default() {
    let g = picked_ffn(1, [10, 10, 2560, 640], true, false);
    let chip = switches(&picked_plan(&g, &b70_preset(), None));
    assert!(!chip.is_empty() && chip.iter().all(|&on| on), "{chip:?}");
    let knob = "intel_trellis_picked:narrow=0";
    let off = switches(&picked_plan(&g, &b70_preset(), Some(knob)));
    assert!(!off.is_empty() && off.iter().all(|&on| !on), "{off:?}");
    let on = "intel_trellis_picked:on=1";
    let other = switches(&picked_plan(&g, &other_intel(), Some(on)));
    assert!(
        !other.is_empty() && other.iter().all(|&on| !on),
        "{other:?}"
    );
}
