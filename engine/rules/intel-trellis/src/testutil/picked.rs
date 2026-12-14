//! Picked decode checks: source gates, plan shapes and bit parity.

use std::path::PathBuf;
use std::process::Command;

use tessera_graph::DimName::Rows;
use tessera_graph::Graph;
use tessera_lower::form::{F32_FORM, Pins, named};
use tessera_lower::{Device, Plan, Platform, Shape, lower};
use tessera_mem::trellis::{Codebook, MCG, PMCG2};

use super::{b70_preset, no_walk, other_intel, shipped, walked};
use crate::picked::PICKED_KILL;
use crate::{PICKED, PICKED_ENTRY};

/// The picked graph lowered on one platform.
pub fn picked_plan(g: &Graph, plat: &Platform, spec: Option<&str>) -> Plan {
    let form = named("trellis_k4_pmcgx").expect("a trellis form");
    let pins = Pins::all(form).activations(F32_FORM).outputs(F32_FORM);
    let mut dev = Device::default().on(plat.clone()).pinned(pins);
    if let Some(spec) = spec {
        dev.knobs
            .parse(spec)
            .unwrap_or_else(|e| panic!("knob {spec}: {e}"));
    }
    lower(g, 0, &[(Rows, 1)], &dev).expect("a plan")
}

/// Another chip keeps the knob-off plan.
pub fn check_knob_off(g: &Graph) {
    let off = picked_plan(g, &other_intel(), None);
    no_walk(&off, "chip 0xe20b");
    let base = picked_plan(g, &b70_preset(), Some("intel_trellis_picked:on=0"));
    no_walk(&base, "knob 0");
    assert_eq!(shipped(&off), shipped(&base), "knob off changed the plan");
}

/// The `0xe223` entry turns the rule on.
pub fn check_chip_default(g: &Graph) {
    let on = picked_plan(g, &b70_preset(), None);
    let taken = walked(&on);
    assert_eq!(taken.len(), 4, "the chip entry ships the walk: {taken:?}");
    no_walk(
        &picked_plan(g, &b70_preset(), Some("intel_trellis_picked:on=0")),
        "knob 0",
    );
}

/// The kill switch must give back the knob-off plan.
pub fn check_kill_switch() {
    let out = Command::new(std::env::current_exe().expect("current_exe"))
        .args(["--exact", "picked_kill_probe", "--nocapture"])
        .env(PICKED_KILL, "1")
        .output()
        .expect("spawn the kill-switch probe");
    assert!(
        out.status.success(),
        "kill-switch probe failed:\n{}{}",
        String::from_utf8_lossy(&out.stdout),
        String::from_utf8_lossy(&out.stderr)
    );
}

/// The lowered plan must follow the kill switch.
#[allow(
    clippy::disallowed_methods,
    reason = "reads the picked kill switch this probe guards"
)]
pub fn check_kill_probe(g: &Graph) {
    let killed = std::env::var_os(PICKED_KILL).as_deref() == Some(std::ffi::OsStr::new("1"));
    let plan = picked_plan(g, &b70_preset(), None);
    if !killed {
        assert_eq!(walked(&plan).len(), 4, "the chip entry must ship the walk");
        return;
    }
    no_walk(&plan, "kill switch");
    let off = picked_plan(g, &b70_preset(), Some("intel_trellis_picked:on=0"));
    assert_eq!(
        shipped(&plan),
        shipped(&off),
        "the kill switch changed the plan"
    );
}

const INV_SQRT128: f32 = 0.088_388_346;

/// Picked source for one codebook, window and stripe count.
fn picked_source(k2: u32, book: u32, stripes: usize) -> String {
    let split = format!("{PICKED_ENTRY}_s{stripes}");
    let red = format!("{split}_red");
    format!(
        "#define TRELLIS_K2 {k2}u\n#define TRELLIS_BOOK {book}u\n\
         #define TRELLIS_PICKED_STRIPES {stripes}u\n#define TRELLIS_PICKED_READ 1u\n\
         #define INTEL_TRELLIS_PICKED_ENTRY {PICKED_ENTRY}\n\
         #define INTEL_TRELLIS_PICKED_SPLIT {split}\n\
         #define INTEL_TRELLIS_PICKED_RED {red}\n{PICKED}"
    )
}

/// Every codebook, window and stripe count fits the register budget.
pub fn picked_variant_fits() {
    let root = PathBuf::from("/tmp").join(format!("tessera-picked75-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&root);
    std::fs::create_dir_all(&root).expect("temp dir");
    for k2 in [4u32, 6, 8] {
        for book in [0u32, 2, 4] {
            for stripes in [1usize, 4] {
                let text = picked_source(k2, book, stripes);
                assert!(
                    text.contains("intel_sub_group_block_read"),
                    "k2={k2}: whole-tile block reads"
                );
                assert!(
                    !text.contains("local float sa"),
                    "k2={k2}: no staging array"
                );
                // The tail word belongs to the 24-word tile only.
                assert!(
                    text.contains(
                        "uint w1 = (TRELLIS_K2 == 6u && lane < 8u) ? tw[16u + lane] : 0u;"
                    ),
                    "k2={k2}: tail word for the 24-word tile"
                );
                let dir = root.join(format!("k{k2}b{book}s{stripes}"));
                std::fs::create_dir_all(&dir).expect("case dir");
                let file = dir.join("kernel.cl");
                std::fs::write(&file, &text).expect("write kernel");
                let out = dir.join("out");
                let build = Command::new("ocloc")
                    .args(["compile", "-file"])
                    .arg(&file)
                    .args(["-device", "0xe223", "-options", "-cl-std=CL2.0", "-out_dir"])
                    .arg(&out)
                    .output();
                let Ok(build) = build else {
                    eprintln!("ocloc unavailable, skipping k2={k2} b{book} s{stripes}");
                    let _ = std::fs::remove_dir_all(&root);
                    return;
                };
                let log = format!(
                    "{}{}",
                    String::from_utf8_lossy(&build.stdout),
                    String::from_utf8_lossy(&build.stderr)
                );
                assert!(log.contains("Build succeeded"), "k2={k2} b{book}: {log}");
                let bin = std::fs::read_dir(&out)
                    .expect("out dir")
                    .flatten()
                    .map(|e| e.path())
                    .find(|p| p.extension().is_some_and(|x| x == "bin"))
                    .unwrap_or_else(|| panic!("k2={k2} b{book}: no image"));
                let info = sh(
                    Command::new("readelf").args(["-p", ".ze_info"]).arg(&bin),
                    &format!("k2={k2} b{book} s{stripes}"),
                );
                let split = format!("{PICKED_ENTRY}_s{stripes}");
                let red = format!("{split}_red");
                let entries: Vec<(&str, u32)> = if stripes > 1 {
                    vec![
                        (PICKED_ENTRY, 512),
                        (split.as_str(), 0),
                        (red.as_str(), 512),
                    ]
                } else {
                    vec![(PICKED_ENTRY, 512)]
                };
                for (name, slm) in entries {
                    let tag = format!("{name} k2={k2} b{book} s{stripes}");
                    let grf = metric(&info, name, "grf_count").expect("grf_count");
                    assert!(grf <= 128, "{tag}: grf {grf}");
                    assert_eq!(
                        metric(&info, name, "slm_size").unwrap_or(0),
                        slm,
                        "{tag}: SLM"
                    );
                    for key in ["spill_size", "spill_mem_size", "scratch_mem_size"] {
                        assert_eq!(metric(&info, name, key).unwrap_or(0), 0, "{tag}: {key}");
                    }
                }
            }
        }
    }
    let _ = std::fs::remove_dir_all(&root);
}

fn rne(x: f64) -> f64 {
    let f = x.floor();
    let r = x - f;
    if r > 0.5 || (r == 0.5 && (f as i64) % 2 != 0) {
        f + 1.0
    } else {
        f
    }
}

fn f16_to_f32(h: u32) -> f32 {
    let (ae, am) = (((h >> 10) & 0x1F) as i32, h & 0x3FF);
    let mag = match ae {
        0 => am as f64 * 2f64.powi(-24),
        31 => return if am == 0 { f32::INFINITY } else { f32::NAN },
        _ => (1024 + am) as f64 * 2f64.powi(ae - 25),
    };
    if h & 0x8000 != 0 {
        -(mag as f32)
    } else {
        mag as f32
    }
}

fn f32_to_f16(v: f32) -> u32 {
    let x = v as f64;
    let sign = if x.is_sign_negative() { 0x8000u32 } else { 0 };
    let a = x.abs();
    if a == 0.0 {
        return sign;
    }
    if a.is_nan() || a.is_infinite() {
        return sign | 0x7C00;
    }
    let e = a.log2().floor();
    if e < -14.0 {
        return sign | rne(a / 2f64.powi(-24)).min(1023.0) as u32;
    }
    if e > 15.0 {
        return sign | 0x7C00;
    }
    let n = rne(a / 2f64.powi(e as i32 - 10));
    if n >= 2048.0 {
        return sign | (((e as i32 + 16) as u32) << 10);
    }
    sign | ((((e as i32) + 15) as u32) << 10) | (n as u32 - 1024)
}

fn hadd(a: u32, b: u32) -> u32 {
    f32_to_f16(f16_to_f32(a) + f16_to_f32(b))
}

/// The e4m3 round the reference weights use.
fn te4m3_fast(h: u32) -> f32 {
    let r = h.wrapping_add(0x003F).wrapping_add((h >> 7) & 1) & 0xFF80;
    let x = f16_to_f32(h);
    let sub = f16_to_f32(f32_to_f16(f16_to_f32(f32_to_f16(x.abs() + 2.0)) - 2.0));
    if (h & 0x7C00) >= 0x2400 {
        return f16_to_f32(r);
    }
    if x.is_sign_negative() { -sub } else { sub }
}

/// The packed pair round: two f16 patterns, one shared round.
fn te4m3_fast_x2(h01: u32) -> (f32, f32) {
    let r = h01
        .wrapping_add(0x003F_003F)
        .wrapping_add((h01 >> 7) & 0x0001_0001)
        & 0xFF80_FF80;
    let one = |h: u32, r: u32| {
        let x = f16_to_f32(h);
        let sub = f16_to_f32(f32_to_f16(f16_to_f32(f32_to_f16(x.abs() + 2.0)) - 2.0));
        if (h & 0x7C00) < 0x2400 {
            if x.is_sign_negative() { -sub } else { sub }
        } else {
            f16_to_f32(r)
        }
    };
    (one(h01 & 0xFFFF, r & 0xFFFF), one(h01 >> 16, r >> 16))
}

fn hash(st: u32, mul: u32) -> u32 {
    (st.wrapping_mul(mul) & 0x8FFF_8FFF) ^ 0x3B60_3B60
}

/// The kernel's paired dequant of one codebook state pair.
fn pair_weights(st0: u32, st1: u32, book: u32) -> (f32, f32) {
    if book >= 2 {
        let (a, b) = (hash(st0, MCG), hash(st0, PMCG2));
        te4m3_fast_x2((hadd(a >> 16, b) << 16) | hadd(a, b >> 16))
    } else {
        let (a0, a1) = (hash(st0, MCG), hash(st1, MCG));
        te4m3_fast_x2((hadd(a1, a1 >> 16) << 16) | hadd(a0, a0 >> 16))
    }
}

/// The packed pair matches the codebook for every reachable sum.
pub fn picked_pair_codebook_bits() {
    let mut seen = 0u32;
    for h in 0..0x1_0000u32 {
        if (h & 0x7C00) >= 0x4400 {
            continue;
        }
        seen += 1;
        let (lo, hi) = te4m3_fast_x2(h | (h << 16));
        assert_eq!(lo.to_bits(), te4m3_fast(h).to_bits(), "h={h:#06x}");
        assert_eq!(hi.to_bits(), te4m3_fast(h).to_bits(), "h={h:#06x}");
    }
    assert_eq!(seen, 34_816, "all |h| < 4 f16 patterns");
    let mut seed = 0x1234_5678_9ABC_DEF1u64;
    for _ in 0..200_000 {
        seed ^= seed << 13;
        seed ^= seed >> 7;
        seed ^= seed << 17;
        let st = seed as u32 & 0xF_FFFF;
        let (v0, v1) = pair_weights(st, st, 2);
        assert_eq!(
            v0.to_bits(),
            Codebook::Pmcgx.weight_at(st, 0).to_bits(),
            "pmcgx st={st:#x}"
        );
        assert_eq!(
            v1.to_bits(),
            Codebook::Pmcgx.weight_at(st, 1).to_bits(),
            "pmcgx st={st:#x}"
        );
        let odd = st.wrapping_mul(0x9E37_79B9) & 0xFFFF;
        let (w0, w1) = pair_weights(st & 0xFFFF, odd, 0);
        assert_eq!(
            w0.to_bits(),
            Codebook::Mcg.weight_at(st & 0xFFFF, 0).to_bits(),
            "mcg st={st:#x}"
        );
        assert_eq!(
            w1.to_bits(),
            Codebook::Mcg.weight_at(odd, 1).to_bits(),
            "mcg st={st:#x}"
        );
    }
}

fn slot(r: u32, c: u32) -> u32 {
    8 * (4 * (c & 7) + ((r & 7) >> 1)) + 4 * (c >> 3) + 2 * (r >> 3) + (r & 1)
}

fn bit_start(j: u32, k2: u32, book: u32) -> u32 {
    let ring = 128 * k2;
    let base = if book >= 2 {
        k2 * (j / 2 + 1) + ring - 20
    } else {
        (k2 / 2) * (j + 1) + ring - 16
    };
    base % ring
}

fn funnel(wa: u32, wb: u32, sh: u32) -> u32 {
    if sh == 0 {
        wa
    } else {
        (wa << sh) | (wb >> (32 - sh))
    }
}

/// One tile's word at stream offset `q`.
fn tile_word(
    words: &dyn Fn(usize, usize, usize, usize) -> u32,
    k2: u32,
    b: usize,
    t: usize,
    to: usize,
    q: u32,
) -> u32 {
    let w0 = words(b, t, to, (q & 15) as usize);
    if q < 16 {
        return w0;
    }
    let m = (q - 16) as usize;
    match k2 {
        4 => 0,
        6 => {
            if m < 8 {
                words(b, t, to, 16 + m)
            } else {
                0
            }
        }
        _ => words(b, t, to, 16 + m),
    }
}

/// 128-point WHT of a lane block, in registers.
fn wht_reg(v: &mut [[f32; 16]; 8]) {
    for m in [1usize, 2, 4, 8] {
        let t = *v;
        for (i, row) in v.iter_mut().enumerate() {
            for (l, x) in row.iter_mut().enumerate() {
                let s = if l & m != 0 { -1.0f32 } else { 1.0 };
                *x = t[i][l ^ m] + s * t[i][l];
            }
        }
    }
    for b in [1usize, 2, 4] {
        let t = *v;
        for (i, row) in v.iter_mut().enumerate() {
            for (l, x) in row.iter_mut().enumerate() {
                *x = t[i ^ b][l] + if i & b != 0 { -t[i][l] } else { t[i][l] };
            }
        }
    }
    for row in v.iter_mut() {
        for x in row.iter_mut() {
            *x *= INV_SQRT128;
        }
    }
}

/// 128-point WHT over one value per work-item, the staged reference.
fn twht_group(v: &mut [f32; 128]) {
    for mask in [1usize, 2, 4, 8, 16, 32, 64] {
        let t = *v;
        for i in 0..128 {
            v[i] = if i & mask != 0 {
                t[i ^ mask] - t[i]
            } else {
                t[i] + t[i ^ mask]
            };
        }
    }
    for x in v.iter_mut() {
        *x *= INV_SQRT128;
    }
}

/// One decode case: shape, book, x row, tile stream.
struct Case<'a> {
    k2: u32,
    book: u32,
    turned: bool,
    blocks: usize,
    words: &'a dyn Fn(usize, usize, usize, usize) -> u32,
    x: &'a [f32],
    suh: &'a [f32],
    svh: &'a [f32],
}

/// Walks the listed blocks into the four phase accumulators.
fn walk_blocks(case: &Case<'_>, blocks: &[usize], acc4: &mut [[f32; 128]; 4]) {
    let (k2, book, turned) = (case.k2, case.book, case.turned);
    let (x, suh, words) = (case.x, case.suh, case.words);
    let wc = 4 * k2;
    let st_sh = if book >= 2 { 12 } else { 16 };
    for &b in blocks {
        let cb = b * 128;
        let mut xv = [[[0.0f32; 16]; 8]; 8];
        for blk in xv.iter_mut() {
            for (t, tile) in blk.iter_mut().enumerate() {
                for (l, v) in tile.iter_mut().enumerate() {
                    let ch = cb + 16 * t + l;
                    *v = if turned { x[ch] * suh[ch] } else { x[ch] };
                }
            }
            if turned {
                wht_reg(blk);
            }
        }
        for (sg, blk) in xv.iter().enumerate() {
            for l in 0..16usize {
                let col = sg * 16 + l;
                let c = l as u32;
                let q0 = bit_start(slot(0, c), k2, book) >> 5;
                let mut qo = [0u32; 8];
                let mut shh = [0u32; 8];
                for (p, (off, sh)) in qo.iter_mut().zip(shh.iter_mut()).enumerate() {
                    let s = bit_start(slot(2 * p as u32, c), k2, book);
                    let q = s >> 5;
                    *off = if q >= q0 { q - q0 } else { q + wc - q0 };
                    *sh = s & 31;
                }
                for (t, tile) in blk.iter().enumerate() {
                    // Lane `m` holds word `m` and the word above it.
                    let mut wq = [0u32; 5];
                    for (e, w) in wq.iter_mut().enumerate() {
                        *w = tile_word(words, k2, b, t, sg, (q0 + e as u32) % wc);
                    }
                    for (p, (&off, &sh)) in qo.iter().zip(shh.iter()).enumerate() {
                        let wa = wq[off as usize];
                        let wb = wq[off as usize + 1];
                        let win = funnel(wa, wb, sh);
                        let st0 = win >> st_sh;
                        let st1 = if book >= 2 {
                            st0
                        } else {
                            (win >> (st_sh - k2 / 2)) & 0xFFFF
                        };
                        let (v0, v1) = pair_weights(st0, st1, book);
                        let xe = tile[2 * p];
                        let xo = tile[2 * p + 1];
                        if book >= 2 {
                            acc4[0][col] = v0.mul_add(xe, acc4[0][col]);
                            acc4[1][col] = v1.mul_add(xo, acc4[1][col]);
                        } else if p & 1 == 0 {
                            acc4[2][col] = v0.mul_add(xe, acc4[2][col]);
                            acc4[3][col] = v1.mul_add(xo, acc4[3][col]);
                        } else {
                            acc4[0][col] = v0.mul_add(xe, acc4[0][col]);
                            acc4[1][col] = v1.mul_add(xo, acc4[1][col]);
                        }
                    }
                }
            }
        }
    }
}

/// The shared tail of both entries: rotate and scale.
fn finish_acc(case: &Case<'_>, mut acc: [f32; 128]) -> Vec<f32> {
    if case.turned {
        twht_group(&mut acc);
        for (a, s) in acc.iter_mut().zip(case.svh) {
            *a *= s;
        }
    }
    acc.to_vec()
}

/// Combines the four phase accumulators, then applies the tail.
fn finish_rows(case: &Case<'_>, acc4: [[f32; 128]; 4]) -> Vec<f32> {
    let mut acc = [0.0f32; 128];
    for (col, a) in acc.iter_mut().enumerate() {
        *a = acc4[0][col] + acc4[1][col] + acc4[2][col] + acc4[3][col];
    }
    finish_acc(case, acc)
}

/// One picked workgroup on the kernel path.
fn kernel_rows(case: &Case<'_>) -> Vec<f32> {
    let mut acc4 = [[0.0f32; 128]; 4];
    walk_blocks(case, &(0..case.blocks).collect::<Vec<usize>>(), &mut acc4);
    finish_rows(case, acc4)
}

/// One picked workgroup on the per-row decode path.
fn reference_rows(case: &Case<'_>) -> Vec<f32> {
    let (k2, book, turned, blocks) = (case.k2, case.book, case.turned, case.blocks);
    let (x, suh, words) = (case.x, case.suh, case.words);
    let wc = 4 * k2;
    let st_sh = if book >= 2 { 12 } else { 16 };
    let mut acc4 = [[0.0f32; 128]; 4];
    for b in 0..blocks {
        let cb = b * 128;
        // One value per work-item: element `i` holds channel `cb + i`.
        let mut xg = [0.0f32; 128];
        for (i, v) in xg.iter_mut().enumerate() {
            let ch = cb + i;
            *v = if turned { x[ch] * suh[ch] } else { x[ch] };
        }
        if turned {
            twht_group(&mut xg);
        }
        for sg in 0..8 {
            for l in 0..16 {
                let col = sg * 16 + l;
                let c = l as u32;
                for t in 0..8usize {
                    for r in 0..16u32 {
                        let s = bit_start(slot(r, c), k2, book);
                        let (q, sh) = (s >> 5, s & 31);
                        let wa = words(b, t, sg, q as usize);
                        let wb = words(b, t, sg, ((q + 1) % wc) as usize);
                        let win = funnel(wa, wb, sh);
                        let odd = r & 1 == 1;
                        let v = match book {
                            0 => Codebook::Mcg.weight_at(win >> st_sh, u32::from(odd)),
                            _ => Codebook::Pmcgx.weight_at(win >> st_sh, u32::from(odd)),
                        };
                        let av = xg[16 * t + r as usize];
                        if book >= 2 {
                            let idx = usize::from(odd);
                            acc4[idx][col] = v.mul_add(av, acc4[idx][col]);
                        } else {
                            let idx = match r & 3 {
                                0 => 2,
                                1 => 3,
                                2 => 0,
                                _ => 1,
                            };
                            acc4[idx][col] = v.mul_add(av, acc4[idx][col]);
                        }
                    }
                }
            }
        }
    }
    finish_rows(case, acc4)
}

/// Deterministic tile stream: both paths read the same words.
fn word_at(b: usize, t: usize, to: usize, w: usize) -> u32 {
    let mut h = 0x9E37_79B9_7F4A_7C15u64
        ^ ((b as u64) << 44)
        ^ ((t as u64) << 36)
        ^ ((to as u64) << 28)
        ^ (w as u64);
    h ^= h << 13;
    h ^= h >> 7;
    h ^= h << 17;
    (h >> 24) as u32
}

/// The register walk matches the per-row decode bit for bit.
pub fn picked_block_read_parity() {
    let mut seed = 0xDEAD_BEEF_CAFE_1234u64;
    let next = |seed: &mut u64| {
        *seed ^= *seed << 13;
        *seed ^= *seed >> 7;
        *seed ^= *seed << 17;
        *seed
    };
    for k2 in [4u32, 6, 8] {
        for book in [0u32, 2] {
            for turned in [false, true] {
                let blocks = 2usize;
                let k = blocks * 128;
                let n = 128usize;
                let mut x = vec![0.0f32; k];
                for v in x.iter_mut() {
                    *v = ((next(&mut seed) % 4096) as f32 - 2048.0) / 1024.0;
                }
                let scales = |len: usize, seed: &mut u64| -> Vec<f32> {
                    (0..len)
                        .map(|_| f16_to_f32(f32_to_f16(0.5 + (next(seed) % 2048) as f32 / 1024.0)))
                        .collect()
                };
                let suh = scales(k, &mut seed);
                let svh = scales(n, &mut seed);
                let case = Case {
                    k2,
                    book,
                    turned,
                    blocks,
                    words: &word_at,
                    x: &x,
                    suh: &suh,
                    svh: &svh,
                };
                let kern = kernel_rows(&case);
                let want = reference_rows(&case);
                for (col, (a, b)) in kern.iter().zip(&want).enumerate() {
                    assert_eq!(
                        a.to_bits(),
                        b.to_bits(),
                        "k2={k2} book={book} turned={turned} col={col}: {a} != {b}"
                    );
                }
            }
        }
    }
}

pub fn picked_dead_early_out() {
    let src = crate::PICKED;
    assert_eq!(src.matches("if (!live) {").count(), 3);
    assert!(!src.contains("live ? id - first : 0u"));
}

/// Four picked steps lower native, none to the row kernel.
pub fn check_native_lowering(plan: &Plan, turned: bool) {
    let names: Vec<_> = plan.steps.iter().map(|s| s.kernel.name()).collect();
    let native = names.iter().filter(|n| n.starts_with(PICKED_ENTRY)).count();
    assert_eq!(native, 4, "turned={turned} {names:?}");
    assert!(
        !names.iter().any(|n| n.contains("picked_trellis")),
        "turned={turned} {names:?}"
    );
}

/// One split and one reduce launch carry each projection.
pub fn check_launch_shape(plan: &Plan, turned: bool) {
    let steps: Vec<_> = plan
        .steps
        .iter()
        .filter(|s| s.kernel.name().starts_with(PICKED_ENTRY))
        .collect();
    assert_eq!(steps.len(), 4, "turned={turned}");
    for step in steps {
        let launches = step.launches();
        assert_eq!(launches.len(), 1);
        if step.kernel.name().ends_with("_red") {
            assert_eq!(launches[0].args.len(), 8, "turned={turned}");
            assert_eq!(launches[0].shape, Shape::grid((5, 10), 128));
        } else {
            // Stripes read the single-token repeat only.

            // The plain graph shares one x row across ten picks.

            // The turned graph expands x per pick.
            let stripes = if turned { 16 } else { 11 };
            assert_eq!(launches[0].args.len(), 12, "turned={turned}");
            assert_eq!(
                launches[0].shape,
                Shape::grid((5, 10 * stripes), 128),
                "turned={turned}"
            );
        }
    }
}

/// A wide ffn splits K twice, single pass never.
pub fn check_wide_split(plan: &Plan) {
    let names: Vec<_> = plan.steps.iter().map(|s| s.kernel.name()).collect();
    let split = names
        .iter()
        .filter(|n| **n == "intel_trellis_picked_s4")
        .count();
    let red = names
        .iter()
        .filter(|n| **n == "intel_trellis_picked_s4_red")
        .count();
    assert_eq!((split, red), (2, 2), "{names:?}");
    assert!(!names.contains(&PICKED_ENTRY), "{names:?}");
}

/// One launch reads every pick's whole matrix.
pub fn check_load_charges(plan: &Plan) {
    let step = plan
        .steps
        .iter()
        .find(|s| s.kernel.name() == PICKED_ENTRY)
        .expect("a picked step");
    let sizes = step.kernel.sizes();
    let (picks, n, k) = (sizes[0], sizes[1], sizes[2]);
    let form = named("trellis_k3_pmcgx").expect("a trellis form");
    let load = step.kernel.load(0).expect("a load");
    assert_eq!(load.reads[0], form.bytes(picks * k * n) as f64);
    assert_eq!(load.threads, (n / 128) * picks * 128);
    assert_eq!(load.written, 4.0 * (picks * n) as f64);
    assert_eq!(load.group_bytes, 512.0, "one rotation buffer");

    // Four tiles fly per lane, tail for wide.
    assert_eq!(load.flight, 32.0);
}

/// Stripes own whole blocks, reduce reads partials.
#[allow(clippy::too_many_arguments)]
pub fn check_thin_shape(plan: &Plan, what: &str, picks: u64, n: u64, k: u64, stripes: usize) {
    let names: Vec<_> = plan.steps.iter().map(|s| s.kernel.name()).collect();
    let split = format!("intel_trellis_picked_s{stripes}");
    let red = format!("{split}_red");
    assert_eq!(
        names.iter().filter(|x| **x == split).count(),
        1,
        "{what} {names:?}"
    );
    assert_eq!(
        names.iter().filter(|x| **x == red).count(),
        1,
        "{what} {names:?}"
    );
    assert!(!names.contains(&PICKED_ENTRY), "{what} {names:?}");

    let step = plan
        .steps
        .iter()
        .find(|s| s.kernel.name() == split)
        .expect("a split step");
    let launches = step.launches();
    assert_eq!(launches.len(), 1, "{what}");
    assert_eq!(launches[0].args.len(), 12, "{what}");

    // 128 outputs per group, picks rows deep.
    assert_eq!(
        launches[0].shape,
        Shape::grid(((n / 128) as usize, picks as usize * stripes), 128),
        "{what} {names:?}"
    );
    let load = step.kernel.load(0).expect("a load");
    assert_eq!(
        load.threads,
        (n / 128) as usize * picks as usize * stripes * 128,
        "{what}"
    );
    assert_eq!(load.group_bytes, 0.0, "{what}: stripes stage zero memory");

    // Stripe `s` walks blocks `s, s + stripes, ..`.
    let blocks = (k / 128) as usize;
    assert!(blocks >= stripes, "{what} has an empty K range");
    assert_eq!(load.trips, (blocks / stripes) as f64, "{what}");
    assert!(load.trips >= 1.0, "{what} reads a block");

    // Partials: one f32 per stripe, pick and column.
    assert_eq!(
        load.written,
        4.0 * (stripes * picks as usize * n as usize) as f64,
        "{what}"
    );

    let red_step = plan
        .steps
        .iter()
        .find(|s| s.kernel.name() == red)
        .expect("a reduce step");
    let red_launches = red_step.launches();
    assert_eq!(red_launches.len(), 1, "{what}");
    assert_eq!(red_launches[0].args.len(), 8, "{what}");
    assert_eq!(
        red_launches[0].shape,
        Shape::grid(((n / 128) as usize, picks as usize), 128),
        "{what}"
    );
    let red_load = red_step.kernel.load(0).expect("a reduce load");
    assert_eq!(
        red_load.reads[0],
        4.0 * (stripes * picks as usize * n as usize) as f64,
        "{what} reads every partial"
    );
    assert_eq!(red_load.trips, stripes as f64, "{what}");
    assert_eq!(red_load.group_bytes, 512.0, "{what}: one rotation buffer");
}

/// Grids reach occupancy with whole blocks.
pub fn check_qwen4_grids(up: &Plan, down: &Plan) {
    let step = up
        .steps
        .iter()
        .find(|s| s.kernel.name() == "intel_trellis_picked_s16")
        .expect("a 16-stripe split");
    assert_eq!(
        step.launches()[0].shape,
        Shape::grid((4, 128), 128),
        "4 column blocks * 8 picks * 16 stripes = 512 WGs"
    );
    let step = down
        .steps
        .iter()
        .find(|s| s.kernel.name() == "intel_trellis_picked_s4")
        .expect("a 4-stripe split");
    assert_eq!(
        step.launches()[0].shape,
        Shape::grid((16, 32), 128),
        "16 column blocks * 8 picks * 4 stripes = 512 WGs"
    );
}

/// `ocloc -device bmg` gate on the 16-stripe split.
pub fn check_qwen4_split_fits(plan: &Plan) {
    let step = plan
        .steps
        .iter()
        .find(|s| s.kernel.name() == "intel_trellis_picked_s16")
        .expect("a 16-stripe split");
    let tessera_lower::Source::Fixed { text, .. } = step.kernel.source() else {
        panic!("the picked split is a fixed source");
    };
    let text = text[tessera_lower::Backend::Intel];
    let root = PathBuf::from("/tmp").join(format!("tessera-picked-qwen4-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&root);
    std::fs::create_dir_all(&root).expect("case dir");
    let file = root.join("kernel.cl");
    std::fs::write(&file, text).expect("write kernel");
    let out = root.join("out");
    let build = Command::new("ocloc")
        .args(["compile", "-file"])
        .arg(&file)
        .args(["-device", "bmg", "-options", "-cl-std=CL2.0", "-out_dir"])
        .arg(&out)
        .output();
    let Ok(build) = build else {
        eprintln!("ocloc unavailable, skipping the 16-stripe gate");
        let _ = std::fs::remove_dir_all(&root);
        return;
    };
    let log = format!(
        "{}{}",
        String::from_utf8_lossy(&build.stdout),
        String::from_utf8_lossy(&build.stderr)
    );
    assert!(log.contains("Build succeeded"), "{log}");
    let bin = std::fs::read_dir(&out)
        .expect("out dir")
        .flatten()
        .map(|e| e.path())
        .find(|p| p.extension().is_some_and(|x| x == "bin"))
        .expect("no image");
    let info = sh(
        Command::new("readelf").args(["-p", ".ze_info"]).arg(&bin),
        "picked s16",
    );
    let name = "intel_trellis_picked_s16";
    let grf = metric(&info, name, "grf_count").expect("grf_count");
    assert!(grf <= 128, "{name}: grf {grf} over 128");
    for key in [
        "spill_size",
        "spill_mem_size",
        "spill_mem_bytes",
        "scratch_mem_size",
    ] {
        assert_eq!(metric(&info, name, key).unwrap_or(0), 0, "{name}: {key}");
    }

    // The stripes stage zero group memory.
    assert_eq!(metric(&info, name, "slm_size").unwrap_or(0), 0, "{name}");
    let _ = std::fs::remove_dir_all(&root);
}

/// Thin grids split K, reduce sums the stripes.
pub fn check_split_pair(plan: &Plan, turned: bool) {
    let names: Vec<_> = plan.steps.iter().map(|s| s.kernel.name()).collect();
    let split = names
        .iter()
        .filter(|n| **n == "intel_trellis_picked_s16")
        .count();
    let red = names
        .iter()
        .filter(|n| **n == "intel_trellis_picked_s16_red")
        .count();
    assert_eq!((split, red), (2, 2), "turned={turned} {names:?}");
    assert!(!names.contains(&PICKED_ENTRY), "{names:?}");
    for step in plan
        .steps
        .iter()
        .filter(|s| s.kernel.name() == "intel_trellis_picked_s16")
    {
        let launches = step.launches();
        assert_eq!(launches.len(), 1);
        assert_eq!(launches[0].args.len(), 12);

        // Two picks over sixteen stripes, one column block wide.
        assert_eq!(launches[0].shape, Shape::grid((1, 32), 128));
        let load = step.kernel.load(0).expect("a load");
        assert_eq!(load.group_bytes, 0.0, "stripes rotate nothing");
        assert_eq!(load.written, 4.0 * (16 * 2 * 128) as f64);
    }
    for step in plan
        .steps
        .iter()
        .filter(|s| s.kernel.name() == "intel_trellis_picked_s16_red")
    {
        let launches = step.launches();
        assert_eq!(launches.len(), 1);
        assert_eq!(launches[0].args.len(), 8);
        assert_eq!(launches[0].shape, Shape::grid((1, 2), 128));
    }
}

/// Stripe counts stay inside the block count of each shape.
pub fn check_thin_stripes(plan: &Plan, n: u64, k: u64) {
    let blocks = (k / 128) as usize;
    let names: Vec<_> = plan.steps.iter().map(|s| s.kernel.name()).collect();
    let picked: Vec<_> = names
        .iter()
        .filter(|x| x.starts_with(PICKED_ENTRY))
        .collect();
    assert!(!picked.is_empty(), "n={n} k={k}: {names:?}");
    for name in picked {
        let Some(rest) = name.strip_prefix(PICKED_ENTRY) else {
            continue;
        };
        let Some(rest) = rest.strip_prefix("_s") else {
            continue;
        };
        let rest = rest.strip_suffix("_red").unwrap_or(rest);
        let stripes: usize = rest.parse().expect("a stripe count");
        assert!(
            (1..=blocks).contains(&stripes),
            "n={n} k={k}: {name} over {blocks} blocks"
        );
    }
}

/// Runs one tool, returns its log, asserts success.
fn sh(cmd: &mut Command, tag: &str) -> String {
    let out = cmd.output().expect("spawn");
    let log = format!(
        "{}{}",
        String::from_utf8_lossy(&out.stdout),
        String::from_utf8_lossy(&out.stderr)
    );
    assert!(out.status.success(), "{tag}: {log}");
    log
}

/// One `ze_info` metric of one kernel entry.
fn metric(info: &str, name: &str, key: &str) -> Option<u32> {
    let text = info.replace("\\n", "\n");
    let mut hit = false;
    for line in text.lines() {
        let t = line.trim();
        if let Some(rest) = t.strip_prefix("- name:") {
            hit = rest.trim() == name;
            continue;
        }
        if hit && let Some(v) = t.strip_prefix(&format!("{key}:")) {
            return v.trim().parse().ok();
        }
    }
    None
}
