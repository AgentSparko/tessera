//! Tests for the fused Intel consumers and residency.

use super::fused::{
    HC_POST_BF16_ENTRY, HC_POST_ENTRY, ONE_SHOT_MAX, SUM_NORM_BF16_ENTRY, SUM_NORM_ENTRY,
    VERIFY_ONE_SHOT_MAX, ack_offset, area_bytes, fused_by_wire, hc_post_fusable, intel_sched,
    intel_source, norm_flags, resident_payload, resident_ranges, source, touched_ranges,
};
use super::{LARGE_GRID, MAX_BYTES, resolve_knobs};
use tessera_lower::Knobs;
use tessera_mem::DType;
use tessera_run::HcPostSum;

fn args(hidden: usize) -> HcPostSum {
    HcPostSum {
        from: 1,
        hyper: 2,
        inj: 3,
        out: 4,
        rows: 2,
        hc: 4,
        hidden,
        flags: 0,
        wire: DType::F32,
        io_bf16: false,
    }
}

#[test]
fn intel_only_entries() {
    let intel = intel_source();
    for entry in [
        SUM_NORM_ENTRY,
        SUM_NORM_BF16_ENTRY,
        HC_POST_ENTRY,
        HC_POST_BF16_ENTRY,
    ] {
        assert!(intel.contains(entry), "{entry} missing from Intel");
        assert!(!source().contains(entry), "{entry} leaked into CUDA");
    }
    assert!(intel.contains("#ifdef P2P_INTEL") && !intel.contains("add4(r, r * wv)"));
    assert!(intel.contains("plus_one ? (r + r * wv) : (r * wv)"));
    let (r, w) = (f32::from_bits(0x3f00_8001), -0.99609375f32);
    let bf = |x: f32| ((x.to_bits() + 0x7fff + ((x.to_bits() >> 16) & 1)) >> 16) as u16;
    assert_eq!(bf(r.mul_add(w, r)), 0x3b01);
    assert_eq!(bf(r + std::hint::black_box(r * w)), 0x3b00);
}

#[test]
fn wire_picks_the_kernel() {
    // The wire form picks the entry.
    let both = (Some("sum_norm"), Some("sum_norm_bf16"));
    for (wire, want) in [
        (DType::F32, Some(&"sum_norm")),
        (DType::Bf16, Some(&"sum_norm_bf16")),
        (DType::F16, None),
        (DType::Fp8, None),
    ] {
        assert_eq!(fused_by_wire(&both.0, &both.1, wire), want, "wire {wire:?}");
    }
    let (missing, present) = (None, Some("hc_post_bf16"));
    assert_eq!(fused_by_wire(&missing, &present, DType::F32), None);
    assert_eq!(
        fused_by_wire(&missing, &present, DType::Bf16),
        Some(&"hc_post_bf16")
    );
    (0..4u32).for_each(|b| assert_eq!(norm_flags(b & 1 != 0, b & 2 != 0), b));
}

#[test]
fn hc_post_vec4_gate() {
    // The push writes whole vec4 columns, so those widths fuse.
    assert!(hc_post_fusable(&args(6144)));
    assert!(hc_post_fusable(&args(4)));
    // A width that is not a multiple of four declines.
    assert!(!hc_post_fusable(&args(6143)));
    assert!(!hc_post_fusable(&args(1)));
    assert!(!hc_post_fusable(&args(0)));
    // The remaining declines match the launch gate.
    assert!(!hc_post_fusable(&HcPostSum {
        rows: 0,
        ..args(6144)
    }));
    assert!(!hc_post_fusable(&HcPostSum {
        hc: 0,
        ..args(6144)
    }));
    assert!(!hc_post_fusable(&HcPostSum {
        wire: DType::F16,
        ..args(6144)
    }));
    // Counts the kernel passes as u32 must fit.
    assert!(!hc_post_fusable(&HcPostSum {
        rows: 1 << 21,
        ..args(4096)
    }));
    assert!(hc_post_fusable(&args(4096)));
    // An overflowing length declines instead of wrapping into the launch.
    assert!(!hc_post_fusable(&args(usize::MAX)));
}

#[test]
fn resident_ranges_align() {
    let nr = 4u32;
    let area = area_bytes(nr);
    let payload = resident_payload(ONE_SHOT_MAX);
    let touched = touched_ranges(nr, payload);
    // The kernel page aligns every range, so only neighbours merge.
    let touched_bytes: usize = touched.iter().map(|&(_, len)| len).sum();
    let page4k = resident_ranges(nr, payload, 4096);
    assert_eq!(
        page4k.iter().map(|&(_, len)| len).sum::<usize>(),
        touched_bytes
    );
    let pages = [4 * 1024, 64 * 1024, 2 * 1024 * 1024];
    let ack = ack_offset(nr);
    for page in pages {
        let ranges = resident_ranges(nr, payload, page);
        assert!(!ranges.is_empty());
        for pair in ranges.windows(2) {
            assert!(
                pair[0].0 + pair[0].1 < pair[1].0,
                "page {page}: ranges touch"
            );
        }
        for &(off, len) in &ranges {
            assert_eq!(off % page, 0, "page {page}: start {off} unaligned");
            assert_eq!(len % page, 0, "page {page}: len {len} unaligned");
            assert!(
                off + len <= area.next_multiple_of(page),
                "page {page}: {off}+{len} past the area"
            );
        }
        for &(off, len) in &touched {
            assert!(
                ranges.iter().any(|&(a, l)| a <= off && off + len <= a + l),
                "page {page}: touched {off}+{len} uncovered"
            );
        }
        // A whole-slot payload coalesces with its tail page.
        let whole = resident_ranges(nr, MAX_BYTES, page);
        assert!(
            whole.len() < touched.len(),
            "page {page}: nothing coalesced"
        );
        assert!(
            whole.iter().any(|&(a, l)| a <= ack && ack + 4096 <= a + l),
            "page {page}: ack block uncovered"
        );
    }
    // Raising the one-shot knob keeps its one-shot pushes resident.
    assert_eq!(resident_payload(ONE_SHOT_MAX), 2 * ONE_SHOT_MAX);
    assert_eq!(resident_payload(ONE_SHOT_MAX * 2), 4 * ONE_SHOT_MAX);
}

#[test]
fn one_shot_select() {
    let c = ONE_SHOT_MAX;
    assert_eq!(intel_sched(true, 0, 1, 4, c, c), (4, 1));
    assert_eq!(intel_sched(true, 0, 1, 4, c + 1, c), (2, 1));
    assert_eq!(intel_sched(true, 0, 1, 4, 5120, 0), (2, 1));
    assert_eq!(intel_sched(true, 0, LARGE_GRID, 4, 5120, c), (4, 1));
    assert_eq!(intel_sched(true, 2, 1, 4, 5120, c), (4, 1));
    assert_eq!(intel_sched(true, 2, 1, 4, c + 1, c), (2, 1));
    assert_eq!(intel_sched(true, 0, 1, 8, 5120, c), (2, 1));
    assert_eq!(intel_sched(false, 0, 1, 4, 5120, c), (0, 1));
    assert_eq!(resolve_knobs(&Knobs::default(), "sm_121").one_shot_max, c);
    assert_eq!(
        resolve_knobs(&Knobs::default(), "0xe223").one_shot_max,
        VERIFY_ONE_SHOT_MAX
    );
    let mut k = Knobs::default();
    k.parse("p2p_sum:one_shot_max_bytes=16384").unwrap();
    assert_eq!(resolve_knobs(&k, "0xe223").one_shot_max, c);
}
