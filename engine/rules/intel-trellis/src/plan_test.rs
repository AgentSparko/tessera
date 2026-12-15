//! CPU-side plan checks for the trellis decode rules.

use tessera_graph::Dim;
use tessera_graph::DimName::Rows;
use tessera_lower::form::{BF16_FORM, F32_FORM, named};
use tessera_lower::{
    Backend, Compute, Device, Kernel, Knobs, Limits, Pins, Platform, Shape, Source, Step, T, lower,
};
use tessera_testkit::graphs::turned;

use crate::decode::{DenseTune, dense_flags, stripe_count, tile_read};
use crate::mix::mix_flags;
use crate::moe_decode::{down_flags, fc1_flags};
use crate::prefill::{
    DTR_PREP, DensePrep, PTR_GROUP, PTR_MIX, PTR_MIX_OUT, PTR_OP_MASK, PTR_OUT_BF16, PTR_PRE,
    PTR_PREP, PTR_ROT_OUT, PTR_TILE_EXTRA, PTR_TILE_OUT, PTR_XSLOT1, PickedPlan, PreMma, WT_MAX_K2,
    dtr_accepts, frag_len, max_pairs, max_tiles, max_tiles_bm, pair_slots, picked_drafts,
    pre_bytes, pre_source,
};
use crate::standalone::{SinglePrep, single_prep_accepts};
use crate::tune::{MixTune, PickedPrefillTune, PrefillTune};
use crate::{
    BLOCK, MAX_ROWS, PREFILL, THREADS, dense_meta_red, dense_meta_stripes, down_meta, fc1_meta,
    parse_book, prefill_half_ok, rows_for,
};

fn dense_meta(k2: u32, book: u32, rows: usize) -> (&'static str, &'static str) {
    dense_meta_stripes(k2, book, rows, 1, 0)
}
fn mma(out_bf16: bool, post: u32, dense: bool) -> PreMma {
    let (rows, n, k, count, first, bits, turned) = (64, 128, 512, 1, 0, 8, 1);
    let (k_top, k2, book, form) = (0, 8, 1, F32_FORM);
    PreMma {
        rows,
        n,
        k,
        count,
        first,
        sv_first: 0,
        aux_first: 0,
        bits,
        turned,
        post,
        cap: 0.0,
        k_top,
        k2,
        book,
        dense,
        pair: false,
        out_bf16,
        form,
    }
}
fn picked_plan() -> PickedPlan {
    let w = named("trellis_k4_mul1").unwrap();
    let (total_rows, rows, hidden, ffn, out_dim, count, first, repeat, k_top) =
        (128, 64, 512, 128, 512, 8, 0, 2, 2);
    let (x_bf16, out_bf16, w_bf16, gk2, gbook, uk2, ubook, dk2, dbook) =
        (false, false, false, 8, 1, 8, 1, 8, 1);
    let (gate_form, up_form, down_form, y_form, w_form) = (w, w, w, F32_FORM, F32_FORM);
    let reads = (0..12).map(T).collect();
    PickedPlan {
        total_rows,
        rows,
        hidden,
        ffn,
        out_dim,
        count,
        first,
        repeat,
        su_firsts: [0; 3],
        sv_firsts: [0; 3],
        k_top,
        x_bf16,
        out_bf16,
        w_bf16,
        gk2,
        gbook,
        gbits: 8,
        gate_cap: 0.0,
        uk2,
        ubook,
        ubits: 8,
        up_cap: 0.0,
        gate_post: 0,
        up_post: 0,
        dk2,
        dbook,
        dbits: 8,
        gate_form,
        up_form,
        down_form,
        y_form,
        w_form,
        pair: false,
        reads,
    }
}
fn prefill_steps(bf16: bool) -> (Vec<Step>, Vec<Step>) {
    let mut lim = Limits::assumed();
    (lim.group_bytes, lim.dynamic_group_bytes) = (65536, 65536);
    let mut p = Platform::host(lim);
    (p.backend, p.arch, p.name) = ("intel".into(), "xe2".into(), "mock".into());
    (p.units, p.bandwidth) = (112, 2700e9);
    let (out, w) = (
        if bf16 { BF16_FORM } else { F32_FORM },
        named("trellis_k4_mul1").unwrap(),
    );
    let pins = Pins::default().pin("w", w).activations(F32_FORM);
    let dev = Device::default()
        .on(p)
        .with_compute(Compute::Bf16)
        .pinned(pins.outputs(out));
    let plan = lower(&turned(&[Dim::bounded(Rows, 64)]), 0, &[(Rows, 64)], &dev).unwrap();
    let pre = plan
        .steps
        .iter()
        .filter(|s| s.rule == "intel_trellis_prefill")
        .cloned()
        .collect();
    (plan.steps, pre)
}

#[test]
fn books_parse() {
    assert_eq!(parse_book("trellis_k4_mul1"), Some((8, 1)));
    assert_eq!(parse_book("trellis_k2"), Some((4, 0)));
    assert_eq!(parse_book("trellis_k1p5_pmul1x_f16"), Some((3, 3)));
    // mul1-f16 is unvalidated here, so rules refuse it.
    assert_eq!(parse_book("trellis_k4_mul1_f16"), None);
    assert_eq!(parse_book("f32"), None);
}

#[test]
fn rows_round_up() {
    assert_eq!((rows_for(1), rows_for(3), rows_for(5)), (1, 4, 8));
}

#[test]
fn dense_sources_specialize() {
    let (text, entry) = dense_meta(8, 1, 4);
    assert_eq!(entry, "intel_trellis_k8_b1_r4");
    assert!(text.contains("#define TRELLIS_K2 8u") && text.contains("#define TRELLIS_BOOK 1u"));
    assert!(text.contains("#define TRELLIS_ROWS 4u") && text.contains(entry));
    assert!(text.contains("kernel void INTEL_TRELLIS_ENTRY("));
    assert_eq!(dense_meta(8, 1, 4).1, entry);
    assert_ne!(dense_meta(8, 1, 8).1, entry);
}

#[test]
fn flags_pack_bits() {
    assert_eq!(dense_flags(false, false, false), 0);
    assert_eq!(dense_flags(true, false, false), 1);
    assert_eq!(dense_flags(false, true, false), 2);
    assert_eq!(dense_flags(true, true, true), 7);
}

#[test]
fn shapes_tile_blocks() {
    let k = |n: usize| Shape::grid((n / BLOCK, 1), THREADS);
    assert_eq!(k(256), Shape::grid((2, 1), THREADS));
}

#[test]
fn fc1_flags_posts() {
    assert_eq!(fc1_flags(false, false, 0, false, 2), 0);
    assert_eq!(fc1_flags(true, false, 0, false, 2), 1);
    assert_eq!(fc1_flags(false, true, 0, false, 2), 16);
    assert_eq!(fc1_flags(false, false, 3, false, 2), 2);
    assert_eq!(fc1_flags(false, false, 6, false, 2), 32);
    assert_eq!(fc1_flags(false, false, 0, true, 2), 4);
    assert_eq!(fc1_flags(false, false, 0, false, 4), 8);
    assert_eq!(fc1_flags(false, false, 0, false, 7), 64);
    assert_eq!(fc1_flags(true, true, 3, true, 4), 31);
}

#[test]
fn down_flags_forms() {
    assert_eq!(down_flags(false, false, false), 0);
    assert_eq!(down_flags(true, false, false), 1);
    assert_eq!(down_flags(false, true, false), 2);
    assert_eq!(down_flags(false, false, true), 4);
    assert_eq!(down_flags(true, true, true), 7);
}

#[test]
fn moe_sources_specialize() {
    let t = fc1_meta(4, 1, 6, 2);
    let ms = ["GK2 4u", "GBOOK 1u", "UK2 6u", "UBOOK 2u", "FC1 1"];
    assert!(
        ms.iter()
            .all(|m| t.contains(&format!("#define TRELLIS_{m}")))
    );
    assert!(!t.contains("#define TRELLIS_DOWN 1") && t == fc1_meta(4, 1, 6, 2));
    assert_ne!(fc1_meta(4, 1, 6, 3), t);
    let d = down_meta(8, 3);
    assert!(d.contains("#define TRELLIS_DK2 8u") && d.contains("#define TRELLIS_DBOOK 3u"));
    assert!(d.contains("#define TRELLIS_DOWN 1") && !d.contains("#define TRELLIS_FC1 1"));
    assert_eq!(down_meta(8, 3), d);
}

#[test]
fn kernels_stay_portable() {
    for text in [fc1_meta(4, 0, 4, 0), down_meta(4, 0), dense_meta(4, 0, 1).0] {
        assert!(!text.contains("__global__") && !text.contains("hip") && !text.contains("__shfl"));
        assert!(text.contains("intel_reqd_sub_group_size(16)"));
    }
    assert!(crate::MOE.contains("kernel void intel_trellis_fc1("));
    assert!(crate::MOE.contains("kernel void intel_trellis_down("));
}

#[test]
fn prefill_sources_specialize() {
    assert_eq!(pre_source(8, 1, true, PTR_PRE).entry(), PTR_PRE);
    let dense = pre_source(8, 1, true, PTR_PRE).hash();
    assert_ne!(dense, pre_source(8, 1, false, PTR_PRE).hash());
    assert_ne!(dense, pre_source(6, 2, true, PTR_PRE).hash());
    assert_eq!(dense, pre_source(8, 1, true, PTR_PRE).hash());
    assert_eq!(pre_source(8, 1, false, DTR_PREP).entry(), DTR_PREP);
    assert_eq!(pre_source(8, 1, false, PTR_PREP).entry(), PTR_PREP);
    assert_eq!(pre_source(8, 1, false, PTR_MIX).entry(), PTR_MIX);
}

#[test]
fn entries_match_names() {
    let ds = picked_drafts(&picked_plan());
    let st = prefill_steps(false).1;
    let ks: [(&dyn Kernel, &str); 5] = [
        (&*ds[0].kernel, PTR_GROUP),
        (&*st[0].kernel, DTR_PREP),
        (&*ds[1].kernel, PTR_PREP),
        (&*ds[2].kernel, PTR_PRE),
        (&*ds[5].kernel, PTR_MIX),
    ];
    for (k, w) in ks {
        assert_eq!((k.name(), k.source().entry()), (w, w));
        let Source::Fixed { text, .. } = k.source() else {
            panic!()
        };
        assert!(text[Backend::Intel].contains(w));
    }
}

#[test]
fn mma_emits_stored() {
    let bf = mma(true, PTR_TILE_OUT, true);
    let f32k = mma(false, PTR_TILE_OUT, true);
    let gp = PTR_ROT_OUT | PTR_TILE_EXTRA | PTR_XSLOT1;
    let g = mma(false, gp, false);
    assert!(bf.emits_at(0, BF16_FORM) && !bf.emits_at(0, F32_FORM));
    assert!(f32k.emits_at(0, F32_FORM) && !f32k.emits_at(0, BF16_FORM));
    assert!(g.emits_at(0, F32_FORM) && !g.emits_at(0, BF16_FORM) && g.name() == PTR_PRE);
}

#[test]
fn mma_written_width() {
    let n = (64 * 128) as f64;
    assert_eq!(
        mma(true, PTR_TILE_OUT, true).load(0).unwrap().written,
        2.0 * n
    );
    assert_eq!(
        mma(false, PTR_TILE_OUT, true).load(0).unwrap().written,
        4.0 * n
    );
}

#[test]
fn picked_prep_scales() {
    let w = named("trellis_k4_mul1").unwrap();
    let k = &picked_drafts(&picked_plan())[1].kernel;
    assert!(k.name() == PTR_PREP && k.accepts(2, w) && k.accepts(3, w));
    assert!(!k.accepts(2, F32_FORM) && !k.accepts(3, F32_FORM));
    assert!(!k.accepts(2, BF16_FORM) && !k.accepts(4, w));
}

#[test]
fn dense_bf16_stored() {
    let (all, st) = prefill_steps(true);
    assert_eq!(st.len(), 2);
    assert_eq!(
        (st[0].kernel.name(), &*st[0].kernel.entry()),
        (DTR_PREP, DTR_PREP)
    );
    assert_eq!(
        (st[1].kernel.name(), &*st[1].kernel.entry()),
        (PTR_PRE, PTR_PRE)
    );
    assert_eq!(st[1].write.form.name(), "bf16");
    assert!(all.iter().all(|s| !s.kernel.name().contains("narrow")));
    assert!(all.iter().all(|s| !s.kernel.name().contains("widen")));
}

#[test]
fn dense_f32_kept() {
    let st = prefill_steps(false).1;
    assert_eq!(
        (st[0].kernel.name(), st[1].kernel.name()),
        (DTR_PREP, PTR_PRE)
    );
    assert_eq!(st[1].write.form.name(), "f32");
}

#[test]
fn prefill_kernel_markers() {
    // WHT128 butterfly keeps the partner-minus-self sign on set lanes.
    assert!(crate::COMMON.contains("t[i ^ b] + (((i & b) != 0u) ? -t[i] : t[i])"));
    assert!(PREFILL.contains("intel_sub_group_bf16_bf16_matrix_mad_k16"));
    assert!(PREFILL.contains("wht128_simd16"));
    for e in ["PTR_PRE", "PTR_PREP", "DTR_PREP", "PTR_GROUP", "PTR_MIX"] {
        assert!(PREFILL.contains(&format!("kernel void INTEL_TRELLIS_{e}(")));
        assert!(PREFILL.contains(&format!("#define INTEL_TRELLIS_{e} ")));
    }
    assert!(!PREFILL.contains("__shfl"));
    // The picked tile guard must precede its entry read.
    let at = PREFILL
        .find("#else\n    num_t = meta[0];")
        .expect("picked tile count");
    let tail = &PREFILL[at..];
    let guard = tail
        .find("if (ob >= nblk || t >= num_t) return;")
        .expect("tile guard");
    let entry = tail
        .find("b = meta[1u + 3u * t];")
        .expect("tile entry read");
    assert!(guard < entry, "the tile guard must precede the entry read");
}

#[test]
fn prefill_slm_rotated_epilogue() {
    assert!(PREFILL.contains("#define PRE_HALF_ROWS 32u"));
    assert!(PREFILL.contains("#define XROT_OFF OUT_WORDS"));
    assert!(PREFILL.contains("#define SLM_WORDS (SA_WORDS + SB_WORDS + WT_WORDS)"));
    assert!(PREFILL.contains("local ushort *xrot = (local ushort *)(slm + XROT_OFF);"));
    assert!(PREFILL.contains("local uint slm[SLM_WORDS];"));
    assert!(PREFILL.contains("#define RID_OFF (XROT_OFF + XROT_WORDS)"));
    assert!(PREFILL.contains("local uint *sm_rids = slm + RID_OFF;"));
    assert!(PREFILL.contains("local float *sm_wts = (local float *)(slm + WTS_OFF);"));
    assert!(PREFILL.contains("WT_HALF (256u * (TRELLIS_K2 > WT_MAX_K2"));
    assert!(PREFILL.contains("#define WT_WORDS WT_HALF"));
    assert!(PREFILL.contains(&format!("#define WT_MAX_K2 {WT_MAX_K2}u")));
    assert!(PREFILL.contains("bool uses_extra = post_op == 1u"));
    for pair in [false, true] {
        for k2 in [2u32, 4, 6, 8, 16] {
            let wt = 256 * k2.max(WT_MAX_K2) as usize;
            let tail = 32 * 128 + 32 * 64 + 128 * if pair { 2 } else { 1 };
            assert_eq!(pre_bytes(k2, pair), (2048 + 4096 + wt).max(tail) * 4);
        }
        assert_eq!(pre_bytes(8, pair), 32768);
    }
}

#[test]
fn prefill_tiles_and_fragments() {
    assert_eq!(frag_len(2, 4, 1), 2 * 4 * 4096);
    assert_eq!(frag_len(2, 4, 2), 4 * 4 * 4096);
    assert_eq!((max_tiles(0, 1), max_tiles(64, 1)), (1, 3));
    assert_eq!((max_tiles(128, 8), max_tiles(32, 64)), (11, 32));
    assert_eq!((max_pairs(512, 8), pair_slots(512, 8)), (13, 26));
    assert!(pre_bytes(8, true) <= 32768 && pre_bytes(16, true) > pre_bytes(8, true));
    let mut plan = picked_plan();
    plan.pair = true;
    let drafts = picked_drafts(&plan);
    assert_eq!(drafts[0].len, 1 + 4 * max_pairs(128, 8) + 128);
}

#[test]
fn prefill_post_bits_disjoint() {
    let b = [
        PTR_XSLOT1,
        PTR_TILE_OUT,
        PTR_TILE_EXTRA,
        PTR_ROT_OUT,
        PTR_MIX_OUT,
        PTR_OUT_BF16,
    ];
    for (i, &x) in b.iter().enumerate() {
        assert!(x.count_ones() == 1 && x > PTR_OP_MASK);
        assert!(b[i + 1..].iter().all(|&y| x & y == 0));
    }
}

#[test]
fn prefill_knobs_read_overrides() {
    let mut k = Knobs::default();
    assert_eq!(PrefillTune::of(&k).pre_min_rows(), 32);
    assert_eq!(PickedPrefillTune::of(&k).pre_min_rows(), 64);
    k.set("intel_trellis_prefill:pre_min_rows", 8).unwrap();
    k.set("intel_picked_trellis_prefill:pre_min_rows", 256)
        .unwrap();
    assert_eq!(PrefillTune::of(&k).pre_min_rows(), 8);
    assert_eq!(PickedPrefillTune::of(&k).pre_min_rows(), 256);
}

#[test]
fn dense_cap_reaches_sixteen() {
    let mut k = Knobs::default();
    assert_eq!((DenseTune::of(&k).max_rows(), MAX_ROWS), (16, 16));
    assert_eq!((rows_for(9), rows_for(16)), (16, 16));
    let (t, e) = dense_meta(8, 1, 16);
    assert!(e == "intel_trellis_k8_b1_r16" && t.contains("#define TRELLIS_ROWS 16u"));
    k.set("intel_trellis_mma:max_rows", 12).unwrap();
    assert_eq!(DenseTune::of(&k).max_rows(), 12);
}

#[test]
fn dense_stripes_clamp() {
    let mut k = Knobs::default();
    let t = DenseTune::of(&k);
    assert_eq!(stripe_count(&t, 4096, 4096, 1), 8);
    assert_eq!(stripe_count(&t, 256, 4096, 1), 2);
    assert_eq!(stripe_count(&t, 1024, 4096, 2), 1);
    assert_eq!(t.min_wgs(), 32);
    assert_eq!(stripe_count(&t, 2560, 128, 1), 20);
    assert_eq!(stripe_count(&t, 2560, 512, 1), 8);
    k.set("intel_trellis_mma:k_stripes", 16).unwrap();
    let t = DenseTune::of(&k);
    assert_eq!(
        (
            stripe_count(&t, 1024, 4096, 1),
            stripe_count(&t, 512, 4096, 1)
        ),
        (8, 4)
    );
    let (txt, entry) = dense_meta_stripes(8, 0, 1, 4, 0);
    assert_eq!(entry, "intel_trellis_k8_b0_r1_s4");
    assert!(txt.contains("#define TRELLIS_KSTRIPES 4u"));
    assert!(txt.contains("#define TRELLIS_SPLIT 1u"));
    assert!(txt.contains("#define INTEL_TRELLIS_ENTRY_RED intel_trellis_k8_b0_r1_s4_red"));
    assert!(
        !dense_meta_stripes(8, 0, 1, 1, 0)
            .0
            .contains("TRELLIS_SPLIT 1u")
    );
    assert_eq!(
        dense_meta_red(8, 0, 1, 4, 0).1,
        "intel_trellis_k8_b0_r1_s4_red"
    );
    assert_eq!(
        dense_meta_stripes(8, 0, 1, 1, 0).1,
        "intel_trellis_k8_b0_r1"
    );
    let (dt, de) = dense_meta_stripes(8, 0, 1, 4, 1);
    assert!(de == "intel_trellis_k8_b0_r1_s4_d2" && dt.contains("#define TRELLIS_TILE_READ 1u"));
}

#[test]
fn dense_stripes_follow_k() {
    let mut k = Knobs::default();
    assert_eq!(DenseTune::of(&k).k_stripe_min_k(), 1024);
    assert_eq!(stripe_count(&DenseTune::of(&k), 2560, 4096, 1), 8);
    assert_eq!(stripe_count(&DenseTune::of(&k), 640, 4096, 1), 5);
    k.set("intel_trellis_mma:k_stripe_min_k", 2048).unwrap();
    k.set("intel_trellis_mma:k_stripes_small", 2).unwrap();
    let t = DenseTune::of(&k);
    assert_eq!(stripe_count(&t, 2560, 4096, 1), 8);
    assert_eq!(stripe_count(&t, 1024, 4096, 1), 2);
    assert_eq!(stripe_count(&t, 640, 4096, 1), 2);
    assert_eq!(stripe_count(&t, 1024, 128, 1), 8);
    k.set("intel_trellis_mma:min_wgs", 1).unwrap();
    assert_eq!(stripe_count(&DenseTune::of(&k), 1024, 128, 1), 2);
}

#[test]
fn dense_tile_read_gates() {
    let mut k = Knobs::default();
    assert_eq!(tile_read(&DenseTune::of(&k), 8), 0);
    k.set("intel_trellis_mma:tile_read", 1).unwrap();
    let t = DenseTune::of(&k);
    assert_eq!(
        (tile_read(&t, 8), tile_read(&t, 4), tile_read(&t, 6)),
        (1, 1, 0)
    );
}

#[test]
fn dense_split_keeps_registers() {
    let (text, entry) = dense_meta_stripes(8, 0, 1, 8, 1);
    assert_eq!(entry, "intel_trellis_k8_b0_r1_s8_d2");
    assert!(text.contains("mix_wht128_reg("));
    assert!(text.contains("local float red[8][128];"));
    assert!(text.contains("intel_sub_group_block_read"));
    let arm = text
        .split("kernel void INTEL_TRELLIS_ENTRY(")
        .nth(1)
        .unwrap();
    let arm = arm
        .split("kernel void INTEL_TRELLIS_ENTRY_RED(")
        .next()
        .unwrap();
    assert!(!arm.contains("sa["), "no activation SLM");
    assert_eq!(arm.matches("barrier(").count(), 1, "one barrier");
    let at = text.find("kernel void INTEL_TRELLIS_ENTRY_RED(").unwrap();
    let red = text[at..].split("\n#else").next().unwrap();
    assert!(!red.contains("barrier(") && !red.contains("sm["), "no SLM");
}

#[test]
fn mix_sources_carry_markers() {
    assert!(crate::MIX.contains("kernel void intel_trellis_mix("));
    assert!(crate::MIX.contains("tweight(win >> stsh"));
    assert!(crate::MIX.contains("intel_reqd_sub_group_size(16)"));
    assert!(!crate::MIX.contains("__shfl") && !crate::MIX.contains("hip"));
    assert!(crate::ROUTE.contains("kernel void INTEL_TRELLIS_PTR_GROUP("));
    assert!(PREFILL.contains("kernel void INTEL_TRELLIS_PTR_GROUP("));
}

#[test]
fn mix_flags_pack_posts() {
    assert_eq!(mix_flags(false, false, false, 0), 0);
    assert_eq!(mix_flags(true, true, true, 0), 7);
    assert_eq!(mix_flags(false, false, false, 2), 16);
    assert_eq!(mix_flags(false, false, false, 7), 56);
    assert_eq!(mix_flags(true, false, true, 7), 61);
}

#[test]
fn mix_knobs_read_overrides() {
    let mut k = Knobs::default();
    assert_eq!(MixTune::of(&k).bucket_rows(), 16);
    k.set("intel_trellis_mix:bucket_rows", 4).unwrap();
    assert_eq!(MixTune::of(&k).bucket_rows(), 4);
}

#[test]
fn prefill_tiles_bounded() {
    assert_eq!(max_tiles_bm(8, 72, 16), 8);
    assert_eq!(max_tiles_bm(512, 72, 16), 105);
    assert_eq!((max_tiles_bm(512, 72, 64), max_tiles(512, 72)), (81, 81));
}

#[test]
fn prefill_half_widths() {
    let wide = [4u32, 6, 8];
    let narrow = [2u32, 3, 5, 9, 10, 12];
    assert!(wide.iter().all(|&k2| prefill_half_ok(k2)));
    assert!(narrow.iter().all(|&k2| !prefill_half_ok(k2)));
    // Both forms parse, yet two passes miss their blocks.
    for form in ["trellis_k1p5_pmul1x_f16", "trellis_k4p5_pmul1x_f16"] {
        assert!(
            !prefill_half_ok(parse_book(form).expect("a form").0),
            "{form}"
        );
    }
    assert!(PREFILL.contains("ek == 4u || ek == 6u || ek == 8u"));
}

#[test]
fn prep_scale_forms() {
    let dense = DensePrep {
        rows: 512,
        hidden: 4096,
        k2: 4,
        book: 2,
        x_bf16: false,
        turned: 1,
    };
    assert!(dtr_accepts(&dense, 1, F32_FORM) && !dtr_accepts(&dense, 1, BF16_FORM));
    let plain = DensePrep { turned: 0, ..dense };
    assert!(dtr_accepts(&plain, 1, BF16_FORM));

    let single = SinglePrep {
        total_rows: 512,
        hidden: 4096,
        count: 8,
        su_first: 0,
        repeat: 1,
        x_bf16: false,
        turned: 1,
        k2: 4,
        book: 2,
        pair: false,
    };
    assert!(single_prep_accepts(&single, 2, F32_FORM));
    assert!(!single_prep_accepts(&single, 2, BF16_FORM));
}
