use super::moe_decode::{dec_pick, push_dec_prune};
use super::moe_prefill::{pf_pick, push_pf_prune};
use super::moe_split::{
    DecodeKnobs, PickedTrellisReduce, PickedTrellisSplit, pre_entry_row, reduce_load, split_load,
};
use tessera_lower::form::named;
use tessera_lower::sites::Coded;

fn sample_site(turned: bool, post: u32, bf16: [bool; 3]) -> Coded {
    let [x_bf16, y_bf16, o_bf16] = bf16;
    Coded {
        rows: 8,
        n: 1024,
        k: 2048,
        count: 8,
        repeat: 4,
        first: 0,
        su_first: 0,
        sv_first: 0,
        turned,
        post,
        cap: 0.0,
        form: named("trellis_k3_pmcgx").unwrap(),
        x_bf16,
        y_bf16,
        o_bf16,
    }
}
#[test]
fn split_reduce_load_stages() {
    let sk_u = PickedTrellisSplit {
        site: sample_site(false, 0, [false; 3]),
        bits: 3,
        book: 2,
        ks: 2,
        dk: DecodeKnobs {
            chunk: None,
            min_blocks: Some(8),
            gen_min_blocks: Some(13),
            evict: None,
            pf_min_blocks: None,
        },
    };
    let split = |site| split_load(&PickedTrellisSplit { site, ..sk_u }, 0).unwrap();
    let lu = split(sk_u.site);
    assert_eq!((lu.reads.len(), lu.written), (3, (4 * 8 * 1024 * 2) as f64));
    let (t0, t2) = (
        sample_site(true, 0, [true, false, false]),
        sample_site(true, 2, [true; 3]),
    );
    let (lt0, lt2) = (split(t0), split(t2));
    // Producer reads X, W, IDs, and SU only.
    assert_eq!(
        (lt0.reads.len(), &lt0.reads, lt0.written),
        (4, &lt2.reads, lt2.written)
    );
    // Reduce reads partials, IDs, SV, and post extra.
    let base = PickedTrellisReduce {
        site: sk_u.site,
        ks: 2,
        min_blocks: None,
    };
    let red = |site| reduce_load(&PickedTrellisReduce { site, ..base }, 0).unwrap();
    let (r0, r2, r7) = (red(t0), red(t2), red(sample_site(true, 7, [true; 3])));
    assert_eq!((r0.reads.len(), r2.reads.len(), r7.reads.len()), (3, 4, 4));
    let (f32_b, bf_b) = ((4 * 8 * 1024) as f64, (2 * 8 * 1024) as f64);
    assert_eq!((r0.written, r2.written, r7.written), (f32_b, bf_b, bf_b));
    assert_eq!((r2.reads[3], r7.reads[3]), (bf_b, bf_b));
}
const PF_SLOTS: [&str; 5] = ["pf_fc1", "pf_fc1f1", "pf_fc1f2", "pf_dn1", "pf_dn2"];
fn chk_prune(defs: &[(&str, usize)], pfx: &str, book: usize, k2: u32, want_k: Option<usize>) {
    let g = |s| {
        defs.iter()
            .find(|d| d.0 == format!("{pfx}_{s}"))
            .map(|d| d.1)
    };
    let want = (Some(book), Some(k2 as usize), want_k);
    assert_eq!((g("ONLY_BOOK"), g("ONLY_K2"), g("ONLY_K")), want);
}
/// Uniform q7x and mul1-f16 decode, prefill, and picked entries.
#[test]
fn book_entries() {
    let chk_dec = |book: u32, k2: u32, tag: &str, want_k: Option<usize>| {
        for (slot, kind) in ["fc1", "down_s", "down_d"].iter().enumerate() {
            let (e, gen_k2, _) = dec_pick(slot, &[(k2, book); 3]);
            assert_eq!(
                (e, gen_k2),
                (format!("dec_{kind}_{tag}_v3").as_str(), false)
            );
            let mut d = Vec::new();
            push_dec_prune(&mut d, e);
            chk_prune(&d, "DEC", book as usize, k2, want_k);
        }
    };
    let chk_pf = |book: u32, k2: u32, mx8: bool, tag: &str, want_k: Option<usize>| {
        for (slot, pfx) in PF_SLOTS.iter().enumerate() {
            let (e, gen_k2, _) = pf_pick(slot, &[(k2, book); 3], mx8, 64);
            assert_eq!((e, gen_k2), (format!("{pfx}_{tag}").as_str(), false));
            let mut d = Vec::new();
            push_pf_prune(&mut d, e);
            chk_prune(&d, "PF", book as usize, k2, want_k);
        }
    };
    for (k4, tag) in [(3, "k0p75"), (4, "k1"), (5, "k1p25")] {
        chk_dec(6, k4, &format!("{tag}_q7x"), None);
        for (mx8, sfx) in [(true, ""), (false, "_f16")] {
            chk_pf(6, k4, mx8, &format!("{tag}_q7x{sfx}"), None);
        }
        for (bm, nt) in [(64, 8), (128, 16)] {
            let want = format!("ptr_pre{nt}_{tag}_q7x_t");
            assert_eq!(pre_entry_row(bm, false, true, 6, k4)[0], want);
        }
    }
    assert_eq!(dec_pick(0, &[(3, 6), (5, 6), (4, 6)]).0, "dec_fc1_q7x_v3");
    for (bm, nt) in [(64, 8), (128, 16)] {
        let want = format!("ptr_pre{nt}_q7x_f16");
        assert_eq!(pre_entry_row(bm, true, true, 6, 4)[0], want);
    }
    for (k2, tag, pk2, pre) in [
        (4u32, "k2", "k2", "m1f_k2"),
        (6, "k3", "k2", "m1f_k2"),
        (8, "k4", "k2", "m1f_k2"),
        (10, "k5", "k5", "m1f_k10"),
        (12, "k6", "k6", "m1f_k12"),
    ] {
        let wk = Some((k2 / 2) as usize);
        chk_dec(5, k2, &format!("{tag}_mul1_f16"), wk);
        chk_pf(5, k2, true, &format!("{tag}_mul1f"), wk);
        for (slot, pfx) in PF_SLOTS.iter().enumerate() {
            let want = format!("{pfx}_{pk2}");
            assert_eq!(pf_pick(slot, &[(k2, 5); 3], false, 64).0, want);
        }
        for (bm, nt) in [(64, 8), (128, 16)] {
            let want = format!("ptr_pre{nt}_{pre}");
            assert_eq!(pre_entry_row(bm, true, true, 5, k2)[0], want);
        }
    }
    for (codes, want) in [
        (&[(12, 5), (10, 5)][..], "dec_fc1_k6_gen_v3"),
        (&[(10, 5), (8, 3)], "dec_fc1_k5_gen_v3"),
        (&[(8, 5), (6, 5)], "dec_fc1_k2_gen_v3"),
    ] {
        assert_eq!(dec_pick(0, codes).0, want);
    }
}
