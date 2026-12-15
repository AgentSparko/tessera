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

/// Uniform q7x and mul1-f16 picked entries.
#[test]
fn pre_entries() {
    for (bm, nt) in [(64, 8), (128, 16)] {
        for (k4, tag) in [(3, "k0p75"), (4, "k1"), (5, "k1p25")] {
            let want = format!("ptr_pre{nt}_{tag}_q7x_t");
            assert_eq!(pre_entry_row(bm, false, true, 6, k4)[0], want);
        }
        let want = format!("ptr_pre{nt}_q7x_f16");
        assert_eq!(pre_entry_row(bm, true, true, 6, 4)[0], want);
        let mul1 = [(4, "k2"), (6, "k2"), (8, "k2"), (10, "k10"), (12, "k12")];
        for (k2, pre) in mul1 {
            let want = format!("ptr_pre{nt}_m1f_{pre}");
            assert_eq!(pre_entry_row(bm, true, true, 5, k2)[0], want);
        }
    }
}
