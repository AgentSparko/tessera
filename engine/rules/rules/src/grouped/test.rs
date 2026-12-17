use super::{cuda_source, propose_picked_bf16, round_bf16, sort_cpu, syrk_tiles_cpu};
use tessera_graph::DimName::Rows;
use tessera_graph::Graph;
use tessera_lower::form::{BF16_FORM, F32_FORM};
use tessera_lower::{Backend, Device, Kernel, Pins, Tree, Wants};
use tessera_rule_cases::testing::fixed_src;
use tessera_testkit::Noise;
use tessera_testkit::graphs::picked_ffn;
/// Tree of `g` at `rows`, with `pins` and knob `specs`.
fn pinned_tree<'a>(g: &'a Graph, rows: u64, pins: Pins, specs: &[&str]) -> Tree<'a> {
    let dev = Device::default().pinned(pins);
    let (parts, r) = (dev.division(), [(Rows, rows)]);
    let mut tree = Tree::upto(g, 0, Wants::ALL, &r, &[], &dev.pins, dev.kept, &parts, 0).unwrap();
    for s in specs {
        tree.knobs.parse(s).unwrap();
    }
    tree
}
/// The CUDA text of `k`.
fn text(k: &dyn Kernel) -> &'static str {
    fixed_src(k.source(), Backend::Cuda)
}
#[test]
fn calib_cuda_entries() {
    let src = cuda_source();
    for entry in [
        "calib_sort_hist(",
        "calib_sort_prefix(",
        "calib_sort_scatter(",
        "calib_syrk_bf16(",
        "calib_syrk_f32(",
    ] {
        assert!(src.contains(entry), "missing {entry}");
    }
    for p in ["pbf16_gemm", "pbf16_gemm_bm64", "pbf16_gu", "pbf16_gu_bm64"] {
        for o in ["bf16", "f32"] {
            let entry = format!("{p}_bf16_{o}");
            assert!(src.contains(&entry), "missing {entry}");
        }
    }
}
#[test]
fn calib_syrk_accuracy() {
    let mut rng = Noise(42);
    let (rows, top_k, experts, dim, tile) = (12usize, 2usize, 4usize, 8usize, 4usize);
    let x: Vec<f32> = (0..rows * dim).map(|_| round_bf16(rng.draw())).collect();
    let ids: Vec<u32> = (0..rows * top_k)
        .map(|i| ((i * 3 + 1) % experts) as u32)
        .collect();
    let (offsets, perm, counts) = sort_cpu(&ids, experts, 0);
    assert_eq!(counts.iter().sum::<i64>() as usize, rows * top_k);
    let tiles = (dim / tile) * (dim / tile + 1) / 2;
    let mut acc1 = vec![0.0f64; experts * tiles * tile * tile];
    syrk_tiles_cpu(&x, &perm, &offsets, dim, tile, top_k, &mut acc1);
    // Check packed tiles against float64 reference.
    for e in 0..experts {
        let mut ref64 = vec![0.0f64; dim * dim];
        for (pick, &eid) in ids.iter().enumerate() {
            if eid as usize != e {
                continue;
            }
            let r = pick / top_k;
            for i in 0..dim {
                for j in 0..dim {
                    ref64[i * dim + j] += f64::from(x[r * dim + i]) * f64::from(x[r * dim + j]);
                }
            }
        }
        let mut tidx = 0usize;
        for br in 0..(dim / tile) {
            for bc in br..(dim / tile) {
                let base = (e * tiles + tidx) * tile * tile;
                for lr in 0..tile {
                    for lc in 0..tile {
                        let got = acc1[base + lr * tile + lc];
                        let want = ref64[(br * tile + lr) * dim + (bc * tile + lc)];
                        assert!((got - want).abs() < 1e-4, "e={e} ({br},{bc}) {got} {want}");
                    }
                }
                tidx += 1;
            }
        }
    }
}
fn moe_graph(fused: bool) -> Graph {
    picked_ffn(64, [256, 8, 6144, 2048], fused, false)
}
#[test]
fn picked_bf16_selection() {
    let mxfp8 = tessera_lower::form::named("mxfp8").unwrap();
    for (fused, act_form, out_form, want_entry) in [
        (false, BF16_FORM, BF16_FORM, "pbf16_gemm_bf16_bf16"),
        (true, BF16_FORM, BF16_FORM, "pbf16_gu_bf16_bf16"),
        (false, F32_FORM, F32_FORM, "pbf16_gemm_f32_f32"),
        (false, F32_FORM, BF16_FORM, "pbf16_gemm_f32_bf16"),
        (true, F32_FORM, F32_FORM, "pbf16_gu_f32_f32"),
        (true, F32_FORM, BF16_FORM, "pbf16_gu_f32_bf16"),
    ] {
        let g = moe_graph(fused);
        for (w_form, want_smem) in [(BF16_FORM, 41_472), (mxfp8, 45_568)] {
            let pins = Pins::all(w_form).activations(act_form).outputs(out_form);
            let tree = pinned_tree(&g, 16, pins, &[]);
            let drafts =
                propose_picked_bf16(&tree, tree.outputs[0].0).expect("matches picked_bf16");
            assert_eq!(drafts.len(), 4);
            let (source, src) = (drafts[3].kernel.source(), text(&*drafts[3].kernel));
            assert_eq!(source.entry(), want_entry);
            assert_eq!(src.contains("PBF16_W_MXFP8 1"), w_form.name() == "mxfp8");
            assert_eq!(drafts[3].kernel.needs().group_bytes, want_smem);
            let load = drafts[3].kernel.load(0).expect("gemm_load");
            assert!(load.trip.loads > 0.0 && load.trip.width == 16.0);
            assert_eq!(load.trip.e4m3 > 0.0, w_form.name() == "mxfp8");
        }
    }
    for (n, tiles) in [(64u64, 1usize), (192, 2), (1856, 15)] {
        let g = picked_ffn(64, [8, 4, 256, n], false, false);
        for wf in [BF16_FORM, mxfp8] {
            let t = pinned_tree(&g, 16, Pins::all(wf), &[]);
            let drafts = propose_picked_bf16(&t, t.outputs[0].0).unwrap();
            let ld = drafts[3].kernel.load(0).unwrap();
            assert_eq!(ld.threads / ld.group, tiles * 8);
        }
    }
}
fn build_tree<'a>(g: &'a Graph, rows: u64, chip: &str, specs: &[&str]) -> Tree<'a> {
    let bf = BF16_FORM;
    let pins = Pins::all(bf).activations(bf).outputs(bf);
    let mut tree = pinned_tree(g, rows, pins, specs);
    tree.chip = chip.into();
    tree
}
#[test]
fn picked_bf16_knobs() {
    let plain = moe_graph(false);
    let fused = moe_graph(true);
    // Scope `rows=` resolves against plan rows (16).
    for (rows, hit) in [("65..256", true), ("1..64,chip=sm_120", false)] {
        let sp = format!("picked_bf16:min_rows_per_expert=1,rows={rows}");
        let t = build_tree(&plain, 16, "sm_120", &[&sp]);
        let matched = propose_picked_bf16(&t, t.outputs[0].0).is_some();
        assert_eq!(matched, hit, "{sp}");
    }
    // Density BM threshold and explicit BM with scoped qualifiers.
    let bm128 = "bm128_rows_per_expert=1,rows=16..16,chip=sm_120";
    for (g, chip, spec, want, want_smem) in [
        (&plain, "sm_120", "", "gemm", 41_472),
        (&plain, "sm_121", "", "gemm_bm64", 30_976),
        (&plain, "sm_120", bm128, "gemm_bm64", 30_976),
        (&fused, "sm_120", "bm=64,chip=sm_120", "gu_bm64", 30_976),
        (&fused, "sm_120", "bm=64,chip=sm_90", "gu", 41_472),
    ] {
        let full = (!spec.is_empty()).then(|| format!("picked_bf16:{spec}"));
        let specs: Vec<&str> = full.as_deref().into_iter().collect();
        let tree = build_tree(g, 16, chip, &specs);
        let drafts = propose_picked_bf16(&tree, tree.outputs[0].0).expect("matches");
        let entry = format!("pbf16_{want}_bf16_bf16");
        assert_eq!(drafts[3].kernel.source().entry(), entry);
        assert_eq!(drafts[3].kernel.needs().group_bytes, want_smem);
    }
    // Sort and GEMM occupancy defines respect scope qualifiers.
    let defs = [
        "picked_bf16:hist_min_blocks=3,rows=16..16,chip=sm_120",
        "picked_bf16:prefix_min_blocks=2,rows=16..16,chip=sm_120",
        "picked_bf16:scatter_min_blocks=6,rows=16..16,chip=sm_120",
        "picked_bf16:min_blocks=3,rows=16..16,chip=sm_120",
        "picked_bf16:group_m=4,rows=16..16,chip=sm_120",
    ];
    let hit = build_tree(&plain, 16, "sm_120", &defs);
    let h = propose_picked_bf16(&hit, hit.outputs[0].0).expect("hit");
    for (i, def) in [
        (0, "PBF16_HIST_MIN_BLOCKS 3"),
        (1, "PBF16_PREFIX_MIN_BLOCKS 2"),
        (2, "PBF16_SCATTER_MIN_BLOCKS 6"),
        (3, "PBF16_MIN_BLOCKS 3"),
        (3, "PBF16_GM 4"),
    ] {
        assert!(text(&*h[i].kernel).contains(def), "{def}");
    }
    let other = build_tree(&plain, 16, "sm_90", &defs);
    let o = propose_picked_bf16(&other, other.outputs[0].0).expect("other");
    for d in &o {
        assert!(std::ptr::eq(text(&*d.kernel), cuda_source()));
    }
}
#[test]
fn picked_mx8_tc_selection() {
    use tessera_lower::Compute::{Bf16, Exact};
    let mxfp8 = tessera_lower::form::named("mxfp8").unwrap();
    let rpe0 = Some("picked_bf16:mx8_tc_min_rpe=0");
    let off = Some("picked_bf16:mx8_tc=0");
    for fused in [false, true] {
        let g = picked_ffn(128, [8, 4, 256, 128], fused, false);
        for (rows, chip, comp, sp, tc, smem) in [
            (96, "sm_121", Bf16, None, true, 33_536),
            (96, "sm_120", Bf16, None, true, 42_496),
            (64, "sm_121", Bf16, None, false, 41_216),
            (64, "sm_121", Bf16, rpe0, true, 33_536),
            (96, "sm_121", Bf16, off, false, 41_216),
            (96, "sm_121", Exact, None, false, 41_216),
            (96, "sm_90", Bf16, None, false, 45_568),
        ] {
            let pins = Pins::all(mxfp8).activations(BF16_FORM).outputs(BF16_FORM);
            let mut t = pinned_tree(&g, rows, pins, sp.as_slice());
            (t.chip, t.compute) = (chip.into(), comp);
            let d = &propose_picked_bf16(&t, t.outputs[0].0).unwrap()[3].kernel;
            assert_eq!(text(&**d).contains("PBF16_MX8_TC 1"), tc);
            assert_eq!((d.needs().mxfp8_tile, d.needs().group_bytes), (tc, smem));
            assert_eq!(d.load(0).unwrap().trip.e4m3 == 0.0, tc);
        }
    }
}
