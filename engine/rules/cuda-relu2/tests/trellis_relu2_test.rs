//! Tests for fused CUDA decode ReLU^2 MoE.

mod common;

use common::{R2Cfg, entry_of, ergo_moe_graph, l2, r2_device, r2_knobs, rel_l2, shard4};
use tessera_cuda_relu2 as _;
use tessera_device::{Backend, flatten_for};
use tessera_graph::DimName::Rows;
use tessera_graph::{Graph, MoeShard};
use tessera_interp::{Tensor, run};
use tessera_lower::form::named;
use tessera_lower::{Arg, Compute, Device, Knobs, Limits, Plan, Platform, Weight, lower};
use tessera_mem::trellis;
use tessera_rule_cases::testing::cuda::{cuda_runner, find_step, step_text};
use tessera_rule_cases::testing::{names, scope};
use tessera_rules as _;
use tessera_run::open;
use tessera_testkit::{Noise, cosine_f32, max_abs_diff};

fn gpu_plat(arch: &str, name: &str, units: usize, bw: f64, mx8: bool) -> Platform {
    let limits = Limits {
        group_bytes: 48 * 1024,
        dynamic_group_bytes: 99 * 1024,
        ..Limits::assumed()
    };
    let mut plat = Platform::host(limits);
    (plat.backend, plat.arch, plat.name) = ("cuda".into(), arch.into(), name.into());
    (plat.units, plat.bandwidth) = (units, bw);
    plat.row.as_mut().unwrap().mxfp8_tile = mx8.then_some([16, 8, 32]);
    plat
}

const R2_DEC: &str = "picked_trellis_relu2_decode";
const K2: &str = "trellis_k2_mul1";

fn k2_dev(plat: &Platform, ranks: usize, rank: u32) -> Device {
    r2_device(plat, [K2, K2], true, Compute::Bf16, ranks, rank)
}

const UP: &str = "picked_trellis_r2_dec_up";
const DN: &str = "picked_trellis_r2_dec_down";
const GRP: &str = "picked_trellis_r2_pf_group";

fn gb10() -> Platform {
    gpu_plat("sm_121", "NVIDIA GB10", 48, 273e9, true)
}

/// Up split-k and the k2 entries of both steps.
fn assert_dec_k2(plan: &Plan, split_k: usize, [up, dn]: [&str; 2], tag: &str) {
    assert_eq!(find_step(plan, UP).kernel.sizes()[3], split_k, "{tag}");
    let want = [up, dn].map(|e| format!("r2c_dec_{e}_k2_mul1"));
    assert_eq!([entry_of(plan, UP), entry_of(plan, DN)], want, "{tag}");
}

fn assert_dec_picked(plan: &Plan, grouped: Option<bool>, tag: &str) {
    let ns = names(plan);
    assert!(ns.contains(&UP) && ns.contains(&DN), "{tag}: {ns:?}");
    if let Some(g) = grouped {
        assert_eq!(ns.contains(&GRP), g, "{tag}: {ns:?}");
    }
    assert!(
        !ns.iter()
            .any(|n| n.starts_with("picked_trellis_mma") || n.starts_with("picked_trellis_pre")),
        "{tag}: unfused trellis step remained in {ns:?}"
    );
}

#[test]
fn dec_ergo_shards() {
    let base = ergo_moe_graph(R2Cfg::ergo());
    let (tp, ep) = (shard4(&base, MoeShard::Tp), shard4(&base, MoeShard::Ep));
    let plats = [
        ("gb10", gb10()),
        (
            "sm120",
            gpu_plat("sm_120", "NVIDIA sm_120", 170, 1792e9, true),
        ),
    ];
    for (pname, plat) in plats {
        for (sname, g, rank) in [("ep-r0", &ep, 0u32), ("ep-r1", &ep, 1)] {
            let dev = k2_dev(&plat, 4, rank);
            for (rows, grouped, want_sk, want) in [
                (1u64, false, 3usize, ["up", "dn1"]),
                (2, true, 3, ["up", "dn1"]),
                (4, true, 3, ["up", "dn1"]),
                (8, true, 3, ["up", "dn1"]),
                (32, true, 1, ["up2", "dn1"]),
                (72, true, 1, ["up2", "dn2"]),
            ] {
                let tag = format!("{pname}/{sname}/r={rows}");
                let plan = lower(g, 0, &[(Rows, rows)], &dev).unwrap();
                assert_dec_picked(&plan, Some(grouped), &tag);
                assert_dec_k2(&plan, want_sk, want, &tag);
                if matches!(rows, 2 | 4) {
                    assert_eq!(find_step(&plan, GRP).kernel.sizes()[2], 4, "{tag}");
                }
                let want_small = pname == "gb10" && rows <= 4;
                for s in [UP, DN] {
                    let pre: Vec<_> = step_text(find_step(&plan, s))
                        .lines()
                        .take_while(|l| l.starts_with("#define "))
                        .collect();
                    for def in ["#define R2_DEC_EVICT 1", "#define R2_DEC_K2_BLK 2"] {
                        assert_eq!(pre.contains(&def), want_small, "{tag}/{s}/{def}");
                    }
                }
            }
            let over: &[u64] = if pname == "gb10" {
                &[289, 290, 512]
            } else {
                &[73, 74, 191, 192]
            };
            if pname == "gb10" {
                for rows in [128u64, 256, 288] {
                    assert_dec_picked(
                        &lower(g, 0, &[(Rows, rows)], &dev).unwrap(),
                        Some(true),
                        &format!("{pname}/{sname}/r={rows}"),
                    );
                }
            }
            assert_over_prefill(g, &dev, over, &format!("{pname}/{sname}"));
            let ex_dev = r2_device(&plat, [K2, K2], false, Compute::Exact, 4, rank);
            for rows in [1u64, 72] {
                assert!(
                    !names(&lower(g, 0, &[(Rows, rows)], &ex_dev).unwrap())
                        .contains(&"picked_trellis_r2_dec_up"),
                    "{pname}/{sname}/exact/r={rows}"
                );
            }
        }

        let tp_dev = k2_dev(&plat, 4, 0);
        let tp_rows: &[(u64, bool)] = if pname == "gb10" {
            &[(1, false), (4, true)]
        } else {
            &[(4, true), (8, true), (32, true), (72, true)]
        };
        for &(rows, grouped) in tp_rows {
            let tag = format!("{pname}/tp-r0/r={rows}");
            assert_dec_picked(
                &lower(&tp, 0, &[(Rows, rows)], &tp_dev).unwrap(),
                Some(grouped),
                &tag,
            );
        }
        let tp_over: &[u64] = if pname == "gb10" {
            &[289, 290, 512]
        } else {
            &[73, 74, 191, 192]
        };
        assert_over_prefill(&tp, &tp_dev, tp_over, &format!("{pname}/tp-r0"));
    }
    // Non-k2_mul1 formats keep the base max_rows=72 cap on sm_121.
    let k3_dev = r2_device(&gb10(), ["trellis_k3_mul1"; 2], true, Compute::Bf16, 4, 0);
    assert_over_prefill(&ep, &k3_dev, &[73, 74], "gb10/k3/ep-r0");
}

/// Rows over the decode cap take the prefill path.
fn assert_over_prefill(g: &Graph, dev: &Device, rows_list: &[u64], tag: &str) {
    for &rows in rows_list {
        let ns = names(&lower(g, 0, &[(Rows, rows)], dev).unwrap());
        let ok = !ns.contains(&UP) && ns.contains(&"picked_trellis_r2_pf_up");
        assert!(ok, "{tag}/r={rows}: {ns:?}");
    }
}

#[test]
fn dec_dual_up() {
    let dev = k2_dev(&gb10(), 1, 0);

    // Chunks=12 (ffn=1536) enables dual_up when split_k=1.
    let g12 = ergo_moe_graph(R2Cfg::new(64, 8, 2048, 1536, true, true, false));
    let mut dual_dev = dev.clone();
    dual_dev.knobs = r2_knobs(R2_DEC, &[("up_split_k", 1)]);
    let p12 = lower(&g12, 0, &[(Rows, 4)], &dual_dev).unwrap();
    assert_eq!(names(&p12), vec![GRP, UP, DN]);
    assert_eq!(entry_of(&p12, UP), "r2c_dec_up2_k2_mul1");

    let g = ergo_moe_graph(R2Cfg {
        with_tail: false,
        ..R2Cfg::small()
    });
    let p_grp = lower(&g, 0, &[(Rows, 16)], &dev).unwrap();
    assert_eq!(names(&p_grp), vec![GRP, UP, DN]);
    assert_eq!(entry_of(&p_grp, UP), "r2c_dec_up_k2_mul1");

    let mut ungrp = dev.clone();
    ungrp.knobs = r2_knobs(R2_DEC, &[("group_min_rows", 17)]);
    assert_eq!(
        names(&lower(&g, 0, &[(Rows, 16)], &ungrp).unwrap()),
        vec![UP, DN]
    );
}

#[test]
fn dec_ergo_split_k() {
    let ep = shard4(&ergo_moe_graph(R2Cfg::ergo()), MoeShard::Ep);
    let dev = k2_dev(&gb10(), 4, 0);
    let cases = [
        (5u64, 3usize, ["up", "dn1"]),
        (9, 3, ["up", "dn1"]),
        (16, 3, ["up", "dn1"]),
        (20, 3, ["up", "dn1"]),
        (24, 3, ["up", "dn1"]),
        (40, 1, ["up2", "dn1"]),
        (64, 1, ["up2", "dn2"]),
    ];
    for (rows, want_sk, want) in cases {
        let p = lower(&ep, 0, &[(Rows, rows)], &dev).unwrap();
        let tag = format!("gb10/ep-r0/r={rows}");
        assert_dec_picked(&p, Some(rows > 1), &tag);
        assert_dec_k2(&p, want_sk, want, &tag);
    }
    for (label, hidden, ffn) in [
        ("blk_per_lt_12", 1024, 4096),
        ("active_base_gt_1024", 8192, 6144),
    ] {
        let g = ergo_moe_graph(R2Cfg {
            hidden,
            ffn,
            ..R2Cfg::ergo()
        });
        let p = lower(&shard4(&g, MoeShard::Ep), 0, &[(Rows, 24)], &dev).unwrap();
        assert_eq!(
            find_step(&p, UP).kernel.sizes()[3],
            1,
            "gb10/ep-r0/r=24/{label}"
        );
    }
}

#[test]
fn dec_format_guards() {
    let sm89 = gpu_plat("sm_89", "NVIDIA sm_89", 128, 1008e9, false);
    let plats = [("gb10", gb10()), ("sm89", sm89)];
    let forms = [
        (K2, K2),
        ("trellis_k3_mul1", "trellis_k3_mul1"),
        ("trellis_k4_mul1", "trellis_k4_mul1"),
        ("trellis_k3_pmcgx", "trellis_k3_pmcgx"),
        ("trellis_k4_pmcgx", "trellis_k4_pmcgx"),
        (K2, "trellis_k3_pmcgx"),
        ("trellis_k1p5_pmcgx", "trellis_k1p5_pmcgx"),
    ];
    for (signs_in, signs_out) in [(true, true), (true, false), (false, true), (false, false)] {
        let g = ergo_moe_graph(R2Cfg {
            signs_in,
            signs_out,
            ..R2Cfg::small()
        });
        for &(uf, df) in &forms {
            for bf16 in [false, true] {
                for &(pn, ref plat) in &plats {
                    let dev = r2_device(plat, [uf, df], bf16, Compute::Bf16, 1, 0);
                    let p = lower(&g, 0, &[(Rows, 16)], &dev).unwrap();
                    assert_dec_picked(&p, Some(true), &format!("{pn}/{uf}/{df}/{bf16}"));
                }
            }
        }
    }

    let plat = gb10();
    let g_extra = ergo_moe_graph(R2Cfg {
        extra_relu_reader: true,
        ..R2Cfg::small()
    });
    let dev = k2_dev(&plat, 1, 0);
    for r in [1u64, 4, 32] {
        assert!(
            !names(&lower(&g_extra, 0, &[(Rows, r)], &dev).unwrap())
                .contains(&"picked_trellis_r2_dec_up")
        );
    }

    let g = ergo_moe_graph(R2Cfg::small());
    for (uf, df, bf16) in [
        (K2, K2, false),
        (K2, K2, true),
        ("trellis_k1p5_pmcgx", "trellis_k1p5_pmcgx", true),
    ] {
        let dev_exact = r2_device(&plat, [uf, df], bf16, Compute::Exact, 1, 0);
        for rows in [1u64, 16] {
            assert!(
                !names(&lower(&g, 0, &[(Rows, rows)], &dev_exact).unwrap())
                    .contains(&"picked_trellis_r2_dec_up"),
                "exact/{uf}/{df}/{bf16}/r={rows}"
            );
        }
    }

    let mut kn = Knobs::default();
    for (k, v) in [
        ("picked_trellis_decode:max_rows", 1),
        ("picked_trellis_relu2_decode:group_min_rows", 2),
        ("picked_trellis_relu2_decode:dual_ob_min_rows", 2),
        ("picked_trellis_relu2_decode:dual_up", 1),
        ("picked_trellis_relu2_decode:up_split_k", 1),
    ] {
        kn.set(k, v).unwrap();
    }
    let mut kdev = dev.clone();
    kdev.knobs = kn;
    let kp = lower(&g, 0, &[(Rows, 2)], &kdev).unwrap();
    assert_dec_picked(&kp, Some(true), "knobs");
    assert_eq!(entry_of(&kp, UP), "r2c_dec_up2_k2_mul1");
    assert_eq!(entry_of(&kp, DN), "r2c_dec_dn2_k2_mul1");
}

/// At 8 rows, only sm_120 hands K2 plain forms over.
#[test]
fn dec_k2_plain_handoff() {
    let g = ergo_moe_graph(R2Cfg::new(64, 2, 256, 256, true, true, true));
    let sm120 = gpu_plat("sm_120", "NVIDIA sm_120", 170, 1792e9, true);
    for (plat, want) in [(sm120, "picked_trellis_decode"), (gb10(), R2_DEC)] {
        let dev = r2_device(&plat, ["trellis_k1p5_pmcgx"; 2], true, Compute::Bf16, 1, 0);
        let plan = lower(&g, 0, &[(Rows, 8)], &dev).unwrap();
        let rules: Vec<_> = plan.steps.iter().map(|s| s.rule).collect();
        assert!(rules.contains(&want), "{}: {rules:?}", plat.arch);
    }
}

#[test]
fn dec_flatten_symbols() {
    let dec = flatten_for(
        Backend::Cuda,
        "moe_relu2.kernel",
        include_str!("../src/trellis_relu2/decode.cu"),
    );
    let kinds = ["up", "up2", "dn1", "dn2"];
    let forms = [
        "k2_mul1", "k3_mul1", "k4_mul1", "k3_pmcgx", "k4_pmcgx", "gen", "k2_gen",
    ];
    for sym in kinds
        .map(|k| forms.map(|f| format!("r2c_dec_{k}_{f}")))
        .concat()
    {
        assert!(dec.contains(&sym), "missing {sym}");
    }
}

type ParityCase = (usize, bool, &'static [(&'static str, u64)]);

fn run_dec_parity(form_name: &str, k2: usize, bf16_list: &[bool], cases: &[ParityCase]) {
    let Some((settings, plat)) = cuda_runner() else {
        return;
    };
    let g = ergo_moe_graph(R2Cfg::new(4, 2, 256, 256, true, true, false));
    let form = named(form_name).unwrap();
    let mut rng = Noise(23 + k2 as u64);
    let pack = |e: usize, k: usize, n: usize, r: &mut Noise| -> Vec<u8> {
        let raw: Vec<u8> = (0..(e * n * k * k2 / 16))
            .map(|_| (r.word() & 0xFF) as u8)
            .collect();
        trellis::packed(k, n, 0, &raw)
    };
    let rand = |sh: Vec<usize>, r: &mut Noise| -> Tensor {
        let n: usize = sh.iter().product();
        Tensor::f32(sh, (0..n).map(|_| r.draw() * 0.4).collect())
    };
    let (e, h, f) = (4usize, 256usize, 256usize);
    let sg_in = rand(vec![h], &mut rng);
    let up_p = pack(e, h, f, &mut rng);
    let (up_su, up_sv) = (rand(vec![e, h], &mut rng), rand(vec![e, f], &mut rng));
    let dn_p = pack(e, f, h, &mut rng);
    let (dn_su, dn_sv) = (rand(vec![e, f], &mut rng), rand(vec![e, h], &mut rng));
    let up_w = Tensor::f32(vec![e, f, h], form.unpack_all(&up_p));
    let dn_w = Tensor::f32(vec![e, h, f], form.unpack_all(&dn_p));
    let sg_out = rand(vec![h], &mut rng);
    let ref_w = vec![sg_in, up_w, up_su, up_sv, dn_w, dn_su, dn_sv, sg_out];

    for &bf16 in bf16_list {
        let base_dev = r2_device(&plat, [form_name, form_name], bf16, Compute::Bf16, 1, 0);
        for &(rows, grouped, overrides) in cases {
            let mut dev = base_dev.clone();
            for &(k, v) in overrides {
                dev.knobs.set(k, v).unwrap();
            }
            let plan = lower(&g, 0, &[(Rows, rows as u64)], &dev).unwrap();
            assert_dec_picked(
                &plan,
                Some(grouped),
                &format!("{form_name}/{bf16}/{rows}/{grouped}"),
            );
            let mut runner = open(plan, &settings).unwrap();
            for (i, w) in ref_w.iter().enumerate() {
                match i {
                    1 => runner.load_weight(1, &Weight::Packed(form, up_p.clone())),
                    4 => runner.load_weight(4, &Weight::Packed(form, dn_p.clone())),
                    _ => runner.load(i as u32, w.view()),
                }
                .unwrap();
            }
            let x = rand(vec![rows, h], &mut rng);
            let ids_v: Vec<u32> = (0..rows * 2).map(|i| (i % e) as u32).collect();
            let ids = Tensor::u32(vec![rows, 2], ids_v);
            let got = runner.run(&[x.view(), ids.view()]).unwrap();
            let want = run(&g, &ref_w, 0, &[x, ids]).unwrap();
            let (g_f, w_f) = (got[0].floats().unwrap(), want[0].floats().unwrap());
            let cos = cosine_f32(g_f, w_f);
            let err = max_abs_diff(g_f, w_f);
            let lim = if bf16 { 5e-2 } else { 5e-3 };
            let (wl, rl) = (l2(w_f), rel_l2(g_f, w_f));
            let rlim = if bf16 { 5e-2 } else { 1e-2 };
            assert!(
                cos > 0.999 && err < lim && wl > 0.0 && rl < rlim,
                "{form_name} bf16={bf16} r={rows} g={grouped} cos={cos} err={err} rel={rl}"
            );
        }
    }
}

#[test]
fn dec_cuda_parity() {
    run_dec_parity(
        K2,
        4,
        &[false, true],
        &[
            (
                16,
                false,
                &[
                    ("picked_trellis_relu2_decode:group_min_rows", 17),
                    ("picked_trellis_relu2_decode:dual_ob_min_rows", 17),
                    ("picked_trellis_relu2_decode:up_split_k", 2),
                ],
            ),
            (
                4,
                true,
                &[
                    ("picked_trellis_decode:max_rows", 1),
                    ("picked_trellis_relu2_decode:dual_up", 1),
                ],
            ),
            (16, true, &[]),
        ],
    );
    run_dec_parity(
        "trellis_k2p5_pmul1x_f16",
        5,
        &[true],
        &[
            (
                16,
                false,
                &[
                    ("picked_trellis_relu2_decode:group_min_rows", 17),
                    ("picked_trellis_relu2_decode:dual_ob_min_rows", 17),
                    ("picked_trellis_relu2_decode:up_split_k", 2),
                ],
            ),
            (
                4,
                true,
                &[
                    ("picked_trellis_decode:max_rows", 1),
                    ("picked_trellis_relu2_decode:up_split_k", 2),
                    ("picked_trellis_relu2_decode:dual_ob_min_rows", 17),
                ],
            ),
            (
                16,
                true,
                &[
                    ("picked_trellis_decode:max_rows", 1),
                    ("picked_trellis_relu2_decode:up_split_k", 1),
                    ("picked_trellis_relu2_decode:dual_up", 1),
                    ("picked_trellis_relu2_decode:dual_ob_min_rows", 2),
                ],
            ),
        ],
    );
    for (form, k2) in [
        ("trellis_k2_mul1_f16", 4usize),
        ("trellis_k3_mul1_f16", 6),
        ("trellis_k4_mul1_f16", 8),
        ("trellis_k5_mul1_f16", 10),
        ("trellis_k6_mul1_f16", 12),
    ] {
        run_dec_parity(
            form,
            k2,
            &[true],
            &[
                (16, true, &[]),
                (
                    16,
                    true,
                    &[
                        ("picked_trellis_relu2_decode:dual_up", 1),
                        ("picked_trellis_relu2_decode:dual_ob_min_rows", 1),
                    ],
                ),
            ],
        );
    }
}

#[test]
fn dec_mul1_f16_metadata() {
    let (g, plat) = (ergo_moe_graph(R2Cfg::small()), gb10());
    let forms = [
        ("trellis_k2_mul1_f16", 4u32, 12_288usize, 24_576usize),
        ("trellis_k3_mul1_f16", 6, 16_384, 32_768),
        ("trellis_k4_mul1_f16", 8, 20_480, 20_480),
        ("trellis_k5_mul1_f16", 10, 24_576, 24_576),
        ("trellis_k6_mul1_f16", 12, 28_672, 28_672),
    ];
    for (form, k2, single, dual) in forms {
        let dev = r2_device(&plat, [form; 2], true, Compute::Bf16, 1, 0);
        let p = lower(&g, 0, &[(Rows, 16)], &dev).unwrap();
        assert_dec_picked(&p, Some(true), form);
        assert_eq!(
            [entry_of(&p, UP), entry_of(&p, DN)],
            ["r2c_dec_up_k2_gen", "r2c_dec_dn1_k2_gen"],
            "{form}"
        );
        for (name, kind, smem) in [(UP, 1u64, single), (DN, 2, single)] {
            let s = find_step(&p, name);
            let pre: Vec<String> = step_text(s)
                .lines()
                .take_while(|l| l.starts_with("#define "))
                .map(str::to_string)
                .collect();
            for d in [
                format!("#define R2_ONLY_K2 {k2}"),
                "#define R2_ONLY_BOOK 5".into(),
                "#define R2_ONLY_K2_GEN 1".into(),
                format!("#define R2_ONLY_KIND {kind}"),
            ] {
                assert!(pre.contains(&d), "{form}/{name}/{d}: {pre:?}");
            }
            assert_eq!(s.kernel.needs().group_bytes, smem, "{form}/{name}");
            assert_eq!(s.kernel.load(0).unwrap().group_bytes, smem as f64);
        }
        let mut d2 = dev.clone();
        d2.knobs = r2_knobs(
            R2_DEC,
            &[
                ("dual_up", 1),
                ("dual_ob_min_rows", 1),
                ("gen_min_blocks", 3),
            ],
        );
        let p2 = lower(&g, 0, &[(Rows, 16)], &d2).unwrap();
        assert_eq!(
            [entry_of(&p2, UP), entry_of(&p2, DN)],
            ["r2c_dec_up2_k2_gen", "r2c_dec_dn2_k2_gen"],
            "{form}"
        );
        for (name, kind) in [(UP, 4u64), (DN, 3)] {
            let s = find_step(&p2, name);
            assert_eq!(s.kernel.needs().group_bytes, dual, "{form}/{name}/dual");
            assert_eq!(s.kernel.load(0).unwrap().group_bytes, dual as f64);
            let pre: Vec<String> = step_text(s)
                .lines()
                .take_while(|l| l.starts_with("#define "))
                .map(str::to_string)
                .collect();
            assert!(pre.contains(&"#define R2_DEC_GEN_BLK 3".into()));
            assert!(pre.contains(&format!("#define R2_ONLY_KIND {kind}")));
        }
        let sm75 = Platform::preset("cuda", "sm_75").unwrap();
        let d75 = r2_device(&sm75, [form; 2], true, Compute::Bf16, 1, 0);
        let mut ds = d75.clone();
        ds.knobs = r2_knobs(R2_DEC, &[("gen_min_blocks", 3)]);
        let ps = lower(&g, 0, &[(Rows, 16)], &ds).unwrap();
        let mut dd = d75.clone();
        dd.knobs = r2_knobs(
            R2_DEC,
            &[
                ("dual_up", 1),
                ("dual_ob_min_rows", 1),
                ("gen_min_blocks", 3),
            ],
        );
        let pd = lower(&g, 0, &[(Rows, 16)], &dd).unwrap();
        let ws = if matches!(k2, 4 | 6 | 8) { 3 } else { 2 };
        let wd = if k2 == 8 { 3 } else { 2 };
        for (p, w) in [(&ps, ws), (&pd, wd)] {
            let def = format!("#define R2_DEC_GEN_BLK {w}");
            for name in [UP, DN] {
                let pre: Vec<_> = step_text(find_step(p, name))
                    .lines()
                    .take_while(|l| l.starts_with("#define "))
                    .collect();
                assert!(pre.iter().any(|l| *l == def), "{form}/{name}/{w}: {pre:?}");
            }
        }
        if matches!(k2, 4 | 6) {
            let mut du = d75;
            du.knobs = r2_knobs(
                R2_DEC,
                &[("dual_up", 1), ("up_split_k", 2), ("gen_min_blocks", 3)],
            );
            let pu = lower(&g, 0, &[(Rows, 16)], &du).unwrap();
            assert_eq!(entry_of(&pu, UP), "r2c_dec_up_k2_gen", "{form}");
            let pre: Vec<_> = step_text(find_step(&pu, UP))
                .lines()
                .take_while(|l| l.starts_with("#define "))
                .collect();
            assert!(pre.contains(&"#define R2_DEC_GEN_BLK 3"), "{form}: {pre:?}");
        }
    }
}

#[test]
fn dec_shard_fallback_zeros() {
    let ep = shard4(&ergo_moe_graph(R2Cfg::ergo()), MoeShard::Ep);
    let mut dev = k2_dev(&gb10(), 4, 0);
    dev.knobs.set("rms_gather_mix:min_rows", 128).unwrap();
    dev.knobs.set("rms_scale_mix:max_rows", 1).unwrap();
    let plan = lower(&ep, 0, &[(Rows, 16)], &dev).unwrap();
    let ns = names(&plan);
    assert!(ns.contains(&"block_rms"), "{ns:?}");
    let launches = find_step(&plan, DN).launches();
    let Some(Arg::Value(raw)) = launches[0].args.last() else {
        panic!("expected flags value arg");
    };
    let flags = u32::from_le_bytes(raw.as_slice().try_into().unwrap());
    assert_eq!(flags & (1 << 4), 0, "unexpected skip-zero bit: {flags:#x}");
}

#[test]
fn dec_ergo_knobs() {
    let (g, plat) = (ergo_moe_graph(R2Cfg::small()), gb10());
    let inspect = |form: &str, spec: &str| -> [(String, u64, u32); 2] {
        let mut dev = r2_device(&plat, [form; 2], true, Compute::Bf16, 1, 0);
        if !spec.is_empty() {
            dev.knobs.parse(&format!("{R2_DEC}:{spec}")).unwrap();
        }
        let plan = lower(&g, 0, &[(Rows, 16)], &dev).unwrap();
        [UP, DN].map(|name| {
            let step = find_step(&plan, name);
            let pre: Vec<_> = step_text(step)
                .lines()
                .take_while(|l| l.starts_with("#define "))
                .collect();
            let flags = match step.launches()[0].args.last() {
                Some(Arg::Value(raw)) => u32::from_le_bytes(raw.as_slice().try_into().unwrap()),
                _ => panic!("expected flags arg"),
            };
            (pre.join("\n"), step.kernel.load_key().unwrap(), flags)
        })
    };

    // Default keeps the base `decode.cu` prefix defines.
    let def_k2 = inspect("trellis_k2_mul1", "");
    for (pre, _, _) in &def_k2 {
        for m in ["EVICT", "K2_BLK", "K3_BLK", "GEN_BLK"] {
            assert!(!pre.contains(&format!("R2_DEC_{m}")), "{m} in {pre}");
        }
    }
    let (ev0, bm4, bm8) = (
        inspect("trellis_k2_mul1", "evict=0"),
        inspect("trellis_k2_mul1", "bm=4"),
        inspect("trellis_k2_mul1", "bm=8"),
    );
    assert!(ev0[0].0.contains("#define R2_DEC_EVICT 0") && ev0[0].1 != def_k2[0].1);
    assert!(ev0[1].0.contains("#define R2_DEC_EVICT 0") && ev0[1].1 != def_k2[1].1);
    assert!(bm4[0].2 & (1 << 8) != 0 && bm8[0].2 & (1 << 8) == 0 && bm4[0].1 != bm8[0].1);

    // Block overrides (specialized k2_gen lifts the legacy cap of 2).
    for (form, spec, want, both) in [
        ("trellis_k2_mul1", "k2_min_blocks=4", "K2_BLK 4", true),
        ("trellis_k3_mul1", "k3_min_blocks=4", "K3_BLK 4", false),
        ("trellis_k4_mul1", "gen_min_blocks=3", "GEN_BLK 3", false),
        ("trellis_k1p5_pmcgx", "gen_min_blocks=3", "GEN_BLK 3", true),
    ] {
        let (def, got) = (inspect(form, ""), inspect(form, spec));
        let tag = format!("#define R2_DEC_{want}");
        assert!(!def[0].0.contains(&tag) && got[0].0.contains(&tag) && got[0].1 != def[0].1);
        assert!(!both || got[1].0.contains(&tag));
    }
    let off = "picked_trellis_relu2_decode:max_rows=1";
    scope::off(g, 16, 32, &k2_dev(&plat, 1, 0), off, "");
}

#[test]
fn dec_k2_defers_small() {
    let tp = shard4(&ergo_moe_graph(R2Cfg::ergo()), MoeShard::Tp);
    let sm120 = gpu_plat("sm_120", "NVIDIA RTX PRO 6000", 188, 1792e9, true);
    let (u, d) = ("trellis_k2p5_pmul1x_f16", "trellis_k2_pmul1x_f16");
    let mut dev = r2_device(&sm120, [u, d], true, Compute::Bf16, 4, 0);
    let run = |r, dv: &Device| lower(&tp, 0, &[(Rows, r)], dv).unwrap();
    for rows in [1, 4, 8] {
        let ns = names(&run(rows, &dev));
        assert!(ns.contains(&"picked_trellis_dec_fc1") && ns.contains(&"picked_trellis_dec_down"));
    }
    assert_dec_picked(&run(16, &dev), Some(true), "r16");
    dev.knobs.set("picked_trellis_decode:max_rows", 1).unwrap();
    assert_dec_picked(&run(4, &dev), Some(true), "ov");
}
