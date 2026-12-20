use super::fuse_ar::{
    bind_args, check_add_norm, check_hc_post, check_map_norm_with, check_narrow_add_norm,
    check_narrow_step, direct_slot, rs_scratch_bytes, slot_dead_after,
};
use super::replay_test::{NormLaunch, OneLaunch};
use tessera_gpukit::launch::Bound;
use tessera_lower::form::{BF16_FORM, F32_FORM};
use tessera_lower::kernels::{AllReduce, Map, MapStage, ReduceScatter};
use tessera_lower::{Arg, Extent, KernelRef, Output, Plan, Slot, Step};
use tessera_mem::DType;
use tessera_run::{Error as RunError, Sum};

fn kr(k: &'static str, w: Slot) -> KernelRef {
    let len = w.len;
    let wire = DType::F32;
    let bf16 = w.form.name() == "bf16";
    let ar = AllReduce { len, wire, bf16 };
    if k.is_empty() {
        KernelRef::new(ar)
    } else {
        KernelRef::new(OneLaunch(k))
    }
}

fn st(r: &[Slot], w: Slot, a: &[Slot], k: &'static str) -> Step {
    let also = a.into();
    Step {
        also,
        ..Step::new(kr(k, w), "t", r.into(), w)
    }
}

fn out(slot: Slot) -> Output {
    let shape = vec![6144];
    Output { slot, shape }
}

fn pl(steps: Vec<Step>, o: Option<Slot>) -> Plan {
    let outputs = o.into_iter().map(out).collect();
    Plan {
        outputs,
        steps,
        ..Default::default()
    }
}

fn two(a: Step, b: Step) -> Plan {
    pl(vec![a, b], None)
}

fn slot(b: u32, w: usize, bf16: bool) -> Slot {
    let form = if bf16 { BF16_FORM } else { F32_FORM };
    let s = Slot::floats(b, w);
    Slot { form, ..s }
}

fn win(s: Slot, offset: usize, len: usize) -> Slot {
    Slot { offset, len, ..s }
}

fn ptr(b: Bound<'_>) -> u64 {
    let Bound::Pointer(p) = b else {
        panic!("expected Pointer")
    };
    p
}

#[test]
fn fuse_ar_checks() {
    let [s0, s1, s2, s3] = [0, 1, 2, 3].map(|b| Slot::floats(b, 6144));
    let (sm0, sm3) = (Slot::floats(0, 2048), Slot::floats(3, 2048));
    let (b0, b1) = (st(&[s1, s2], s3, &[s2], ""), st(&[s3], sm0, &[], ""));
    let a = two(st(&[s1, s2], s1, &[s2], ""), st(&[s1], s3, &[], ""));
    let b = pl(vec![b0.clone(), b1.clone(), st(&[sm0], sm3, &[], "")], None);
    let c = pl(
        vec![
            b0,
            b1,
            st(&[win(s1, 8192, 4096)], Slot::floats(3, 4096), &[], ""),
        ],
        None,
    );
    assert!(slot_dead_after(&a, 0, s1));
    assert!(slot_dead_after(&b, 0, s1));
    assert!(!slot_dead_after(&c, 0, s1));
    let p_id = |s: Slot| s.buffer as u64;
    let off = |s: Slot| s.buffer as u64 + 10;
    let v = [1, 6144, 1e-5f32.to_bits()];
    let p = two(st(&[s0], s1, &[], ""), st(&[s1, s2], s3, &[], "block_norm"));
    let bad = st(&[s1, Slot::floats(2, 2048)], s3, &[], "lane_norm");
    assert!(check_add_norm(&p, &p.steps[0], 1, &bad, &v, p_id).is_none());
    let live = pl(p.steps, Some(s1));
    assert!(check_add_norm(&live, &live.steps[0], 1, &live.steps[1], &v, p_id).is_none());
    // Uncached BF16 re-reads residual, so overlapping save corrupts it.
    let alias = |w, bf16, save| {
        let [s0, s1, s2, s3, s4] = [0, 1, 2, 3, 4].map(|b| slot(b, w, bf16));
        let p = two(
            st(&[s0], s1, &[], ""),
            st(&[s1, s2, s3], s4, &[save], "block_add_norm_save"),
        );
        check_add_norm(&p, &p.steps[0], 1, &p.steps[1], &[1, w as u32, v[2]], p_id)
    };
    let r = slot(2, 8256, true);
    assert!(alias(8256, true, r).is_none());
    assert!(alias(8256, true, win(r, 64, r.len)).is_none());
    assert!(alias(8256, true, slot(5, 8256, true)).is_some());
    assert!(alias(8192, true, slot(2, 8192, true)).is_some());
    assert!(alias(8256, false, slot(2, 8256, false)).is_some());
    let [a, b, c, d] = [0, 1, 3, 4].map(|i| slot(i, 6144, true));
    let mp = two(
        st(&[a], b, &[], ""),
        st(&[b, s2, c], d, &[s2], "block_add_norm_save"),
    );
    let mg = check_add_norm(&mp, &mp.steps[0], 1, &mp.steps[1], &v, p_id).unwrap();
    assert!(mg.io_bf16 && !mg.resid_bf16 && mg.w_bf16 && mg.out_bf16 && !mg.save_bf16);
    assert!(!mg.ar_round_bf16);
    let (nar_b, out_b) = (slot(5, 6144, true), slot(4, 6144, true));
    let ck = |name: &'static str, want: bool| {
        let (save, add) = (name.ends_with("_save"), name.contains("add_norm"));
        let reads: &[Slot] = if add { &[s1, s2, c] } else { &[s1, c] };
        let also: &[Slot] = if save { &[nar_b] } else { &[] };
        let p = two(st(&[s0], s1, &[], ""), st(reads, out_b, also, name));
        let g = check_add_norm(&p, &p.steps[0], 1, &p.steps[1], &v, off).unwrap();
        let t = (g.from, g.weight, g.out, g.rows, g.width);
        let u = (g.plus_one, g.save.is_some(), g.resid != 0);
        assert_eq!((t, u), ((10, 13, 14, 1, 6144), (want, save, add)));
    };
    let pair = |a: &'static str, b: &'static str| (ck(a, false), ck(b, true));
    pair("block_add_norm_save", "block_add_norm1_save");
    pair("lane_add_norm_save", "lane_add_norm1_save");
    pair("block_add_norm", "block_add_norm1");
    pair("lane_add_norm", "lane_add_norm1");
    pair("block_norm", "block_norm1");
    pair("lane_norm", "lane_norm1");
    let cn = |p: &Plan| check_narrow_add_norm(p, &p.steps[0], 1, 2, &v, p_id);
    let narrow = |name: &'static str, one| {
        let ns = vec![
            st(&[s0], s1, &[], ""),
            st(&[s1], nar_b, &[], "narrow"),
            st(&[nar_b, s2, c], out_b, &[s2], name),
        ];
        let ng = cn(&pl(ns.clone(), None)).unwrap();
        assert!(!ng.io_bf16 && ng.ar_round_bf16 && !ng.resid_bf16 && ng.out_bf16 && !ng.save_bf16);
        assert_eq!((ng.plus_one, ng.save.is_some()), (one, true), "{name}");
        assert!(cn(&pl(ns.clone(), Some(s1))).is_none());
        assert!(cn(&pl(ns, Some(nar_b))).is_none());
    };
    narrow("block_add_norm_save", false);
    narrow("block_add_norm1_save", true);
    let rej = |s: Step, vals: &[u32]| {
        let p = two(st(&[s0], s1, &[], ""), s);
        assert!(check_add_norm(&p, &p.steps[0], 1, &p.steps[1], vals, p_id).is_none());
    };
    let wide = Slot { len: 12288, ..c };
    let extra = [1, 6144, v[2], 8192, 64];
    rej(st(&[s1, wide], out_b, &[], "block_norm1"), &v);
    rej(st(&[s1, c], out_b, &[], "lane_norm1"), &extra);
    rej(
        st(&[s1, s2, c], out_b, &[nar_b], "block_add3_norm1_save"),
        &v,
    );
    let over = |write: Slot, also: Slot| {
        let p = two(
            st(&[s0], s1, &[], ""),
            st(&[s1, s2, s3], write, &[also], "block_add_norm_save"),
        );
        check_add_norm(&p, &p.steps[0], 1, &p.steps[1], &v, p_id)
    };
    assert!(over(s0, Slot::floats(4, 6144)).is_some());
    assert!(over(Slot::floats(4, 6144), s0).is_some());
    // Three-slot direct schedule avoids consecutive and wrap-around reuse.
    for count in [2usize, 3, 4, 5, 17, 278] {
        let sched: Vec<usize> = (0..count).map(|i| direct_slot(i, count)).collect();
        assert!(sched.windows(2).all(|w| w[0] != w[1]), "count {count}");
        assert_ne!(sched[count - 1], sched[0]);
        assert!(sched.iter().all(|&s| s < 3), "count {count}");
    }
    let other = Slot::floats(2, 64);
    let target = win(slot(1, 128, true), 64, 128);
    let zero = Extent::Fixed(0);
    let args = [
        Arg::Buffer(other, zero),
        Arg::Buffer(target, Extent::Fixed(16)),
        Arg::Mx4Kn(other),
    ];
    let face = Some((target, 0x8000_0000));
    let scale = |s: Slot| (s.buffer as u64 + 1) * 0x1000;
    let base = |s: Slot| s.buffer as u64;
    let kn = |s: Slot| (s.buffer as u64 + 1) * 0x9000;
    let bound = bind_args(&args, face, scale, base, kn).unwrap();
    let ptrs: Vec<u64> = bound.bound().map(ptr).collect();
    assert_eq!(ptrs, vec![0x3000, 0x8000_0000 + 32, 0x1_b000]);
    assert!(bind_args(&[Arg::Mx4Kn(other)], None, scale, base, |_| 0).is_err());
}

#[test]
fn hc_post_gates() {
    let (hidden, hc) = (6144usize, 4usize);
    let vals = [1u32, hc as u32, hidden as u32];
    let at = |s: Slot| s.buffer as u64 + 10;
    let post = |p: &Plan, step: &Step, v: &[u32]| check_hc_post(p, &p.steps[0], 1, step, v, at);
    let case_at = |hidden: usize, hyper_b, y_b, inj_b, out_b| {
        let (src, ar) = (slot(0, hidden, y_b), slot(1, hidden, y_b));
        let hyper = slot(2, hc * hidden, hyper_b);
        let inj = slot(3, hc, inj_b);
        let out = slot(4, hc * hidden, out_b);
        let p = two(
            st(&[src], ar, &[], ""),
            st(&[hyper, ar, inj], out, &[], "intel_hc_post"),
        );
        (p, (src, hyper, inj, out))
    };
    let case = |a, b, c, d| case_at(hidden, a, b, c, d);
    // Only whole vec4 columns fuse.
    for odd in [6143usize, 1] {
        let (p, _) = case_at(odd, false, false, false, false);
        assert!(post(&p, &p.steps[1], &[1, hc as u32, odd as u32]).is_none());
    }
    // Uniform f32 leaves flags at zero.
    let (p, _) = case(false, false, false, false);
    let g = post(&p, &p.steps[1], &vals).unwrap();
    let got = (
        g.from, g.hyper, g.inj, g.out, g.rows, g.hc, g.hidden, g.flags, g.io_bf16, g.wire,
    );
    assert_eq!(got, (10, 12, 13, 14, 1, hc, hidden, 0, false, DType::F32));
    // Uniform bf16 leaves flags at 0xF.
    let (p, _) = case(true, true, true, true);
    let g = post(&p, &p.steps[1], &vals).unwrap();
    assert_eq!((g.flags, g.io_bf16), (0xF, true));
    // Mixed forms need the flags argument.
    let (p, _) = case(true, true, false, true);
    assert!(post(&p, &p.steps[1], &vals).is_none());
    let mut four = vals.to_vec();
    four.push(0b1011);
    assert_eq!(post(&p, &p.steps[1], &four).unwrap().flags, 0b1011);
    four[3] = 0;
    assert!(post(&p, &p.steps[1], &four).is_none());
    // `y` must be the all-reduce output slot.
    let (p, (src, hyper, inj, out)) = case(false, false, false, false);
    let ar = Slot::floats(1, hidden);
    let swapped = st(&[hyper, inj, src], out, &[], "intel_hc_post");
    assert!(post(&p, &swapped, &vals).is_none());
    // Writing over `inj` corrupts later lanes.
    let alias = win(out, 0, hc);
    let aliased = st(&[hyper, ar, alias], out, &[], "intel_hc_post");
    assert!(post(&p, &aliased, &vals).is_none());
    // `out` over `src` corrupts the fused re-read.
    let over = st(&[hyper, ar, inj], src, &[], "intel_hc_post");
    assert!(post(&p, &over, &vals).is_none());
    // Counts must describe the all-reduce output exactly.
    let short = [1, hc as u32, hidden as u32 - 4];
    let wide = [1, hc as u32 + 1, hidden as u32];
    assert!(post(&p, &p.steps[1], &short).is_none());
    assert!(post(&p, &p.steps[1], &wide).is_none());
    // A plain `hc_post` entry never matches the fused path.
    let other = st(&[hyper, ar, inj], out, &[], "hc_post");
    assert!(post(&p, &other, &vals).is_none());
    // A live all-reduce output blocks the fold.
    let live = pl(p.steps, Some(ar));
    assert!(post(&live, &live.steps[1], &vals).is_none());
}

#[test]
fn rs_map_norm_checks() {
    let (rows, width) = (512usize, 6144usize);
    let (len, total, r32, w32) = (rows * width, rows * width * 2, rows as u32, width as u32);
    let (rs_f32, nar_b) = (slot(1, len, false), slot(2, len, true));
    let (resid, sum) = (slot(3, len, false), slot(4, len, false));
    let (w, out, res_b) = (slot(5, width, true), slot(6, len, true), slot(3, len, true));
    let (src_f, src_b) = (slot(0, len, false), slot(0, len, true));
    let vals = [r32, w32, 1e-5f32.to_bits()];
    let mk_rs = |wire, bf16, dst| {
        let k = ReduceScatter {
            start: 0,
            total,
            wire,
            bf16,
        };
        Step::new(KernelRef::new(k), "t", vec![slot(0, total, bf16)], dst)
    };
    let mk_map = |stage, dst| {
        let fs = vec![F32_FORM, BF16_FORM];
        let k = KernelRef::new(Map(vec![stage], vec![None], fs, F32_FORM, true));
        Step::new(k, "t", vec![resid, nar_b], dst)
    };
    let nl = |n, r, w| KernelRef::new(NormLaunch(n, r, w, vals[2]));
    let nm_at = |n, r, wd, reads: &[Slot], dst| Step::new(nl(n, r, wd), "t", reads.into(), dst);
    let nm = |n, reads: &[Slot], dst| nm_at(n, r32, w32, reads, dst);
    let rs = mk_rs(DType::Fp8, false, rs_f32);
    let rs_b = mk_rs(DType::Fp8, true, nar_b);
    let nar = st(&[rs_f32], nar_b, &[], "narrow");
    let add = mk_map(MapStage::Add, sum);
    let addr = |s: Slot| (s.buffer as u64 + 1) * 1000;
    let pl_of = |s: &[&Step], live| pl(s.iter().map(|x| (*x).clone()).collect(), live);
    let run =
        |p: &Plan, ar, a, n, ov| check_map_norm_with(p, &p.steps[0], ar, a, n, &vals, ov, addr);
    let r1 = |p: &Plan, ov| run(p, (nar_b, false), 1, 2, ov);
    let sc_on = |s: &[&Step], live, g: &dyn Sum| {
        let mut p = pl_of(s, live);
        p.ranks = 2;
        rs_scratch_bytes(&p, 0..p.steps.len(), g)
    };
    struct RsGrid(usize);
    impl Sum for RsGrid {
        fn sum(&mut self, _: u64, _: u64, _: usize, _: DType) -> Result<(), RunError> {
            Ok(())
        }
        fn supports_rs_add_norm(&self, rows: usize, width: usize, wire: DType) -> bool {
            rows * width <= self.0 && width <= 8192 && wire == DType::Fp8
        }
    }
    let sc = |s: &[&Step], live| sc_on(s, live, &RsGrid(len));
    let gr = |inp| st(&[inp], slot(7, len, true), &[], "gather_rows");
    for name in ["block_norm", "block_norm1", "lane_norm", "lane_norm1"] {
        let want = name.ends_with('1');
        let norm = nm(name, &[sum, w], out);
        let plan = pl_of(&[&rs, &nar, &add, &norm], Some(sum));
        let narrowed = check_narrow_step(&plan, &plan.steps[0], 1).unwrap();
        let g = run(&plan, (narrowed, true), 2, 3, None).unwrap();
        let t = (g.rows, g.width, g.save, g.ar_round_bf16, g.plus_one);
        assert_eq!(t, (rows, width, Some(5000), true, want), "{name}");
        // Aliased output over residual requires a scratch redirect.
        let al = nm(name, &[sum, w], res_b);
        let aliased = pl_of(&[&rs_b, &add, &al], Some(sum));
        let out_ov = r1(&aliased, Some(9999)).unwrap();
        assert!(r1(&aliased, None).is_none() && (out_ov.out, out_ov.plus_one) == (9999, want));
        let gra = gr(res_b);
        let s2 = sc(&[&rs_b, &add, &al, &gra], Some(sum));
        let s3 = sc(&[&rs, &nar, &add, &al, &gra], Some(sum));
        let s0 = sc(&[&rs_b, &add, &norm, &gr(out)], Some(sum));
        assert_eq!((s2, s3, s0), (res_b.bytes(), res_b.bytes(), 0), "{name}");
        // Dead sum elides save.
        let g2 = r1(&pl_of(&[&rs_b, &add, &norm], None), None).unwrap();
        let g2s = (g2.save, g2.io_bf16, g2.ar_round_bf16, g2.plus_one);
        assert_eq!(g2s, (None, true, false, want), "{name}");
    }
    let mul = mk_map(MapStage::Mul, sum);
    let k = nm("block_norm", &[sum, w], out);
    assert!(r1(&pl_of(&[&rs_b, &mul, &k], None), None).is_none());
    // Ineligible grouped norm1 reserves zero scratch.
    let grp = nm_at("block_norm1", r32 * 2, w32 / 2, &[sum, w], res_b);
    assert_eq!(sc(&[&rs_b, &add, &grp, &gr(res_b)], Some(sum)), 0);
    // Non-F32 RS declines src-aliasing dst/out/save, while F32 stays allowed.
    let ck = |wire, bf16, dst, next: Step| {
        let p = two(mk_rs(wire, bf16, dst), next);
        check_add_norm(&p, &p.steps[0], 1, &p.steps[1], &vals, addr).is_some()
    };
    let n1 = nm("block_norm1", &[rs_f32, w], src_f);
    let mut ns = nm("block_add_norm1_save", &[rs_f32, resid, w], out);
    ns.also = vec![src_f];
    let nd = nm("block_norm1", &[src_b, w], out);
    assert!(!ck(DType::Bf16, false, rs_f32, n1.clone()) && !ck(DType::Bf16, false, rs_f32, ns));
    assert!(!ck(DType::Fp8, true, src_b, nd) && ck(DType::F32, false, rs_f32, n1));
    let n_src = nm("block_norm1", &[sum, w], src_b);
    let p_src = pl_of(&[&rs_b, &add, &n_src], Some(sum));
    assert!(r1(&p_src, None).is_none() && r1(&p_src, Some(9999)).is_some());
    let gr_src = gr(src_b);
    let s_src = [&rs_b, &add, &n_src, &gr_src];
    assert_eq!(sc(&s_src, Some(sum)), src_b.bytes());
    // Grid-ineligible shape or wire reserves zero scratch.
    let rs_bf = mk_rs(DType::Bf16, true, nar_b);
    assert_eq!(sc_on(&s_src, Some(sum), &RsGrid(len - 1)), 0);
    assert_eq!(sc(&[&rs_bf, &add, &n_src, &gr_src], Some(sum)), 0);
    let add_s = mk_map(MapStage::Add, src_f);
    let n_sav = nm("block_norm1", &[src_f, w], res_b);
    let p_sav = pl_of(&[&rs_b, &add_s, &n_sav], Some(src_f));
    assert!(r1(&p_sav, None).is_none() && r1(&p_sav, Some(9999)).is_none());
    assert_eq!(sc(&[&rs_b, &add_s, &n_sav, &gr(res_b)], Some(src_f)), 0);
}
