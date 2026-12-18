use super::fuse_ar::{
    bind_args, check_add_norm, check_hc_post, check_map_norm_with, check_narrow_add_norm,
    check_narrow_step, direct_slot, slot_dead_after,
};
use tessera_gpukit::launch::Bound;
use tessera_lower::form::{BF16_FORM, F32_FORM};
use tessera_lower::kernels::{AllReduce, Map, MapStage, ReduceScatter};
use tessera_lower::{
    Arg, ByBackend, Extent, Kernel, KernelRef, Launch, Needs, Output, Plan, Slot, Source, Step,
};
use tessera_mem::DType;

#[derive(Clone, Debug)]
struct K(&'static str);

impl Kernel for K {
    fn name(&self) -> &'static str {
        self.0
    }
    fn source(&self) -> Source {
        let text = ByBackend::from_fn(|_| "");
        let entry = self.0;
        Source::Fixed { text, entry }
    }
    fn launches(&self, _: &Step) -> Vec<Launch> {
        vec![]
    }
    fn needs(&self) -> Needs {
        Needs::text()
    }
}

fn kr(k: &'static str, w: Slot) -> KernelRef {
    let len = w.len;
    let wire = DType::F32;
    let bf16 = w.form.name() == "bf16";
    let ar = AllReduce { len, wire, bf16 };
    if k.is_empty() {
        KernelRef::new(ar)
    } else {
        KernelRef::new(K(k))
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
    let g = check_add_norm(&p, &p.steps[0], 1, &p.steps[1], &v, off).unwrap();
    let got = (g.from, g.resid, g.weight, g.out, g.rows, g.width);
    assert_eq!(got, (10, 0, 12, 13, 1, 6144));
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
    let cn = |p: &Plan| check_narrow_add_norm(p, &p.steps[0], 1, 2, &v, p_id);
    let ns = vec![
        st(&[s0], s1, &[], ""),
        st(&[s1], nar_b, &[], "narrow"),
        st(&[nar_b, s2, c], out_b, &[s2], "block_add_norm_save"),
    ];
    let ng = cn(&pl(ns.clone(), None)).unwrap();
    assert!(!ng.io_bf16 && ng.ar_round_bf16 && !ng.resid_bf16 && ng.out_bf16 && !ng.save_bf16);
    assert!(cn(&pl(ns.clone(), Some(s1))).is_none());
    assert!(cn(&pl(ns, Some(nar_b))).is_none());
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
    let swapped = st(&[hyper, inj, src], out, &[], "intel_hc_post");
    assert!(post(&p, &swapped, &vals).is_none());
    // Writing over `inj` corrupts later lanes.
    let alias = win(out, 0, hc);
    let aliased = st(
        &[hyper, Slot::floats(1, hidden), alias],
        out,
        &[],
        "intel_hc_post",
    );
    assert!(post(&p, &aliased, &vals).is_none());
    // `out` over `src` corrupts the fused re-read.
    let over = st(
        &[hyper, Slot::floats(1, hidden), inj],
        src,
        &[],
        "intel_hc_post",
    );
    assert!(post(&p, &over, &vals).is_none());
    // Counts must describe the all-reduce output exactly.
    let short = [1, hc as u32, hidden as u32 - 4];
    let wide = [1, hc as u32 + 1, hidden as u32];
    assert!(post(&p, &p.steps[1], &short).is_none());
    assert!(post(&p, &p.steps[1], &wide).is_none());
    // A plain `hc_post` entry never matches the fused path.
    let other = st(&[hyper, Slot::floats(1, hidden), inj], out, &[], "hc_post");
    assert!(post(&p, &other, &vals).is_none());
    // A live all-reduce output blocks the fold.
    let live = pl(p.steps, Some(Slot::floats(1, hidden)));
    assert!(post(&live, &live.steps[1], &vals).is_none());
}

#[test]
fn rs_map_norm_checks() {
    let (rows, width) = (512usize, 6144usize);
    let (len, total) = (rows * width, rows * width * 4);
    let (rs_f32, nar_b, resid, sum) = (
        slot(1, len, false),
        slot(2, len, true),
        slot(3, len, false),
        slot(4, len, false),
    );
    let (w, out) = (slot(5, width, true), slot(6, len, true));
    let mk_rs = |bf16, dst| {
        let (start, wire) = (0, DType::Fp8);
        let k = KernelRef::new(ReduceScatter {
            start,
            total,
            wire,
            bf16,
        });
        Step::new(k, "t", vec![slot(0, total, bf16)], dst)
    };
    let mk_map = |stage| {
        let forms = vec![F32_FORM, BF16_FORM];
        let k = KernelRef::new(Map(vec![stage], vec![None], forms, F32_FORM, true));
        Step::new(k, "t", vec![resid, nar_b], sum)
    };
    let (rs, add) = (mk_rs(false, rs_f32), mk_map(MapStage::Add));
    let (norm, nar) = (
        st(&[sum, w], out, &[], "block_norm"),
        st(&[rs_f32], nar_b, &[], "narrow"),
    );
    let vals = [rows as u32, width as u32, 1e-5f32.to_bits()];
    let addr = |s: Slot| (s.buffer as u64 + 1) * 1000;
    let run =
        |p: &Plan, ar, a, n, ov| check_map_norm_with(p, &p.steps[0], ar, a, n, &vals, ov, addr);
    let plan = pl(vec![rs.clone(), nar, add.clone(), norm.clone()], Some(sum));
    let narrowed = check_narrow_step(&plan, &plan.steps[0], 1).unwrap();
    let got = run(&plan, (narrowed, true), 2, 3, None).unwrap();
    assert_eq!(
        (got.rows, got.width, got.save, got.ar_round_bf16),
        (rows, width, Some(5000), true)
    );
    // Aliased output over residual requires a scratch redirect.
    let norm_alias = st(&[sum, w], slot(3, len, true), &[], "block_norm");
    let aliased = pl(vec![rs.clone(), add.clone(), norm_alias], Some(sum));
    assert!(run(&aliased, (nar_b, false), 1, 2, None).is_none());
    assert_eq!(
        run(&aliased, (nar_b, false), 1, 2, Some(9999)).unwrap().out,
        9999
    );
    // Dead sum elides save and non-add map is rejected.
    let p2 = pl(vec![mk_rs(true, nar_b), add, norm.clone()], None);
    let g2 = run(&p2, (nar_b, false), 1, 2, None).unwrap();
    assert_eq!((g2.save, g2.io_bf16, g2.ar_round_bf16), (None, true, false));
    let bad = pl(vec![rs, mk_map(MapStage::Mul), norm], None);
    assert!(run(&bad, (nar_b, false), 1, 2, None).is_none());
}
