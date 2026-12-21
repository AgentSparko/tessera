//! Split-phase, mixed-dtype, and weight-null AR/RS+Add CUDA parity tests.
#![cfg(feature = "cuda")]
mod common;
use common::*;
use tessera_device_grid::arx;
use tessera_engine_comm::ArxLink;
use tessera_gpukit::cuda::Context;
use tessera_gpukit::device::{Device, cached_context};
use tessera_gpukit::launch::{KernelArgs, Launch};

#[test]
fn arx_split_parity() {
    let _guard = GPU_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    let Ok(ctx) = cached_context::<Context>() else {
        return;
    };
    let sp_t = flatten_arx("arx_split.cu", arx::split_source());
    let mn_t = flatten_arx("arx.cu", arx::source().0);
    let c = |t: &str, name| ctx.compile(t, name).unwrap();
    let [k_s1, k_w1, k_wn] = [
        "tessera_arx_one_send_bf16io_bf16",
        "tessera_arx_one_wait_bf16io_bf16",
        "tessera_arx_one_wait_norm_bf16io_bf16",
    ]
    .map(|n| c(&sp_t, n));
    let [k_norm, k_ar_nar, k_rs_bf, k_rs_nar, k_two_add, k_two_ref] = [
        "tessera_arx_one_norm_bf16io_bf16",
        "tessera_arx_one_norm_f32",
        "tessera_arx_rs_norm_bf16io_bf16",
        "tessera_arx_rs_norm_f32",
        "tessera_arx_two_norm_bf16io_fp8",
        "tessera_arx_two_bf16io_fp8",
    ]
    .map(|n| c(&mn_t, n));
    let g = open_loopback2(ctx);
    let (to, sl) = ((5.0 * ctx.ticks()) as u64, 1 | LANES_SINGLE_BIT);
    let go = |k, gr, a: &mut KernelArgs| ctx.launch(k, (gr, 1, 1), (256, 1, 1), 0, a).unwrap();
    let mk = |m, f: fn(usize) -> f32| (0..m).map(|i| f32_to_bf16(f(i))).collect::<Vec<_>>();
    let to_bf = |xs: &[f32]| xs.iter().map(|&x| f32_to_bf16(x)).collect::<Vec<_>>();
    let n_args = |r: usize, ps: [u64; 5], us: [u32; 5]| {
        let mut a = g.arenas[r].base_args();
        ps.into_iter().for_each(|p| {
            a.u64(p);
        });
        [us[0], us[1], us[2], us[3], r as u32, 2, us[4]]
            .into_iter()
            .for_each(|u| {
                a.u32(u);
            });
        a.u64(to);
        a
    };
    let (rows, w, n) = (4usize, 3584usize, 4 * 3584);
    let v0 = mk(n, |i| ((i % 31) as f32 - 14.0) * 0.05);
    let v1 = mk(n, |i| ((i % 17) as f32 - 8.0) * 0.07);
    let res = mk(n, |i| ((i % 19) as f32 - 9.0) * 0.03);
    let wt = mk(w, |i| 0.5 + (i % 13) as f32 * 0.08);
    let want: Vec<_> = (0..n)
        .map(|i| f32_to_bf16(bf16_to_f32(v0[i]) + bf16_to_f32(v1[i])))
        .collect();
    let in_b = [upload_bf16(ctx, &v0), upload_bf16(ctx, &v1)];
    let (rb, wb) = (upload_bf16(ctx, &res), upload_bf16(ctx, &wt));
    let (out_b, sav_b) = (alloc_n::<2>(ctx, n * 2), alloc_n::<2>(ctx, n * 2));
    let off = 2 * ArxLink::SEND_BYTES;
    for (r, v) in [&v0, &v1].into_iter().enumerate() {
        let d = (g.arenas[r].send_h as *mut u8).wrapping_add(off);
        unsafe { std::ptr::copy_nonoverlapping(v.as_ptr() as *const u8, d, n * 2) };
    }
    for &(dir, ln, sg) in &[(false, sl, 4u32), (true, 1, 1), (true, 1, 1), (true, 1, 1)] {
        out_b.iter().for_each(|ob| ob.zero().unwrap());
        run_ranks(ctx, 2, &|r| {
            let ar = &g.arenas[r];
            let p = if dir {
                ar.send_d + off as u64
            } else {
                in_b[r].device_ptr()
            };
            go(&k_s1, sg, ar.send_args(p, n).u32(ln));
            let mut wa = ar.base_args();
            wa.u64(p).u64(out_b[r].device_ptr()).u32(n as u32);
            go(&k_w1, 4, wa.u32(r as u32).u32(2).u32(ln).u64(to));
        });
        out_b
            .iter()
            .for_each(|ob| assert_eq!(download_bf16(ob, n), want));
    }
    let mut got_norm = Vec::new();
    for sp in [true, false] {
        out_b.iter().chain(&sav_b).for_each(|b| b.zero().unwrap());
        run_ranks(ctx, 2, &|r| {
            let p = in_b[r].device_ptr();
            if sp {
                go(&k_s1, 4, g.arenas[r].send_args(p, n).u32(sl));
            }
            let ps = [
                p,
                rb.device_ptr(),
                wb.device_ptr(),
                out_b[r].device_ptr(),
                sav_b[r].device_ptr(),
            ];
            go(
                if sp { &k_wn } else { &k_norm },
                rows as u32,
                &mut n_args(r, ps, [rows as u32, w as u32, 1e-6f32.to_bits(), 1, sl]),
            );
        });
        got_norm.push([0, 1].map(|r| (download_bf16(&out_b[r], n), download_bf16(&sav_b[r], n))));
    }
    assert_eq!(got_norm[0], got_norm[1]);
    let (mr, mw, mn) = (128usize, 4096usize, 128 * 4096);
    let f0: Vec<f32> = (0..mn).map(|i| ((i % 29) as f32 - 14.0) * 0.04).collect();
    let f1: Vec<f32> = (0..mn).map(|i| ((i % 23) as f32 - 11.0) * 0.05).collect();
    let mres: Vec<f32> = (0..mn).map(|i| ((i % 19) as f32 - 9.0) * 0.03).collect();
    let mb_bf = [upload_bf16(ctx, &to_bf(&f0)), upload_bf16(ctx, &to_bf(&f1))];
    let mb_f32 = [upload_f32(ctx, &f0), upload_f32(ctx, &f1)];
    let (mrb, mwb) = (
        upload_f32(ctx, &mres),
        upload_bf16(ctx, &mk(mw, |i| 0.5 + (i % 13) as f32 * 0.06)),
    );
    let (mo, ms) = (alloc_n::<2>(ctx, mn * 2), alloc_n::<2>(ctx, mn * 4));
    let k_bf = [
        "tessera_arx_one_norm_bf16io_fp8",
        "tessera_arx_two_norm_bf16io_fp8",
    ]
    .map(|n| c(&mn_t, n));
    let k_f32 = ["tessera_arx_one_norm_fp8", "tessera_arx_two_norm_fp8"].map(|n| c(&mn_t, n));
    for (ks, ib, nf, ip) in [
        (&k_bf, &mb_bf, 0b10101u32, true),
        (&k_f32, &mb_f32, 0b110101u32, false),
    ] {
        let mut mixed = Vec::new();
        for (ti, k) in ks.iter().enumerate() {
            mo.iter().chain(&ms).for_each(|b| b.zero().unwrap());
            let ob = if ip && ti == 1 { ib } else { &mo };
            run_ranks(ctx, 2, &|r| {
                let ps = [
                    ib[r].device_ptr(),
                    mrb.device_ptr(),
                    mwb.device_ptr(),
                    ob[r].device_ptr(),
                    ms[r].device_ptr(),
                ];
                go(
                    k,
                    4,
                    &mut n_args(r, ps, [mr as u32, mw as u32, 1e-6f32.to_bits(), nf, 1]),
                );
            });
            mixed.push((download_bf16(&ob[0], mn), download_f32(&ms[0], mn)));
        }
        assert!(mixed[0].1[0].abs() > 0.1);
        for i in (0..mn).step_by(97) {
            let d_o = (bf16_to_f32(mixed[0].0[i]) - bf16_to_f32(mixed[1].0[i])).abs();
            assert!(d_o <= 0.16 && (mixed[0].1[i] - mixed[1].1[i]).abs() <= 0.08);
        }
    }
    // Weight-null AR, split-AR, and RS+Add parity with narrow path.
    let (ar_r, ar_w, ar_n) = (4u32, 64u32, 256usize);
    let r0: Vec<f32> = (0..512).map(|i| 1.0 + (i % 5) as f32 * 0.25).collect();
    let r1: Vec<f32> = (0..512)
        .map(|i| 0.005859375 + (i % 7) as f32 * 0.015625)
        .collect();
    let (r0_bf, r1_bf, a_res) = (to_bf(&r0), to_bf(&r1), vec![f32_to_bf16(-1.0); ar_n]);
    let (rs_bf, rs_f32) = (
        [upload_bf16(ctx, &r0_bf), upload_bf16(ctx, &r1_bf)],
        [upload_f32(ctx, &r0), upload_f32(ctx, &r1)],
    );
    let (ao, a_rb) = (alloc_n::<2>(ctx, ar_n * 2), upload_bf16(ctx, &a_res));
    let (ar_ip, rs_ip) = (
        [upload_bf16(ctx, &a_res), upload_bf16(ctx, &a_res)],
        [upload_bf16(ctx, &a_res), upload_bf16(ctx, &a_res)],
    );
    let add_bf = |x: f32, y: f32, r| f32_to_bf16(bf16_to_f32(f32_to_bf16(x + y)) + bf16_to_f32(r));
    let want_w0 = |nar: bool, o: usize| -> Vec<u16> {
        (0..ar_n)
            .map(|i| {
                let (a, b) = if nar {
                    (r0[o + i], r1[o + i])
                } else {
                    (bf16_to_f32(r0_bf[o + i]), bf16_to_f32(r1_bf[o + i]))
                };
                add_bf(a, b, a_res[i])
            })
            .collect()
    };
    for (k, ib, ip, ob, nf, sp, nar, rs) in [
        (&k_norm, &rs_bf, false, &ao, 0u32, false, false, false),
        (&k_wn, &rs_bf, false, &ao, 0, true, false, false),
        (&k_norm, &rs_bf, true, &ar_ip, 0, false, false, false),
        (&k_ar_nar, &rs_f32, false, &ao, 0x36, false, true, false),
        (&k_rs_bf, &rs_bf, false, &ao, 0, false, false, true),
        (&k_rs_bf, &rs_bf, true, &rs_ip, 0, false, false, true),
        (&k_rs_nar, &rs_f32, false, &ao, 0x36, false, true, true),
    ] {
        run_ranks(ctx, 2, &|r| {
            let rp = if ip {
                ob[r].device_ptr()
            } else {
                a_rb.device_ptr()
            };
            if sp {
                go(
                    &k_s1,
                    2,
                    g.arenas[r].send_args(ib[r].device_ptr(), ar_n).u32(sl),
                );
            }
            let ps = [ib[r].device_ptr(), rp, 0, ob[r].device_ptr(), 0];
            let mut a = n_args(r, ps, [ar_r, ar_w, 0, nf, if sp { sl } else { 1 }]);
            ctx.launch(k, (2, 1, 1), (256, 1, 1), 0, &mut a).unwrap();
        });
        for (r, b) in ob.iter().enumerate() {
            assert_eq!(
                download_bf16(b, ar_n),
                want_w0(nar, if rs { r * ar_n } else { 0 })
            );
        }
    }
    let (tw_n, tr) = (2048usize, mk(2048, |i| ((i % 19) as f32 - 9.0) * 0.03));
    let ti = [
        upload_bf16(ctx, &mk(tw_n, |i| ((i % 29) as f32 - 14.0) * 0.05)),
        upload_bf16(ctx, &mk(tw_n, |i| ((i % 23) as f32 - 11.0) * 0.04)),
    ];
    let (trb, to_b, tref) = (
        upload_bf16(ctx, &tr),
        alloc_n::<2>(ctx, tw_n * 2),
        alloc_n::<2>(ctx, tw_n * 2),
    );
    run_ranks(ctx, 2, &|r| {
        let ps = [
            ti[r].device_ptr(),
            trb.device_ptr(),
            0,
            to_b[r].device_ptr(),
            0,
        ];
        go(&k_two_add, 2, &mut n_args(r, ps, [2, 1024, 0, 0, 1]));
        let mut b = g.arenas[r].base_args();
        b.u64(ti[r].device_ptr())
            .u64(tref[r].device_ptr())
            .u32(tw_n as u32);
        go(&k_two_ref, 2, b.u32(r as u32).u32(2).u32(1).u64(to));
    });
    let (got_tw, ref_ar) = (download_bf16(&to_b[0], tw_n), download_bf16(&tref[0], tw_n));
    assert!(
        (0..tw_n).all(|i| got_tw[i] == f32_to_bf16(bf16_to_f32(ref_ar[i]) + bf16_to_f32(tr[i])))
    );
}
