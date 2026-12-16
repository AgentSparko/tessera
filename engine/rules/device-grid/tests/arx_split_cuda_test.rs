//! Split-phase, mixed-dtype, and weight-null AR/RS+Add CUDA parity tests.

#![cfg(feature = "cuda")]

mod common;

use common::*;
use tessera_device_grid::arx;
use tessera_engine_comm::ArxLink;
use tessera_gpukit::cuda::Context;
use tessera_gpukit::device::{Device, DeviceBuffer, cached_context};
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
    let k_s1 = c(&sp_t, "tessera_arx_one_send_bf16io_bf16");
    let k_w1 = c(&sp_t, "tessera_arx_one_wait_bf16io_bf16");
    let k_wn = c(&sp_t, "tessera_arx_one_wait_norm_bf16io_bf16");
    let k_norm = c(&mn_t, "tessera_arx_one_norm_bf16io_bf16");
    let g = open_loopback2(ctx);
    let (timeout, sl) = ((5.0 * ctx.ticks()) as u64, 1 | LANES_SINGLE_BIT);
    let go = |k, gr, a: &mut KernelArgs| ctx.launch(k, (gr, 1, 1), (256, 1, 1), 0, a).unwrap();

    // One-shot split sum, direct-stage reuse, and wait-norm parity.
    let (rows, w) = (4usize, 3584usize);
    let n = rows * w;
    let mk = |m, f: fn(usize) -> f32| (0..m).map(|i| f32_to_bf16(f(i))).collect::<Vec<u16>>();
    let v0 = mk(n, |i| ((i % 31) as f32 - 14.0) * 0.05);
    let v1 = mk(n, |i| ((i % 17) as f32 - 8.0) * 0.07);
    let res = mk(n, |i| ((i % 19) as f32 - 9.0) * 0.03);
    let wt = mk(w, |i| 0.5 + (i % 13) as f32 * 0.08);
    let want: Vec<_> = (0..n)
        .map(|i| f32_to_bf16(bf16_to_f32(v0[i]) + bf16_to_f32(v1[i])))
        .collect();
    let in_b = [upload_bf16(ctx, &v0), upload_bf16(ctx, &v1)];
    let (rb, wb) = (upload_bf16(ctx, &res), upload_bf16(ctx, &wt));
    let alloc = |b| [0, 1].map(|_| DeviceBuffer::alloc(ctx, b).unwrap());
    let (out_b, sav_b) = (alloc(n * 2), alloc(n * 2));
    let off = 2 * ArxLink::SEND_BYTES;
    for (r, v) in [&v0, &v1].into_iter().enumerate() {
        let d = (g.arenas[r].send_h as *mut u8).wrapping_add(off);
        unsafe { std::ptr::copy_nonoverlapping(v.as_ptr() as *const u8, d, n * 2) };
    }
    ctx.finish().unwrap();
    for &(direct, lanes, sg) in &[(false, sl, 4u32), (true, 1, 1), (true, 1, 1), (true, 1, 1)] {
        out_b.iter().for_each(|ob| ob.zero().unwrap());
        ctx.finish().unwrap();
        for (r, ob) in out_b.iter().enumerate() {
            ctx.set_lane(1 + r as u8);
            let ar = &g.arenas[r];
            let p = if direct {
                ar.send_d + off as u64
            } else {
                in_b[r].device_ptr()
            };
            go(&k_s1, sg, ar.send_args(p, n).u32(lanes));
            let mut wa = ar.base_args();
            wa.u64(p).u64(ob.device_ptr()).u32(n as u32);
            go(&k_w1, 4, wa.u32(r as u32).u32(2).u32(lanes).u64(timeout));
        }
        ctx.set_lane(0);
        ctx.synchronize().unwrap();
        out_b
            .iter()
            .for_each(|ob| assert_eq!(download_bf16(ob, n), want));
    }
    let mut got_norm = Vec::new();
    for split in [true, false] {
        out_b.iter().chain(&sav_b).for_each(|b| b.zero().unwrap());
        ctx.finish().unwrap();
        for r in 0..2usize {
            ctx.set_lane(1 + r as u8);
            let (ar, p) = (&g.arenas[r], in_b[r].device_ptr());
            if split {
                go(&k_s1, 4, ar.send_args(p, n).u32(sl));
            }
            let mut a = ar.base_args();
            a.u64(p).u64(rb.device_ptr()).u64(wb.device_ptr());
            a.u64(out_b[r].device_ptr()).u64(sav_b[r].device_ptr());
            for u in [rows as u32, w as u32, 1e-6f32.to_bits(), 1] {
                a.u32(u);
            }
            let k = if split { &k_wn } else { &k_norm };
            go(k, rows as u32, a.u32(r as u32).u32(2).u32(sl).u64(timeout));
        }
        ctx.set_lane(0);
        ctx.synchronize().unwrap();
        got_norm.push([0, 1].map(|r| (download_bf16(&out_b[r], n), download_bf16(&sav_b[r], n))));
    }
    assert_eq!(got_norm[0], got_norm[1]);
    // Mixed-dtype one_norm and two_norm_fp8 parity.
    let (mr, mw, mn) = (128usize, 4096usize, 128 * 4096);
    let f0: Vec<f32> = (0..mn).map(|i| ((i % 29) as f32 - 14.0) * 0.04).collect();
    let f1: Vec<f32> = (0..mn).map(|i| ((i % 23) as f32 - 11.0) * 0.05).collect();
    let up_bf =
        |f: &[f32]| upload_bf16(ctx, &f.iter().map(|&x| f32_to_bf16(x)).collect::<Vec<_>>());
    let (mb_bf, mb_f32) = (
        [up_bf(&f0), up_bf(&f1)],
        [upload_f32(ctx, &f0), upload_f32(ctx, &f1)],
    );
    let mres: Vec<f32> = (0..mn).map(|i| ((i % 19) as f32 - 9.0) * 0.03).collect();
    let (mrb, mwb) = (
        upload_f32(ctx, &mres),
        upload_bf16(ctx, &mk(mw, |i| 0.5 + (i % 13) as f32 * 0.06)),
    );
    let (mo, ms) = (alloc(mn * 2), alloc(mn * 4));
    let k_bf = [
        "tessera_arx_one_norm_bf16io_fp8",
        "tessera_arx_two_norm_bf16io_fp8",
    ]
    .map(|n| c(&mn_t, n));
    let k_f32 = ["tessera_arx_one_norm_fp8", "tessera_arx_two_norm_fp8"].map(|n| c(&mn_t, n));
    for (ks, ib, nflags, inplace) in [
        (&k_bf, &mb_bf, 0b10101u32, true),
        (&k_f32, &mb_f32, 0b110101u32, false),
    ] {
        let mut mixed_out = Vec::new();
        for (ti, k) in ks.iter().enumerate() {
            mo.iter().chain(&ms).for_each(|b| b.zero().unwrap());
            ctx.finish().unwrap();
            let out_b = if inplace && ti == 1 { ib } else { &mo };
            for r in 0..2usize {
                ctx.set_lane(1 + r as u8);
                let mut a = g.arenas[r].base_args();
                for b in [&ib[r], &mrb, &mwb, &out_b[r], &ms[r]] {
                    a.u64(b.device_ptr());
                }
                for u in [mr as u32, mw as u32, 1e-6f32.to_bits(), nflags] {
                    a.u32(u);
                }
                go(k, 4, a.u32(r as u32).u32(2).u32(1).u64(timeout));
            }
            ctx.set_lane(0);
            ctx.synchronize().unwrap();
            mixed_out.push((download_bf16(&out_b[0], mn), download_f32(&ms[0], mn)));
        }
        assert!(mixed_out[0].1[0].abs() > 0.1);
        for i in (0..mn).step_by(97) {
            let d_o = (bf16_to_f32(mixed_out[0].0[i]) - bf16_to_f32(mixed_out[1].0[i])).abs();
            assert!(d_o <= 0.16 && (mixed_out[0].1[i] - mixed_out[1].1[i]).abs() <= 0.08);
        }
    }
    // Weight-null AR, split-AR, and RS+Add parity with narrow path.
    let (k_ar_nar, k_rs_bf, k_rs_nar, k_two_add, k_two_ref) = (
        c(&mn_t, "tessera_arx_one_norm_f32"),
        c(&mn_t, "tessera_arx_rs_norm_bf16io_bf16"),
        c(&mn_t, "tessera_arx_rs_norm_f32"),
        c(&mn_t, "tessera_arx_two_norm_bf16io_fp8"),
        c(&mn_t, "tessera_arx_two_bf16io_fp8"),
    );
    let (ar_r, ar_w, ar_n) = (4u32, 64u32, 256usize);
    let r0: Vec<f32> = (0..512).map(|i| 1.0 + (i % 5) as f32 * 0.25).collect();
    let r1: Vec<f32> = (0..512)
        .map(|i| 0.005859375 + (i % 7) as f32 * 0.015625)
        .collect();
    let to_bf = |xs: &[f32]| xs.iter().map(|&x| f32_to_bf16(x)).collect::<Vec<_>>();
    let (r0_bf, r1_bf, a_res) = (to_bf(&r0), to_bf(&r1), vec![f32_to_bf16(-1.0); ar_n]);
    let rs_bf = [upload_bf16(ctx, &r0_bf), upload_bf16(ctx, &r1_bf)];
    let rs_f32 = [upload_f32(ctx, &r0), upload_f32(ctx, &r1)];
    let (ao, a_rb) = (alloc(ar_n * 2), upload_bf16(ctx, &a_res));
    let mk_ip = || [upload_bf16(ctx, &a_res), upload_bf16(ctx, &a_res)];
    let (ar_ip, rs_ip) = (mk_ip(), mk_ip());
    let run_w0 =
        |k: &_, ib: &[DeviceBuffer<Context>; 2], ip, ob: &[DeviceBuffer<Context>; 2], nf, sp| {
            ctx.finish().unwrap();
            for r in 0..2usize {
                ctx.set_lane(1 + r as u8);
                let (ar, rp) = (
                    &g.arenas[r],
                    if ip {
                        ob[r].device_ptr()
                    } else {
                        a_rb.device_ptr()
                    },
                );
                if sp {
                    go(&k_s1, 2, ar.send_args(ib[r].device_ptr(), ar_n).u32(sl));
                }
                let mut a = ar.base_args();
                for p in [ib[r].device_ptr(), rp, 0, ob[r].device_ptr(), 0] {
                    a.u64(p);
                }
                let ln = if sp { sl } else { 1 };
                for u in [ar_r, ar_w, 0, nf, r as u32, 2, ln] {
                    a.u32(u);
                }
                ctx.launch(k, (2, 1, 1), (256, 1, 1), 0, a.u64(timeout))
                    .unwrap();
            }
            ctx.set_lane(0);
            ctx.synchronize().unwrap();
        };
    let add_bf = |x: f32, y: f32, r| f32_to_bf16(bf16_to_f32(f32_to_bf16(x + y)) + bf16_to_f32(r));
    let want_bf = |off: usize| -> Vec<u16> {
        (0..ar_n)
            .map(|i| {
                add_bf(
                    bf16_to_f32(r0_bf[off + i]),
                    bf16_to_f32(r1_bf[off + i]),
                    a_res[i],
                )
            })
            .collect()
    };
    let want_nar = |off: usize| -> Vec<u16> {
        (0..ar_n)
            .map(|i| add_bf(r0[off + i], r1[off + i], a_res[i]))
            .collect()
    };
    for (k, sp) in [(&k_norm, false), (&k_wn, true)] {
        run_w0(k, &rs_bf, false, &ao, 0, sp);
        assert_eq!(download_bf16(&ao[0], ar_n), want_bf(0));
    }
    run_w0(&k_norm, &rs_bf, true, &ar_ip, 0, false);
    assert_eq!(download_bf16(&ar_ip[1], ar_n), want_bf(0));
    run_w0(&k_ar_nar, &rs_f32, false, &ao, 0x36, false);
    assert_eq!(download_bf16(&ao[0], ar_n), want_nar(0));
    run_w0(&k_rs_bf, &rs_bf, false, &ao, 0, false);
    run_w0(&k_rs_bf, &rs_bf, true, &rs_ip, 0, false);
    for r in 0..2 {
        let w = want_bf(r * ar_n);
        assert_eq!(
            (download_bf16(&ao[r], ar_n), download_bf16(&rs_ip[r], ar_n)),
            (w.clone(), w)
        );
    }
    run_w0(&k_rs_nar, &rs_f32, false, &ao, 0x36, false);
    for (r, ob) in ao.iter().enumerate() {
        assert_eq!(download_bf16(ob, ar_n), want_nar(r * ar_n));
    }
    let (tw_n, tr) = (2048usize, mk(2048, |i| ((i % 19) as f32 - 9.0) * 0.03));
    let ti = [
        upload_bf16(ctx, &mk(tw_n, |i| ((i % 29) as f32 - 14.0) * 0.05)),
        upload_bf16(ctx, &mk(tw_n, |i| ((i % 23) as f32 - 11.0) * 0.04)),
    ];
    let (trb, to, tref) = (upload_bf16(ctx, &tr), alloc(tw_n * 2), alloc(tw_n * 2));
    ctx.finish().unwrap();
    for r in 0..2usize {
        ctx.set_lane(1 + r as u8);
        let mut a = g.arenas[r].base_args();
        for p in [
            ti[r].device_ptr(),
            trb.device_ptr(),
            0,
            to[r].device_ptr(),
            0,
        ] {
            a.u64(p);
        }
        for u in [2u32, 1024, 0, 0, r as u32, 2, 1] {
            a.u32(u);
        }
        go(&k_two_add, 2, a.u64(timeout));
        let mut b = g.arenas[r].base_args();
        b.u64(ti[r].device_ptr())
            .u64(tref[r].device_ptr())
            .u32(tw_n as u32);
        go(&k_two_ref, 2, b.u32(r as u32).u32(2).u32(1).u64(timeout));
    }
    ctx.set_lane(0);
    ctx.synchronize().unwrap();
    let (got_tw, ref_ar) = (download_bf16(&to[0], tw_n), download_bf16(&tref[0], tw_n));
    for i in 0..tw_n {
        assert_eq!(
            got_tw[i],
            f32_to_bf16(bf16_to_f32(ref_ar[i]) + bf16_to_f32(tr[i]))
        );
    }
}
