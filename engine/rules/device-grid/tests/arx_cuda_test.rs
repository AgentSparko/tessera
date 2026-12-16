//! Communicating two-rank CUDA parity tests for ARX collective kernels.

#![cfg(feature = "cuda")]

mod common;

use common::*;
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::thread;
use tessera_device_grid::arx;
use tessera_engine_comm::ArxLink;
use tessera_gpukit::cuda::Context;
use tessera_gpukit::device::{Device, DeviceBuffer, cached_context};
use tessera_gpukit::launch::Launch;
use tessera_mem::Backing;

#[test]
fn arx_cuda_parity() {
    let _guard = GPU_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    let Ok(ctx) = cached_context::<Context>() else {
        return;
    };
    let text = flatten_arx("arx.cu", arx::source().0);
    let k_one = ctx.compile(&text, "tessera_arx_one_bf16io_bf16").unwrap();
    let k_two = ctx.compile(&text, "tessera_arx_two_bf16io_bf16").unwrap();
    let k_rs = ctx.compile(&text, "tessera_arx_rs_bf16io_bf16").unwrap();
    let k_norm = ctx
        .compile(&text, "tessera_arx_one_norm_bf16io_bf16")
        .unwrap();
    let k_ag_f32 = ctx.compile(&text, "tessera_arx_allgather").unwrap();
    let k_ag_bf16 = ctx.compile(&text, "tessera_arx_allgather_bf16io").unwrap();
    let k_agu_f32 = ctx.compile(&text, "tessera_arx_allgather_uneven").unwrap();
    let k_agu_bf16 = ctx
        .compile(&text, "tessera_arx_allgather_uneven_bf16io")
        .unwrap();

    let guard = open_loopback2(ctx);
    let timeout = (5.0 * ctx.ticks()) as u64;
    let base_args = |r: usize| guard.arenas[r].base_args();

    // One-shot, direct-staged, and two-shot BF16 all_reduce.
    let sl = 1 | LANES_SINGLE_BIT;
    for (label, kernel, n, grid, lanes, direct) in [
        ("one-single", &k_one, 64usize, 1u32, sl, None),
        ("one-multi", &k_one, 256, 1, 1, None),
        ("two-shot", &k_two, 2048, 2, 1, None),
        ("direct-0", &k_one, 7168, 1, 1, Some(0usize)),
        ("direct-1", &k_one, 4 * 7168, 4, 1, Some(1)),
        ("direct-2", &k_one, 7168, 2, 1, Some(2)),
    ] {
        let v0: Vec<u16> = (0..n)
            .map(|i| f32_to_bf16((i % 31) as f32 * 0.25 + 1.0))
            .collect();
        let v1: Vec<u16> = (0..n)
            .map(|i| f32_to_bf16(0.5 - (i % 17) as f32 * 0.125))
            .collect();
        let in_b = direct
            .is_none()
            .then(|| [upload_bf16(ctx, &v0), upload_bf16(ctx, &v1)]);
        let off = direct.map(|s| 2 * ArxLink::SEND_BYTES + s * ArxLink::DIRECT_SLOT_BYTES);
        if let Some(o) = off {
            for (r, v) in [&v0, &v1].into_iter().enumerate() {
                let dst = (guard.arenas[r].send_h as *mut u8).wrapping_add(o);
                unsafe { std::ptr::copy_nonoverlapping(v.as_ptr() as *const u8, dst, n * 2) };
            }
        }
        let out_b = [0, 1].map(|_| DeviceBuffer::alloc(ctx, n * 2).unwrap());
        ctx.finish().unwrap();
        for (r, ob) in out_b.iter().enumerate() {
            ctx.set_lane(1 + r as u8);
            let from = off.map_or_else(
                || in_b.as_ref().unwrap()[r].device_ptr(),
                |o| guard.arenas[r].send_d + o as u64,
            );
            let mut args = base_args(r);
            args.u64(from).u64(ob.device_ptr()).u32(n as u32);
            args.u32(r as u32).u32(2).u32(lanes).u64(timeout);
            ctx.launch(kernel, (grid, 1, 1), (256, 1, 1), 0, &mut args)
                .unwrap();
        }
        ctx.set_lane(0);
        ctx.synchronize().unwrap();
        for (r, ob) in out_b.iter().enumerate() {
            for (i, g) in download_bf16(ob, n).into_iter().enumerate() {
                let want = f32_to_bf16(bf16_to_f32(v0[i]) + bf16_to_f32(v1[i]));
                assert_eq!(g, want, "{label} r={r} i={i}");
            }
        }
    }

    // Multi-chunk reduce_scatter (two chunks with parity flip).
    {
        let part = 128usize;
        let total = part * 2;
        let v0: Vec<u16> = (0..total)
            .map(|i| f32_to_bf16((i as f32) * 0.125))
            .collect();
        let v1: Vec<u16> = (0..total)
            .map(|i| f32_to_bf16(1.0 + (i as f32) * 0.0625))
            .collect();
        let in_b = [upload_bf16(ctx, &v0), upload_bf16(ctx, &v1)];
        let out_b = [
            DeviceBuffer::alloc(ctx, part * 2).unwrap(),
            DeviceBuffer::alloc(ctx, part * 2).unwrap(),
        ];
        ctx.finish().unwrap();
        for r in 0..2 {
            ctx.set_lane(1 + r as u8);
            let mut args = base_args(r);
            args.u64(in_b[r].device_ptr()).u64(out_b[r].device_ptr());
            args.u32(part as u32)
                .u32(64)
                .u32(r as u32)
                .u32(2)
                .u32(1)
                .u64(timeout);
            ctx.launch(&k_rs, (2, 1, 1), (256, 1, 1), 0, &mut args)
                .unwrap();
        }
        ctx.set_lane(0);
        ctx.synchronize().unwrap();
        for (r, ob) in out_b.iter().enumerate() {
            let got = download_bf16(ob, part);
            for (i, &g) in got.iter().enumerate() {
                let idx = r * part + i;
                let want = f32_to_bf16(bf16_to_f32(v0[idx]) + bf16_to_f32(v1[idx]));
                assert_eq!(g, want, "rs_bf16 r={r} i={i}");
            }
        }
    }

    // Fused BF16 add+norm across the 8192 cache cutoff.
    for width in [64usize, 8256usize] {
        let mut prev_out: Option<Vec<u16>> = None;
        for with_save in [false, true] {
            // Sum rounds in BF16 before residual add.
            let v0 = vec![f32_to_bf16(1.0); width];
            let v1 = vec![f32_to_bf16(0.005859375); width];
            let resid = vec![f32_to_bf16(-1.0); width];
            let weight = vec![f32_to_bf16(1.0); width];
            let in_b = [upload_bf16(ctx, &v0), upload_bf16(ctx, &v1)];
            let res_b = upload_bf16(ctx, &resid);
            let w_b = upload_bf16(ctx, &weight);
            let out_b = [
                DeviceBuffer::alloc(ctx, width * 2).unwrap(),
                DeviceBuffer::alloc(ctx, width * 2).unwrap(),
            ];
            let save_b = [
                DeviceBuffer::alloc(ctx, width * 2).unwrap(),
                DeviceBuffer::alloc(ctx, width * 2).unwrap(),
            ];
            let eps = 1e-6f32;
            ctx.finish().unwrap();
            for r in 0..2 {
                ctx.set_lane(1 + r as u8);
                let mut args = base_args(r);
                args.u64(in_b[r].device_ptr())
                    .u64(res_b.device_ptr())
                    .u64(w_b.device_ptr());
                args.u64(out_b[r].device_ptr()).u64(if with_save {
                    save_b[r].device_ptr()
                } else {
                    0
                });
                for u in [1u32, width as u32, eps.to_bits(), 1, r as u32, 2, 1] {
                    args.u32(u);
                }
                args.u64(timeout);
                ctx.launch(&k_norm, (1, 1, 1), (256, 1, 1), 0, &mut args)
                    .unwrap();
            }
            ctx.set_lane(0);
            ctx.synchronize().unwrap();

            // Expected: round_bf16(r0 + r1) + resid = 0.0078125.
            let ar_rounded = bf16_to_f32(f32_to_bf16(bf16_to_f32(v0[0]) + bf16_to_f32(v1[0])));
            let s_val = ar_rounded + bf16_to_f32(resid[0]);
            let inv = 1.0f32 / (s_val * s_val + eps).sqrt();
            let want_out = bf16_to_f32(f32_to_bf16(s_val * inv));
            let want_save = f32_to_bf16(s_val);
            // Skipping BF16 rounding shifts save by 25%.
            for r in 0..2 {
                let got_out = download_bf16(&out_b[r], width);
                for i in [0, width / 2, width - 1] {
                    let g = bf16_to_f32(got_out[i]);
                    assert!(
                        (g - want_out).abs() <= 1e-2,
                        "one_norm width={width} save={with_save} r={r} i={i}: got {g} want {want_out}"
                    );
                }
                if r == 0 {
                    if let Some(ref p) = prev_out {
                        assert_eq!(got_out, *p, "one_norm width={width} save vs no-save drift");
                    } else {
                        prev_out = Some(got_out);
                    }
                }
                if with_save {
                    let got_save = download_bf16(&save_b[r], width);
                    assert_eq!(got_save[0], want_save, "one_norm save width={width} r={r}");
                    assert_eq!(got_save[width - 1], want_save);
                }
            }
        }
    }

    // One-shot, pipelined, and uneven F32/BF16 all_gather.
    let run_ag2 = |kernel: &_,
                   rows: usize,
                   w: [usize; 2],
                   grid: u32,
                   elem: usize,
                   lanes: u32,
                   aliased: bool,
                   uneven: bool,
                   b0: &[u8],
                   b1: &[u8]| {
        let in_b = [upload_bytes(ctx, b0), upload_bytes(ctx, b1)];
        let tot = rows * (w[0] + w[1]) * elem;
        let mut out_b = [
            DeviceBuffer::alloc(ctx, tot).unwrap(),
            DeviceBuffer::alloc(ctx, tot).unwrap(),
        ];
        if aliased {
            out_b[0].upload(0, b0).unwrap();
            out_b[1].upload(0, b1).unwrap();
        }
        ctx.finish().unwrap();
        let p01 = (w[0] as u64) | ((w[1] as u64) << 32);
        for r in 0..2 {
            ctx.set_lane(1 + r as u8);
            let mut args = base_args(r);
            let from_p = if aliased {
                out_b[r].device_ptr()
            } else {
                in_b[r].device_ptr()
            };
            args.u64(from_p).u64(out_b[r].device_ptr()).u32(rows as u32);
            if uneven {
                args.u64(p01).u64(0).u64(0).u64(0);
            } else {
                args.u32(w[0] as u32);
            }
            args.u32(r as u32).u32(2).u32(lanes).u64(timeout);
            ctx.launch(kernel, (grid, 1, 1), (256, 1, 1), 0, &mut args)
                .unwrap();
        }
        ctx.set_lane(0);
        ctx.synchronize().unwrap();
        let (r0, r1, stride_b) = (w[0] * elem, w[1] * elem, (w[0] + w[1]) * elem);
        let mut raw = vec![0u8; tot];
        for (r, ob) in out_b.iter().enumerate() {
            ob.download(0, &mut raw).unwrap();
            for row in 0..rows {
                assert_eq!(
                    &raw[row * stride_b..row * stride_b + r0],
                    &b0[row * r0..(row + 1) * r0],
                    "ag r={r} row={row} s=0"
                );
                assert_eq!(
                    &raw[row * stride_b + r0..(row + 1) * stride_b],
                    &b1[row * r1..(row + 1) * r1],
                    "ag r={r} row={row} s=1"
                );
            }
        }
    };
    for (rows, w, grid, aliased) in [
        (2, 64, 1, false),
        (4, 20_480, 4, false),
        (4, 20_480, 4, true),
    ] {
        let b0: Vec<u8> = (0..rows * w)
            .flat_map(|i| ((i % 97) as f32 * 0.25 + 1.0).to_le_bytes())
            .collect();
        let b1: Vec<u8> = (0..rows * w)
            .flat_map(|i| (-((i % 89) as f32) * 0.125 - 0.5).to_le_bytes())
            .collect();
        run_ag2(
            &k_ag_f32,
            rows,
            [w, w],
            grid,
            4,
            1,
            aliased,
            false,
            &b0,
            &b1,
        );
    }
    for (rows, w, grid) in [(2, 64, 1), (4, 40_960, 4)] {
        let b0: Vec<u8> = (0..rows * w)
            .flat_map(|i| f32_to_bf16((i % 73) as f32 * 0.25 + 0.5).to_le_bytes())
            .collect();
        let b1: Vec<u8> = (0..rows * w)
            .flat_map(|i| f32_to_bf16((i % 67) as f32 * 0.125 - 1.0).to_le_bytes())
            .collect();
        run_ag2(&k_ag_bf16, rows, [w, w], grid, 2, 1, false, false, &b0, &b1);
    }
    for (k, rows, w, grid, elem, lanes, aliased) in [
        (&k_agu_f32, 3, [13, 19], 1, 4, sl, false),
        (&k_agu_f32, 4, [27_296, 27_312], 4, 4, 1, true),
        (&k_agu_bf16, 1, [27_296, 27_312], 1, 2, sl, false),
        (&k_agu_bf16, 8, [27_296, 27_312], 4, 2, 1, false),
    ] {
        let b0: Vec<u8> = (0..rows * w[0] * elem)
            .map(|i| (i * 31 + 7) as u8)
            .collect();
        let b1: Vec<u8> = (0..rows * w[1] * elem)
            .map(|i| (i * 17 + 3) as u8)
            .collect();
        run_ag2(k, rows, w, grid, elem, lanes, aliased, true, &b0, &b1);
    }

    drop(guard);
}

const MODE_RS_RING_HOP1: u64 = 6;
const MODE_RS_RING_HOP2: u64 = 7;

fn copy_flag(src: u64, off: usize, dst: (u64, usize, u64, usize), len: usize, flag: u64) {
    unsafe {
        std::ptr::copy_nonoverlapping(
            (src as *const u8).add(off),
            (dst.0 as *mut u8).add(dst.1),
            len,
        );
        (*(dst.2 as *const AtomicU64).add(dst.3)).store(flag, Ordering::Release);
    }
}

fn spawn_ring4_loopback(
    ranks: &[(u64, u64, u64, u64); 4],
    stop: Arc<AtomicBool>,
) -> thread::JoinHandle<()> {
    let info = *ranks;
    thread::spawn(move || {
        let mut done = [0u64; 4];
        let mut relay: [std::collections::VecDeque<(u64, u64, usize, usize)>; 4] =
            std::array::from_fn(|_| std::collections::VecDeque::new());
        while !stop.load(Ordering::Acquire) {
            let mut worked = false;
            for r in 0..4usize {
                let (prev, next) = ((r + 3) % 4, (r + 1) % 4);
                while let Some(&(seq, piece, lo, hi)) = relay[r].front() {
                    let flag = seq * FLAG_STRIDE + piece + 1;
                    if unsafe { &*(info[r].2 as *const AtomicU64).add(prev) }
                        .load(Ordering::Acquire)
                        < flag
                    {
                        break;
                    }
                    relay[r].pop_front();
                    let slot = (((seq & 1) as usize) * 4 + prev) * ArxLink::SLOT_BYTES + lo;
                    let d = (info[next].1, slot, info[next].2, prev);
                    copy_flag(info[r].1, slot, d, hi.saturating_sub(lo), flag);
                    worked = true;
                }
                let (send_h, _, _, ctl_h) = info[r];
                let base = CTL_RING + (done[r] as usize % RING_CAP) * WORK_WORDS;
                let ctl = ctl_h as *const AtomicU64;
                if unsafe { (*ctl.add(base + WORK_WORDS - 1)).load(Ordering::Acquire) }
                    != done[r] + 1
                {
                    continue;
                }
                worked = true;
                done[r] += 1;
                let w = |i: usize| unsafe { (*ctl.add(base + i)).load(Ordering::Relaxed) };
                let (op, seq, piece, slice, lo, hi) = (
                    w(0),
                    w(1),
                    w(2),
                    w(3) as usize,
                    w(4) as usize,
                    w(5) as usize,
                );
                let (par, len) = ((seq & 1) as usize, hi.saturating_sub(lo));
                let (flag, pair, opp) = (seq * FLAG_STRIDE + piece + 1, r ^ 1, (r + 2) % 4);
                let cross = if r.is_multiple_of(2) { prev } else { next };
                if op == MODE_RS_RING_HOP1 {
                    let src = par * ArxLink::SEND_BYTES + opp * slice + lo;
                    let dst = (par * 4 + pair) * ArxLink::SLOT_BYTES + lo;
                    copy_flag(
                        send_h,
                        src,
                        (info[pair].1, dst, info[pair].2, pair),
                        len,
                        flag,
                    );
                } else if op == MODE_RS_RING_HOP2 {
                    let dst = (par * 4 + r) * ArxLink::SLOT_BYTES + lo;
                    for (peer, src_off) in [
                        (cross, par * ArxLink::SEND_BYTES + cross * slice + lo),
                        (pair, par * ArxLink::SEND_BYTES + pair * slice + lo),
                    ] {
                        copy_flag(
                            send_h,
                            src_off,
                            (info[peer].1, dst, info[peer].2, r),
                            len,
                            flag,
                        );
                    }
                } else {
                    let src = par * ArxLink::SEND_BYTES + lo;
                    let dst = (par * 4 + r) * ArxLink::SLOT_BYTES + lo;
                    for peer in [prev, next] {
                        copy_flag(send_h, src, (info[peer].1, dst, info[peer].2, r), len, flag);
                    }
                    relay[r].push_back((seq, piece, lo, hi));
                }
            }
            if !worked {
                std::hint::spin_loop();
            }
        }
    })
}

#[test]
fn arx_ring4_parity() {
    let _guard = GPU_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    let Ok(ctx) = cached_context::<Context>() else {
        return;
    };
    let text = format!(
        "#define ARX_RING_RS 1\n{}",
        flatten_arx("arx.cu", arx::source().0)
    );
    let c = |name| ctx.compile(&text, name).unwrap();
    let (k_rs_bf, k_rs_fp8, k_two_bf, k_ag_f32) = (
        c("tessera_arx_rs_bf16io_bf16"),
        c("tessera_arx_rs_bf16io_fp8"),
        c("tessera_arx_two_bf16io_bf16"),
        c("tessera_arx_allgather"),
    );
    let arenas: [_; 4] = std::array::from_fn(|_| RankArena::new(ctx, 4));
    ctx.finish().unwrap();
    let stop = Arc::new(AtomicBool::new(false));
    let info = std::array::from_fn(|r| {
        let a = &arenas[r];
        (a.send_h, a.recv_h, a.flag_h, a.ctl_h)
    });
    let proxy = Some(spawn_ring4_loopback(&info, stop.clone()));
    let guard = LoopbackGuard {
        ctx,
        arenas,
        stop,
        proxy,
    };
    let timeout = (10.0 * ctx.ticks()) as u64;
    let run_ring4 = |k: &_,
                     ib: &[DeviceBuffer<Context>; 4],
                     ob: &[DeviceBuffer<Context>; 4],
                     len: u32,
                     mp: Option<u32>,
                     grid: u32| {
        ctx.finish().unwrap();
        for r in 0..4 {
            ctx.set_lane(1 + r as u8);
            let mut a = guard.arenas[r].base_args();
            a.u64(ib[r].device_ptr()).u64(ob[r].device_ptr()).u32(len);
            if let Some(m) = mp {
                a.u32(m);
            }
            a.u32(r as u32).u32(4).u32(1).u64(timeout);
            ctx.launch(k, (grid, 1, 1), (256, 1, 1), 0, &mut a).unwrap();
        }
        ctx.set_lane(0);
        ctx.synchronize().unwrap();
    };
    // 4-rank ring reduce_scatter (multi-chunk BF16 and multi-piece FP8).
    for (label, kernel, part, mp, grid, step, tol) in [
        (
            "rs_bf16", &k_rs_bf, 256usize, 128u32, 2u32, 1usize, 0.0625f32,
        ),
        ("rs_fp8", &k_rs_fp8, 262_144, 262_144, 4, 257, 0.25),
    ] {
        let vals: [Vec<u16>; 4] = std::array::from_fn(|r| {
            (0..part * 4)
                .map(|i| f32_to_bf16((r + 1) as f32 * 0.25 + ((i % 13) as f32 - 6.0) * 0.125))
                .collect()
        });
        let in_b = std::array::from_fn(|r| upload_bf16(ctx, &vals[r]));
        let out_b = std::array::from_fn(|_| DeviceBuffer::alloc(ctx, part * 2).unwrap());
        run_ring4(kernel, &in_b, &out_b, part as u32, Some(mp), grid);
        for (r, ob) in out_b.iter().enumerate() {
            let got = download_bf16(ob, part);
            for i in (0..part).step_by(step) {
                let want: f32 = (0..4).map(|k| bf16_to_f32(vals[k][r * part + i])).sum();
                assert!(
                    (bf16_to_f32(got[i]) - want).abs() <= tol,
                    "{label} r={r} i={i}"
                );
            }
        }
    }
    // 4-rank ring two-shot BF16 all_reduce.
    let n = 4096usize;
    let vals: [Vec<u16>; 4] = std::array::from_fn(|r| {
        (0..n)
            .map(|i| f32_to_bf16((r + 1) as f32 * 0.5 + (i % 11) as f32 * 0.125))
            .collect()
    });
    let in_b = std::array::from_fn(|r| upload_bf16(ctx, &vals[r]));
    let out_b = std::array::from_fn(|_| DeviceBuffer::alloc(ctx, n * 2).unwrap());
    run_ring4(&k_two_bf, &in_b, &out_b, n as u32, None, 2);
    for (r, ob) in out_b.iter().enumerate() {
        for (i, g) in download_bf16(ob, n).into_iter().enumerate() {
            let want: f32 = (0..4).map(|k| bf16_to_f32(vals[k][i])).sum();
            assert!((bf16_to_f32(g) - want).abs() <= 0.0625, "two r={r} i={i}");
        }
    }
    // 4-rank ring pipelined F32 all_gather (>256 KiB).
    let (rows, width) = (4usize, 20_480usize);
    let vals_f32: [Vec<f32>; 4] = std::array::from_fn(|r| {
        (0..rows * width)
            .map(|i| (r + 1) as f32 * 10.0 + (i % 61) as f32 * 0.25)
            .collect()
    });
    let in_ag = std::array::from_fn(|r| upload_f32(ctx, &vals_f32[r]));
    let out_ag = std::array::from_fn(|_| DeviceBuffer::alloc(ctx, rows * width * 16).unwrap());
    run_ring4(
        &k_ag_f32,
        &in_ag,
        &out_ag,
        rows as u32,
        Some(width as u32),
        4,
    );
    for ob in &out_ag {
        let got = download_f32(ob, rows * width * 4);
        for row in 0..rows {
            for src in 0..4 {
                for col in (0..width).step_by(257) {
                    assert_eq!(
                        got[row * width * 4 + src * width + col],
                        vals_f32[src][row * width + col]
                    );
                }
            }
        }
    }
}
