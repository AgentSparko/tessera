//! Shared loopback harness for communicating ARX CUDA parity tests.

#![cfg(feature = "cuda")]
#![allow(dead_code)]

use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::{Arc, Mutex};
use std::thread;
use tessera_device_grid::arx;
use tessera_engine_comm::ArxLink;
use tessera_gpukit::cuda::Context;
use tessera_gpukit::device::{Device, DeviceBuffer};
use tessera_gpukit::launch::KernelArgs;
use tessera_mem::Backing;

pub const CTL_DIRECT_ACK: usize = 9;
pub const CTL_RING: usize = 16;
pub const RING_CAP: usize = 64;
pub const WORK_WORDS: usize = 7;
pub const MODE_SCATTER_PIECE: u64 = 3;
pub const MODE_FULL_SINGLE: u64 = 5;
pub const MODE_DIRECT_FULL: u64 = 8;
pub const TAIL_TAG: u64 = 0x7FF5_D1A9_0000_0000;
pub const FLAG_STRIDE: u64 = 32;
pub const LANES_SINGLE_BIT: u32 = 1 << 16;
pub static GPU_LOCK: Mutex<()> = Mutex::new(());

pub fn f32_to_bf16(v: f32) -> u16 {
    let b = v.to_bits();
    ((b.wrapping_add(0x7FFF + ((b >> 16) & 1))) >> 16) as u16
}

pub fn bf16_to_f32(b: u16) -> f32 {
    f32::from_bits(u32::from(b) << 16)
}

pub struct RankArena {
    pub send_h: u64,
    pub send_d: u64,
    pub recv_h: u64,
    pub recv_d: u64,
    pub flag_h: u64,
    pub flag_d: u64,
    pub ctl_h: u64,
    pub ctl_d: u64,
    pub state: DeviceBuffer<Context>,
    pub blocks: DeviceBuffer<Context>,
}

impl RankArena {
    pub fn new(ctx: &Context, ranks: usize) -> Self {
        let st = 2 * ArxLink::SEND_BYTES + ArxLink::DIRECT_SLOTS * ArxLink::DIRECT_SLOT_BYTES;
        let ((send_h, send_d), (recv_h, recv_d)) = (
            ctx.pin(st).unwrap(),
            ctx.pin(2 * ranks * ArxLink::SLOT_BYTES).unwrap(),
        );
        let ((flag_h, flag_d), (ctl_h, ctl_d)) = (ctx.pin(4096).unwrap(), ctx.pin(8192).unwrap());
        unsafe {
            std::ptr::write_bytes(flag_h as *mut u8, 0, 4096);
            std::ptr::write_bytes(ctl_h as *mut u8, 0, 8192);
        }
        let [state, blocks] = [0, 1].map(|_| {
            let b = DeviceBuffer::alloc(ctx, 256).unwrap();
            b.zero().unwrap();
            b
        });
        Self {
            send_h,
            send_d,
            recv_h,
            recv_d,
            flag_h,
            flag_d,
            ctl_h,
            ctl_d,
            state,
            blocks,
        }
    }

    pub fn free(&self, ctx: &Context) {
        for h in [self.send_h, self.recv_h, self.flag_h, self.ctl_h] {
            ctx.unpin(h);
        }
    }

    pub fn base_args(&self) -> KernelArgs {
        let mut a = KernelArgs::new();
        a.u64(self.send_d).u64(self.recv_d).u64(self.flag_d);
        a.u64(self.ctl_d).device_ptr(self.state.device_ptr());
        a.device_ptr(self.blocks.device_ptr());
        a
    }

    pub fn send_args(&self, from: u64, n: usize) -> KernelArgs {
        let mut a = KernelArgs::new();
        a.u64(self.send_d).u64(self.ctl_d);
        a.device_ptr(self.state.device_ptr());
        a.device_ptr(self.blocks.device_ptr());
        a.u64(from).u32(n as u32);
        a
    }
}

pub struct LoopbackGuard<'a, const N: usize> {
    pub ctx: &'a Context,
    pub arenas: [RankArena; N],
    pub stop: Arc<AtomicBool>,
    pub proxy: Option<thread::JoinHandle<()>>,
}

impl<const N: usize> Drop for LoopbackGuard<'_, N> {
    fn drop(&mut self) {
        self.stop.store(true, Ordering::Release);
        if let Some(h) = self.proxy.take() {
            let _ = h.join();
        }
        let _ = self.ctx.synchronize();
        self.arenas.iter().for_each(|a| a.free(self.ctx));
    }
}

fn spawn_loopback(
    ranks: &[(u64, u64, u64, u64); 2],
    stop: Arc<AtomicBool>,
) -> thread::JoinHandle<()> {
    let info = *ranks;
    thread::spawn(move || {
        let mut done = [0u64; 2];
        while !stop.load(Ordering::Acquire) {
            let mut worked = false;
            for r in 0..2usize {
                let (send_h, _, _, ctl_h) = info[r];
                let (_, peer_recv_h, peer_flag_h, _) = info[1 - r];
                let Some((op, seq, piece, slice, lo, hi)) = poll_ctl(ctl_h, &mut done[r]) else {
                    continue;
                };
                let ctl = ctl_h as *const AtomicU64;
                worked = true;
                let (par, len) = ((seq & 1) as usize, hi.saturating_sub(lo));
                let (flag, peer) = (seq * FLAG_STRIDE + piece + 1, 1 - r);
                let dst_slot = (par * 2 + r) * ArxLink::SLOT_BYTES + lo;
                let (direct, single) = (op == MODE_DIRECT_FULL, op == MODE_FULL_SINGLE);
                let src_off = if direct {
                    slice + lo
                } else if op == MODE_SCATTER_PIECE {
                    par * ArxLink::SEND_BYTES + peer * slice + lo
                } else {
                    par * ArxLink::SEND_BYTES + lo
                };
                unsafe {
                    let dst = (peer_recv_h as *mut u8).add(dst_slot);
                    std::ptr::copy_nonoverlapping((send_h as *const u8).add(src_off), dst, len);
                    if single {
                        let tail = dst.add((len + 7) & !7) as *const AtomicU64;
                        (*tail).store(flag ^ TAIL_TAG, Ordering::Release);
                    } else {
                        (*(peer_flag_h as *const AtomicU64).add(r)).store(flag, Ordering::Release);
                    }
                    if direct {
                        (*ctl.add(CTL_DIRECT_ACK)).store(seq, Ordering::Release);
                    }
                }
            }
            if !worked {
                std::hint::spin_loop();
            }
        }
    })
}

pub fn upload_bytes(ctx: &Context, bytes: &[u8]) -> DeviceBuffer<Context> {
    let mut buf = DeviceBuffer::alloc(ctx, bytes.len()).unwrap();
    buf.upload(0, bytes).unwrap();
    buf
}

pub fn upload_bf16(ctx: &Context, v: &[u16]) -> DeviceBuffer<Context> {
    upload_bytes(
        ctx,
        &v.iter().flat_map(|x| x.to_le_bytes()).collect::<Vec<_>>(),
    )
}

pub fn download_bf16(buf: &DeviceBuffer<Context>, n: usize) -> Vec<u16> {
    let mut raw = vec![0u8; n * 2];
    buf.download(0, &mut raw).unwrap();
    raw.as_chunks::<2>()
        .0
        .iter()
        .map(|&c| u16::from_le_bytes(c))
        .collect()
}

pub fn upload_f32(ctx: &Context, v: &[f32]) -> DeviceBuffer<Context> {
    upload_bytes(
        ctx,
        &v.iter().flat_map(|x| x.to_le_bytes()).collect::<Vec<_>>(),
    )
}

pub fn download_f32(buf: &DeviceBuffer<Context>, n: usize) -> Vec<f32> {
    let mut raw = vec![0u8; n * 4];
    buf.download(0, &mut raw).unwrap();
    raw.as_chunks::<4>()
        .0
        .iter()
        .map(|&c| f32::from_le_bytes(c))
        .collect()
}

pub fn flatten_arx(file: &str, src: &str) -> String {
    let (_, self_copy, wire, split) = arx::source();
    let options = tessera_device::Options::plain(tessera_device::Backend::Cuda);
    tessera_device::flatten(
        file,
        src,
        &|name| match name {
            "self_copy.cuh" => Some(self_copy.to_string()),
            "arx_wire.cuh" => Some(wire.to_string()),
            "split.cuh" => Some(split.to_string()),
            _ => None,
        },
        &options,
    )
    .unwrap()
    .text
}

pub fn open_loopback2(ctx: &Context) -> LoopbackGuard<'_, 2> {
    let arenas = [RankArena::new(ctx, 2), RankArena::new(ctx, 2)];
    ctx.finish().unwrap();
    let stop = Arc::new(AtomicBool::new(false));
    let info = std::array::from_fn(|r| {
        (
            arenas[r].send_h,
            arenas[r].recv_h,
            arenas[r].flag_h,
            arenas[r].ctl_h,
        )
    });
    let proxy = Some(spawn_loopback(&info, stop.clone()));
    LoopbackGuard {
        ctx,
        arenas,
        stop,
        proxy,
    }
}

pub fn run_ranks(ctx: &Context, n: usize, f: &dyn Fn(usize)) {
    ctx.finish().unwrap();
    for r in 0..n {
        ctx.set_lane(1 + r as u8);
        f(r);
    }
    ctx.set_lane(0);
    ctx.synchronize().unwrap();
}

pub fn alloc_n<const N: usize>(ctx: &Context, bytes: usize) -> [DeviceBuffer<Context>; N] {
    std::array::from_fn(|_| DeviceBuffer::alloc(ctx, bytes).unwrap())
}

pub fn poll_ctl(ctl_h: u64, done: &mut u64) -> Option<(u64, u64, u64, usize, usize, usize)> {
    let base = CTL_RING + (*done as usize % RING_CAP) * WORK_WORDS;
    let ctl = ctl_h as *const AtomicU64;
    if unsafe { (*ctl.add(base + WORK_WORDS - 1)).load(Ordering::Acquire) } != *done + 1 {
        return None;
    }
    *done += 1;
    let w = |i: usize| unsafe { (*ctl.add(base + i)).load(Ordering::Relaxed) };
    Some((
        w(0),
        w(1),
        w(2),
        w(3) as usize,
        w(4) as usize,
        w(5) as usize,
    ))
}
