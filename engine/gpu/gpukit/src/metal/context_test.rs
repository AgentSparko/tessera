use super::Context;
use super::context::ComputePipeline;
use crate::device::Device;
use crate::launch::{KernelArgs, Launch};

const SRC: &str = "\
#include <metal_stdlib>
using namespace metal;
kernel void pc_k0(device float* o [[buffer(0)]], uint i [[thread_position_in_grid]]) { o[i] = 0.0f; }
kernel void pc_k1(device float* o [[buffer(0)]], uint i [[thread_position_in_grid]]) { o[i] = 1.0f; }
kernel void pc_k2(device float* o [[buffer(0)]], uint i [[thread_position_in_grid]]) { o[i] = 2.0f; }
kernel void pc_k3(device float* o [[buffer(0)]], uint i [[thread_position_in_grid]]) { o[i] = 3.0f; }
";

fn with_metal(f: impl FnOnce(Context)) {
    if let Ok(ctx) = Context::new() {
        f(ctx);
    }
}

/// Pinned and registered host memory work via GPU addresses.
#[test]
fn pin_round_trip() {
    use crate::device::DeviceBuffer;
    use tessera_mem::Backing;

    with_metal(|ctx| {
        let mut buf = DeviceBuffer::pinned(&ctx, 16).expect("pin");
        assert_ne!(buf.device_ptr(), 0);
        let mapped = buf.mapped_mut().expect("host view");
        for (i, chunk) in mapped.as_chunks_mut::<4>().0.iter_mut().enumerate() {
            *chunk = (i as f32).to_le_bytes();
        }
        let mut host = [1.0f32, 2.0, 3.0, 4.0];
        let reg = ctx
            .register(host.as_mut_ptr().cast(), size_of_val(&host))
            .expect("register");
        let src = "\
#include <metal_stdlib>
using namespace metal;
kernel void inc(constant ulong& dst_addr [[buffer(0)]],
                device const float* add [[buffer(1)]],
                uint i [[thread_position_in_grid]]) {
    device float* dst = reinterpret_cast<device float*>(dst_addr);
    dst[i] += add[i];
}
";
        let kernel = ctx.compile_kernel(src, "inc").expect("compile");
        let mut args = KernelArgs::new();
        args.u64(buf.device_ptr()).device_ptr(reg);
        ctx.launch(&kernel, (1, 1, 1), (4, 1, 1), 0, &mut args)
            .expect("launch");
        let graph = ctx
            .capture(|| -> Result<(), crate::Error> {
                let mut g_args = KernelArgs::new();
                g_args.u64(buf.device_ptr()).device_ptr(reg);
                ctx.launch(&kernel, (1, 1, 1), (4, 1, 1), 0, &mut g_args)
            })
            .expect("capture");
        ctx.replay(&graph).expect("replay");
        ctx.finish().expect("finish");
        let mut bytes = [0u8; 16];
        buf.read_bytes(&mut bytes).expect("read");
        let out: Vec<f32> = bytes
            .as_chunks::<4>()
            .0
            .iter()
            .map(|b| f32::from_le_bytes(*b))
            .collect();
        assert_eq!(out, [2.0, 5.0, 8.0, 11.0]);
        ctx.unregister(host.as_mut_ptr().cast());
    });
}

/// Concurrent compiles share one set of pipelines.
#[test]
fn compile_race_free() {
    with_metal(|ctx| {
        let a = ctx.compile_library(SRC).expect("first library compile");
        let b = ctx.compile_library(SRC).expect("cached library compile");
        assert!(std::ptr::eq(
            objc2::rc::Retained::as_ptr(&a),
            objc2::rc::Retained::as_ptr(&b)
        ));
        let entries = ["pc_k0", "pc_k1", "pc_k2", "pc_k3"];
        let handles: Vec<_> = (0..8)
            .map(|_| {
                std::thread::spawn(move || {
                    let ctx = Context::new().expect("device");
                    for _ in 0..4 {
                        for e in entries {
                            ctx.compile_kernel(SRC, e).expect("pipeline compile");
                        }
                    }
                })
            })
            .collect();
        for h in handles {
            h.join().expect("worker panicked: a pipeline race?");
        }
    });
}

const CHAIN_SRC: &str = "\
#include <metal_stdlib>
using namespace metal;
kernel void add_one(
    device float* x [[buffer(0)]],
    constant float& step [[buffer(1)]],
    uint i [[thread_position_in_grid]]) {
    if (i == 0u) x[0] += step;
}
";

/// One `add_one` launch that adds `step` to `x[0]`.
fn add_step(
    ctx: &Context,
    kernel: &ComputePipeline,
    ptr: u64,
    step: f32,
) -> Result<(), crate::Error> {
    let mut args = KernelArgs::new();
    args.device_ptr(ptr).bytes(&step.to_le_bytes());
    ctx.launch(kernel, (1, 1, 1), (1, 1, 1), 0, &mut args)
}

fn read_f32(ctx: &Context, ptr: u64) -> f32 {
    let mut raw = [0u8; 4];
    ctx.download(ptr, &mut raw).expect("download");
    f32::from_le_bytes(raw)
}

fn capture_chain(ctx: &Context, ptr: u64, steps: usize) -> super::Graph {
    let kernel = ctx.compile_kernel(CHAIN_SRC, "add_one").expect("compile");
    let graph = ctx
        .capture(|| -> Result<(), crate::Error> {
            assert!(ctx.capturing());
            ctx.set_concurrent(true);
            for _ in 0..steps {
                add_step(ctx, &kernel, ptr, 1.0)?;
                ctx.barrier()?;
            }
            ctx.set_concurrent(false);
            Ok(())
        })
        .expect("capture");
    assert!(!ctx.capturing());
    graph
}

/// Captured graphs replay across chunked buffers with barriers.
#[test]
fn graph_replay_chunked() {
    with_metal(|ctx| {
        let ptr = ctx.alloc(16).expect("alloc");
        let steps = 700usize;
        let graph = capture_chain(&ctx, ptr, steps);
        for round in 1..=3 {
            let init = (round as f32) * 10.0;
            ctx.upload(ptr, &init.to_le_bytes()).expect("upload");
            ctx.replay(&graph).expect("replay");
            ctx.finish().expect("finish");
            assert_eq!(read_f32(&ctx, ptr), init + steps as f32);
        }
        // Worker teardown without explicit finish still commits the tail.
        ctx.upload(ptr, &0.0f32.to_le_bytes()).expect("reset");
        let (w_ctx, w_graph) = (ctx.clone(), graph.clone());
        std::thread::spawn(move || w_ctx.replay(&w_graph).expect("worker replay"))
            .join()
            .expect("worker join");
        assert_eq!(read_f32(&ctx, ptr), steps as f32);
        // Unretained blit retains buffers freed before finish.
        let (src, dst) = (ctx.alloc(16).unwrap(), ctx.alloc(16).unwrap());
        ctx.upload(src, &42.5f32.to_le_bytes()).unwrap();
        ctx.replay(&graph).unwrap();
        ctx.copy_d2d(dst, src, 4).unwrap();
        ctx.free(src);
        ctx.finish().unwrap();
        assert_eq!(read_f32(&ctx, dst), 42.5);
        ctx.free(dst);
        ctx.free(ptr);
    });
}

/// Capture guards, mode flips, and mixed replay paths work.
#[test]
fn graph_capture_guards() {
    use crate::device::DeviceBuffer;
    use tessera_mem::Backing;

    let Ok(ctx) = Context::new() else {
        eprintln!("skip: no Metal device");
        return;
    };
    let kernel = ctx.compile_kernel(CHAIN_SRC, "add_one").expect("compile");
    let ptr = ctx.alloc(16).expect("alloc");
    let mut pinned = DeviceBuffer::pinned(&ctx, 16).expect("pin");
    pinned.upload(0, &[7u8; 4]).expect("init pinned");
    let empty = ctx
        .capture(|| -> Result<(), crate::Error> { Ok(()) })
        .expect("empty");
    ctx.replay(&empty).expect("replay empty");
    ctx.finish().expect("finish empty");

    let g1 = ctx
        .capture(|| -> Result<(), crate::Error> {
            assert!(
                ctx.capture(|| -> Result<(), crate::Error> { Ok(()) })
                    .is_err()
            );
            assert!(ctx.replay(&empty).is_err());
            assert!(ctx.finish().is_err());
            assert!(ctx.upload(ptr, &[0u8; 4]).is_err());
            let mut raw = [0u8; 4];
            assert!(ctx.download(ptr, &mut raw).is_err());
            assert!(ctx.zero(ptr, 4).is_err());
            assert!(ctx.copy_d2d(ptr, ptr, 4).is_err());
            assert!(ctx.mapped(ptr, 4).is_none());
            assert!(pinned.mapped().is_none());
            assert!(pinned.mapped_mut().is_none());
            assert!(pinned.upload(0, &[9u8; 4]).is_err());
            assert!(pinned.download(0, &mut raw).is_err());

            ctx.set_concurrent(true);
            add_step(&ctx, &kernel, ptr, 2.0)?;
            // Mode flip preserves the fence between launches.
            ctx.set_concurrent(false);
            ctx.set_concurrent(true);
            add_step(&ctx, &kernel, ptr, 3.0)?;
            ctx.set_concurrent(false);
            Ok(())
        })
        .expect("capture g1");
    let mut check = [0u8; 4];
    pinned.download(0, &mut check).expect("read pinned");
    assert_eq!(check, [7u8; 4]);

    // Mixed direct launch and back-to-back graph replays.
    ctx.upload(ptr, &10.0f32.to_le_bytes()).expect("upload");
    add_step(&ctx, &kernel, ptr, 1.0).expect("direct 1");
    ctx.replay(&g1).expect("replay 1");
    ctx.replay(&g1).expect("replay 2");
    add_step(&ctx, &kernel, ptr, 1.0).expect("direct 2");
    ctx.finish().expect("finish mixed");
    assert_eq!(read_f32(&ctx, ptr), 22.0);
    ctx.free(ptr);
    drop(pinned);
    drop(ctx);

    // Dropped context IDs never match fresh contexts.
    for _ in 0..8 {
        let fresh = Context::new().expect("fresh context");
        assert!(fresh.replay(&g1).is_err());
    }
}

/// A stored kernel loads and runs without its source.
#[test]
fn disk_cache_round_trip() {
    use crate::cache::DiskCache;

    let Ok(ctx) = Context::new() else {
        eprintln!("skip: no Metal device");
        return;
    };
    let dir = tessera_testkit::Scratch::new("metal-disk");
    let disk = DiskCache::new(Some(dir.to_path_buf()), Vec::new());
    let src = CHAIN_SRC.replace("add_one", "disk_add_one");
    ctx.compile_cached(&disk, &src, "disk_add_one")
        .expect("compile");
    let mut stored = Vec::new();
    if let Ok(entries) = std::fs::read_dir(&*dir) {
        for entry in entries {
            stored.push(entry.expect("entry").path());
        }
    }
    if stored.is_empty() && ctx.name().contains("Paravirtual") {
        eprintln!("skip: paravirtual Metal device cannot load stored archives");
        return;
    }
    assert_eq!(stored.len(), 1);
    let device = objc2_metal::MTLCreateSystemDefaultDevice().expect("device");
    let library = super::pipeline_cache::load(&device, &stored[0]).expect("stored library");
    let kernel = ctx
        .pipeline(&library, "disk_add_one", "disk_add_one#stored")
        .expect("stored pipeline");
    let ptr = ctx.alloc(16).expect("alloc");
    add_step(&ctx, &kernel, ptr, 2.0).expect("launch");
    ctx.finish().expect("finish");
    assert_eq!(read_f32(&ctx, ptr), 2.0);
    ctx.free(ptr);
}

/// Tuned chunks honor barriers without exhausting the command queue.
#[test]
fn graph_replay_tuned_chunks() {
    with_metal(|ctx| {
        let ptr = ctx.alloc(16).expect("alloc");
        for (steps, chunks) in [(700, (8, 32)), (700, (256, 2048)), (9000, (8, 32))] {
            let graph = capture_chain(&ctx, ptr, steps);
            ctx.upload(ptr, &0.0f32.to_le_bytes()).expect("upload");
            ctx.replay_chunks(&graph, chunks).expect("replay_chunks");
            ctx.finish().expect("finish");
            assert_eq!(read_f32(&ctx, ptr), steps as f32);
        }
        ctx.free(ptr);
    });
}

#[test]
fn metal_queue_fence() {
    use crate::device::{DeviceBuffer, QueueFence};
    use objc2_metal::{MTLCommandQueue, MTLCreateSystemDefaultDevice, MTLDevice};
    use std::sync::Arc;
    use tessera_mem::Backing;

    let Ok(ctx) = Context::new() else { return };
    let f = Arc::new(QueueFence::new());
    let pin = DeviceBuffer::pinned(&ctx, 16)
        .unwrap()
        .with_fence(f.clone());
    let dev = DeviceBuffer::alloc(&ctx, 16).unwrap().with_fence(f.clone());
    let t = ctx.note_queued();
    f.mark(&ctx, t);
    let err = std::thread::spawn(move || {
        pin.download(0, &mut [0; 4]).is_err()
            && dev.download(0, &mut [0; 4]).is_err()
            && dev.read_bytes(&mut [0; 4]).is_err()
    });
    assert!(err.join().unwrap());
    ctx.finish().unwrap();
    assert!(ctx.finished_ticket() >= t && f.sync(&ctx).is_ok());
    // Cross-thread mark poisons instead of overwriting the owner.
    f.mark(&ctx, ctx.note_queued());
    let (f2, c2) = (f.clone(), ctx.clone());
    std::thread::spawn(move || f2.mark(&c2, c2.note_queued()))
        .join()
        .unwrap();
    assert!(f.is_poisoned() && f.check_access(&ctx).is_err() && f.sync(&ctx).is_err());
    // Failed command status and failed tickets block sync.
    let d = MTLCreateSystemDefaultDevice().unwrap();
    let cmd = d.newCommandQueue().unwrap().commandBuffer().unwrap();
    assert!(super::check_cmd(&cmd).is_err());
    f.clear();
    let dev = DeviceBuffer::alloc(&ctx, 16).unwrap().with_fence(f.clone());
    let tf = ctx.note_queued();
    f.mark(&ctx, tf);
    super::fail_ticket(ctx.id(), tf);
    ctx.finish().unwrap();
    assert!(ctx.finished_ticket() < tf && dev.read_bytes(&mut [0; 4]).is_err() && f.is_poisoned());
}

#[test]
fn max_buffer_error() {
    let err = super::context::alloc_error(41_887_454_464, 41_750_000_000);
    let msg = err.to_string();
    assert!(msg.contains("41887454464") && msg.contains("41750000000") && err.is_oom());
    with_metal(|ctx| {
        assert!(ctx.limits().max_buffer_bytes.is_some_and(|n| n > 0));
    });
}
