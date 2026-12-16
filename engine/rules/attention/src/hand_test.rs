use crate::hand::{ConvKernels, HandConv};
use tessera_lower::{Extent, Keeping, Kernel, Load, Source};

fn stub_source(_: &'static str) -> Source {
    unreachable!()
}

fn stub_entry(_: usize, _: usize) -> Option<&'static str> {
    Some("conv")
}

static TEST_KERNELS: ConvKernels = ConvKernels {
    name: "test_conv",
    source: stub_source,
    lacks: &[],
    guess: 1.0,
    group_bytes: 0,
    entry: stub_entry,
    silu: true,
    bias_silu: false,
};

fn make_conv(rows: usize, keeping: Keeping) -> HandConv {
    HandConv {
        seqs: 1,
        rows: Extent::Fixed(rows),
        width: 128,
        taps: 4,
        dilation: 3,
        io_flags: 0,
        keeping,
        entry: "conv",
        post_mode: 0,
        post_scale: 1.0,
        decode_max_rows: 16,
        block_rows: 16,
        inline_commit: false,
        threads_override: None,
        source_with: None,
        kernels: &TEST_KERNELS,
    }
}

#[test]
fn hand_conv_prefill_load() {
    let rows = 2048;
    let len = rows * 128;
    let stores = make_conv(rows, Keeping::Stores).load(len).unwrap();
    let peeks = make_conv(rows, Keeping::Peeks).load(len).unwrap();
    let commits = make_conv(rows, Keeping::Commits).load(len).unwrap();
    assert_eq!(commits.written, 4608.0);
    assert_eq!(peeks.written, 1_048_576.0);
    assert_eq!(stores.written, peeks.written + commits.written);
    let sum_reads = |l: &Load| l.reads.iter().sum::<f64>();
    assert!(sum_reads(&stores) > sum_reads(&peeks));
    assert!(stores.trips > peeks.trips);
    assert_ne!(stores.threads, commits.threads);
    let total = |l: &Load, f: fn(&Load) -> f64| l.threads as f64 * l.trips * f(l);
    let close = |a: f64, b: f64| assert!((a - b).abs() < 1e-6, "{a} != {b}");
    close(
        total(&stores, |l| l.trip.float),
        total(&peeks, |l| l.trip.float) + total(&commits, |l| l.trip.float),
    );
    close(
        total(&stores, |l| l.trip.stores),
        total(&peeks, |l| l.trip.stores) + total(&commits, |l| l.trip.stores),
    );
    close(
        total(&stores, |l| l.trip.loads),
        total(&peeks, |l| l.trip.loads) + total(&commits, |l| l.trip.loads),
    );
    close(total(&stores, |l| l.trip.float), 2_097_152.0);
    close(total(&stores, |l| l.trip.stores), 65_824.0);
    close(total(&stores, |l| l.trip.loads), 327_968.0);
}

#[test]
fn hand_conv_decode_load() {
    let len = 128;
    let peeks = make_conv(1, Keeping::Peeks).load(len).unwrap();
    let stores = make_conv(1, Keeping::Stores).load(len).unwrap();
    assert_eq!(peeks.written, 512.0);
    assert_eq!(stores.written, 5120.0);
    let mut b_f32 = make_conv(1, Keeping::Peeks);
    b_f32.post_mode = 4;
    let mut b_bf16 = make_conv(1, Keeping::Peeks);
    b_bf16.post_mode = 5;
    assert_eq!(b_f32.load(len).unwrap().reads.last().copied(), Some(512.0));
    assert_eq!(b_bf16.load(len).unwrap().reads.last().copied(), Some(256.0));
}
