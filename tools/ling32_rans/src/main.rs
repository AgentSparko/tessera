//! Benchmark CLI for warp-parallel lossless rANS-32 on Ling-3.2 shapes.

use ling32_rans::{
    max_ulp_diff_f32, rel_l2_diff_f32, shannon_entropy_bytes, EcMxInt8, MxInt8, Rng, WeightDist,
    DEFAULT_ROWS_PER_TILE,
};

fn main() {
    let rows = 2048usize;
    let cols = 4096usize;
    let peak_gb10 = 273.0f64;
    let mut rng = Rng::new(2026);
    let x: Vec<f32> = (0..3 * cols).map(|_| rng.normal() as f32).collect();

    println!("# Ling-3.2-Flash TP=4 KDA Shard [{rows}, {cols}] — Lossless rANS-32 (`ec_mxint8`)");
    println!(
        "Tile size: {DEFAULT_ROWS_PER_TILE} rows/warp ({} tiles, 160B/desc + 20 KiB LUTs), GB10 peak = {peak_gb10:.0} GB/s (projected, CPU-verified)\n",
        rows / DEFAULT_ROWS_PER_TILE
    );
    println!("| Distribution | H(Q) b/el | H(S)/32 b/el | Ser b/el | Dev b/el | Dev Ratio | Proj GB/s | Plane Diff | Warp GEMV ULP | vs Serial RelL2 |");
    println!("|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|");

    for (idx, dist) in [
        WeightDist::Gaussian,
        WeightDist::StudentT6,
        WeightDist::StudentT4,
        WeightDist::Laplace,
        WeightDist::StudentT3,
    ]
    .into_iter()
    .enumerate()
    {
        let w = dist.sample(rows, cols, 9001 + idx as u64);
        let mx = MxInt8::quantize(&w, rows, cols);
        let q_u8: Vec<u8> = mx.q.iter().map(|&v| v as u8).collect();
        let h_q = shannon_entropy_bytes(&q_u8);
        let h_s = shannon_entropy_bytes(&mx.s) / 32.0;

        let enc = EcMxInt8::encode(&mx, DEFAULT_ROWS_PER_TILE);
        let dec = enc.decode_checked().expect("checked decode");
        let plane_diff = dec.q.iter().zip(&mx.q).filter(|(a, b)| a != b).count()
            + dec.s.iter().zip(&mx.s).filter(|(a, b)| a != b).count();
        assert_eq!(plane_diff, 0);

        // Evaluate M=3 fused warp GEMV against references.
        let y_warp_enc = enc.gemv_warp_checked(&x, 3).expect("checked warp gemv");
        let y_warp_ref = mx.gemv_warp_ref(&x, 3);
        let y_serial_ref = mx.gemv_serial_ref(&x, 3);
        let warp_ulp = max_ulp_diff_f32(&y_warp_enc, &y_warp_ref);
        let vs_serial_l2 = rel_l2_diff_f32(&y_warp_enc, &y_serial_ref);
        assert_eq!(warp_ulp, 0);

        println!(
            "| {:<17} | {:9.4} | {:12.4} | {:8.4} | {:8.4} | {:8.4}x | {:9.1} | {:10} | {:13} | {:15.3e} |",
            dist.name(),
            h_q,
            h_s,
            enc.serialized_bits_per_elem(),
            enc.device_bits_per_elem(),
            enc.device_compression_ratio(),
            enc.projected_effective_gbs(peak_gb10),
            plane_diff,
            warp_ulp,
            vs_serial_l2,
        );
    }
}
