//! Benchmark CLI for warp-parallel lossless rANS-32 on Ling-3.2 shapes.

use ling32_rans::{shannon_entropy_bytes, EcMxInt8, MxInt8, WeightDist, DEFAULT_ROWS_PER_TILE};

fn main() {
    let rows = 2048usize;
    let cols = 4096usize;
    let peak_gb10 = 273.0f64;

    println!("# Ling-3.2-Flash TP=4 KDA Shard [{rows}, {cols}] — Lossless rANS-32 (`ec_mxint8`)");
    println!("Tile size: {DEFAULT_ROWS_PER_TILE} rows/warp ({} tiles), GB10 peak = {peak_gb10:.0} GB/s\n", rows / DEFAULT_ROWS_PER_TILE);
    println!("| Distribution | H(Q) b/el | H(S)/32 b/el | Achieved b/el | Ratio vs 8.25b | Eff GB/s | Max ULP |");
    println!("|---|---:|---:|---:|---:|---:|---:|");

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
        let dec = enc.decode();
        assert_eq!(dec.q, mx.q);
        assert_eq!(dec.s, mx.s);

        println!(
            "| {:<17} | {:9.4} | {:12.4} | {:13.4} | {:13.4}x | {:8.1} | {:7.1} |",
            dist.name(),
            h_q,
            h_s,
            enc.bits_per_elem(),
            enc.compression_ratio(),
            enc.effective_gbs(peak_gb10),
            0.0
        );
    }
}
