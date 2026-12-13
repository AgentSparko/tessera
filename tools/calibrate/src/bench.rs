//! Whole-plan speed over shapes many models share, for comparisons.

use crate::grid::{bounded, fill, opened, turned_linear};
use std::time::Instant;
use tessera_engine::{Error, trellis};
use tessera_graph::DimName::{self, Context, Rows, Seqs};
use tessera_graph::{Graph, Mask};
use tessera_lower::form::{BF16_FORM, Load};
use tessera_lower::{Device, Pins, Settings, Tensor, View, lower};
use tessera_testkit::Noise;
use tessera_testkit::graphs::{Attend, attend, attention, linear};

/// Rows, depth and width of each matmul timed.
const GEMMS: [[u64; 3]; 20] = [
    [1, 512, 2048],
    [4, 512, 2048],
    [16, 512, 2048],
    [200, 512, 2048],
    [2048, 512, 2048],
    [1, 2048, 512],
    [4, 2048, 512],
    [16, 2048, 512],
    [200, 2048, 512],
    [2048, 2048, 512],
    [1, 4096, 4096],
    [4, 4096, 4096],
    [16, 4096, 4096],
    [200, 4096, 4096],
    [2048, 4096, 4096],
    // A width past every whole block.
    [1, 512, 1000],
    [4, 512, 1000],
    [16, 512, 1000],
    [200, 512, 1000],
    [2048, 512, 1000],
];

/// Heads, key heads and head width of each attention timed.
const HEADS: [[u64; 3]; 3] = [[8, 8, 64], [16, 4, 128], [4, 2, 256]];
/// Queries and keys of each attention timed.
const SPANS: [[u64; 2]; 4] = [[1, 256], [1, 4096], [200, 200], [512, 2048]];

/// Depth and width of DiT matrices: MiniMax-H3, Qwen-Image, FLUX.3.
const DIT_GEMMS: [[u64; 2]; 8] = [
    [5376, 7168],
    [7168, 5376],
    [5376, 28672],
    [14336, 5376],
    [4096, 12288],
    [12288, 4096],
    [3072, 18432],
    [9216, 3072],
];
/// Rows of each DiT matmul timed, up to video prompts.
const DIT_ROWS: [u64; 3] = [8192, 16384, 28672];
/// Heads and head width of each DiT attention timed.
const DIT_HEADS: [[u64; 2]; 3] = [[56, 128], [32, 128], [24, 128]];
/// Tokens of each DiT attention timed, as queries and keys.
const DIT_SPANS: [u64; 4] = [4096, 8192, 16384, 28672];

/// Timing stops after this many seconds of one shape.
const BUDGET: f64 = 0.3;
const MOST: usize = 20;

/// One shape's best time, and the floating-point work it does.
pub struct Mark {
    pub name: String,
    pub seconds: f64,
    pub flops: f64,
}

/// `g` at `sizes` in `pins`, planned here and timed.
fn timed(
    g: &Graph,
    sizes: &[(DimName, u64)],
    pins: &Pins,
    settings: &Settings,
) -> Result<f64, Error> {
    let mut noise = Noise(7);
    let plan = lower(g, 0, sizes, &Device::guess(settings).pinned(pins.clone()))?;
    let mut runner = opened(g, plan, &mut noise, settings)?;
    // Stored samples choose kernels, as a model run does.
    let device =
        Device::stored(runner.platform(), settings).unwrap_or_else(|_| Device::guess(settings));
    let plan = lower(g, 0, sizes, &device.pinned(pins.clone()))?;
    runner.replan(&plan)?;
    let sizes = sizes.to_vec();
    let ports = g.entries[0].inputs.iter();
    let fed: Result<Vec<Tensor>, Error> =
        ports.map(|p| fill(g, &p.ty, &sizes, &mut noise)).collect();
    let fed = fed?;
    let feeds: Vec<View> = fed.iter().map(Tensor::view).collect();
    runner.feed(&feeds)?;
    let steps = 0..plan.steps.len();
    runner.submit(steps.clone())?;
    let (mut best, mut spent) = (f64::INFINITY, 0.0);
    for _ in 0..MOST {
        let start = Instant::now();
        let clocked = runner.clocked(steps.clone())?;
        let seconds = clocked.unwrap_or_else(|| start.elapsed().as_secs_f64());
        best = best.min(seconds);
        spent += seconds;
        if spent > BUDGET {
            break;
        }
    }
    Ok(best)
}

/// Every shape, timed on the backend `settings` pick.
pub fn bench(settings: &Settings) -> Result<Vec<Mark>, Error> {
    let mut marks = Vec::new();
    let one = bounded(&[Rows]);
    for [m, k, n] in GEMMS {
        let seconds = timed(
            &linear(&one, k, n),
            &[(Rows, m)],
            &Pins::default(),
            settings,
        )?;
        let name = format!("gemm m={m} k={k} n={n}");
        let flops = 2.0 * (m * k * n) as f64;
        marks.push(Mark {
            name,
            seconds,
            flops,
        });
    }
    let three = bounded(&[Seqs, Rows, Context]);
    for heads in HEADS {
        let g = attention(&three, heads);
        for [queries, keys] in SPANS {
            let sizes = [(Seqs, 1), (Rows, queries), (Context, keys)];
            let seconds = timed(&g, &sizes, &Pins::default(), settings)?;
            let [h, kv, width] = heads;
            let name = format!("attend h={h}/{kv}x{width} q={queries} k={keys}");
            let flops = 4.0 * (h * queries * keys * width) as f64;
            marks.push(Mark {
                name,
                seconds,
                flops,
            });
        }
    }
    marks.extend(dit(settings)?);
    Ok(marks)
}

/// Rotated trellis matmuls and bidirectional attention at DiT sizes.
fn dit(settings: &Settings) -> Result<Vec<Mark>, Error> {
    let mut marks = Vec::new();
    let one = bounded(&[Rows]);
    let books = [
        &trellis::TRELLIS_K4_MUL1 as &'static dyn Load,
        &trellis::TRELLIS_K3_PMCGX,
        &trellis::TRELLIS_K4_PMUL1X_F16,
    ];
    let bf16 = |pins: Pins| pins.activations(BF16_FORM).outputs(BF16_FORM);
    for [k, n] in DIT_GEMMS {
        let g = turned_linear(&one, [k, n]);
        for book in books {
            let pins = bf16(Pins::default().pin("w", book));
            for m in DIT_ROWS {
                let seconds = timed(&g, &[(Rows, m)], &pins, settings)?;
                let name = format!("dit gemm m={m} k={k} n={n} {}", book.name());
                let flops = 2.0 * (m * k * n) as f64;
                marks.push(Mark {
                    name,
                    seconds,
                    flops,
                });
            }
        }
    }
    let pins = bf16(Pins::default());
    for [h, width] in DIT_HEADS {
        let scale = 1.0 / (width as f32).sqrt();
        let (max_rows, context) = (1 << 20, 1 << 20);
        let (seqs, head_dim, mask) = (1, width, Mask::Bidirectional);
        let spec = Attend {
            seqs,
            max_rows,
            context,
            heads: h,
            head_dim,
            mask,
            scale,
        };
        let g = attend(&spec);
        for n in DIT_SPANS {
            let sizes = [(Seqs, 1), (Rows, n), (Context, n)];
            let seconds = timed(&g, &sizes, &pins, settings)?;
            let name = format!("dit attend h={h}x{width} n={n}");
            let flops = 4.0 * (h * n * n * width) as f64;
            marks.push(Mark {
                name,
                seconds,
                flops,
            });
        }
    }
    Ok(marks)
}

/// Each mark as a name and seconds, a line each.
pub fn text(marks: &[Mark]) -> String {
    let line = |m: &Mark| format!("{}\t{:.6e}\n", m.name, m.seconds);
    marks.iter().map(line).collect()
}

/// Marks slower than `base` by more than `slack`.
pub fn slower(marks: &[Mark], base: &str, slack: f64) -> Vec<String> {
    let mut out = Vec::new();
    for line in base.lines() {
        let Some((name, seconds)) = line.split_once('\t') else {
            continue;
        };
        let Ok(was) = seconds.trim().parse::<f64>() else {
            continue;
        };
        let now = marks.iter().find(|m| m.name == name);
        if let Some(m) = now.filter(|m| m.seconds > was * (1.0 + slack)) {
            out.push(format!("{name}: {:.3e} s, was {was:.3e} s", m.seconds));
        }
    }
    out
}

/// Shapes timed before and after a calibration, to see drift.
const SENTINELS: [[u64; 3]; 2] = [[16, 4096, 4096], [1, 4096, 4096]];

/// Each sentinel shape's best whole-plan time.
pub fn sentinels(settings: &Settings) -> Result<Vec<f64>, Error> {
    let one = bounded(&[Rows]);
    let mut seconds = Vec::new();
    for [m, k, n] in SENTINELS {
        let g = linear(&one, k, n);
        seconds.push(timed(&g, &[(Rows, m)], &Pins::default(), settings)?);
    }
    Ok(seconds)
}

/// Sentinel sets timed again until two agree, so clocks settle.
pub fn settled(settings: &Settings) -> Result<Vec<f64>, Error> {
    let mut last = sentinels(settings)?;
    for _ in 0..SETTLE {
        let now = sentinels(settings)?;
        if drift(&last, &now) < AGREE {
            return Ok(now);
        }
        last = now;
    }
    Ok(last)
}

/// Most sentinel sets `settled` times, and the agreement it needs.
const SETTLE: usize = 20;
const AGREE: f64 = 0.02;

/// The largest change between two sentinel runs, as a share.
pub fn drift(first: &[f64], last: &[f64]) -> f64 {
    let change = first.iter().zip(last).map(|(a, b)| (b / a - 1.0).abs());
    change.fold(0.0, f64::max)
}
