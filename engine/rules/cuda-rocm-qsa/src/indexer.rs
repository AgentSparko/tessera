//! ROCm wave32 WMMA Lightning Indexer lowering rule.

use tessera_attention::indexer::TiledIndexer;
use tessera_cuda_attention::{indexer_args, indexer_site};
use tessera_device::{Backend, cuda_prefixed, io_defs, needs, rocm_rule};
use tessera_graph::Order;
use tessera_lower::form::Load as Stored;
use tessera_lower::{
    Draft, Kernel, Launch, Load, Needs, Shape, Source, Step, T, Tree, load_key, plan_target,
};

const ROCM_KERNEL: &str = include_str!("indexer.cu");
const ROCM_SMALL_U16: usize = 11_008;
const ROCM_WIDE_U16: usize = 32_256;
const THREADS: usize = 128;

tessera_device::device_module!(
    pub(crate) rocm_indexer_source = Rocm("indexer_rocm.kernel", ROCM_KERNEL)
);

tessera_kernel_registry::knob_table! {
    kernel "rocm_indexer" as RocmIndexerTune;
    min_rows = 2, knob 1..=65_536;
    tile_keys, knob 16..=4096, unset;
    small_rows = 4, knob 1..=4096;
    small_tile_keys = 64, knob 16..=4096;
    large_tile_keys = 256, knob 16..=4096;
    qt_min_rows = 4, knob 1..=65_536;
    qt_wave = 80, knob 1..=512;
    qt_max_tile = 512, knob 32..=4096;
    qt_tile_keys, knob 32..=4096, dynamic;
    waves_per_eu, knob 1..=16, unset;
    qt_waves_per_eu, knob 1..=16, unset;
}

fn rocm_qt_bq(heads: usize) -> usize {
    if heads < 16 { 64 / heads } else { 4 }
}

fn rocm_qt_tile(rows: usize, out_keys: usize, bq: usize, tune: RocmIndexerTune<'_>) -> usize {
    let blocks_y = rows.div_ceil(bq.max(1)).max(1);
    let max_tile = tune.qt_max_tile();
    let target_x = tune.qt_wave().div_ceil(blocks_y).max(1);
    let raw = out_keys.div_ceil(target_x).div_ceil(32).max(1) * 32;
    raw.min(max_tile)
}

fn idx_entry(kv: &str, qt: bool, heads: usize, small: bool) -> Option<&'static str> {
    let f = ["fp8", "bf16", "f32"].iter().position(|&k| k == kv)?;
    let r = match (qt, heads, small) {
        (false, _, true) => 0,
        (false, _, false) => 1,
        (true, 4, _) => 2,
        (true, 8, _) => 3,
        (true, 16, _) => 4,
        (true, 32, _) => 5,
        _ => return None,
    };
    const S: [&str; 18] = [
        "rocm_idx_row_fp8",
        "rocm_idx_row_bf16",
        "rocm_idx_row_f32",
        "rocm_idx_wide_fp8",
        "rocm_idx_wide_bf16",
        "rocm_idx_wide_f32",
        "rocm_idx_qt4_fp8",
        "rocm_idx_qt4_bf16",
        "rocm_idx_qt4_f32",
        "rocm_idx_qt8_fp8",
        "rocm_idx_qt8_bf16",
        "rocm_idx_qt8_f32",
        "rocm_idx_qt16_fp8",
        "rocm_idx_qt16_bf16",
        "rocm_idx_qt16_f32",
        "rocm_idx_qt32_fp8",
        "rocm_idx_qt32_bf16",
        "rocm_idx_qt32_f32",
    ];
    Some(S[r * 3 + f])
}

/// ROCm Lightning Indexer over kept keys.
#[derive(Clone, Copy, Debug, Kernel)]
#[launch(
    name = "rocm_indexer",
    sizes = [self.idx.rows, self.idx.out_keys, self.idx.heads, self.idx.dim],
    work = self.idx.work(),
    accepts = idx_accepts,
    emits = idx_emits,
    needs = idx_needs(self),
    order = Order::PerConfig,
    source = idx_source(self),
    launches = idx_launches,
    load = idx_load,
    load_key = load_key((
        (self.idx.rows, self.idx.out_keys, self.idx.keys, self.idx.context, self.idx.kept.name()),
        (self.idx.heads, self.idx.dim, self.masked, self.qt, self.small, self.idx.tile_keys),
        (self.waves, self.qt_waves, self.idx.k_form.name(), self.entry),
        (self.idx.q_bf16, self.idx.y_bf16, self.idx.w_bf16),
    )),
    unproven,
)]
struct RocmIndexer {
    idx: TiledIndexer,
    masked: bool,
    qt: bool,
    small: bool,
    waves: Option<u32>,
    qt_waves: Option<u32>,
    entry: &'static str,
}

impl RocmIndexer {
    fn smem(&self) -> usize {
        match (self.qt, self.idx.heads > 16, self.small) {
            (true, true, _) => (128 + 32) * 136 * 2 + 128 * 4 + 288,
            (true, false, _) => (64 + 32) * 136 * 2 + 64 * 4 + 288,
            (false, _, true) => ROCM_SMALL_U16 * 2 + 128 * 4,
            (false, _, false) => ROCM_WIDE_U16 * 2 + 128 * 4,
        }
    }

    fn blocks_y(&self) -> usize {
        let bq = if self.qt {
            rocm_qt_bq(self.idx.heads)
        } else {
            1
        };
        self.idx.rows.div_ceil(bq)
    }
}

fn idx_source(k: &RocmIndexer) -> Source {
    let (key, val) = if k.qt {
        ("ROCM_IDX_QT_WAVES", k.qt_waves)
    } else {
        ("ROCM_IDX_WAVES", k.waves)
    };
    let defs = val.map(|v| (key, v as usize));
    let io = io_defs(defs, k.idx.q_bf16, k.idx.y_bf16, k.idx.w_bf16);
    Source::rocm(cuda_prefixed(rocm_indexer_source(), io), k.entry)
}

fn idx_accepts(k: &RocmIndexer, input: usize, form: &dyn Stored) -> bool {
    k.idx.accepts(input, form, |f| f.name() == "u32")
}

fn idx_emits(k: &RocmIndexer, form: &dyn Stored) -> bool {
    k.idx.emits(form)
}

fn idx_needs(k: &RocmIndexer) -> Needs {
    Needs {
        tile: true,
        ..needs(Backend::Rocm, k.smem(), THREADS)
    }
}

fn idx_load(k: &RocmIndexer, _: usize) -> Option<Load> {
    let trips = k.idx.tile_keys.div_ceil(if k.qt { 32 } else { 64 }) as f64
        * k.idx.heads.div_ceil(16) as f64;
    let (bx, by) = (k.idx.out_keys.div_ceil(k.idx.tile_keys), k.blocks_y());
    let (q_e, y_e) = (
        if k.idx.q_bf16 { 2 } else { 4 },
        if k.idx.y_bf16 { 2 } else { 4 },
    );
    let mut load = Load {
        threads: bx * by * THREADS,
        group: THREADS,
        trips,
        reads: vec![
            k.idx.k_form.bytes(by * k.idx.out_keys * k.idx.dim) as f64,
            (q_e * k.idx.rows * k.idx.heads * k.idx.dim) as f64,
        ],
        written: (y_e * k.idx.rows * k.idx.out_keys) as f64,
        flight: 1024.0,
        group_bytes: k.smem() as f64,
        ..Load::default()
    };
    load.trip.fresh = 1.0;
    load.trip.bf16_flops = (2 * 16 * 16 * k.idx.dim) as f64 / 32.0;
    Some(load)
}

fn idx_launches(k: &RocmIndexer, step: &Step) -> Vec<Launch> {
    let shape = Shape::Grid {
        across: k.idx.out_keys.div_ceil(k.idx.tile_keys),
        down: k.blocks_y(),
        threads: THREADS,
    };
    vec![Launch {
        args: indexer_args(&k.idx, k.masked, step),
        shape,
    }]
}

pub(crate) fn check_rocm_indexer(tree: &Tree, at: T) -> Option<Result<Vec<Draft>, String>> {
    let site = match indexer_site(tree, at)? {
        Ok(site) => site,
        Err(e) => return Some(Err(e)),
    };
    let (rows, out_keys, heads, dim) = (
        site.idx.rows,
        site.idx.out_keys,
        site.idx.heads,
        site.idx.dim,
    );
    let tune = RocmIndexerTune::at(&tree.knobs, plan_target(tree, rows));
    let need_u16 = (heads.max(16) + 64) * (dim + 8);
    if rows < tune.min_rows() {
        return Some(Err(format!("rows={rows} < min_rows {}", tune.min_rows())));
    }
    if need_u16 > ROCM_WIDE_U16 {
        return Some(Err(format!("heads={heads}, dim={dim} exceed LDS")));
    }
    let small = need_u16 <= ROCM_SMALL_U16;
    let qt = dim == 128 && matches!(heads, 4 | 8 | 16 | 32) && rows >= tune.qt_min_rows();
    let tk = tune
        .tile_keys()
        .unwrap_or_else(|| match (qt, rows <= tune.small_rows()) {
            (true, _) => {
                tune.qt_tile_keys(|| rocm_qt_tile(rows, out_keys, rocm_qt_bq(heads), tune))
            }
            (false, true) => tune.small_tile_keys(),
            (false, false) => tune.large_tile_keys(),
        });
    let entry = idx_entry(site.idx.k_form.name(), qt, heads, small);
    let make = |idx: TiledIndexer, entry: &'static str| RocmIndexer {
        idx,
        masked: site.masked,
        qt,
        small,
        waves: tune.waves_per_eu().map(|v| v as u32),
        qt_waves: tune.qt_waves_per_eu().map(|v| v as u32),
        entry,
    };
    Some(site.draft((tk, qt), entry, make))
}

rocm_rule!("rocm_indexer", check = check_rocm_indexer);
