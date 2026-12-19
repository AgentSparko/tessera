//! CUDA snapshot KV compaction (1-launch <=64, 2-stage >64).

use crate::common::{
    CompactSpec, LOCAL, MAX_COMPACT_ROWS, compact_accepts as gpu_compact_accepts, compact_args,
    compact_drafts, compact_emits as gpu_compact_emits, match_compact,
};
use tessera_device::{Backend, cuda_rule, needs};
use tessera_graph::Order;
use tessera_lower::form::Load as Stored;
use tessera_lower::module::Target;
use tessera_lower::{
    ByBackend, Draft, GUESS, Kernel, Launch, Load, Shape, Source, Step, T, Tree, load_key,
};

const LEGACY_THREADS: usize = 64;
const LEGACY_SMEM: usize = MAX_COMPACT_ROWS * 256;
const VEC_PTR_SMEM: usize = MAX_COMPACT_ROWS * 16;

tessera_lower::knob_table! {
    kernel "cuda_kv_compact" as CompactTune;
    vec = 1, knob 0..=1;
    tile_shift = 1, knob 1..=4;
    warps = 4, knob 1..=8;
}

tessera_device::device_module!(
    tree_compact_text = Cuda("tree_compact.cu", include_str!("tree_compact.cu"), LOCAL)
);

fn compact_name(stage: u8) -> &'static str {
    match stage {
        0 => "cuda_kv_compact",
        1 => "cuda_kv_compact_read",
        _ => "cuda_kv_compact_write",
    }
}

fn compact_source(k: &CudaKvCompact) -> Source {
    let entry = match k.stage {
        0 => "tree_kv_compact",
        1 => "tree_kv_compact_read",
        _ => "tree_kv_compact_write",
    };
    let defs: Vec<(&'static str, usize)> = if k.vec {
        vec![
            ("TREE_COMPACT_VEC", 1),
            ("TREE_COMPACT_TILE", k.tile_bytes()),
            ("TREE_COMPACT_WARPS", k.warps as usize),
        ]
    } else {
        vec![("TREE_COMPACT_VEC", 0)]
    };
    let text = tessera_device::cuda_prefixed(tree_compact_text(), defs);
    Source::Fixed {
        text: ByBackend::from_fn(move |_| text),
        entry,
    }
}

#[derive(Clone, Copy, Debug, Kernel)]
#[launch(
    name = compact_name(self.stage),
    sizes = [self.s.rows, self.s.row_bytes],
    work = self.s.rows * self.s.row_bytes * if self.stage == 0 { 2 } else { 1 },
    guess = GUESS * if self.stage == 0 { 0.10 } else { 0.12 },
    accepts = compact_accepts,
    emits = compact_emits,
    needs = needs(Backend::Cuda, self.smem_bytes(), self.threads()),
    order = Order::PerConfig,
    source = compact_source(self),
    launches = compact_launches,
    load = compact_load,
    load_key = load_key((
        self.s.rows,
        self.s.context,
        self.s.row_bytes,
        self.s.kept.name(),
        self.s.sparse,
        self.s.kept_form.name(),
        self.stage,
        self.vec,
        self.tile_shift,
        self.warps,
    )),
)]
struct CudaKvCompact {
    s: CompactSpec,
    /// 0: in-place, 1: read scratch, 2: write scratch.
    stage: u8,
    vec: bool,
    tile_shift: u8,
    warps: u8,
}

impl CudaKvCompact {
    fn tile_bytes(&self) -> usize {
        16usize << self.tile_shift
    }

    fn threads(&self) -> usize {
        if self.vec {
            self.warps as usize * 32
        } else {
            LEGACY_THREADS
        }
    }

    fn smem_bytes(&self) -> usize {
        if self.stage != 0 {
            0
        } else if self.vec {
            MAX_COMPACT_ROWS * self.tile_bytes() + VEC_PTR_SMEM
        } else {
            LEGACY_SMEM
        }
    }

    fn grid(&self) -> (usize, usize) {
        let s = &self.s;
        if !self.vec {
            let across = if self.stage == 0 {
                s.row_bytes.div_ceil(256).max(1)
            } else {
                s.row_bytes.div_ceil(LEGACY_THREADS).max(1)
            };
            return (across, 1);
        }
        if self.stage == 0 {
            (s.row_bytes.div_ceil(self.tile_bytes()).max(1), 1)
        } else {
            (
                s.row_bytes.div_ceil(512).max(1),
                s.rows.div_ceil(self.warps as usize).max(1),
            )
        }
    }
}

fn compact_accepts(k: &CudaKvCompact, input: usize, form: &dyn Stored) -> bool {
    gpu_compact_accepts(&k.s, k.stage, input, form)
}

fn compact_emits(k: &CudaKvCompact, form: &dyn Stored) -> bool {
    gpu_compact_emits(k.stage, form)
}

fn compact_load(k: &CudaKvCompact, _: usize) -> Option<Load> {
    let s = &k.s;
    let bytes = (s.rows * s.row_bytes) as f64;
    let (across, down) = k.grid();
    let threads = k.threads();
    let trips = if k.vec && k.stage != 0 {
        1.0
    } else {
        s.rows as f64
    };
    Some(Load {
        threads: across * down * threads,
        group: threads,
        trips,
        reads: vec![bytes],
        written: bytes,
        flight: 256.0,
        ..Load::default()
    })
}

fn compact_launches(k: &CudaKvCompact, step: &Step) -> Vec<Launch> {
    let args = compact_args(&k.s, step, k.stage, true);
    let (across, down) = k.grid();
    let shape = Shape::Grid {
        across,
        down,
        threads: k.threads(),
    };
    vec![Launch { args, shape }]
}

fn check_kv_compact(tree: &Tree, at: T) -> Option<Result<Vec<Draft>, String>> {
    let m = match_compact(tree, at, true)?;
    let tune = CompactTune::at(
        &tree.knobs,
        Target {
            rows: m.spec.rows as u64,
            chip: &tree.chip,
        },
    );
    let vec = tune.vec() != 0;
    let tile_shift = tune.tile_shift() as u8;
    let warps = tune.warps() as u8;
    Some(Ok(compact_drafts(m, |s, stage| CudaKvCompact {
        s,
        stage,
        vec,
        tile_shift,
        warps,
    })))
}

cuda_rule!("cuda_kv_compact", check = check_kv_compact);
