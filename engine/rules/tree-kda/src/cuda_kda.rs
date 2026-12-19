//! Zero-spill CUDA tree-topology KDA/GDN lowering rule.

use crate::{MAX_NODES, io_match, match_kda};
use tessera_device::{Backend, cuda_rule, needs};
use tessera_graph::Order;
use tessera_lower::form::Load as Stored;
use tessera_lower::module::Target;
use tessera_lower::{
    Arg, ByBackend, Draft, Extent, GUESS, Keeping, Kernel, KernelRef, Launch, Needs, Shape, Source,
    Step, T, Tree,
};

tessera_lower::knob_table! {
    kernel "cuda_tree_kda" as TreeKdaTune;
    v_tile = 8, knob 8..=32;
    v_tile = 32, chip "sm_121";
    cow_slots = 5, knob 2..=5;
    cow_slots = 2, chip "sm_121";
    min_blocks = 4, knob 1..=8;
    min_blocks = 2, chip "sm_121";
}

tessera_device::device_module!(kda_text = Cuda("tree_kda.cu", include_str!("tree_kda.cu"), &[]));

fn norm_v_tile(v: usize, width: usize) -> usize {
    let v = if v >= 32 {
        32
    } else if v >= 16 {
        16
    } else {
        8
    };
    if width < 16 {
        8
    } else if width < 32 && v > 16 {
        16
    } else {
        v
    }
}

fn kda_smem(v_tile: usize, cow_slots: usize) -> usize {
    let threads = 4 * v_tile;
    let cow = cow_slots * 32 * threads * 4;
    let qkg = 3 * 4 * 32 * 4;
    let red = 2 * 4 * v_tile * 4;
    let meta = 8 + 4 + 7 * MAX_NODES;
    (cow + qkg + red + meta).next_multiple_of(16)
}

fn kda_source(v_tile: usize, cow_slots: usize, min_blocks: usize) -> Source {
    let text = tessera_device::cuda_prefixed(
        kda_text(),
        [
            ("TKDA_V_TILE", v_tile),
            ("TKDA_MAX_SLOTS", cow_slots),
            ("TKDA_MIN_BLOCKS", min_blocks),
        ],
    );
    Source::Fixed {
        text: ByBackend::from_fn(move |_| text),
        entry: "tessera_tree_kda_rows",
    }
}

fn kda_needs(k: &CudaTreeKda) -> Needs {
    Needs {
        dynamic_shared: kda_smem(k.v_tile, k.cow_slots),
        ..needs(Backend::Cuda, 0, 4 * k.v_tile)
    }
}

#[derive(Clone, Copy, Debug, Kernel)]
#[launch(
    name = "cuda_tree_kda_rows",
    sizes = [self.seqs, self.rows.most(), self.heads, self.width],
    work = self.out() * self.key_width * 4,
    guess = GUESS * 0.25,
    order = if self.fast_math { Order::PerConfig } else { Order::Fixed },
    accepts = kda_accepts,
    emits = kda_emits,
    needs = kda_needs(self),
    source = kda_source(self.v_tile, self.cow_slots, self.min_blocks),
    launches = kda_launches,
    commit = kda_commit,
    no_spare,
)]
struct CudaTreeKda {
    scale: f32,
    seqs: usize,
    rows: Extent,
    heads: usize,
    kv_heads: usize,
    key_width: usize,
    width: usize,
    vector_decay: bool,
    fast_math: bool,
    keeping: Keeping,
    bf16_mask: u32,
    v_tile: usize,
    cow_slots: usize,
    min_blocks: usize,
}

impl CudaTreeKda {
    fn out(&self) -> usize {
        self.rows.most() * self.heads * self.width
    }
}

fn kda_accepts(k: &CudaTreeKda, input: usize, form: &dyn Stored) -> bool {
    match input {
        0..=4 => io_match(((k.bf16_mask >> input) & 1) != 0, form),
        5..=7 => form.name() == "u32",
        8 => form.name() == "f32",
        _ => false,
    }
}

fn kda_emits(k: &CudaTreeKda, form: &dyn Stored) -> bool {
    io_match(((k.bf16_mask >> 5) & 1) != 0, form)
}

fn kda_commit(k: &CudaTreeKda) -> Option<KernelRef> {
    k.keeping.twin(|keeping| CudaTreeKda { keeping, ..*k })
}

fn kda_launches(k: &CudaTreeKda, step: &Step) -> Vec<Launch> {
    let (ds, st) = if k.vector_decay {
        (k.key_width, 1)
    } else {
        (1, 0)
    };
    let store_flags = usize::from(k.keeping != Keeping::Peeks)
        | (usize::from(k.fast_math) << 1)
        | ((k.bf16_mask as usize) << 8);
    let mut args: Vec<Arg> = (0..9).map(|i| step.read(i)).collect();
    args.extend([
        step.out(),
        k.keeping.keep(step),
        Arg::value(&k.scale),
        Arg::count(k.seqs),
        Arg::size(k.keeping.rows(k.rows)),
        Arg::size(k.rows),
        Arg::count(k.heads),
        Arg::count(k.kv_heads),
        Arg::count(k.key_width),
        Arg::count(k.width),
        Arg::count(ds),
        Arg::count(st),
        Arg::count(store_flags),
    ]);
    vec![Launch {
        args,
        shape: Shape::Grid {
            across: (k.seqs * k.heads).max(1),
            down: k.width.div_ceil(k.v_tile).clamp(1, 65_535),
            threads: 4 * k.v_tile,
        },
    }]
}

fn propose(tree: &Tree, at: T) -> Option<Vec<Draft>> {
    let sp = match_kda(tree, at, false)?;
    if sp.householder != 1 {
        return None;
    }
    let tune = TreeKdaTune::at(
        &tree.knobs,
        Target {
            rows: sp.rows.most() as u64,
            chip: &tree.chip,
        },
    );
    let v_tile = norm_v_tile(tune.v_tile(), sp.width);
    let cow_slots = tune.cow_slots().clamp(2, 5);
    let min_blocks = tune.min_blocks().clamp(1, 8);
    let kernel = CudaTreeKda {
        scale: sp.scale,
        seqs: sp.seqs,
        rows: sp.rows,
        heads: sp.heads,
        kv_heads: sp.kv_heads,
        key_width: sp.key_width,
        width: sp.width,
        vector_decay: sp.vector_decay,
        fast_math: sp.fast_math,
        keeping: sp.keeping,
        bf16_mask: sp.bf16_mask,
        v_tile,
        cow_slots,
        min_blocks,
    };
    Some(vec![Draft::new(kernel, sp.reads, kernel.out())])
}

cuda_rule!("cuda_tree_kda_rows", propose);
