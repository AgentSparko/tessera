//! Gated delta and selective SSM recurrences: one thread per column.

use crate::slots::slot_scan;
use tessera_codegen::prelude::*;
use tessera_lower::{
    Arg, Draft, Keeping, Kernel, Launch, Load, Ops, Read, Shape, Step, T, Tree, ZoneKind, load_key,
    sites,
};
use tessera_lower::{GUESS, small, source};

/// Keys or state wider than this exceed a thread column.
const WIDEST: usize = 128;

tessera_kernel_registry::knob_table! {
    kernel "delta";
    // Threads in a GPU group.
    threads = 128, knob 32..=1024;
}

tessera_kernel_registry::knob_table! {
    kernel "ssm" as SsmTune;
    // Threads in a GPU group.
    threads = 128, knob 32..=1024;
}

/// One thread's state column across key dimensions.
#[derive(Group)]
struct StateCol {
    val: [f32; 128],
}

/// Applies one recurrence row and returns its query output.
#[kernel]
fn delta_step(
    col: &mut StateCol,
    q: Buf<F32>,
    k: Buf<F32>,
    v: Buf<F32>,
    decay: Buf<F32>,
    rate: Buf<F32>,
    scale: f32,
    row: u32,
    at: u64,
    v_base: u64,
    #[build] key_width: u32,
    #[build] width: u32,
    #[build] vector_decay: bool,
    #[build] householder: u32,
) -> f32 {
    let mut read = 0.0f32;
    if householder > 0 {
        let d_base = if vector_decay {
            row as u64 * key_width as u64
        } else {
            row as u64
        };
        let d_step = if vector_decay { 1u32 } else { 0u32 };
        for i in 0..key_width {
            col.val[i as usize] *= exp(decay[d_base + (i * d_step) as u64]);
        }
        let k_row = at * householder as u64;
        for m in 0..householder {
            let k_at = k_row + (m * key_width) as u64;
            let v_at = v_base + (m * width) as u64;
            let mut seen = 0.0f32;
            for i in 0..key_width {
                seen += col.val[i as usize] * k[k_at + i as u64];
            }
            let change = (v[v_at] - seen) * rate[(row * householder + m) as u64];
            for i in 0..key_width {
                col.val[i as usize] += k[k_at + i as u64] * change;
            }
        }
        for i in 0..key_width {
            read += col.val[i as usize] * q[at + i as u64];
        }
        read *= scale;
    } else {
        let da = exp(decay[row as u64]);
        let dx = rate[row as u64] * v[v_base];
        for i in 0..key_width {
            col.val[i as usize] = col.val[i as usize] * da + dx * k[at + i as u64];
            read += col.val[i as usize] * q[at + i as u64];
        }
    }
    read
}

/// Per row: decay, write the value, answer the query.
#[kernel]
fn delta_rule(
    q: Buf<F32>,
    k: Buf<F32>,
    v: Buf<F32>,
    decay: Buf<F32>,
    rate: Buf<F32>,
    mut out: BufMut<F32>,
    scale: f32,
    jobs: u32,
    rows: u32,
    #[build] heads: u32,
    #[build] kv_heads: u32,
    #[build] key_width: u32,
    #[build] width: u32,
    #[build] vector_decay: bool,
    #[build] householder: u32,
) {
    if gid() >= jobs {
        return;
    }
    let j = gid() % width;
    let sh = gid() / width;
    let s = sh / heads;
    let h = sh % heads;
    let kh = h / (heads / kv_heads);
    let mut col = StateCol { val: [0.0f32; 128] };
    for i in 0..key_width {
        col.val[i as usize] = 0.0;
    }
    let stride_h = if householder > 0 { householder } else { 1 };
    for t in 0..rows {
        let row = (s * rows + t) * heads + h;
        let at = ((s * rows + t) * kv_heads + kh) as u64 * key_width as u64;
        let o = row as u64 * width as u64 + j as u64;
        let v_base = (row * stride_h) as u64 * width as u64 + j as u64;
        out[o] = delta_step(
            &mut col,
            q,
            k,
            v,
            decay,
            rate,
            scale,
            row,
            at,
            v_base,
            key_width,
            width,
            vector_decay,
            householder,
        );
    }
}

slot_scan!(
    /// Ragged recurrence updating kept per-slot state in place.
    fn delta_rule_rows(
        q: Buf<F32>,
        k: Buf<F32>,
        v: Buf<F32>,
        decay: Buf<F32>,
        rate: Buf<F32>,
        slots: Buf<U32>,
        positions: Buf<U32>,
        mut state: BufMut<F32>,
        mut out: BufMut<F32>,
        mut keep: BufMut<F32>,
        scale: f32,
        jobs: u32,
        rows: u32,
        #[build] heads: u32,
        #[build] kv_heads: u32,
        #[build] key_width: u32,
        #[build] width: u32,
        #[build] vector_decay: bool,
        #[build] householder: u32,
    ),
    [slots, positions, out, rows],
    [s, r, pos, o, last],
    setup: {
        if gid() >= jobs {
            return;
        }
        let j = gid() % width;
        let sh = gid() / width;
        let s = sh / heads;
        let h = sh % heads;
        let kh = h / (heads / kv_heads);
        let mut col = StateCol { val: [0.0f32; 128] };
        let base = (sh * key_width) as u64 * width as u64 + j as u64;
        let stride_h = if householder > 0 { householder } else { 1 };
    },
    open: {},
    zero: {
        for i in 0..key_width {
            col.val[i as usize] = 0.0;
        }
    },
    load: {
        for i in 0..key_width {
            col.val[i as usize] = state[base + (i * width) as u64];
        }
    },
    store: {
        for i in 0..key_width {
            keep[base + (i * width) as u64] = col.val[i as usize];
        }
    },
    row: {
        let row = r * heads + h;
        let o = row as u64 * width as u64 + j as u64;
    },
    step: {
        let at = (r * kv_heads + kh) as u64 * key_width as u64;
        let v_base = (row * stride_h) as u64 * width as u64 + j as u64;
        last = delta_step(
            &mut col,
            q,
            k,
            v,
            decay,
            rate,
            scale,
            row,
            at,
            v_base,
            key_width,
            width,
            vector_decay,
            householder,
        );
    },
);

/// Whole or ragged sequences, on the CPU or a GPU.
#[derive(Clone, Copy, Debug, Kernel)]
#[launch(
    crate = tessera_lower,
    name = self.name(),
    sizes = vec![self.site.seqs, self.site.rows.most(), self.site.heads, self.site.width],
    work = self.site.out() * self.site.key_width * self.site.householder * 4,
    guess = GUESS,
    runs_on = self.zone,
    source = source(self.name(), self.body()),
    launches = launches,
    load = delta_load,
    load_key = load_key((
        (
            self.zone as u8,
            self.site.seqs,
            self.site.rows,
            self.site.heads,
            self.site.kv_heads,
            self.site.key_width,
            self.site.width,
        ),
        (
            self.site.vector_decay,
            self.site.householder,
            self.site.state.is_some(),
            self.threads,
            self.erase,
            self.cuda,
        ),
    )),
    commit = self.keeping.twin(|keeping| Delta { keeping, ..*self }),
)]
pub(crate) struct Delta {
    site: sites::Delta,
    zone: ZoneKind,
    keeping: Keeping,
    threads: usize,
    erase: bool,
    cuda: bool,
}

impl Delta {
    fn name(&self) -> &'static str {
        match (self.erase, self.zone, self.site.state.is_some()) {
            (true, ZoneKind::Cpu, true) => "cpu_delta_rows",
            (true, ZoneKind::Cpu, false) => "cpu_delta",
            (true, _, true) => "delta_rows",
            (true, _, false) => "delta",
            (false, ZoneKind::Cpu, true) => "cpu_ssm_rows",
            (false, ZoneKind::Cpu, false) => "cpu_ssm",
            (false, _, true) => "ssm_rows",
            (false, _, false) => "ssm",
        }
    }

    fn jobs(&self) -> usize {
        self.site.seqs * self.site.heads * self.site.width
    }

    fn body(&self) -> tessera_codegen::ir::Body {
        let d = &self.site;
        let [heads, kv_heads] = [d.heads, d.kv_heads].map(|n| n as u32);
        let [key_width, width] = [d.key_width, d.width].map(|n| n as u32);
        let householder = if self.erase { d.householder as u32 } else { 0 };
        match d.state {
            Some(_) => delta_rule_rows_ir(
                heads,
                kv_heads,
                key_width,
                width,
                d.vector_decay,
                householder,
            ),
            None => delta_rule_ir(
                heads,
                kv_heads,
                key_width,
                width,
                d.vector_decay,
                householder,
            ),
        }
    }
}

/// One launch: the scale, the job count, then the rows.
fn launches(k: &Delta, step: &Step) -> Vec<Launch> {
    let jobs = k.jobs();
    let shape = match k.zone {
        ZoneKind::Cpu => small(jobs),
        _ => Shape::Grid {
            across: jobs.div_ceil(k.threads),
            down: 1,
            threads: k.threads,
        },
    };
    let mut launch = Launch::plain(step, &[jobs], shape);
    let at = launch.args.len() - 1;
    if k.site.state.is_some() {
        launch.args.insert(at, k.keeping.keep(step));
    }
    let at = launch.args.len() - 1;
    launch.args.insert(at, Arg::value(&k.site.scale));
    launch.args.push(Arg::size(k.keeping.rows(k.site.rows)));
    vec![launch]
}

/// F32 state and input traffic for vector-decay or SSM scan.
fn delta_load(k: &Delta, _: usize) -> Option<Load> {
    if k.zone != ZoneKind::Gpu || (!k.site.vector_decay && k.erase) {
        return None;
    }
    let d = &k.site;
    let rows = d.rows.most().max(1) as f64;
    let state_bytes = if d.state.is_some() {
        let active = d.seqs.min(d.rows.most().max(1));
        (active * d.heads * d.key_width * d.width * 4) as f64
    } else {
        0.0
    };
    let blocks_per_head = d.width.div_ceil(k.threads).max(1) as f64;
    let decay_elems = if d.vector_decay { d.key_width } else { 1 };
    let qkd_bytes =
        rows * (d.kv_heads * d.key_width * 8 + d.heads * decay_elems * 4) as f64 * blocks_per_head;
    let vo_bytes = rows * (d.heads * d.width * 4) as f64;
    // CUDA `col[128]` spills past K=64 (160B lmem at K=128).
    let (held, spill_bytes) = if k.cuda && d.key_width > 64 {
        let held = (d.key_width as f64 * 2.0).min(255.0);
        let bytes = ((d.key_width - 64) * 5 / 2 * k.jobs()) as f64 * rows;
        (held, bytes)
    } else {
        (0.0, 0.0)
    };
    let mut reads = vec![state_bytes + vo_bytes + qkd_bytes];
    if spill_bytes > 0.0 {
        reads.push(spill_bytes);
    }
    Some(Load {
        threads: k.jobs(),
        group: k.threads,
        trips: rows,
        trip: Ops {
            float: (d.key_width * 4) as f64,
            special: d.key_width as f64,
            loads: d.key_width as f64,
            held,
            ..Ops::default()
        },
        reads,
        written: state_bytes + vo_bytes + spill_bytes,
        flight: 4.0,
        ..Load::default()
    })
}

fn propose_site(
    zone: ZoneKind,
    tree: &Tree,
    site: sites::Delta,
    erase: bool,
) -> Option<Vec<Draft>> {
    if site.key_width > WIDEST {
        return None;
    }
    let len = site.out();
    let mut reads: Vec<Read> = site.reads.into_iter().map(Read::Node).collect();
    if let Some((idx, [slots, positions])) = site.state {
        reads.extend([Read::Node(slots), Read::Node(positions), Read::Kept(idx)]);
    }
    let keeping = match site.state {
        Some(_) => tree.keeping(),
        None => Keeping::Stores,
    };
    let rows = match site.state {
        Some(_) => site.rows.most(),
        None => site.seqs * site.rows.most(),
    };
    let tgt = crate::plan_target(tree, rows);
    let threads = if erase {
        Tune::at(&tree.knobs, tgt).threads()
    } else {
        SsmTune::at(&tree.knobs, tgt).threads()
    };
    let kernel = Delta {
        site,
        zone,
        keeping,
        threads,
        erase,
        cuda: tree.chip.starts_with("sm_"),
    };
    Some(vec![Draft::new(kernel, reads, len)])
}

fn ssm_site(s: sites::Ssm) -> sites::Delta {
    let [x, b, c, decay, dt] = s.reads;
    sites::Delta {
        scale: 1.0,
        reads: [c, b, x, decay, dt],
        state: s.state,
        seqs: s.seqs,
        rows: s.rows,
        heads: s.heads,
        kv_heads: s.groups,
        key_width: s.state_dim,
        width: s.head_dim,
        vector_decay: false,
        householder: 1,
    }
}

fn on_cpu(tree: &Tree, at: T) -> Option<Vec<Draft>> {
    propose_site(ZoneKind::Cpu, tree, tree.site(at)?, true)
}

fn on_gpu(tree: &Tree, at: T) -> Option<Vec<Draft>> {
    propose_site(ZoneKind::Gpu, tree, tree.site(at)?, true)
}

fn ssm_cpu(tree: &Tree, at: T) -> Option<Vec<Draft>> {
    propose_site(ZoneKind::Cpu, tree, ssm_site(tree.site(at)?), false)
}

fn ssm_gpu(tree: &Tree, at: T) -> Option<Vec<Draft>> {
    propose_site(ZoneKind::Gpu, tree, ssm_site(tree.site(at)?), false)
}

tessera_lower::rule!("cpu_delta", on_cpu);
tessera_lower::rule!("delta", on_gpu);
tessera_lower::rule!("cpu_ssm", ssm_cpu);
tessera_lower::rule!("ssm", ssm_gpu);
