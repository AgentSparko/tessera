//! Sibling MXFP8 projections for one decode row on RDNA.

mod conv;

use crate::bf16_multi::{MultiGroup, Site, find_group_for, multi_draft, plain_bf16};
use tessera_device::{Backend, cuda_prefixed, needs, rocm_rule};
use tessera_graph::Order;
use tessera_lower::{
    Arg, Draft, GUESS, Kernel, Launch, Load, Ops, Read, Shape, Source, Step, T, Tree, load_key,
};

const RULE: &str = "rocm_mxfp8_multi";
const SRC: &str = include_str!("multi.cu");
const THREADS: usize = 128;
const LDS: usize = 4 * (268 + 1) * 4;

tessera_device::device_module!(rocm_text = Rocm("mxfp8_multi.kernel", SRC, &[]));

tessera_lower::knob_table! {
    kernel "rocm_mxfp8_multi" as Tune;
    cols_per_wave = 1, knob 1..=4;
    waves_per_eu, knob 1..=16, unset;
}

#[derive(Clone, Copy, Debug, Kernel)]
#[launch(
    name = RULE,
    sizes = [1, self.group.total_n(), self.k],
    work = self.group.total_n() * self.k,
    guess = GUESS * 0.15,
    order = Order::PerConfig,
    needs = needs(Backend::Rocm, LDS, THREADS),
    accepts = match input {
        0 => plain_bf16(form) == Some(self.bf16),
        i if i <= self.group.count() => form.name() == "mxfp8",
        _ => false,
    },
    emits = plain_bf16(form) == Some(self.group.y_bf16(0)),
    emits_at = output < self.group.count() && plain_bf16(form) == Some(self.group.y_bf16(output)),
    source = self.source_code(),
    launches = launch,
    shape = self.grid(),
    load = load,
    load_key = load_key((self.group.ns, self.group.y_mask, self.k, self.bf16, self.cols, self.waves)),
)]
struct Mxfp8Multi {
    group: MultiGroup,
    k: usize,
    bf16: bool,
    cols: usize,
    waves: Option<usize>,
}

impl Mxfp8Multi {
    fn source_code(self) -> Source {
        let mut defs = vec![("MX_COLS", self.cols)];
        defs.extend(self.waves.map(|w| ("MX_WAVES", w)));
        let entry = if self.bf16 {
            "rocm_mxfp8_multi_bf16"
        } else {
            "rocm_mxfp8_multi_f32"
        };
        Source::rocm(cuda_prefixed(rocm_text(), defs), entry)
    }

    // Match G12 narrow GEMV reduction order.
    fn narrow(self, n: usize) -> bool {
        n <= 256 && self.k >= 2048
    }

    fn blocks(self, n: usize) -> usize {
        if self.narrow(n) {
            n
        } else {
            n.div_ceil(4 * self.cols)
        }
    }

    fn groups(self) -> usize {
        self.group.ns.iter().map(|&n| self.blocks(n)).sum()
    }

    fn grid(self) -> Shape {
        Shape::grid((self.groups(), 1), THREADS)
    }
}

fn launch(k: &Mxfp8Multi, step: &Step) -> Vec<Launch> {
    let mut split = 0u32;
    for (i, &n) in k.group.ns.iter().enumerate() {
        split |= u32::from(k.narrow(n)) << i;
    }
    let mut args = vec![
        step.read(0),
        Arg::count(k.k),
        Arg::value(&k.group.y_mask),
        Arg::value(&split),
    ];
    let mut end = 0;
    let mut offset = 0;
    for (i, n) in k.group.ns.into_iter().enumerate() {
        let slot = i.min(k.group.count() - 1);
        end += k.blocks(n);
        args.extend([
            step.read(slot + 1),
            if step.also.is_empty() {
                Arg::at(step.write, offset)
            } else {
                step.out_at(slot)
            },
            Arg::count(n),
            Arg::count(end),
        ]);
        if i + 1 < k.group.count() {
            offset += n;
        }
    }
    vec![Launch {
        args,
        shape: k.grid(),
    }]
}

fn load(k: &Mxfp8Multi, _: usize) -> Option<Load> {
    let mut reads = vec![(k.k * if k.bf16 { 2 } else { 4 }) as f64];
    let mut written = 0.0;
    for i in 0..k.group.count() {
        let n = k.group.ns[i];
        reads.push((n * (k.k / 32) * 33) as f64);
        written += (n * if k.group.y_bf16(i) { 2 } else { 4 }) as f64;
    }
    Some(Load {
        threads: k.groups() * THREADS,
        group: THREADS,
        trips: k.k.div_ceil(1024) as f64,
        reads,
        written,
        flight: 1056.0,
        group_bytes: LDS as f64,
        trip: Ops {
            fresh: 1.0,
            ..Ops::default()
        },
    })
}

fn propose(tree: &Tree, at: T) -> Option<Vec<Draft>> {
    if tree.lanes != 32 || !(tree.chip.starts_with("gfx11") || tree.chip.starts_with("gfx12")) {
        return None;
    }
    if let Some(sites) = find_group_for(tree, at, "mxfp8", 32, 1, false) {
        let (kernel, reads) = projection(tree, &sites)?;
        return Some(vec![multi_draft(kernel, reads, &sites)]);
    }
    conv::propose(tree, at)
}

fn projection(tree: &Tree, sites: &[Site]) -> Option<(Mxfp8Multi, Vec<Read>)> {
    let k = sites[0].k;
    let mut total = 0usize;
    for s in sites {
        if s.mode != 0 {
            return None;
        }
        u32::try_from(s.n).ok()?;
        total = total.checked_add(s.n)?;
    }
    u32::try_from(k).ok()?;
    total.checked_mul(k / 32)?.checked_mul(33)?;
    let tune = Tune::at(&tree.knobs, crate::plan_target(tree, 1));
    let (group, reads) = MultiGroup::from_sites(sites);
    let kernel = Mxfp8Multi {
        group,
        k,
        bf16: sites[0].x_bf16,
        cols: tune.cols_per_wave(),
        waves: tune.waves_per_eu(),
    };
    u32::try_from(kernel.groups().checked_mul(THREADS)?).ok()?;
    Some((kernel, reads))
}

rocm_rule!("rocm_mxfp8_multi", propose);

#[cfg(test)]
mod test;
