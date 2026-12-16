//! Fused CUDA DFlash bridge and refine rule.

use crate::kit::{ENTRIES, TcLimits, plan_target, tc_eligible, tc_entry};
use tessera_composites::dflash_bridge::{BridgeCore, match_bridge};
use tessera_graph::Order;
use tessera_lower::{Draft, GUESS, Kernel, Needs, T, Tree};

const TC_SMEM: usize = 24_576;

pub(crate) use tessera_composites::dflash_bridge::match_join1;

tessera_lower::knob_table! {
    kernel "dflash_bridge_tc" as TcTune;
    dot_tc = 1, knob 0..=1;
    min_m = 8, knob 4..=32;
    min_n = 8, knob 4..=64;
    min_out = 1536, knob 128..=8192;
    i4_min_m = 12, knob 4..=32;
    i4_min_ctas = 48, knob 8..=256;
}

mod base {
    use tessera_lower::{Draft, T, Tree};

    tessera_kernel_registry::kernel_base! {
        kernel "dflash_bridge";
        abstract {}
        concrete {
            warps: DB_WARPS = 4, knob 1..=8;
            warps = 8, chip "sm_121";
            rn_warps: DB_RN_WARPS = 0, knob 1..=32, unset;
        }
    }
    const fn required(_: &Port) -> &'static [&'static str] {
        &["warps"]
    }
    pub fn check(tree: &Tree, at: T, port: &'static Port) -> Option<Result<Vec<Draft>, String>> {
        super::check_dflash_bridge(tree, at, port)
    }
}

tessera_lower::kernel_module! {
    file = "dflash_bridge.cu",
    base = base,
    rule = "cuda_dflash_bridge",
}

#[derive(Clone, Copy, Debug, Kernel)]
#[launch(
    name = ENTRIES[self.core.kind as usize],
    sizes = [self.core.dims[0], self.core.dims[1], self.core.dims[2], self.core.dims[3]],
    work = self.core.work_elems(),
    guess = GUESS * if self.core.tc { 0.05 } else { 0.1 },
    order = Order::PerConfig,
    accepts = self.core.accepts(input, form, false),
    emits = self.core.emits(form),
    needs = db_needs(self),
    source = self.port.source(self.tune, self.source_entry()),
    launches = self.core.launches(step, self.tune.warps(), self.tune.rn_warps()),
    load = self.core.load(self.tune.warps(), self.tune.rn_warps()),
    load_key = self.core.load_key(false, self.tune.warps(), self.tune.rn_warps()),
)]
struct DFlashBridge {
    core: BridgeCore,
    port: &'static base::Port,
    tune: base::Tune,
}

impl DFlashBridge {
    fn source_entry(&self) -> &'static str {
        if self.core.tc {
            tc_entry(self.core.kind)
        } else {
            ENTRIES[self.core.kind as usize]
        }
    }
}

fn db_needs(k: &DFlashBridge) -> Needs {
    let sm = k.core.smem_bytes(k.tune.warps(), k.tune.rn_warps());
    let th = k.core.threads(k.tune.warps(), k.tune.rn_warps());
    if k.core.tc {
        Needs {
            bf16_tile: true,
            ..k.port.module.needs(TC_SMEM, 128)
        }
    } else {
        k.port.module.needs(sm, th)
    }
}

fn check_dflash_bridge(
    tree: &Tree,
    at: T,
    port: &'static base::Port,
) -> Option<Result<Vec<Draft>, String>> {
    let m = match_bridge(tree, at, false)?;
    let target = plan_target(tree, m.rows_hint);
    let tc_t = TcTune::at(&tree.knobs, target);
    let tc_lim = TcLimits {
        dot_tc: tc_t.dot_tc() != 0,
        min_m: tc_t.min_m(),
        min_n: tc_t.min_n(),
        min_out: tc_t.min_out(),
        i4_min_m: tc_t.i4_min_m(),
        i4_min_ctas: tc_t.i4_min_ctas(),
    };
    let tune = port.tune(&tree.knobs, &target);
    let core = BridgeCore::from_matched(&m, false);
    if !core.check_bounds(&m, tune.warps(), tune.rn_warps()) {
        return None;
    }
    let k = DFlashBridge { core, port, tune };
    if tc_eligible(core.kind, core.flags, core.dims, tc_lim) {
        let tc_core = BridgeCore { tc: true, ..core };
        if tc_core.check_bounds(&m, tune.warps(), tune.rn_warps()) {
            let k_tc = DFlashBridge { core: tc_core, ..k };
            return Some(Ok(vec![
                Draft::new(k_tc, m.reads.clone(), m.out_len).choice(0),
                Draft::new(k, m.reads, m.out_len).choice(1),
            ]));
        }
    }
    Some(Ok(vec![Draft::new(k, m.reads, m.out_len)]))
}
