//! Runtime knobs a speculative batch reads as it opens.

use super::admit::Headroom;
use super::mode::Lone;
use super::{BatchCore, BatchMtp, DEFAULT_SLICES};
use crate::batch_dual::round::{Round, SlotDraft};
use crate::suffix::SuffixCfg;
use tessera_engine_comm::{Reader, Writer};
use tessera_models::dflash_beam::{
    DEFAULT_CHAIN_CONF as BEAM_CHAIN_CONF, DEFAULT_FORK_GAP as BEAM_FORK_GAP,
    DEFAULT_PASSES as BEAM_PASSES, DEFAULT_WIDTH as BEAM_WIDTH,
};
use tessera_models::dflash_ttt::DEFAULT_EVERY as TTT_EVERY;
use tessera_speculate_core::spec_len::LoadDepth;

// Admit headroom, solo mode, then rounds between MTP depth probes.
tessera_kernel_registry::knob_table! {
    kernel "spec" as SpecKnobs;
    headroom_rows = Headroom::DEFAULT_ROWS, knob 0..=1_048_576;
    solo_least = Lone::DEFAULT_LEAST, knob 1..=65_536;
    tail_answers = Lone::DEFAULT_NEAR, knob 0..=4_096;
    depth_probe = LoadDepth::DEFAULT_PROBE, knob 0..=u64::MAX;
    suffix_min = SuffixCfg::DEFAULT_MIN, knob 0..=64;
    suffix_max = SuffixCfg::DEFAULT_MAX, knob 0..=u64::MAX;
    suffix_bypass = SuffixCfg::DEFAULT_BYPASS, knob 0..=64;
    prefill_slices = DEFAULT_SLICES, knob 1..=64;
    gumbel_coupled = 0, knob 0..=1;
    // Gumbel draft temp cap in millitemps (0 = off).
    draft_temp_cap = 0, knob 0..=10_000;
    dflash_overlap = 1, knob 0..=1;
    ttt_lr = 0, knob 0..=10_000;
    ttt_every = TTT_EVERY, knob 1..=256;
    beam_passes = BEAM_PASSES, knob 1..=2;
    beam_width = BEAM_WIDTH, knob 1..=4;
    beam_chain_conf = BEAM_CHAIN_CONF, knob 0..=100;
    beam_fork_gap = BEAM_FORK_GAP, knob 0..=1000;
    pack_prefill = 1, knob 0..=1;
    tree_budget = 0, knob 0..=64;
    tree_width = 4, knob 1..=16;
    tree_depth = 7, knob 1..=63;
    tree_temp = 1000, knob 50..=5000;
    tree_gumbel_tau = 550, knob 50..=5000;
    tree_gumbel_mix = 0, knob 0..=1000;
    tree_min_prob = 0, knob 0..=1000;
    tree_cost_prune = 0, knob 0..=1;
    // 0 = auto, 1 = off, 2 = fixed, 3 = adaptive.
    draft_mode = 0, knob 0..=3;
    draft_chain = 1, knob 1..=3;
    chain_conf = 50, knob 0..=100;
    chain_refill = 0, knob 0..=1;
    max_k = 0, knob 0..=15;
    lp_scale = 1000, knob 250..=4000;
    cal_prior = 4000, knob 100..=64_000;
    cal_pos_decay = 900, knob 500..=1000;
    skip_min = 4, knob 1..=64;
    skip_max = 16, knob 1..=256;
    zero_streak = 5, knob 1..=64;
    dual_dwell = 8, knob 1..=256;
    dual_margin = 80, knob 0..=1000;
}

/// Speculation knobs safe to swap without relowering or reopen.
pub(crate) const LIVE_SPEC: &[&str] = &[
    "headroom_rows",
    "solo_least",
    "tail_answers",
    "depth_probe",
    "suffix_min",
    "suffix_max",
    "suffix_bypass",
    "prefill_slices",
    "gumbel_coupled",
    "draft_temp_cap",
    "pack_prefill",
    "draft_mode",
    "draft_chain",
    "chain_conf",
    "chain_refill",
    "max_k",
    "lp_scale",
    "cal_prior",
    "cal_pos_decay",
    "skip_min",
    "skip_max",
    "zero_streak",
];

/// Whether `spec:<name>` applies live without relowering.
pub fn is_live_spec(name: &str) -> bool {
    LIVE_SPEC.contains(&name)
}

/// Reads `kernel:name` from the recipe of the target.
pub(crate) type Knob<'k> = &'k dyn Fn(&str, &str) -> Option<usize>;

/// Converts `spec:draft_temp_cap` millitemps (`0` = disabled, `500` = `0.5`) to `Option<f32>`.
pub(crate) fn draft_temp_cap_of(milli: usize) -> Option<f32> {
    (milli > 0).then_some(milli as f32 / 1000.0)
}

struct Tuned {
    chunk: Option<usize>,
    prefill_rows: Option<usize>,
    slices: usize,
    pack: bool,
    pool: [usize; 2],
    headroom: usize,
    suffix: SuffixCfg,
    gumbel: bool,
    draft_temp_cap_milli: usize,
    draft_off: bool,
}

impl Tuned {
    fn read(knob: Knob) -> Self {
        let percent = |name| knob("kv", name).unwrap_or(200);
        Self {
            chunk: knob("batch", "rows").map(|r| r.max(1)),
            prefill_rows: knob("batch", "prefill_rows").map(|r| r.max(1)),
            slices: knob("spec", "prefill_slices")
                .unwrap_or(DEFAULT_SLICES)
                .clamp(1, 64),
            pack: knob("spec", "pack_prefill").unwrap_or(1) > 0,
            pool: [percent("grow_percent"), percent("keep_percent")],
            headroom: knob("spec", "headroom_rows").unwrap_or(Headroom::DEFAULT_ROWS),
            suffix: SuffixCfg::from_knob(knob),
            gumbel: knob("spec", "gumbel_coupled").unwrap_or(0) != 0,
            draft_temp_cap_milli: knob("spec", "draft_temp_cap").unwrap_or(0),
            draft_off: knob("spec", "draft_mode").unwrap_or(0) == 1,
        }
    }
}

impl BatchCore<'_> {
    /// Takes the prefill chunk, KV pool and admit knobs.
    pub(crate) fn tune(&mut self, knob: Knob) {
        self.apply_tuned(Tuned::read(knob));
    }

    /// Swaps live knobs on `target` and refreshes runtime policy.
    pub(crate) fn apply_knobs(&mut self, knobs: &tessera_lower::Knobs, chunk: Option<usize>) {
        self.target.set_knobs(knobs);
        let tuned = Tuned::read(&|k, n| self.target.knob(k, n));
        self.apply_tuned(tuned);
        if let Some(rows) = chunk {
            self.prefill_chunk = rows.max(1);
        }
    }

    fn apply_tuned(&mut self, t: Tuned) {
        if let Some(rows) = t.chunk {
            self.prefill_chunk = rows;
        }
        self.prefill_rows = t.prefill_rows;
        (self.prefill_slices, self.pack, self.pool) = (t.slices, t.pack, t.pool);
        self.admit = Box::new(Headroom { rows: t.headroom });
        self.suffix = t.suffix;
        self.gumbel_coupled = t.gumbel;
        self.draft_temp_cap_milli = t.draft_temp_cap_milli;
        self.draft_off = t.draft_off;
    }

    /// `pages` grown by `kv:grow_percent`, doubled by default.
    pub(crate) fn grown(&self, pages: usize) -> usize {
        pages * self.pool[0] / 100
    }
}

/// `Lone` with `spec:solo_least` and `spec:tail_answers`.
pub(crate) fn lone(knob: Knob) -> Lone {
    let unset = Lone::default();
    Lone {
        least: knob("spec", "solo_least").unwrap_or(unset.least),
        near: knob("spec", "tail_answers").unwrap_or(unset.near),
    }
}

impl BatchMtp<'_> {
    /// Takes runtime knobs. `--max-batch-rows` goes after.
    pub fn with_knobs(mut self, knob: impl Fn(&str, &str) -> Option<usize>) -> Self {
        self.core.tune(&knob);
        if self.draft.dual.is_none() {
            self.cfg.tune_spec_len(&knob);
        }
        self.draft.coalesce_cuts.tune(&knob);
        self.draft.mode = lone(&knob);
        let probe = knob("spec", "depth_probe").unwrap_or(LoadDepth::DEFAULT_PROBE);
        if let Some(load) = &mut self.draft.load {
            load.set_probe(probe);
        }
        self
    }
}

/// Batch knobs rank 0 sends with each round.
#[derive(Clone, Copy, Debug, PartialEq)]
pub(crate) struct Policy {
    pub chunk: usize,
    /// Prompt row cap while answers decode, zero when unset.
    pub prefill_rows: usize,
    pub pool: [usize; 2],
    pub lone: Lone,
    /// The MTP depth probe interval, zero when off or absent.
    pub probe: usize,
    pub suffix: SuffixCfg,
    pub gumbel: bool,
    /// Optional proposal temperature cap in millitemps (`0` = disabled).
    pub draft_temp_cap_milli: usize,
    /// True when `spec:draft_mode = 1` bypasses model drafting.
    pub draft_off: bool,
    /// Multi-block cached-KV chaining config `[blocks, conf_pct, refill]`.
    pub chain_cfg: [usize; 3],
}

impl Policy {
    /// The knobs `host` runs with on this rank.
    pub(crate) fn of<'a, D: SlotDraft<'a>>(r: &mut Round<'a, D>) -> Self {
        let lone = r.draft.lone().map_or_else(Lone::default, |l| *l);
        let probe = r.draft.load().map_or(0, |l| l.probe());
        let chain_cfg = r.draft.chain().map_or([1, 50, 0], |c| *c);
        let core = &r.core;
        Self {
            chunk: core.prefill_chunk,
            prefill_rows: core.prefill_rows.unwrap_or(0),
            pool: core.pool,
            lone,
            probe,
            suffix: core.suffix,
            gumbel: core.gumbel_coupled,
            draft_temp_cap_milli: core.draft_temp_cap_milli,
            draft_off: core.draft_off,
            chain_cfg,
        }
    }

    /// Runs `host` with these knobs.
    pub(crate) fn set<'a, D: SlotDraft<'a>>(self, r: &mut Round<'a, D>) {
        if let Some(lone) = r.draft.lone() {
            *lone = self.lone;
        }
        if let Some(load) = r.draft.load() {
            load.set_probe(self.probe);
        }
        if let Some(chain) = r.draft.chain() {
            *chain = self.chain_cfg;
        }
        let core = &mut r.core;
        core.prefill_chunk = self.chunk;
        core.prefill_rows = (self.prefill_rows > 0).then_some(self.prefill_rows);
        core.pool = self.pool;
        core.suffix = self.suffix;
        core.gumbel_coupled = self.gumbel;
        core.draft_temp_cap_milli = self.draft_temp_cap_milli;
        core.draft_off = self.draft_off;
    }

    pub(crate) fn encode(&self, w: &mut Writer) {
        let [grow, keep] = self.pool;
        let head = [
            self.chunk,
            grow,
            keep,
            self.lone.least,
            self.lone.near,
            self.probe,
        ];
        self.suffix.encode_batch(
            w,
            head,
            self.gumbel,
            self.draft_temp_cap_milli,
            self.draft_off,
            self.prefill_rows,
        );
        let [blocks, conf, refill] = self.chain_cfg;
        let packed = (blocks.clamp(1, 3) as u32)
            | ((conf.min(100) as u32) << 8)
            | ((u32::from(refill != 0)) << 16);
        w.u32(packed);
    }

    pub(crate) fn decode(r: &mut Reader) -> Option<Self> {
        let (
            [chunk, grow, keep, least, near, probe],
            suffix,
            gumbel,
            draft_temp_cap_milli,
            draft_off,
            prefill_rows,
        ) = SuffixCfg::decode_batch(r)?;
        let packed = r.u32()?;
        let blocks = (packed & 0xff) as usize;
        let conf = ((packed >> 8) & 0xff) as usize;
        let refill = ((packed >> 16) & 0xff) as usize;
        if !(1..=3).contains(&blocks) || conf > 100 || refill > 1 {
            return None;
        }
        Some(Self {
            chunk,
            prefill_rows,
            pool: [grow, keep],
            lone: Lone { least, near },
            probe,
            suffix,
            gumbel,
            draft_temp_cap_milli,
            draft_off,
            chain_cfg: [blocks, conf, refill],
        })
    }
}
