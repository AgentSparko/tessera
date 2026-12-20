//! DFlash speculative decoding over a target and drafter.

use crate::batch_spec::tuned::draft_temp_cap_of;
use crate::spec_len::{CostModel, SpecLen};
use crate::spec_loop::{run_dflash_req, spec_entry};
use crate::suffix::{MtpPolicy, SuffixCfg};
use tessera_engine_hooks::{Error, Hooks};
use tessera_speculate_core::follow::{SoloKept, check_solo_pair, solo_local_bad};
use tessera_speculate_draft::Drafter;
use tessera_speculate_tree::TreeConfig;

/// DFlash speculative decoding over a target and drafter pair.
pub struct Speculate<'a> {
    target: &'a mut dyn Hooks,
    drafter: &'a mut Drafter,
    boot_spec: SpecLen,
    policy: MtpPolicy,
    prefill_chunk: Option<usize>,
    gumbel_coupled: bool,
    draft_temp_cap: Option<f32>,
    dflash_overlap: bool,
    tree: Option<TreeConfig>,
    kept: Option<SoloKept>,
}

impl<'a> Speculate<'a> {
    /// Pairs a tapped target engine with its DFlash drafter.
    pub fn new(target: &'a mut dyn Hooks, drafter: &'a mut Drafter) -> Result<Self, Error> {
        if target.rank().is_none() {
            check_solo_pair(target, drafter.tap_width(), None, None, false)?;
            if solo_local_bad(target, drafter.paged_unmanaged()) {
                return Err(Error::Rows);
            }
        }
        let spec = SpecLen::fixed(drafter.max_draft_k(false))
            .with_cost(CostModel::dflash())
            .with_block_draft();
        Ok(Self {
            target,
            drafter,
            boot_spec: spec.clone(),
            policy: MtpPolicy {
                spec,
                suffix: SuffixCfg::default(),
                draft_off: false,
                residual: true,
            },
            prefill_chunk: None,
            gumbel_coupled: false,
            draft_temp_cap: None,
            dflash_overlap: true,
            tree: None,
            kept: None,
        })
    }

    /// Configures adaptive or truncated draft length selection.
    pub fn with_spec_len(mut self, spec_len: SpecLen) -> Self {
        self.boot_spec = spec_len.clone();
        self.policy.spec = spec_len;
        self
    }

    /// Takes runtime speculation knobs.
    pub fn with_knobs(mut self, knob: impl Fn(&str, &str) -> Option<usize>) -> Self {
        let live = read_live(&self.boot_spec, &knob);
        self.set_live(live);
        self.dflash_overlap = knob("spec", "dflash_overlap").unwrap_or(1) != 0;
        self.tree = TreeConfig::from_knobs(&knob).filter(|c| c.budget > 1);
        self
    }

    fn set_live(&mut self, (mut spec, suffix, gumbel, cap, off, residual): LiveSpec) {
        spec.sync_timing(self.policy.spec.timing());
        self.policy.spec = spec;
        self.policy.suffix = suffix;
        self.policy.draft_off = off;
        self.policy.residual = residual;
        (self.gumbel_coupled, self.draft_temp_cap) = (gumbel, cap);
    }

    /// Swaps live knobs in place without dropping timing state.
    pub fn apply_knobs(&mut self, knobs: &tessera_lower::Knobs) {
        self.target.set_knobs(knobs);
        let live = read_live(&self.boot_spec, &|k, n| self.target.knob(k, n));
        self.set_live(live);
    }

    /// Keeps rows for follow-up prompts. Gives whether reuse is on.
    pub fn reuse(&mut self) -> bool {
        let t = &*self.target;
        let paged = t.lanes().is_some();
        if t.rank().is_some() || paged || (t.stateful() && !t.exact_tail_reusable()) {
            return false;
        }
        self.kept = Some(SoloKept::new(t));
        true
    }
}

type LiveSpec = (SpecLen, SuffixCfg, bool, Option<f32>, bool, bool);

fn read_live(boot: &SpecLen, knob: &impl Fn(&str, &str) -> Option<usize>) -> LiveSpec {
    (
        boot.tuned(knob),
        SuffixCfg::from_knob(knob),
        knob("spec", "gumbel_coupled").unwrap_or(0) != 0,
        draft_temp_cap_of(knob("spec", "draft_temp_cap").unwrap_or(0)),
        knob("spec", "draft_mode").unwrap_or(0) == 1,
        knob("spec", "exact_sampled").unwrap_or(0) == 0,
    )
}

spec_entry!(
    Speculate<'a>,
    MtpPolicy,
    policy,
    gumbel = gumbel_coupled,
    draft_temp_cap = draft_temp_cap,
    tree = tree,
    |s, t, req, pol, emit| {
        let (sp, ov, kept) = (&mut s.policy.spec, s.dflash_overlap, s.kept.as_mut());
        run_dflash_req(t, s.drafter, sp, req, (pol, ov), kept, emit)
    }
);
