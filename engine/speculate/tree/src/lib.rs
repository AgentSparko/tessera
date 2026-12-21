//! Best-first Markov speculative trees and exact lossless verification.

pub mod builder;
pub mod eval;
pub mod topology;
pub mod verify;

pub use builder::{
    LogitsDraft, MarkovStep, build_gumbel, build_logits, build_logits_at, build_markov,
    build_markov_at, build_markov_gumbel,
};
pub use topology::{SpecTree, parents_from_meta};
pub use verify::{
    ResidualTree, SampledVerify, TreeVerify, verify_direct, verify_greedy, verify_gumbel,
    verify_residual, verify_sampled,
};

/// Maximum nodes supported by the 64-bit ancestor mask.
pub const MAX_TREE_NODES: usize = 64;

/// Sentinel parent index marking a tree root node.
pub const ROOT_PARENT: u32 = u32::MAX;

/// Default verify node budget matching GB10 MXFP8 tiles.
pub const DEFAULT_BUDGET: usize = 16;

/// Default maximum children per tree node.
pub const DEFAULT_WIDTH: usize = 4;

/// Default maximum speculative tree depth beyond root.
pub const DEFAULT_DEPTH: usize = 7;

/// Default logit-drift scale for Gumbel-margin tree ranking.
pub const DEFAULT_GUMBEL_TAU: f32 = 0.55;

/// Default Pando mixture weight between Gumbel and draft mass.
pub const DEFAULT_GUMBEL_MIX: f32 = 0.0;

/// Default cumulative path-probability floor for frontier pruning.
const DEFAULT_MIN_PROB: f32 = 0.0;

/// Validation or shape error for speculative tree operations.
#[derive(Clone, Copy, Debug, PartialEq, Eq, thiserror::Error)]
pub enum TreeError {
    #[error("speculative tree has no root node")]
    Empty,
    #[error("speculative tree has {len} nodes, exceeding {MAX_TREE_NODES}")]
    TooLarge { len: usize },
    #[error("speculative tree root must have parent -1")]
    BadRoot,
    #[error("tree node {node} has invalid parent {parent}")]
    BadParent { node: usize, parent: i32 },
    #[error("tree node {node} has depth {depth}, expected {want}")]
    BadDepth { node: usize, depth: u16, want: u16 },
    #[error("tree node {node} ancestor mask mismatch")]
    BadMask { node: usize },
    #[error("tree parent {parent} has duplicate child token {token}")]
    DuplicateChild { parent: usize, token: u32 },
    #[error("tree children adjacency does not match parents")]
    BadChildren,
    #[error("expected {want} elements, got {got}")]
    Length { want: usize, got: usize },
    #[error("invalid tree verification geometry")]
    Geometry,
}

/// Configuration for best-first speculative tree construction.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct TreeConfig {
    /// Total node budget including root (`1..=64`).
    pub budget: usize,
    /// Maximum children expanded per parent node.
    pub max_width: usize,
    /// Maximum depth below root (`0` means root only).
    pub max_depth: usize,
    /// Softmax temperature applied to draft scores.
    pub temp: f32,
    /// Log-odds noise scale for Gumbel margin ranking.
    pub gumbel_tau: f32,
    /// Mixture weight on draft probability in Gumbel ranking.
    pub gumbel_mix: f32,
    /// Cumulative path-probability floor for stopping expansion.
    pub min_prob: f32,
    /// Truncate best-first prefix by verify cost model.
    pub cost_prune: bool,
}

impl Default for TreeConfig {
    fn default() -> Self {
        Self {
            budget: DEFAULT_BUDGET,
            max_width: DEFAULT_WIDTH,
            max_depth: DEFAULT_DEPTH,
            temp: 1.0,
            gumbel_tau: DEFAULT_GUMBEL_TAU,
            gumbel_mix: DEFAULT_GUMBEL_MIX,
            min_prob: DEFAULT_MIN_PROB,
            cost_prune: false,
        }
    }
}

impl TreeConfig {
    /// Returns a linear-chain config with `budget` nodes.
    pub fn linear(budget: usize) -> Self {
        Self {
            budget: budget.clamp(1, MAX_TREE_NODES),
            max_width: 1,
            max_depth: budget.saturating_sub(1),
            ..Self::default()
        }
    }

    /// Returns a branching config capped by `budget` and `width`.
    pub fn budgeted(budget: usize, width: usize) -> Self {
        Self {
            budget: budget.clamp(1, MAX_TREE_NODES),
            max_width: width.clamp(1, MAX_TREE_NODES),
            ..Self::default()
        }
    }

    /// Parses optional `spec:tree_*` knobs into a tree config.
    pub fn from_knobs(knob: impl Fn(&str, &str) -> Option<usize>) -> Option<Self> {
        let budget = knob("spec", "tree_budget").unwrap_or(0);
        if budget == 0 {
            return None;
        }
        let width = knob("spec", "tree_width").unwrap_or(DEFAULT_WIDTH);
        let max_depth = knob("spec", "tree_depth")
            .unwrap_or(DEFAULT_DEPTH)
            .clamp(1, MAX_TREE_NODES - 1);
        let temp = knob("spec", "tree_temp").map_or(1.0, |m| (m as f32 / 1000.0).max(0.05));
        let gumbel_tau = knob("spec", "tree_gumbel_tau")
            .map_or(DEFAULT_GUMBEL_TAU, |m| (m as f32 / 1000.0).max(0.05));
        let gumbel_mix = knob("spec", "tree_gumbel_mix")
            .map_or(DEFAULT_GUMBEL_MIX, |m| (m as f32 / 1000.0).clamp(0.0, 1.0));
        let min_prob = knob("spec", "tree_min_prob")
            .map_or(DEFAULT_MIN_PROB, |m| (m as f32 / 1000.0).clamp(0.0, 1.0));
        let cost_prune = knob("spec", "tree_cost_prune").unwrap_or(0) != 0;
        Some(Self {
            max_depth,
            temp,
            gumbel_tau,
            gumbel_mix,
            min_prob,
            cost_prune,
            ..Self::budgeted(budget, width)
        })
    }
}

/// Snaps `budget` to a `row_bucket` boundary within `[1, cap]`.
pub fn align_tree_budget(budget: usize, cap: usize) -> usize {
    let cap = cap.clamp(1, MAX_TREE_NODES);
    let b = budget.clamp(1, cap);
    let up = tessera_engine_hooks::row_bucket(b);
    if up <= cap {
        return up;
    }
    if cap <= 9 {
        cap
    } else if cap < 12 {
        9
    } else if cap < 16 {
        12
    } else {
        (cap / 8) * 8
    }
}

/// Builds a `SpecTree` from drafter lattice candidates and scores.
pub fn build_lattice_tree(
    anchor: u32,
    k: usize,
    cands: &[u32],
    scores: &[f32],
    depth_n: usize,
    gkey: Option<tessera_engine_hooks::GumbelKey>,
    cfg: &TreeConfig,
) -> Result<SpecTree, TreeError> {
    build_lattice_tree_at(anchor, (k, depth_n), (cands, scores), gkey, cfg, None)
}

/// Builds a `SpecTree` from lattice outputs with optional verify-cost pruning.
pub fn build_lattice_tree_at(
    anchor: u32,
    (k, depth_n): (usize, usize),
    (cands, scores): (&[u32], &[f32]),
    gkey: Option<tessera_engine_hooks::GumbelKey>,
    cfg: &TreeConfig,
    cost: Option<&dyn Fn(usize) -> f64>,
) -> Result<SpecTree, TreeError> {
    if k == 0 {
        return Err(TreeError::Geometry);
    }
    let nk = depth_n.checked_mul(k).ok_or(TreeError::Geometry)?;
    let nkk = nk.checked_mul(k).ok_or(TreeError::Geometry)?;
    if cands.len() < nk || scores.len() < nkk {
        return Err(TreeError::Geometry);
    }
    let steps: Vec<MarkovStep> = (0..depth_n)
        .map(|d| {
            let c_row = &cands[d * k..(d + 1) * k];
            let candidates = c_row.iter().map(|&id| (id, 0.0)).collect();
            let transitions = (0..k)
                .map(|p| scores[(d * k + p) * k..(d * k + p + 1) * k].to_vec())
                .collect();
            MarkovStep {
                candidates,
                is_logits: true,
                conf: None,
                transitions: Some(transitions),
                backbone: None,
            }
        })
        .collect();
    Ok(build_markov_at(anchor, &steps, gkey, cfg, cost))
}
