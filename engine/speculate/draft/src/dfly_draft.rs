//! Hy4-flash built-in 0.85B DFly2 speculative drafter.

use crate::launch::sync_prep;
use crate::speculate::{DraftCore, draft_methods};
use tessera_engine_comm::Transport;
use tessera_engine_hooks::{Error, Hooks, Lanes, Place, open_rank};
use tessera_graph::{DimName, Graph, Role};
use tessera_lower::{Recipe, Settings, Wants, Weight};
use tessera_models::hy4::dfly;
use tessera_run::{Run, open};
use tessera_speculate_core::dfly::{DflyBatchArgs, DflySeq, pack_step_batch};

const BLOCK_DIM: DimName = DimName::named("Block");
const CTX_KV_DIM: DimName = DimName::named("CtxKv");

/// Validated DFly2 graph dimensions extracted at open time.
struct DflyDims {
    draft_k: usize,
    kv_width: usize,
    hidden: usize,
}

/// Shards (when placed) and validates DFly2 stepper dimensions.
fn prepare_graph(
    graph: Graph,
    context: usize,
    recipe: &Recipe,
    place: Option<&Place>,
) -> Result<(Graph, DflyDims), Error> {
    if context < 2 {
        return Err(Error::Rows);
    }
    let graph = match place {
        Some(place) => {
            let shares = recipe.pins.shares(&graph);
            let sharded = dfly::shard(&graph, &place.parts, &shares, place.moe)?;
            place.log_whole(&graph, "dfly ", &sharded.whole);
            place.resolve(sharded.graph, &recipe.sums)
        }
        None => graph,
    };
    let dim = |name| {
        graph
            .dims
            .iter()
            .find(|d| d.name == name)
            .map_or(0, |d| d.size.max() as usize)
    };
    let block = dim(BLOCK_DIM);
    let kv_width = dim(CTX_KV_DIM);
    let hidden = dim(DimName::Hidden);
    if block < 2 || kv_width == 0 || hidden == 0 {
        return Err(Error::Rows);
    }
    let dims = DflyDims {
        draft_k: block - 1,
        kv_width,
        hidden,
    };
    Ok((graph, dims))
}

/// Runs Hy4-flash's 5-layer DFly2 drafter with kept KV.
pub struct DflyDrafter {
    pub core: DraftCore,
    draft_k: usize,
    pub mask_token: u32,
    kv_width: usize,
    hidden: usize,
}

draft_methods!(DflyDrafter, solo);

impl DflyDrafter {
    /// Opens a single-rank Hy4 DFly2 stepper graph.
    pub fn open(
        graph: Graph,
        context: usize,
        mask_token: u32,
        recipe: &Recipe,
        settings: &Settings,
    ) -> Result<Self, Error> {
        Self::build(graph, context, mask_token, (recipe, settings), None, |p| {
            Ok(open(p, settings)?)
        })
    }

    /// Opens one rank of a TP-sharded Hy4 DFly2 drafter.
    pub fn open_ranked<T: Transport + 'static>(
        graph: Graph,
        context: usize,
        mask_token: u32,
        opts: (&Recipe, &Settings),
        mut place: Place,
        sums: T,
    ) -> Result<Self, Error> {
        place.rank = sums.rank();
        let grid = place.grid.take();
        place.settle(grid.as_deref(), &opts.0.pins);
        let [run_sums, mut gate] = crate::Drafter::share_transport(Box::new(sums));
        let res = Self::build(graph, context, mask_token, opts, Some(&place), |p| {
            open_rank(p, opts.1, run_sums, grid)
        });
        crate::launch::agree_open_rank(Some(&mut gate), res, Self::open_sig)
    }

    pub(crate) fn open_sig(&self) -> (&DraftCore, [u64; 4]) {
        (
            &self.core,
            [
                self.draft_k as u64,
                self.kv_width as u64,
                self.hidden as u64,
                self.mask_token as u64,
            ],
        )
    }

    /// Maps slot zero linearly and agrees solo context and config.
    pub fn map_solo_cap(
        &mut self,
        target: &mut dyn Hooks,
        limit: usize,
        bad: bool,
    ) -> Result<usize, Error> {
        let sig = self.open_sig().1;
        self.core.map_solo_cap(target, limit, bad, &sig)
    }

    fn build(
        graph: Graph,
        context: usize,
        mask_token: u32,
        (recipe, settings): (&Recipe, &Settings),
        place: Option<&Place>,
        make: impl FnOnce(tessera_lower::Plan) -> Result<Box<dyn Run>, Error>,
    ) -> Result<Self, Error> {
        tessera_run::configure(settings);
        let (graph, dims) = prepare_graph(graph, context, recipe, place)?;
        let wants = Wants::roles(&graph, 0, &[Role::Tokens]);
        let core = DraftCore::open(
            graph, context, 1, wants, recipe, settings, place, "dfly", make,
        )?;
        let (draft_k, kv_width, hidden) = (dims.draft_k, dims.kv_width, dims.hidden);
        Ok(Self {
            core,
            draft_k,
            mask_token,
            kv_width,
            hidden,
        })
    }

    pub fn lanes(&self) -> Option<&Lanes> {
        self.core.lanes.as_ref()
    }

    pub fn lanes_mut(&mut self) -> Option<&mut Lanes> {
        self.core.lanes.as_mut()
    }

    pub fn min_pool_pages(&self) -> usize {
        self.core.min_pool_pages
    }

    pub fn max_pool_pages(&self) -> usize {
        self.core.max_pool_pages
    }

    pub fn resize_kv_pool(&mut self, target: usize) -> Result<usize, Error> {
        self.core.resize_kv_pool(target)
    }

    pub fn copy_kept_pages(
        &mut self,
        page: usize,
        copies: &[tessera_kv::PageCopy],
    ) -> Result<(), Error> {
        self.core
            .runner
            .copy_kept_pages(page, copies, None)?
            .then_some(())
            .ok_or(Error::RowPlace)
    }

    pub fn draft_wants(&self) -> Wants {
        Wants::roles(&self.core.graph, 0, &[Role::Tokens])
    }

    /// Peak bytes this DFly2 drafter needs across launches.
    pub fn peak_bytes(&self, max_prefill: Option<usize>) -> u64 {
        self.core
            .peak_bytes(self.draft_wants(), self.draft_k + 1, max_prefill)
    }

    /// Mask token id used to pad DFly2 draft blocks.
    pub fn mask_token(&self) -> u32 {
        self.mask_token
    }

    /// Draft tokens produced per DFly2 launch (`Block - 1`).
    pub fn draft_k(&self) -> usize {
        self.draft_k
    }

    /// KV tap width sliced out of target taps.
    pub fn kv_width(&self) -> usize {
        self.kv_width
    }

    /// Expected target tap width (`kv_width + hidden`).
    pub fn tap_width(&self) -> usize {
        self.kv_width + self.hidden
    }

    /// Runs one DFly2 batch step, voting on prep when ranked.
    pub fn step_batch_synced(
        &mut self,
        target: &mut dyn Hooks,
        seqs: &[DflySeq<'_>],
        wants: Wants,
        wait: bool,
    ) -> Result<Vec<Vec<u32>>, Error> {
        let packed = pack_step_batch(DflyBatchArgs {
            slots: self.core.slots,
            context: self.core.effective_ctx(),
            draft_k: self.draft_k,
            mask_token: self.mask_token,
            kv_width: self.kv_width,
            hidden: self.hidden,
            seqs,
        });
        let packed = sync_prep(&mut Some(&mut *target), packed)?;
        let outs = self.core.exec_tap_synced(
            Some(&mut *target),
            &packed.feeds,
            &packed.copies,
            &packed.sizes,
            wants,
            wait,
        )?;
        let n = seqs.len();
        let read = (|| -> Result<Vec<Vec<u32>>, Error> {
            let mut per_seq = vec![Vec::with_capacity(outs.len()); n];
            for &s in &outs {
                let ids = self.core.runner.ids(s)?;
                if ids.len() < n {
                    return Err(Error::Rows);
                }
                for (b, row) in per_seq.iter_mut().enumerate() {
                    row.push(ids[b]);
                }
            }
            Ok(per_seq)
        })();
        sync_prep(&mut Some(&mut *target), read)
    }
}
