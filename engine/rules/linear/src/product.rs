//! Parts every matmul kernel shares.

use std::cell::RefCell;
use std::collections::HashMap;
use std::hash::{Hash, Hasher};
use tessera_codegen::ir::{BinOp, Body, Expr, Stmt, Ty};
use tessera_codegen::{Dialect, hash};
use tessera_graph::{Op, Stage};
use tessera_lower::form::{F32_FORM, Load as Stored, plain, writable};
use tessera_lower::kernels::{add_operand_forms, finish, hash_stages, write_stages};
use tessera_lower::sites;
use tessera_lower::sites::{After, Near, Picked};
use tessera_lower::{KeyPart, Launch, Ops, Read, Shape, Source, SourceKey, Step, T, Term, Tree};

/// Fast non-cryptographic 64-bit FNV-1a hasher for cost keys.
struct FnvHasher(u64);

impl FnvHasher {
    fn new() -> Self {
        Self(0xcbf29ce484222325)
    }

    #[inline]
    fn mix(&mut self, value: u64) {
        self.0 = (self.0 ^ value).wrapping_mul(0x100000001b3);
    }
}

impl Hasher for FnvHasher {
    #[inline]
    fn finish(&self) -> u64 {
        self.0
    }
    #[inline]
    fn write(&mut self, bytes: &[u8]) {
        bytes.iter().for_each(|&b| self.mix(b as u64));
    }
    #[inline]
    fn write_u8(&mut self, i: u8) {
        self.mix(i as u64);
    }
    #[inline]
    fn write_u32(&mut self, i: u32) {
        self.mix(i as u64);
    }
    #[inline]
    fn write_u64(&mut self, i: u64) {
        self.mix(i);
    }
    #[inline]
    fn write_usize(&mut self, i: usize) {
        self.mix(i as u64);
    }
}

/// Kernel, schedule, operands, flags, extra tag, and lanes.
pub type Variant = (
    &'static str,
    usize,
    &'static str,
    &'static str,
    &'static str,
    u8,
    usize,
    usize,
);

/// Cached trip entry for exact collision-free lookup.
struct TripEntry {
    picked: bool,
    near: bool,
    other_forms: Vec<&'static str>,
    after: After,
    ops: Ops,
}

thread_local! {
    /// Each kernel per variant, built once.
    static TREES: RefCell<HashMap<Variant, Body>> = RefCell::new(HashMap::new());
    /// Each kernel's loop-trip ops, keyed by variant and chain.
    static TRIPS: RefCell<HashMap<(Variant, u64), Vec<TripEntry>>> = RefCell::new(HashMap::new());
}

/// Zero-allocation pre-check for nodes that can finish a matmul.
fn may_finish_matmul(tree: &Tree, at: T) -> bool {
    let node = tree.node(at);
    if node.term == Term::Op(Op::Matmul) {
        return true;
    }
    if !matches!(node.term, Term::Stage(_)) {
        return false;
    }
    // Walk a superset of elementwise chain predecessors without allocating.
    let mut stack = [at; 16];
    let mut top = 1usize;
    let mut steps = 0usize;
    while top > 0 {
        top -= 1;
        let cur = stack[top];
        steps += 1;
        if steps > 32 {
            return true;
        }
        let n = tree.node(cur);
        let commutes = matches!(n.term, Term::Stage(Stage::Add | Stage::Mul));
        let square =
            n.term == Term::Stage(Stage::Mul) && n.args.len() == 2 && n.args[0] == n.args[1];
        for (i, &arg) in n.args.iter().enumerate() {
            if tree.root(arg) && !(i == 0 && square && tree.joins_square(arg)) {
                continue;
            }
            let a = tree.node(arg);
            if a.term == Term::Op(Op::Matmul) {
                return true;
            }
            let follow = matches!(a.term, Term::Stage(_))
                && (i == 0
                    || (i == 1
                        && commutes
                        && arg != n.args[0]
                        && tree.elements(arg) == tree.elements(cur)));
            if follow {
                if top == stack.len() {
                    return true;
                }
                stack[top] = arg;
                top += 1;
            }
        }
    }
    false
}

/// `x[m, k]` times `w[n, k]` transposed, then `after`.
#[derive(Clone, Debug)]
pub struct Product {
    pub m: usize,
    pub n: usize,
    pub k: usize,
    pub form: &'static dyn Stored,
    pub x_form: &'static dyn Stored,
    pub out_form: &'static dyn Stored,
    pub other_forms: Vec<&'static dyn Stored>,
    pub after: After,
    /// Set when each row reads its own matrix.
    pub picked: Option<Picked>,
    /// Set when `x` is each pixel's neighbours, read by id.
    pub near: Option<Near>,
}

/// How a kernel takes the rows: whole, or in chunks.
#[derive(Clone, Copy, Debug)]
pub(crate) struct Rows {
    /// Rows one thread group sums.
    pub cap: usize,
    /// Each group sums `cap` rows of `cols` columns.
    pub split: bool,
    /// Columns one thread group sums.
    pub cols: usize,
}

impl Rows {
    /// `m` rows whole up to `most`, else chunks of `most`.
    pub(crate) fn of(m: usize, most: usize, least: usize) -> Self {
        match m > most {
            true => Self {
                cap: most,
                split: true,
                cols: 1,
            },
            false => Self {
                cap: m.max(least),
                split: false,
                cols: 1,
            },
        }
    }

    /// Chunks of `rows` rows, `cols` columns to a group.
    pub(crate) fn chunked(self, m: usize, rows: usize, cols: usize) -> Self {
        match self.split {
            true => Self {
                cap: rows.min(m),
                cols,
                ..self
            },
            false => self,
        }
    }

    /// The whole name or the split name of `kinds`.
    pub(crate) fn kind(&self, kinds: [&'static str; 2]) -> &'static str {
        kinds[usize::from(self.split)]
    }
}

/// Whether the tile layouts do not fit the device's lanes.
pub(crate) fn untiled(tree: &Tree) -> bool {
    tree.lanes != tree.tile_lanes
}

/// The index of the output at `row` and `col`.
pub fn place(row: Expr, col: Expr) -> Expr {
    let u64 = |e| Expr::cast(Ty::U64, e);
    let o = Expr::bin(BinOp::Mul, u64(row), u64(Expr::var("n")));
    Expr::bin(BinOp::Add, o, u64(col))
}

impl Product {
    /// The finished matmul at `at`, with its reads.
    pub fn find(tree: &Tree, at: T) -> Option<(Self, Vec<Read>)> {
        Self::find_if(tree, at, |_| true)
    }

    /// The finished matmul at `at` when `keep` accepts it.
    pub(crate) fn find_if(
        tree: &Tree,
        at: T,
        keep: impl FnOnce(&sites::Matmul) -> bool,
    ) -> Option<(Self, Vec<Read>)> {
        if !may_finish_matmul(tree, at) {
            return None;
        }
        let site: sites::Finished = tree.site(at)?;
        if site.product.form.name() == tessera_mem::ec_mxfp8::NAME
            || tessera_mem::fitq::is_fitq(site.product.form.name())
            || !keep(&site.product)
        {
            return None;
        }
        let sites::Matmul {
            x,
            m,
            n,
            k,
            form,
            picked,
            ..
        } = site.product;
        let x_form = plain(tree.node(x).form);
        let out_form = writable(tree.node(at).form);
        let mut other_forms = Vec::with_capacity(site.others.len());
        for read in &site.others {
            let form = match *read {
                Read::Node(t) => plain(tree.node(t).form),
                Read::Kept(_) | Read::Draft(_) => F32_FORM,
            };
            other_forms.push(form);
        }
        let reads = site.reads();
        Some((
            Self {
                m,
                n,
                k,
                form,
                x_form,
                out_form,
                other_forms,
                after: site.after,
                picked,
                near: None,
            },
            reads,
        ))
    }

    /// Key of this product's IR variant.
    pub(crate) fn variant(
        &self,
        kind: &'static str,
        rows: usize,
        flags: u8,
        extra: usize,
    ) -> Variant {
        (
            kind,
            rows,
            self.x_form.name(),
            self.form.name(),
            self.out_form.name(),
            flags,
            extra,
            0,
        )
    }

    /// The kernel for `key`, with the chain's operands added.
    pub fn tree(&self, key: Variant, build: impl FnOnce() -> Body) -> Body {
        let mut body = TREES.with(|t| t.borrow_mut().entry(key).or_insert_with(build).clone());
        // The operands sit between the weights and the output.
        let at = 2 + usize::from(self.picked.is_some()) + usize::from(self.near.is_some());
        add_operand_forms(&mut body, at, &self.other_forms);
        body
    }

    /// Cached loop-trip ops for `key` and this finishing chain.
    pub(crate) fn trip(&self, key: Variant, build: impl FnOnce() -> Body) -> Ops {
        let (picked, near) = (self.picked.is_some(), self.near.is_some());
        let mut h = FnvHasher::new();
        (picked, near).hash(&mut h);
        self.other_forms.len().hash(&mut h);
        for form in &self.other_forms {
            form.name().hash(&mut h);
        }
        self.after.sum.hash(&mut h);
        hash_stages(&self.after.stages, &mut h);
        let chain_key = (key, h.finish());
        TRIPS.with(|cache| {
            let mut map = cache.borrow_mut();
            let bucket = map.entry(chain_key).or_default();
            for entry in bucket.iter() {
                if entry.picked == picked
                    && entry.near == near
                    && entry.other_forms.len() == self.other_forms.len()
                    && entry
                        .other_forms
                        .iter()
                        .zip(&self.other_forms)
                        .all(|(a, b)| *a == b.name())
                    && entry.after == self.after
                {
                    return entry.ops;
                }
            }
            let ops = build().trip();
            bucket.push(TripEntry {
                picked,
                near,
                other_forms: self.other_forms.iter().map(|f| f.name()).collect(),
                after: self.after.clone(),
                ops,
            });
            ops
        })
    }

    /// Each row's sum through the stages, into its place.
    pub fn rows(&self, row: &str, sums: &str, col: Expr) -> Stmt {
        let sum = Expr::index(Expr::var(sums), Expr::var(row));
        Stmt::For {
            var: row.into(),
            from: Expr::Int(0),
            to: Expr::Int(self.m as i64),
            step: Expr::Int(1),
            unroll: 0,
            body: finish(&self.after, sum, place(Expr::var(row), col)),
        }
    }

    /// Thread groups per column: one, or one per chunk.
    pub(crate) fn chunks(&self, rows: Rows) -> usize {
        match rows.split {
            true => self.m.div_ceil(rows.cap),
            false => 1,
        }
    }

    /// Rows the text fixes: none when split.
    pub(crate) fn fixed_rows(&self, rows: Rows) -> usize {
        match rows.split {
            true => 0,
            false => self.m,
        }
    }

    /// The load key. Whole rows keep the plain key.
    pub(crate) fn rows_key(&self, rows: Rows, extra: impl Hash) -> u64 {
        match rows.split {
            true => self.key_with((extra, "split")),
            false => self.key_with(extra),
        }
    }

    /// One launch. A split kernel also takes `m`.
    pub(crate) fn rows_launch(&self, step: &Step, rows: Rows, shape: Shape) -> Vec<Launch> {
        match rows.split {
            true => self.launch(step, &[self.m, self.n, self.k], shape),
            false => self.launch(step, &[self.n, self.k], shape),
        }
    }

    /// Column sets: one thread group each, per chunk.
    pub(crate) fn sets(&self, rows: Rows) -> usize {
        self.n.div_ceil(rows.cols)
    }

    /// Whether 32 bits index every thread, `per` to a group.
    pub(crate) fn indexed(&self, rows: Rows, per: usize) -> bool {
        let groups = self.sets(rows).checked_mul(self.chunks(rows));
        let threads = groups.and_then(|g| g.checked_mul(per));
        threads.is_some_and(|t| u32::try_from(t).is_ok())
    }

    /// Chunk rows from `start` on, through the stages.
    pub(crate) fn split_rows(&self, rows: Rows, sums: &str) -> Stmt {
        let row = Expr::bin(BinOp::Add, Expr::var("base"), Expr::var("r"));
        let loop_over = |var: &str, to: usize, body: Vec<Stmt>| Stmt::For {
            var: var.into(),
            from: Expr::Int(0),
            to: Expr::Int(to as i64),
            step: Expr::Int(1),
            unroll: 0,
            body,
        };
        let when = |cond: Expr, then: Vec<Stmt>| Stmt::If {
            cond,
            then,
            els: Vec::new(),
        };
        let own = Expr::bin(BinOp::Ge, row.clone(), Expr::var("start"));
        if rows.cols == 1 {
            let sum = Expr::index(Expr::var(sums), Expr::var("r"));
            let at = place(row, Expr::var("col"));
            return loop_over("r", rows.cap, vec![when(own, finish(&self.after, sum, at))]);
        }
        // Sums lie row by row, `cols` to a row.
        let cols = Expr::Int(rows.cols as i64);
        let j = Expr::bin(BinOp::Mul, Expr::var("r"), cols);
        let sum = Expr::index(Expr::var(sums), Expr::bin(BinOp::Add, j, Expr::var("c")));
        let col = Expr::bin(BinOp::Add, Expr::var("col"), Expr::var("c"));
        let inside = Expr::bin(BinOp::Lt, col.clone(), Expr::var("n"));
        let store = when(inside, finish(&self.after, sum, place(row, col)));
        let across = loop_over("c", rows.cols, vec![store]);
        loop_over("r", rows.cap, vec![when(own, vec![across])])
    }

    /// `read_bytes`, with `w` streamed once per chunk.
    pub(crate) fn chunk_reads(&self, chunks: usize) -> Vec<f64> {
        let mut reads = self.read_bytes();
        let again = (1..chunks).map(|_| self.form.bytes(self.n * self.k) as f64);
        reads.splice(2..2, again);
        reads
    }

    /// The tree under an entry name that hashes its text.
    pub fn source(&self, mut body: Body, kind: &str) -> Source {
        let hashed = hash(&body.text().render(Dialect::Cuda));
        body.entry = format!("{kind}_{}_{hashed:x}", self.form.name());
        Source::Made(body)
    }

    /// One launch: the reads, the output, then `counts`.
    pub fn launch(&self, step: &Step, counts: &[usize], shape: Shape) -> Vec<Launch> {
        vec![Launch::plain(step, counts, shape)]
    }

    pub fn outputs(&self) -> usize {
        self.m * self.n
    }

    pub fn sizes(&self) -> Vec<usize> {
        vec![self.m, self.n, self.k]
    }

    pub fn work(&self) -> f64 {
        (self.m * self.n * self.k) as f64
    }

    /// Hashes every product field affecting `load()` into `h`.
    fn hash_load(&self, h: &mut FnvHasher) {
        (self.m, self.n, self.k).hash(h);
        self.form.name().hash(h);
        self.x_form.name().hash(h);
        self.out_form.name().hash(h);
        self.other_forms.len().hash(h);
        for form in &self.other_forms {
            form.name().hash(h);
        }
        self.after.sum.hash(h);
        hash_stages(&self.after.stages, h);
        self.picked
            .map(|p| (p.count, p.stride, p.offset, p.repeat, p.first))
            .hash(h);
        self.near
            .map(|n| (n.pixels, n.in_pixels, n.cin, n.taps))
            .hash(h);
    }

    /// Canonical key over every field affecting `source(tree(), kind)`.
    pub(crate) fn source_key(
        &self,
        variant: Variant,
        kind: &str,
        extra: impl KeyPart,
    ) -> SourceKey {
        let mut key = SourceKey::new();
        key.push((
            variant,
            kind,
            self.picked.is_some(),
            self.near.is_some(),
            self.other_forms.len(),
        ));
        for form in &self.other_forms {
            key.push(form.name());
        }
        key.push(self.after.sum);
        write_stages(&self.after.stages, &mut key);
        key.push(extra);
        key
    }

    /// Hash of every product field affecting `load()`.
    pub fn load_key(&self) -> u64 {
        let mut h = FnvHasher::new();
        self.hash_load(&mut h);
        h.finish()
    }

    /// Combines the product load key with kernel-specific fields.
    pub fn key_with(&self, extra: impl Hash) -> u64 {
        let mut h = FnvHasher::new();
        self.hash_load(&mut h);
        extra.hash(&mut h);
        h.finish()
    }

    pub fn accepts(&self, input: usize, form: &dyn Stored) -> bool {
        let extra = usize::from(self.picked.is_some()) + usize::from(self.near.is_some());
        match input {
            0 => form.name() == self.x_form.name(),
            1 => form.name() == self.form.name(),
            i if i < 2 + extra => !form.narrow(),
            i => self
                .other_forms
                .get(i - 2 - extra)
                .is_some_and(|f| form.name() == f.name()),
        }
    }

    pub fn emits(&self, form: &dyn Stored) -> bool {
        form.name() == self.out_form.name()
    }

    pub fn read_bytes(&self) -> Vec<f64> {
        let mut reads = vec![
            self.x_form.bytes(self.m * self.k) as f64,
            self.form.bytes(self.n * self.k) as f64,
        ];
        for other in &self.other_forms {
            reads.push(other.bytes(self.m * self.n) as f64);
        }
        reads
    }
}
