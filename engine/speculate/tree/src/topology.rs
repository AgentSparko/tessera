//! Speculative tree topology, heavy-last DFS, and attention masks.

use crate::{MAX_TREE_NODES, ROOT_PARENT, TreeError};

/// Validated topological speculative token tree rooted at index 0.
#[derive(Clone, Debug, PartialEq)]
pub struct SpecTree {
    pub(crate) tokens: Vec<u32>,
    pub(crate) parents: Vec<i32>,
    pub(crate) depths: Vec<u16>,
    pub(crate) ancestor_mask: Vec<u64>,
    pub(crate) edge_prob: Vec<f32>,
    pub(crate) path_prob: Vec<f32>,
    pub(crate) children: Vec<Vec<usize>>,
}

impl SpecTree {
    /// Builds a single-node tree containing only `root`.
    pub fn root_only(root: u32) -> Self {
        Self {
            tokens: vec![root],
            parents: vec![-1],
            depths: vec![0],
            ancestor_mask: vec![1u64],
            edge_prob: vec![1.0],
            path_prob: vec![1.0],
            children: vec![Vec::new()],
        }
    }

    /// Builds a linear chain tree from `root` and `drafts`.
    pub fn linear(root: u32, drafts: &[u32]) -> Result<Self, TreeError> {
        let len = drafts.len().saturating_add(1);
        if len > MAX_TREE_NODES {
            return Err(TreeError::TooLarge { len });
        }
        let mut tokens = Vec::with_capacity(len);
        let mut parents = Vec::with_capacity(len);
        let mut depths = Vec::with_capacity(len);
        let mut ancestor_mask = Vec::with_capacity(len);
        let mut children = vec![Vec::new(); len];
        tokens.push(root);
        parents.push(-1);
        depths.push(0);
        ancestor_mask.push(1u64);
        for (i, &tok) in drafts.iter().enumerate() {
            let idx = i + 1;
            tokens.push(tok);
            parents.push(i as i32);
            depths.push(idx as u16);
            ancestor_mask.push(ancestor_mask[i] | (1u64 << idx));
            children[i].push(idx);
        }
        Ok(Self {
            tokens,
            parents,
            depths,
            ancestor_mask,
            edge_prob: vec![1.0; len],
            path_prob: vec![1.0; len],
            children,
        })
    }

    /// Builds a validated tree from `tokens` and topological `parents`.
    pub fn from_parents(tokens: Vec<u32>, parents: Vec<i32>) -> Result<Self, TreeError> {
        let len = tokens.len();
        if len == 0 {
            return Err(TreeError::Empty);
        }
        if len > MAX_TREE_NODES {
            return Err(TreeError::TooLarge { len });
        }
        if parents.len() != len {
            return Err(TreeError::Length {
                want: len,
                got: parents.len(),
            });
        }
        if parents[0] != -1 {
            return Err(TreeError::BadRoot);
        }
        let mut depths = Vec::with_capacity(len);
        let mut ancestor_mask = Vec::with_capacity(len);
        let mut children = vec![Vec::new(); len];
        depths.push(0);
        ancestor_mask.push(1u64);
        for i in 1..len {
            let p = parents[i];
            if p < 0 || p as usize >= i {
                return Err(TreeError::BadParent { node: i, parent: p });
            }
            let pu = p as usize;
            let tok = tokens[i];
            if children[pu].iter().any(|&c| tokens[c] == tok) {
                return Err(TreeError::DuplicateChild {
                    parent: pu,
                    token: tok,
                });
            }
            depths.push(depths[pu] + 1);
            ancestor_mask.push(ancestor_mask[pu] | (1u64 << i));
            children[pu].push(i);
        }
        Ok(Self {
            tokens,
            parents,
            depths,
            ancestor_mask,
            edge_prob: vec![1.0; len],
            path_prob: vec![1.0; len],
            children,
        })
    }

    /// Token id per node (`tokens()[0]` is root).
    pub fn tokens(&self) -> &[u32] {
        &self.tokens
    }

    /// Parent index per node (`-1` for root).
    pub fn parents(&self) -> &[i32] {
        &self.parents
    }

    /// Depth from root (`depths()[0] == 0`).
    pub fn depths(&self) -> &[u16] {
        &self.depths
    }

    /// Bitmask of ancestors including self per node.
    pub fn ancestor_mask(&self) -> &[u64] {
        &self.ancestor_mask
    }

    /// Estimated conditional acceptance probability on parent edge.
    pub fn edge_prob(&self) -> &[f32] {
        &self.edge_prob
    }

    /// Cumulative path acceptance probability from root.
    pub fn path_prob(&self) -> &[f32] {
        &self.path_prob
    }

    /// Direct child indices per node, unique by token.
    pub fn children(&self) -> &[Vec<usize>] {
        &self.children
    }

    /// Total nodes including root.
    pub fn len(&self) -> usize {
        self.tokens.len()
    }

    /// True when the tree has zero nodes.
    pub fn is_empty(&self) -> bool {
        self.tokens.is_empty()
    }

    /// Maximum depth reached by any node in this tree.
    pub fn max_depth(&self) -> usize {
        self.depths.iter().copied().max().unwrap_or(0) as usize
    }

    /// Expected accepted draft tokens under `path_prob`.
    pub fn expected_acc(&self) -> f64 {
        self.path_prob
            .iter()
            .skip(1)
            .map(|&p| f64::from(p.clamp(0.0, 1.0)))
            .sum()
    }

    /// Finds the direct child of `parent` carrying `token`.
    pub fn find_child(&self, parent: usize, token: u32) -> Option<usize> {
        self.children
            .get(parent)?
            .iter()
            .copied()
            .find(|&c| self.tokens[c] == token)
    }

    /// Parent indices encoded as `u32` (`ROOT_PARENT` for root).
    pub fn parent_u32(&self) -> Vec<u32> {
        self.parents
            .iter()
            .map(|&p| if p < 0 { ROOT_PARENT } else { p as u32 })
            .collect()
    }

    /// Per-node `[base, mask_lo, mask_hi]` metadata for tree-verify kernels.
    pub fn meta_u32(&self, base: u32) -> Vec<u32> {
        let mut out = Vec::with_capacity(self.ancestor_mask.len() * 3);
        for &m in &self.ancestor_mask {
            out.extend_from_slice(&[base, m as u32, (m >> 32) as u32]);
        }
        out
    }

    /// Validates all topological, mask, and sibling-uniqueness invariants.
    pub fn validate(&self) -> Result<(), TreeError> {
        let len = self.tokens.len();
        if self.is_empty() {
            return Err(TreeError::Empty);
        }
        if len > MAX_TREE_NODES {
            return Err(TreeError::TooLarge { len });
        }
        for other in [
            self.parents.len(),
            self.depths.len(),
            self.ancestor_mask.len(),
            self.edge_prob.len(),
            self.path_prob.len(),
            self.children.len(),
        ] {
            if other != len {
                return Err(TreeError::Length {
                    want: len,
                    got: other,
                });
            }
        }
        if self.parents[0] != -1 {
            return Err(TreeError::BadRoot);
        }
        if self.depths[0] != 0 {
            return Err(TreeError::BadDepth {
                node: 0,
                depth: self.depths[0],
                want: 0,
            });
        }
        if self.ancestor_mask[0] != 1u64 {
            return Err(TreeError::BadMask { node: 0 });
        }
        let mut expected = vec![Vec::new(); len];
        for i in 1..len {
            let p = self.parents[i];
            if p < 0 || p as usize >= i {
                return Err(TreeError::BadParent { node: i, parent: p });
            }
            let pu = p as usize;
            let want_depth = self.depths[pu] + 1;
            if self.depths[i] != want_depth {
                return Err(TreeError::BadDepth {
                    node: i,
                    depth: self.depths[i],
                    want: want_depth,
                });
            }
            let want_mask = self.ancestor_mask[pu] | (1u64 << i);
            if self.ancestor_mask[i] != want_mask {
                return Err(TreeError::BadMask { node: i });
            }
            expected[pu].push(i);
        }
        for (p, want) in expected.iter().enumerate() {
            let mut got = self.children[p].clone();
            got.sort_unstable();
            if got != *want {
                return Err(TreeError::BadChildren);
            }
            for (a, &ci) in self.children[p].iter().enumerate() {
                let tok = self.tokens[ci];
                if self.children[p][..a]
                    .iter()
                    .any(|&cj| self.tokens[cj] == tok)
                {
                    return Err(TreeError::DuplicateChild {
                        parent: p,
                        token: tok,
                    });
                }
            }
        }
        Ok(())
    }

    /// Reorders nodes by Sethi-Ullman COW order, preserving sibling order.
    pub fn heavy_last_dfs(&self) -> Self {
        let len = self.len();
        if len <= 2 {
            return self.clone();
        }
        let mut sub = vec![1usize; len];
        let mut need = vec![0usize; len];
        for i in (0..len).rev() {
            if !self.children[i].is_empty() {
                let mut kids = self.children[i].clone();
                kids.sort_by(|&a, &b| need[b].cmp(&need[a]).then_with(|| sub[b].cmp(&sub[a])));
                let mut peak = need[kids[0]];
                for &c in &kids[1..] {
                    peak = peak.max(need[c] + 1);
                }
                need[i] = peak;
            }
            if i > 0 {
                sub[self.parents[i] as usize] += sub[i];
            }
        }
        let mut order = Vec::with_capacity(len);
        let mut stack = vec![0usize];
        while let Some(u) = stack.pop() {
            order.push(u);
            let mut kids = self.children[u].clone();
            // Push highest-need subtree first so DFS visits it last.
            kids.sort_by(|&a, &b| {
                need[b]
                    .cmp(&need[a])
                    .then_with(|| sub[b].cmp(&sub[a]))
                    .then_with(|| self.path_prob[a].total_cmp(&self.path_prob[b]))
                    .then_with(|| b.cmp(&a))
            });
            for c in kids {
                stack.push(c);
            }
        }
        let mut map = vec![0usize; len];
        for (new_i, &old_i) in order.iter().enumerate() {
            map[old_i] = new_i;
        }
        let mut tokens = Vec::with_capacity(len);
        let mut parents = Vec::with_capacity(len);
        let mut depths = Vec::with_capacity(len);
        let mut ancestor_mask = Vec::with_capacity(len);
        let mut edge_prob = Vec::with_capacity(len);
        let mut path_prob = Vec::with_capacity(len);
        let mut children = vec![Vec::new(); len];
        for (new_i, &old_i) in order.iter().enumerate() {
            tokens.push(self.tokens[old_i]);
            edge_prob.push(self.edge_prob[old_i]);
            path_prob.push(self.path_prob[old_i]);
            if new_i == 0 {
                parents.push(-1);
                depths.push(0);
                ancestor_mask.push(1u64);
            } else {
                let np = map[self.parents[old_i] as usize];
                parents.push(np as i32);
                depths.push(depths[np] + 1);
                ancestor_mask.push(ancestor_mask[np] | (1u64 << new_i));
            }
            // Preserve original sibling proposal order under remapped ids.
            children[new_i] = self.children[old_i].iter().map(|&c| map[c]).collect();
        }
        Self {
            tokens,
            parents,
            depths,
            ancestor_mask,
            edge_prob,
            path_prob,
            children,
        }
    }

    /// Peak simultaneous COW branch slots required for KDA verify.
    pub fn cow_slots(&self) -> usize {
        let len = self.len();
        if len <= 1 {
            return 0;
        }
        let mut rem = vec![0usize; len];
        for &p in self.parents.iter().skip(1) {
            rem[p as usize] += 1;
        }
        let mut live = vec![false; len];
        let mut cur_live = 0usize;
        let mut peak = 0usize;
        let mut prev: Option<usize> = None;
        for r in 0..len {
            let p = self.parents[r];
            if p >= 0 {
                let pu = p as usize;
                if prev == Some(pu) {
                    if rem[pu] > 1 {
                        live[pu] = true;
                        cur_live += 1;
                        peak = peak.max(cur_live);
                    }
                    rem[pu] -= 1;
                } else {
                    if let Some(pr) = prev
                        && rem[pr] > 0
                        && !live[pr]
                    {
                        live[pr] = true;
                        cur_live += 1;
                        peak = peak.max(cur_live);
                    }
                    rem[pu] -= 1;
                    if rem[pu] == 0 && live[pu] {
                        live[pu] = false;
                        cur_live -= 1;
                    }
                }
            }
            prev = Some(r);
        }
        peak
    }

    /// Parent-ancestor attention mask over `prefix` plus tree nodes.
    pub fn mask_rows(&self, prefix: usize) -> Result<Vec<Vec<bool>>, TreeError> {
        let len = self.len();
        let total = prefix.checked_add(len).ok_or(TreeError::Geometry)?;
        if total
            .checked_mul(len)
            .is_none_or(|n| n > isize::MAX as usize)
        {
            return Err(TreeError::Geometry);
        }
        let mut out = Vec::with_capacity(len);
        for i in 0..len {
            let mut row = Vec::new();
            row.try_reserve_exact(total)
                .map_err(|_| TreeError::Geometry)?;
            row.resize(total, false);
            row[..prefix].fill(true);
            let mask = self.ancestor_mask[i];
            for j in 0..len {
                if ((mask >> j) & 1) != 0 {
                    row[prefix + j] = true;
                }
            }
            out.push(row);
        }
        Ok(out)
    }

    /// Per-node DSA picked key lists respecting tree ancestor visibility.
    pub fn dsa_keys(
        &self,
        prefix: usize,
        prefix_picks: &[u32],
        keep: usize,
    ) -> Result<Vec<Vec<u32>>, TreeError> {
        let len = self.len();
        let total = prefix.checked_add(len).ok_or(TreeError::Geometry)?;
        if total >= u32::MAX as usize {
            return Err(TreeError::Geometry);
        }
        if keep
            .checked_mul(len)
            .and_then(|n| n.checked_mul(std::mem::size_of::<u32>()))
            .is_none_or(|b| b > isize::MAX as usize)
        {
            return Err(TreeError::Geometry);
        }
        let mut out = Vec::with_capacity(len);
        for i in 0..len {
            let mask = self.ancestor_mask[i];
            let mut row = Vec::new();
            row.try_reserve_exact(keep)
                .map_err(|_| TreeError::Geometry)?;
            // Always place self first so short budgets keep self.
            if keep > 0 {
                row.push((prefix + i) as u32);
            }
            for j in (0..i).rev() {
                if ((mask >> j) & 1) != 0 && row.len() < keep {
                    row.push((prefix + j) as u32);
                }
            }
            for &k in prefix_picks {
                if row.len() >= keep {
                    break;
                }
                if (k as usize) < prefix && !row.contains(&k) {
                    row.push(k);
                }
            }
            row.resize(keep, u32::MAX);
            out.push(row);
        }
        Ok(out)
    }

    /// Ordered in-place `(src_pos, dst_pos)` KV compaction moves.
    pub fn compact_moves(
        &self,
        accepted: &[usize],
        start: usize,
    ) -> Result<Vec<(usize, usize)>, TreeError> {
        self.validate()?;
        if accepted.is_empty() || accepted[0] != 0 {
            return Err(TreeError::Geometry);
        }
        let len = self.len();
        if start.checked_add(len).is_none() {
            return Err(TreeError::Geometry);
        }
        for w in accepted.windows(2) {
            let (p, c) = (w[0], w[1]);
            if c >= len || self.parents[c] != p as i32 {
                return Err(TreeError::Geometry);
            }
        }
        let mut moves = Vec::new();
        for (depth, &node) in accepted.iter().enumerate() {
            if node != depth {
                moves.push((start + node, start + depth));
            }
        }
        Ok(moves)
    }
}

/// Nearest strict ancestor per row of `meta_u32` output, or `ROOT_PARENT`.
pub fn parents_from_meta(meta: &[u32], rows: usize) -> Vec<u32> {
    let mut out = Vec::with_capacity(rows);
    for r in 0..rows {
        let lo = u64::from(meta[r * 3 + 1]);
        let hi = u64::from(meta[r * 3 + 2]);
        let anc = lo | (hi << 32);
        let strict = if r == 0 { 0 } else { anc & ((1u64 << r) - 1) };
        out.push(if strict == 0 {
            ROOT_PARENT
        } else {
            63 - strict.leading_zeros()
        });
    }
    out
}
