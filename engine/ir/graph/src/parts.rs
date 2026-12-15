//! How a split axis divides among ranks, evenly or not.

/// Each rank's weight. Equal weights give equal parts.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Parts(pub Vec<u32>);

impl Parts {
    pub fn even(ranks: usize) -> Self {
        Self(vec![1; ranks])
    }

    pub fn ranks(&self) -> usize {
        self.0.len()
    }

    /// Each rank's elements of a `whole` axis the sum divides.
    pub fn counts(&self, whole: usize) -> Option<Vec<usize>> {
        let sum: u32 = self.0.iter().sum();
        if sum == 0 || !whole.is_multiple_of(sum as usize) {
            return None;
        }
        let unit = whole / sum as usize;
        Some(self.0.iter().map(|w| *w as usize * unit).collect())
    }

    /// Rank `rank`'s start and length of `whole` rows, any count.
    pub fn rows(&self, whole: usize, rank: usize) -> (usize, usize) {
        let sum: u64 = self.0.iter().map(|w| u64::from(*w)).sum();
        let before = |r: usize| -> usize {
            let held: u64 = self.0[..r].iter().map(|w| u64::from(*w)).sum();
            (whole as u64 * held / sum.max(1)) as usize
        };
        (before(rank), before(rank + 1) - before(rank))
    }

    /// Each rank's elements of `whole`, raggedly over `groups`.
    pub fn split_counts(&self, whole: usize, groups: u32) -> Option<Vec<usize>> {
        if groups == 0 {
            return self.counts(whole);
        }
        let g = groups as usize;
        let sum: u32 = self.0.iter().sum();
        if sum == 0 || !whole.is_multiple_of(g) {
            return None;
        }
        let unit = whole / g;
        let counts: Vec<usize> = (0..self.ranks())
            .map(|r| self.rows(g, r).1 * unit)
            .collect();
        if counts.contains(&0) {
            return None;
        }
        Some(counts)
    }

    /// Rank `rank`'s `(first, count)` of `whole` over `groups`.
    pub fn split_part(&self, whole: usize, groups: u32, rank: usize) -> Option<(usize, usize)> {
        let counts = self.split_counts(whole, groups)?;
        let first = counts[..rank].iter().sum();
        Some((first, counts[rank]))
    }

    /// Whether every rank holds an equal share.
    pub fn is_even(&self) -> bool {
        self.0
            .first()
            .is_some_and(|&w| w > 0 && self.0.iter().all(|&p| p == w))
    }

    /// `(ep, tp_rank, ep_rank)` for `rank` in a `tp`-wide grid.
    pub fn group(&self, tp: u32, rank: usize) -> Option<(usize, usize, usize)> {
        let tp = tp as usize;
        let ranks = self.ranks();
        if tp <= 1 || !self.is_even() || !ranks.is_multiple_of(tp) || rank >= ranks {
            return None;
        }
        Some((ranks / tp, rank % tp, rank / tp))
    }

    /// Rank `rank`'s `(first, count)` of `whole` along outer EP.
    pub fn group_outer(&self, whole: usize, tp: u32, rank: usize) -> Option<(usize, usize)> {
        let (ep, _, ep_rank) = self.group(tp, rank)?;
        if whole < ep {
            return None;
        }
        let (q, rem) = (whole / ep, whole % ep);
        let before = |r: usize| q * r + (rem as u128 * r as u128 / ep as u128) as usize;
        let first = before(ep_rank);
        Some((first, before(ep_rank + 1) - first))
    }

    /// Each EP group's count of `whole` along outer EP.
    pub fn outer_counts(&self, whole: usize, tp: u32) -> Option<Vec<usize>> {
        let (ep, _, _) = self.group(tp, 0)?;
        if whole < ep {
            return None;
        }
        let (q, rem) = (whole / ep, whole % ep);
        let before = |r: usize| q * r + (rem as u128 * r as u128 / ep as u128) as usize;
        Some((0..ep).map(|r| before(r + 1) - before(r)).collect())
    }

    /// Rank `rank`'s `(first, count)` overlapping window of `whole`.
    pub fn overlap_part(&self, whole: usize, extra: u32, rank: usize) -> Option<(usize, usize)> {
        let ranks = self.ranks();
        let extra = extra as usize;
        if ranks < 2 || rank >= ranks || !self.is_even() || extra == 0 {
            return None;
        }
        let count = whole.div_ceil(ranks).checked_add(extra)?;
        let cap = (2 * whole as u128 / (ranks as u128 + 1)) as usize;
        if count > whole || (ranks > 2 && count > cap) {
            return None;
        }
        let span = whole - count;
        let start = |r: usize| (r as u128 * span as u128 / (ranks - 1) as u128) as usize;
        for r in 0..ranks.saturating_sub(2) {
            if start(r + 2) < start(r) + count {
                return None;
            }
        }
        Some((start(rank), count))
    }

    /// Rank `rank`'s `(first, count)` overlapping outer EP window.
    pub fn group_overlap(
        &self,
        whole: usize,
        tp: u32,
        extra: u32,
        rank: usize,
    ) -> Option<(usize, usize)> {
        let (ep, _, ep_rank) = self.group(tp, rank)?;
        Parts::even(ep).overlap_part(whole, extra, ep_rank)
    }

    /// Rank `rank`'s outer EP slice, disjoint when `extra == 0`.
    pub fn group_ep_part(
        &self,
        whole: usize,
        tp: u32,
        extra: u32,
        rank: usize,
    ) -> Option<(usize, usize)> {
        if extra > 0 {
            self.group_overlap(whole, tp, extra, rank)
        } else {
            self.group_outer(whole, tp, rank)
        }
    }
}
