//! Flat op-value liveness metadata and greedy topological ordering.

/// Precomputed flat op-value indices shared across greedy scheduling passes.
pub(crate) struct OpMeta {
    pub val_len: Vec<isize>,
    pub init_readers: Vec<usize>,
    all_reads: Vec<u32>,
    all_read_off: Vec<(usize, usize)>,
    temp_reads: Vec<u32>,
    temp_read_off: Vec<(usize, usize)>,
    temp_writes: Vec<u32>,
    temp_write_off: Vec<(usize, usize)>,
    comm_writes: Vec<u32>,
    comm_write_off: Vec<(usize, usize)>,
}

impl OpMeta {
    /// Builds flat read/write tables from per-op value accesses.
    pub fn build(
        val_len: Vec<isize>,
        nops: usize,
        mut push_op: impl FnMut(usize, &mut Vec<u32>, &mut Vec<u32>, &mut Vec<u32>),
        extra_readers: impl IntoIterator<Item = u32>,
    ) -> Self {
        let mut init_readers = vec![0usize; val_len.len()];
        let (mut all_reads, mut all_read_off) =
            (Vec::with_capacity(nops * 4), Vec::with_capacity(nops));
        let (mut temp_reads, mut temp_read_off) =
            (Vec::with_capacity(nops * 2), Vec::with_capacity(nops));
        let (mut temp_writes, mut temp_write_off) =
            (Vec::with_capacity(nops * 2), Vec::with_capacity(nops));
        let (mut comm_writes, mut comm_write_off) =
            (Vec::with_capacity(nops * 2), Vec::with_capacity(nops));
        let (mut rbuf, mut wbuf, mut cbuf) = (Vec::new(), Vec::new(), Vec::new());
        for i in 0..nops {
            rbuf.clear();
            wbuf.clear();
            cbuf.clear();
            push_op(i, &mut rbuf, &mut wbuf, &mut cbuf);
            let (ar0, tr0) = (all_reads.len(), temp_reads.len());
            for &vi in &rbuf {
                init_readers[vi as usize] += 1;
                all_reads.push(vi);
                if val_len[vi as usize] != 0 {
                    temp_reads.push(vi);
                }
            }
            all_read_off.push((ar0, all_reads.len()));
            temp_read_off.push((tr0, temp_reads.len()));
            let tw0 = temp_writes.len();
            for &vi in &wbuf {
                if val_len[vi as usize] != 0 {
                    temp_writes.push(vi);
                }
            }
            temp_write_off.push((tw0, temp_writes.len()));
            let cw0 = comm_writes.len();
            comm_writes.extend_from_slice(&cbuf);
            comm_write_off.push((cw0, comm_writes.len()));
        }
        for vi in extra_readers {
            init_readers[vi as usize] += 1;
        }
        Self {
            val_len,
            init_readers,
            all_reads,
            all_read_off,
            temp_reads,
            temp_read_off,
            temp_writes,
            temp_write_off,
            comm_writes,
            comm_write_off,
        }
    }

    #[inline]
    pub fn reads_of(&self, i: usize) -> &[u32] {
        let (lo, hi) = self.all_read_off[i];
        &self.all_reads[lo..hi]
    }

    #[inline]
    pub fn temp_reads_of(&self, i: usize) -> &[u32] {
        let (lo, hi) = self.temp_read_off[i];
        &self.temp_reads[lo..hi]
    }

    #[inline]
    pub fn temp_writes_of(&self, i: usize) -> &[u32] {
        let (lo, hi) = self.temp_write_off[i];
        &self.temp_writes[lo..hi]
    }

    #[inline]
    pub fn comm_writes_of(&self, i: usize) -> &[u32] {
        let (lo, hi) = self.comm_write_off[i];
        &self.comm_writes[lo..hi]
    }

    /// Greedy topological order minimizing live temporary growth.
    #[allow(clippy::too_many_arguments)]
    pub fn greedy_order(
        &self,
        waves: bool,
        after: &[Vec<usize>],
        init_waiting: &[usize],
        is_comm: &[bool],
        early: &[bool],
        weight_only: &[bool],
        next_strip: &[usize],
        earliest_comm: Option<&[u32]>,
    ) -> Vec<usize> {
        let (nops, nvals) = (after.len(), self.val_len.len());
        let mut waiting = init_waiting.to_vec();
        let mut act_waiting = vec![0usize; nops];
        for (u, next) in after.iter().enumerate() {
            if !weight_only[u] {
                for &v in next {
                    act_waiting[v] += 1;
                }
            }
        }
        let mut comm_seq = vec![0u32; nvals];
        let (mut next_seq, mut cur_wave, mut prev) = (0u32, 0u32, usize::MAX);
        let mut min_wave = if waves { vec![0u32; nops] } else { Vec::new() };
        let mut ready: Vec<usize> = (0..nops).filter(|&i| waiting[i] == 0).collect();
        let mut readers = self.init_readers.clone();
        let mut alloc = vec![false; nvals];
        let mut order = Vec::with_capacity(nops);
        while !ready.is_empty() {
            let stick_target = next_strip.get(prev).copied().unwrap_or(usize::MAX);
            let growth = |i: usize, readers: &[usize], alloc: &[bool]| -> isize {
                let mut g = 0isize;
                for &vi in self.temp_writes_of(i) {
                    if !alloc[vi as usize] {
                        g += self.val_len[vi as usize];
                    }
                }
                for &vi in self.temp_reads_of(i) {
                    if readers[vi as usize] == 1 {
                        g -= self.val_len[vi as usize];
                    }
                }
                g
            };
            let (mut best_at, mut best_op) = (0usize, usize::MAX);
            let mut best_prefix = (u8::MAX, u32::MAX, u8::MAX, u8::MAX, u8::MAX);
            let mut best_growth: Option<isize> = None;
            for (at, &i) in ready.iter().enumerate() {
                let stick = u8::from(stick_target != i);
                let mut g_cache = None;
                let tier = if is_comm[i] {
                    0
                } else if weight_only[i] && !after[i].iter().any(|&c| act_waiting[c] == 0) {
                    let g = growth(i, &readers, &alloc);
                    g_cache = Some(g);
                    if g > 0 {
                        u32::MAX
                    } else {
                        let mut m = 0u32;
                        for &vi in self.reads_of(i) {
                            m = m.max(comm_seq[vi as usize]);
                        }
                        1 + m
                    }
                } else {
                    let mut m = 0u32;
                    for &vi in self.reads_of(i) {
                        m = m.max(comm_seq[vi as usize]);
                    }
                    1 + m
                };
                let wave = if waves {
                    u8::from(min_wave[i] == 0 || min_wave[i] > cur_wave)
                } else {
                    0
                };
                let tap = u8::from(!early[i]);
                let feeds_next = u8::from(earliest_comm.is_some_and(|ec| ec[i] != next_seq));
                let prefix = (stick, tier, wave, tap, feeds_next);
                if prefix < best_prefix {
                    (best_at, best_op, best_prefix, best_growth) = (at, i, prefix, g_cache);
                } else if prefix == best_prefix {
                    let bg = *best_growth.get_or_insert_with(|| growth(best_op, &readers, &alloc));
                    let g = g_cache.unwrap_or_else(|| growth(i, &readers, &alloc));
                    if (g, i) < (bg, best_op) {
                        (best_at, best_op, best_growth) = (at, i, Some(g));
                    }
                }
            }
            let next = ready.swap_remove(best_at);
            prev = next;
            if waves {
                cur_wave = cur_wave.max(min_wave[next]);
            }
            for &vi in self.temp_writes_of(next) {
                alloc[vi as usize] = true;
            }
            for &vi in self.reads_of(next) {
                readers[vi as usize] -= 1;
            }
            if is_comm[next] {
                next_seq += 1;
                for &vi in self.comm_writes_of(next) {
                    comm_seq[vi as usize] = next_seq;
                }
            } else {
                for &vi in self.reads_of(next) {
                    comm_seq[vi as usize] = 0;
                }
            }
            order.push(next);
            let done_wave = if waves {
                cur_wave.max(min_wave[next])
            } else {
                0
            };
            for &r in &after[next] {
                if waves {
                    min_wave[r] = min_wave[r].max(done_wave + 1);
                }
                if !weight_only[next] {
                    act_waiting[r] -= 1;
                }
                waiting[r] -= 1;
                if waiting[r] == 0 {
                    ready.push(r);
                }
            }
        }
        assert_eq!(order.len(), nops, "traced order is always possible");
        order
    }

    /// Peak live temporary elements under `order`.
    pub fn peak(&self, order: &[usize]) -> usize {
        let mut readers = self.init_readers.clone();
        let mut alloc = vec![false; self.val_len.len()];
        let (mut live, mut most) = (0isize, 0isize);
        for &i in order {
            let mut written = 0isize;
            for &w in self.temp_writes_of(i) {
                if !alloc[w as usize] {
                    written += self.val_len[w as usize];
                }
            }
            let mut freed = 0isize;
            for &r in self.temp_reads_of(i) {
                if readers[r as usize] == 1 {
                    freed += self.val_len[r as usize];
                }
            }
            // The write exists before the reads are let go.
            let growth = written - freed;
            most = most.max(live + written.max(growth));
            live += growth;
            for &w in self.temp_writes_of(i) {
                alloc[w as usize] = true;
            }
            for &r in self.reads_of(i) {
                readers[r as usize] -= 1;
            }
        }
        most as usize
    }
}
