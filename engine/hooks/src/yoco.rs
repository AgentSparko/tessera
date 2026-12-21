//! YOCO prefill tail-split bucket heuristics.

use crate::{prompt_tail_split, row_bucket};

/// Largest `row_bucket` at or below `x`, or `0` below `256`.
fn prev_row_bucket(x: usize) -> usize {
    if x < 256 {
        return 0;
    }
    if x <= tessera_engine_settings::FAST_MAX_ROWS {
        return (x / 256) * 256;
    }
    let p = x.next_power_of_two();
    if x == p {
        return p;
    }
    let mid = p - (p >> 2);
    if x >= mid { mid } else { p >> 1 }
}

/// Splits a YOCO prompt before its tail when buckets shrink.
pub fn yoco_tail_split(
    n: usize,
    start: usize,
    pos: usize,
    (chunk, yoco, exact): (usize, usize, usize),
) -> usize {
    const LAUNCH_MARGIN: usize = 1536;
    let cut = n.saturating_sub(yoco);
    let rem = n.saturating_sub(pos);
    let len = rem.min(chunk);
    if yoco > 0 && cut > pos && pos + len > cut {
        let early = cut - pos;
        let mut best = (2 * row_bucket(len), 0usize);
        let c_exact = row_bucket(early) + 2 * row_bucket(yoco) + LAUNCH_MARGIN;
        if c_exact < best.0 {
            best = (c_exact, yoco);
        }
        let ef = prev_row_bucket(early);
        if ef > 0 && ef < early && rem - ef <= chunk {
            let tail = rem - ef;
            let c_floor = row_bucket(ef) + 2 * row_bucket(tail) + LAUNCH_MARGIN;
            if c_floor <= best.0 && c_floor < 2 * row_bucket(len) {
                best = (c_floor, tail);
            }
        }
        if best.1 > 0 {
            return best.1;
        }
    }
    prompt_tail_split(n, start, exact)
}
