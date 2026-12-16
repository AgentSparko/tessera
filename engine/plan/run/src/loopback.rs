//! Every rank in one process, crossing through host memory.

use crate::Error;
use crate::Run;
use crate::open;
use tessera_engine_comm::{gathered, gathered_rows, summed};
use tessera_engine_settings::Settings;
use tessera_lower::kernels::{AllGather, GatherRows, ReduceScatter};
use tessera_lower::{Plan, Weight};
use tessera_mem::{DType, Tensor, View};

/// One runner per rank. Sums run in rank order.
pub struct Loopback {
    ranks: Vec<Box<dyn Run>>,
}

impl Loopback {
    /// A runner per plan, one per rank in order.
    pub fn open(plans: &[Plan], settings: &Settings) -> Result<Self, Error> {
        let mut ranks = Vec::with_capacity(plans.len());
        for (rank, plan) in plans.iter().enumerate() {
            if plan.rank as usize != rank || plan.ranks.max(1) as usize != plans.len() {
                return Err(Error::RankOrder);
            }
            ranks.push(open(plan.clone(), settings)?);
        }
        Ok(Self { ranks })
    }

    pub fn rank(&self, r: usize) -> &dyn Run {
        &*self.ranks[r]
    }

    /// Rank `r` alone, to take bytes cut for it.
    pub fn rank_mut(&mut self, r: usize) -> &mut dyn Run {
        &mut *self.ranks[r]
    }

    /// Every rank takes its slice of the whole weight.
    pub fn load(&mut self, weight: u32, data: View) -> Result<(), Error> {
        for r in &mut self.ranks {
            r.load(weight, data.clone())?;
        }
        Ok(())
    }

    /// Every rank takes its part of the weight as stored.
    pub fn load_weight(&mut self, weight: u32, w: &Weight) -> Result<(), Error> {
        // Ranks share one read of a weight file.
        let read = match &self.ranks[..] {
            [first, _, ..] => w.held(first.base().reads),
            _ => Ok(None),
        };
        let read = read.map_err(|e| Error::WeightRead(weight, e))?;
        let w = read.as_ref().unwrap_or(w);
        for r in &mut self.ranks {
            r.load_weight(weight, w)?;
        }
        Ok(())
    }

    /// Runs each rank's own steps. Sums meet between steps.
    pub fn run(&mut self, inputs: &[View]) -> Result<Vec<Tensor>, Error> {
        for r in &mut self.ranks {
            r.feed(inputs)?;
        }
        // Uneven ranks lower to different steps.
        let sums: Vec<Vec<usize>> = self.ranks.iter().map(|r| sums(r.plan())).collect();
        if sums.iter().any(|s| s.len() != sums[0].len()) {
            return Err(Error::RankOrder);
        }
        for (at, &first_idx) in sums[0].iter().enumerate() {
            let first = &self.ranks[0].plan().steps[first_idx];
            for (rank, rank_sums) in self.ranks.iter().zip(&sums).skip(1) {
                let step = &rank.plan().steps[rank_sums[at]];
                if step.kernel.name() != first.kernel.name() || step.covers != first.covers {
                    return Err(Error::RankOrder);
                }
            }
        }
        let mut from = vec![0; self.ranks.len()];
        for at in 0..=sums[0].len() {
            for (r, rank) in self.ranks.iter_mut().enumerate() {
                let to = sums[r].get(at).copied();
                let to = to.unwrap_or(rank.plan().steps.len());
                rank.submit(from[r]..to)?;
                from[r] = to + 1;
            }
            if at == sums[0].len() {
                break;
            }
            let step = |r: usize| &self.ranks[r].plan().steps[sums[r][at]];
            let mut parts = Vec::with_capacity(self.ranks.len());
            for (r, rank) in self.ranks.iter().enumerate() {
                parts.push(rank.read(step(r).reads[0])?);
            }
            let first = step(0);
            let whole = match first.kernel.name() {
                AllGather::NAME | GatherRows::NAME => {
                    let all = first.kernel.name() == AllGather::NAME;
                    let rows = if all { first.kernel.sizes()[0] } else { 1 };
                    let dtype = parts[0].dtype();
                    let elem = dtype.bytes();
                    let unit = rows.checked_mul(elem).filter(|&u| u > 0);
                    let want = first.write.len.checked_mul(elem);
                    let bytes: Vec<&[u8]> = parts.iter().map(Tensor::bytes).collect();
                    let total: usize = bytes.iter().map(|b| b.len()).sum();
                    let same_shape = (0..self.ranks.len()).all(|r| {
                        let s = step(r);
                        (!all || s.kernel.sizes()[0] == rows)
                            && s.write.len == first.write.len
                            && parts[r].dtype() == dtype
                    });
                    if !same_shape
                        || unit.is_none_or(|u| bytes.iter().any(|b| !b.len().is_multiple_of(u)))
                        || want != Some(total)
                    {
                        return Err(Error::RankOrder);
                    }
                    let joined = match all {
                        true => gathered(&bytes, rows),
                        false => gathered_rows(&bytes),
                    };
                    Tensor::from_bytes(vec![first.write.len], dtype, &joined)
                }
                ReduceScatter::NAME => {
                    let input_len = f32_len(&parts)?;
                    let mut spans = Vec::with_capacity(self.ranks.len());
                    for r in 0..self.ranks.len() {
                        let s = step(r);
                        let start = s.kernel.sizes()[0];
                        let end = start.checked_add(s.write.len).ok_or(Error::RankOrder)?;
                        if end > input_len {
                            return Err(Error::RankOrder);
                        }
                        spans.push(start..end);
                    }
                    let wire = crate::rank::wire(first);
                    let floats = parts.iter().map(|p| p.floats().expect("floats"));
                    let sum = summed(floats, |x| wire.round(x));
                    for (r, rank) in self.ranks.iter_mut().enumerate() {
                        let write = rank.plan().steps[sums[r][at]].write;
                        let part = Tensor::f32(vec![write.len], sum[spans[r].clone()].to_vec());
                        rank.write(write, part.view())?;
                    }
                    continue;
                }
                _ => {
                    let len = f32_len(&parts)?;
                    if (0..self.ranks.len()).any(|r| step(r).write.len != len) {
                        return Err(Error::RankOrder);
                    }
                    let wire = crate::rank::wire(first);
                    let floats = parts.iter().map(|p| p.floats().expect("floats"));
                    Tensor::f32(vec![first.write.len], summed(floats, |x| wire.round(x)))
                }
            };
            for (r, rank) in self.ranks.iter_mut().enumerate() {
                let write = rank.plan().steps[sums[r][at]].write;
                rank.write(write, whole.view())?;
            }
        }
        let outputs = self.ranks[0].plan().outputs.clone();
        let mut out = Vec::with_capacity(outputs.len());
        for (at, o) in outputs.iter().enumerate() {
            let first = self.ranks[0].read(o.slot)?;
            for r in &self.ranks[1..] {
                if r.read(r.plan().outputs[at].slot)? != first {
                    return Err(Error::OutputsDisagree);
                }
            }
            out.push(first.reshaped(o.shape.clone()));
        }
        Ok(out)
    }
}

/// Floats per part, when all are F32 of one length.
fn f32_len(parts: &[Tensor]) -> Result<usize, Error> {
    let expected = parts[0].bytes().len();
    let same = |p: &Tensor| p.dtype() == DType::F32 && p.bytes().len() == expected;
    match expected.is_multiple_of(4) && parts.iter().all(same) {
        true => Ok(expected / 4),
        false => Err(Error::RankOrder),
    }
}

/// The steps of `plan` that cross ranks, in order.
fn sums(plan: &Plan) -> Vec<usize> {
    let steps = plan.steps.iter().enumerate();
    let sums = steps.filter(|(_, s)| s.kernel.crosses());
    sums.map(|(i, _)| i).collect()
}
