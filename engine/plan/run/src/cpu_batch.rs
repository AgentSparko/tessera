//! Concurrent stateless plan execution on host worker threads.

use crate::Error;
use crate::cpu::{Runner, decode_launch, jit_arg};
use std::collections::HashMap;
use tessera_host::lockstep::THREADS;
use tessera_jit::batch::{BatchLaunch, BatchPlan, BatchSrc, BatchStep, exec_many, pool};
use tessera_lower::{Loaded, Plan, Shape, Slot, Source};
use tessera_mem::{DType, Tensor};

type Meta = (Vec<(usize, DType, usize)>, Vec<(usize, DType)>);

fn weight_buf(r: &Runner, zone: u32, es: &[&Loaded]) -> Option<usize> {
    let w = &r.base.held.weights;
    w.get(&(es[0].weight, es[0].part))?.iter().find_map(|p| {
        let b = &r.base.held.all[p.buffer];
        if b.zone != zone || b.backing().mapped().is_none() {
            return None;
        }
        let ok = es.iter().all(|l| {
            w.get(&(l.weight, l.part)).is_some_and(|xs| {
                xs.iter().any(|q| {
                    q.buffer == p.buffer && q.offset == l.slot.offset && q.bytes >= l.bytes()
                })
            })
        });
        ok.then_some(p.buffer)
    })
}

fn prepare(r: &mut Runner, raw: &Plan) -> Option<(BatchPlan, Meta)> {
    if !raw.kept.is_empty() || raw.zoned() || raw.table.is_some() || raw.counters.is_some() {
        return None;
    }
    let split = r.base.held.split_var_weights(raw, false);
    let plan = r.base.held.reuse_weights(split.as_ref(), |_, _| None);
    let mut by_buf: HashMap<u32, Vec<&Loaded>> = HashMap::new();
    for l in &plan.weights {
        by_buf.entry(l.slot.buffer).or_default().push(l);
    }
    let (mut map, mut scratch) = (Vec::with_capacity(plan.buffers.len()), Vec::new());
    for (b, &bytes) in plan.buffers.iter().enumerate() {
        map.push(match by_buf.get(&(b as u32)) {
            Some(es) => BatchSrc::Weight(weight_buf(r, plan.zone(b as u32), es)?),
            None => {
                scratch.push(bytes.max(4));
                BatchSrc::Scratch(scratch.len() - 1)
            }
        });
    }
    let sc = |s: Slot| match map[s.buffer as usize] {
        BatchSrc::Scratch(i) => Some((i, s.start(), s.bytes())),
        BatchSrc::Weight(_) => None,
    };
    let inputs = plan.inputs.iter().map(|&s| sc(s)).collect::<Option<_>>()?;
    let outputs = plan
        .outputs
        .iter()
        .map(|o| sc(o.slot))
        .collect::<Option<_>>()?;
    let in_m = plan
        .inputs
        .iter()
        .map(|s| (s.len, s.form.dtype(), s.bytes()))
        .collect();
    let out_m = plan
        .outputs
        .iter()
        .map(|o| (o.slot.len, o.slot.form.dtype()))
        .collect();
    let mut steps = Vec::with_capacity(plan.steps.len());
    for step in &plan.steps {
        if sc(step.write).is_none() || step.also.iter().any(|&s| sc(s).is_none()) {
            return None;
        }
        let Source::Made(body) = step.kernel.source() else {
            return None;
        };
        let entry = Runner::compile_known(r.compiles, &mut r.known, &body)?;
        let lanes = if body.lanes == 0 { r.lanes } else { body.lanes };
        let spans = &r.base.held.kept_spans;
        let span_of = |s: Slot| match map[s.buffer as usize] {
            BatchSrc::Weight(a) => spans.get(&(a, s.start())).copied().unwrap_or(s.bytes()),
            BatchSrc::Scratch(_) => s.bytes(),
        };
        let mut launches = Vec::new();
        for launch in step.launches() {
            if matches!(launch.shape, Shape::Runtime(_)) {
                return None;
            }
            let (raw_slices, args, grid) = decode_launch(&launch, &body, span_of).ok()?;
            if grid.threads > THREADS {
                return None;
            }
            let slices = raw_slices
                .into_iter()
                .map(|(b, o, l)| (map[b as usize], o, l))
                .collect();
            let args = args.into_iter().map(jit_arg).collect();
            launches.push(BatchLaunch {
                slices,
                args,
                groups: grid.groups,
                threads: grid.threads,
            });
        }
        steps.push(BatchStep {
            entry,
            lanes,
            launches,
        });
    }
    let bp = BatchPlan {
        scratch,
        inputs,
        outputs,
        steps,
    };
    Some((bp, (in_m, out_m)))
}

/// Runs stateless host plans concurrently over shared read-only weights.
pub(crate) fn run_many(
    r: &mut Runner,
    jobs: &[(&Plan, &[&Tensor])],
) -> Result<Option<Vec<Vec<Tensor>>>, Error> {
    let p = pool();
    if jobs.len() <= 1
        || !r.compiles
        || r.base.profile.is_some()
        || p.current_thread_index().is_some()
        || p.current_num_threads() <= 1
    {
        return Ok(None);
    }
    let (mut plans, mut meta, mut seen) = (Vec::new(), Vec::new(), HashMap::new());
    let mut job_ins = Vec::with_capacity(jobs.len());
    for &(plan, inputs) in jobs {
        let key = std::ptr::from_ref(plan) as usize;
        let idx = match seen.get(&key) {
            Some(&i) => i,
            None => {
                let Some((bp, m)) = prepare(r, plan) else {
                    return Ok(None);
                };
                plans.push(bp);
                meta.push(m);
                seen.insert(key, plans.len() - 1);
                plans.len() - 1
            }
        };
        let in_m = &meta[idx].0;
        if inputs.len() != in_m.len() {
            return Err(Error::InputCount);
        }
        let mut slices = Vec::with_capacity(inputs.len());
        for (at, (&(len, dt, bytes), t)) in in_m.iter().zip(inputs).enumerate() {
            if t.dtype() != dt || t.len() != len {
                return Err(Error::InputShape(at));
            }
            let b = t.bytes();
            if b.len() != bytes {
                return Ok(None);
            }
            slices.push(b);
        }
        job_ins.push((idx, slices));
    }
    let ws: Vec<_> = r
        .base
        .held
        .all
        .iter()
        .map(|b| {
            b.backing()
                .mapped()
                .map_or((std::ptr::null(), 0), |s| (s.as_ptr(), s.len()))
        })
        .collect();
    // SAFETY: weights are read-only and banks are exclusive.
    let raw = unsafe { exec_many(&plans, &job_ins, &ws, &mut r.wave_scratch, &r.precision) };
    if let Some(why) = tessera_jit::failure() {
        return Err(Error::Jit(why));
    }
    let mut out = Vec::with_capacity(raw.len());
    for (bytes, &(pi, _)) in raw.into_iter().zip(&job_ins) {
        let ts = bytes
            .into_iter()
            .zip(&meta[pi].1)
            .map(|(b, &(l, dt))| Tensor::from_bytes(vec![l], dt, &b))
            .collect();
        out.push(ts);
    }
    Ok(Some(out))
}
