//! The pick check and the parity check of one case.

use crate::testing::case::{CallSizes, Case, Tol, Want, form};
use tessera_graph::{DType, DimName, Graph, Op, PathSeg};
use tessera_interp::{Store, Tensor, run_kept};
use tessera_lower::form::Load;
use tessera_lower::{Device, Plan, Settings, Source, Weight, lower};
use tessera_run::{Run, open};
use tessera_run_device::testing::lockstep;
use tessera_testkit::graphs::QsaIndex;
use tessera_testkit::{Noise, Placed, fill_port, max_abs_diff, weights_with, x_pair_of};

/// Lowers on the case's mock. Returns the rules that won.
pub fn pick(case: &Case, g: &Graph) -> Result<Vec<&'static str>, String> {
    if case.live && case.backend() != "host" {
        return Err("live needs a host platform".into());
    }
    bars_bite(case, g)?;
    let lowered = lower(g, 0, &case.dims()?, &case.mock()?);
    match (&case.want, lowered) {
        (Want::Fails, Err(_)) => Ok(Vec::new()),
        (Want::Fails, Ok(plan)) => Err(format!("wants a failure, {}", listing(&plan))),
        (_, Err(e)) => Err(format!("lower: {e}")),
        (want, Ok(plan)) => holds(want, &plan),
    }
}

/// The unbarred plan must hold each barred kernel.
fn bars_bite(case: &Case, g: &Graph) -> Result<(), String> {
    if case.bar.is_empty() {
        return Ok(());
    }
    let free = lower(g, 0, &case.dims()?, &case.mock_unbarred()?);
    let free = free.map_err(|e| format!("lower without bars: {e}"))?;
    for kernel in &case.bar {
        if !free.steps.iter().any(|s| s.kernel.name() == kernel) {
            return Err(format!(
                "bar names {kernel}, but the plan without bars lacks it, {}",
                listing(&free)
            ));
        }
    }
    Ok(())
}

/// Checks `want` on `plan`. Returns the rules that won.
fn holds(want: &Want, plan: &Plan) -> Result<Vec<&'static str>, String> {
    let found = |kernel: &str, entry: Option<&str>| match find(plan, kernel, entry) {
        Some(rule) => Ok(vec![rule]),
        None => Err(format!("wants {kernel} {entry:?}, {}", listing(plan))),
    };
    match want {
        Want::Pick { kernel, entry } => found(kernel, Some(entry)),
        Want::Kernel(kernel) => found(kernel, None),
        Want::Decline(prefix) => {
            for step in &plan.steps {
                if step.kernel.name().starts_with(prefix.as_str())
                    || step.kernel.source().entry().starts_with(prefix.as_str())
                {
                    return Err(format!("{prefix}* must be absent, {}", listing(plan)));
                }
            }
            Ok(Vec::new())
        }
        Want::Fails => Err("a failure cannot sit in a list".into()),
        Want::All(all) => {
            let mut won = Vec::new();
            for one in all {
                won.extend(holds(one, plan)?);
            }
            Ok(won)
        }
    }
}

/// Live runs of one case.
#[derive(Default)]
pub struct Parity {
    /// Runs that matched the reference.
    pub ran: usize,
    /// Of those, runs on a GPU.
    pub gpu_ran: usize,
    /// Other chips whose plan lacks the wanted step.
    pub foreign: Vec<String>,
    /// Live device architecture that ran parity.
    pub live_arch: String,
    /// Worst output diff across runs and calls.
    pub diff: Option<f32>,
    /// Tolerance bound paired with the worst diff.
    pub bound: Option<f32>,
}

/// Parity on each matching run.
pub fn parity(case: &Case, g: &Graph, runs: &[Settings]) -> Result<Parity, String> {
    let mut done = Parity::default();
    if !case.want.picks() {
        return match case.tol {
            Some(_) => Err("a case without a pick must not have a tol".into()),
            None => Ok(done),
        };
    }
    let tol = case.tol.ok_or("a pick needs a tol")?;
    let mut feeds: Option<Feeds> = None;
    for settings in runs {
        let live_gpu = case.live && settings.gpu().is_some();
        if settings.backend.name() != case.backend() && !live_gpu {
            continue;
        }
        let dev = case.tune(Device::guess(settings))?;
        let mut plans = Vec::new();
        for call in case.call_sizes()? {
            plans.push(lower(g, 0, &call.sizes, &dev).map_err(|e| format!("lower: {e}"))?);
        }
        if let Some(e) = plans.iter().find_map(|p| holds(&case.want, p).err()) {
            let arch = &dev.platform.arch;
            if case.own_chip(arch) {
                return Err(format!("live {e}"));
            }
            done.foreign.push(arch.clone());
            continue;
        }
        if feeds.is_none() {
            feeds = Some(feed(case, g)?);
        }
        let feeds = feeds.as_ref().expect("feeds set above");
        let first = plans[0].clone();
        let mut runners = vec![open(first.clone(), settings).map_err(|e| format!("open: {e}"))?];
        // The host also runs each tree in lockstep.
        if settings.gpu().is_none() {
            runners.push(lockstep(first, settings).map_err(|e| format!("lockstep: {e}"))?);
        }
        for runner in &mut runners {
            load(runner.as_mut(), feeds)?;
            for (i, (call, plan)) in feeds.calls.iter().zip(&plans).enumerate() {
                if i > 0 {
                    runner.replan(plan).map_err(|e| format!("replan: {e}"))?;
                }
                reverse_pages(runner.as_mut())?;
                let (d, b) =
                    compare(runner.as_mut(), call, tol).map_err(|e| format!("call {i}: {e}"))?;
                if done.diff.is_none_or(|prev| d >= prev) {
                    done.diff = Some(d);
                    done.bound = Some(b);
                }
            }
        }
        done.live_arch.clone_from(&dev.platform.arch);
        done.ran += 1;
        done.gpu_ran += usize::from(settings.gpu().is_some());
    }
    Ok(done)
}

/// Loads each packed weight.
fn load(exe: &mut dyn Run, feeds: &Feeds) -> Result<(), String> {
    for (i, (form, raw)) in feeds.packed.iter().enumerate() {
        let w = Weight::Packed(*form, raw.clone());
        exe.load_weight(i as u32, &w)
            .map_err(|e| format!("load: {e}"))?;
    }
    Ok(())
}

/// Runs one call and checks each output.
fn compare(exe: &mut dyn Run, feeds: &CallFeeds, tol: Tol) -> Result<(f32, f32), String> {
    let views: Vec<_> = feeds.inputs.iter().map(Tensor::view).collect();
    let got = exe.run(&views).map_err(|e| format!("run: {e}"))?;
    if got.len() != feeds.want.len() {
        return Err(format!("{} outputs, want {}", got.len(), feeds.want.len()));
    }
    let mut worst = (0.0f32, tol.abs);
    for (i, (g_out, w_out)) in got.iter().zip(&feeds.want).enumerate() {
        let (diff, bound) = match (g_out.indices(), w_out.indices()) {
            (Ok(a), Ok(b)) if a == b => (0.0, tol.abs),
            (Ok(_), Ok(_)) => (f32::INFINITY, tol.abs),
            _ => {
                let want = floats(w_out)?;
                (max_abs_diff(floats(g_out)?, want), tol.bound(want))
            }
        };
        if diff.is_nan() || diff >= bound {
            return Err(format!("output {i} off by {diff:e}, bound {bound:e}"));
        }
        if diff >= worst.0 {
            worst = (diff, bound);
        }
    }
    Ok(worst)
}

/// Writes each page table in reverse, against identity pages.
pub fn reverse_pages(exe: &mut dyn Run) -> Result<(), String> {
    let plan = exe.plan();
    let tables: Vec<_> = [plan.table, plan.index_table]
        .into_iter()
        .flatten()
        .collect();
    for slot in tables {
        let pages: Vec<u8> = (0..slot.len as u32)
            .rev()
            .flat_map(u32::to_le_bytes)
            .collect();
        exe.held_mut()
            .upload(slot, &pages)
            .map_err(|e| format!("page table: {e}"))?;
    }
    Ok(())
}

/// Opens `plan` with reversed page tables and `w` loaded.
pub fn opened(plan: Plan, settings: &Settings, w: &[Tensor]) -> Box<dyn Run> {
    let mut runner = open(plan, settings).unwrap();
    reverse_pages(runner.as_mut()).unwrap();
    for (i, t) in w.iter().enumerate() {
        runner.load(i as u32, t.view()).unwrap();
    }
    runner
}

/// A QSA graph with `[compress, budget, rotary]` and theta `1e4`.
pub fn qsa_spec(seqs: u64, ctx: u64, rows: Option<u64>, [c, b, r]: [u32; 3]) -> QsaIndex {
    QsaIndex {
        seqs,
        context: ctx,
        max_rows: rows,
        row_scale: 1,
        heads: 4,
        dim: 128,
        compress: c,
        budget: b,
        rotary: r,
        theta: 1e4,
        eps: 1e-6,
        mrope: None,
        block_cache: false,
    }
}

/// The rule of a step with `kernel` and any `entry`.
fn find(plan: &Plan, kernel: &str, entry: Option<&str>) -> Option<&'static str> {
    for step in &plan.steps {
        if step.kernel.name() != kernel {
            continue;
        }
        match (entry, step.kernel.source()) {
            (None, _) => return Some(step.rule),
            (Some(want), Source::Fixed { entry: e, .. }) if e == want => return Some(step.rule),
            _ => {}
        }
    }
    None
}

/// Each step as `kernel entry`, for failure text.
fn listing(plan: &Plan) -> String {
    let mut parts = Vec::new();
    for step in &plan.steps {
        let entry = match step.kernel.source() {
            Source::Fixed { entry, .. } => entry,
            _ => "-",
        };
        parts.push(format!("{} {entry}", step.kernel.name()));
    }
    format!("plan has [{}]", parts.join(", "))
}

/// Packed weights and each call's feeds.
struct Feeds {
    packed: Vec<(&'static dyn Load, Vec<u8>)>,
    calls: Vec<CallFeeds>,
}

/// One call's inputs and the interpreter's outputs.
struct CallFeeds {
    inputs: Vec<Tensor>,
    want: Vec<Tensor>,
}

/// Feeds drawn from a seed of the case name.
fn feed(case: &Case, g: &Graph) -> Result<Feeds, String> {
    let mut noise = Noise(seed(&case.name));
    let pins = case.pins.pins()?;
    // Each weight is packed in its pinned form.
    let mut packed = Vec::new();
    let mut ws = Vec::new();
    let mut names: Vec<String> = g.weights.iter().map(|w| PathSeg::dotted(&w.path)).collect();
    names.extend((0..g.entries[0].inputs.len()).map(|i| format!("input:{i}")));
    for (name, _, _) in &case.spread {
        if !names.contains(name) {
            return Err(format!(
                "spread names {name}: no weight or input has this name"
            ));
        }
    }
    let spread = |w: &tessera_graph::Weight| {
        let name = PathSeg::dotted(&w.path);
        case.spread_of(&name, case.gain.weights)
    };
    for (w, t) in g.weights.iter().zip(weights_with(g, &mut noise, spread)) {
        let form = pins.form(&w.path);
        // Codes that cannot pack floats are drawn as bytes.
        let raw = match form.packs() {
            true => form.pack(floats(&t)?),
            false => form.draw(&t.shape, &mut || noise.word()).ok_or_else(|| {
                format!(
                    "form {} cannot pack floats or draw {:?}",
                    form.name(),
                    t.shape
                )
            })?,
        };
        ws.push(Tensor::f32(t.shape.to_vec(), form.unpack_all(&raw)));
        packed.push((form, raw));
    }
    let wide_g = widened(g);
    let mut store = Store::default();
    let mut calls = Vec::new();
    for CallSizes { sizes, placed } in case.call_sizes()? {
        let (mut inputs, mut wide) = call_inputs(case, g, &sizes, placed.as_ref(), &mut noise)?;
        keep_form(case, g, &mut wide)?;
        keep_form(case, g, &mut inputs)?;
        let want = run_kept(&wide_g, &ws, &mut store, 0, &wide);
        let want = want.map_err(|e| format!("interp: {e}"))?;
        calls.push(CallFeeds { inputs, want });
    }
    Ok(Feeds { packed, calls })
}

/// One call's device inputs and the floats the interpreter reads.
fn call_inputs(
    case: &Case,
    g: &Graph,
    sizes: &[(DimName, u64)],
    placed: Option<&Placed>,
    noise: &mut Noise,
) -> Result<(Vec<Tensor>, Vec<Tensor>), String> {
    // Float inputs take the pinned activation form.
    let act = case.pins.activations.as_deref().map(form).transpose()?;
    let (mut inputs, mut wide) = (Vec::new(), Vec::new());
    for (i, port) in g.entries[0].inputs.iter().enumerate() {
        let t = fill_port(g, port, sizes, placed, noise).ok_or("an unsized input")?;
        let (offset, gain) = case.spread_of(&format!("input:{i}"), case.gain.inputs);
        let t = match t.floats() {
            Ok(vals) => {
                let scaled = vals.iter().map(|v| offset + gain * v).collect();
                Tensor::f32(t.shape.to_vec(), scaled)
            }
            Err(_) => t,
        };
        let t = match (act, t.floats()) {
            (Some(form), Ok(vals)) => Tensor::f32(t.shape.to_vec(), form.roundtrip(vals)),
            _ => t,
        };
        // A bf16 port takes bf16 bytes. The interpreter reads floats.
        if let (DType::Bf16, Ok(vals)) = (port.ty.dtype, t.floats()) {
            let (f, h) = x_pair_of(t.shape.to_vec(), vals.to_vec(), true);
            wide.push(f);
            inputs.push(h);
        } else {
            wide.push(t.clone());
            inputs.push(t);
        }
    }
    Ok((inputs, wide))
}

/// Rounds inputs that kept appends store to the kept form.
fn keep_form(case: &Case, g: &Graph, inputs: &mut [Tensor]) -> Result<(), String> {
    let kept = form(&case.pins.kept)?;
    for node in &g.nodes {
        if !matches!(node.op, Op::Append(_)) {
            continue;
        }
        let Op::Input { entry: 0, port } = g.nodes[node.args[0].0 as usize].op else {
            continue;
        };
        let t = &inputs[port as usize];
        if let Ok(vals) = t.floats() {
            inputs[port as usize] = Tensor::f32(t.shape.to_vec(), kept.roundtrip(vals));
        }
    }
    Ok(())
}

/// `g` with each bf16 port, weight and node as f32.
fn widened(g: &Graph) -> Graph {
    let mut g = g.clone();
    let wide = |dtype: &mut DType| {
        if *dtype == DType::Bf16 {
            *dtype = DType::F32;
        }
    };
    for port in &mut g.entries[0].inputs {
        wide(&mut port.ty.dtype);
    }
    for w in &mut g.weights {
        wide(&mut w.ty.dtype);
    }
    for n in &mut g.nodes {
        wide(&mut n.ty.dtype);
    }
    g
}

fn floats(t: &Tensor) -> Result<&[f32], String> {
    t.floats().map_err(|e| format!("output: {e}"))
}

/// FNV-1a over the case name.
fn seed(name: &str) -> u64 {
    let mut h: u64 = 0xcbf2_9ce4_8422_2325;
    for b in name.bytes() {
        h = (h ^ u64::from(b)).wrapping_mul(0x0100_0000_01b3);
    }
    h
}
