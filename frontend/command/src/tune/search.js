// Search stages for `tesserax tune`: rules, launch, shape, engine and kept-row knobs.
// Every stage tries recipe candidates through one gated trial.

const TUNED = ["shape", "favor", "barred", "compute", "launch", "pins"];
const STAGES = ["rules", "launch", "shape", "engine", "kept", "draft"];
const COMPUTE = ["exact", "bf16"];
// Decode tokens per drafted measure.
const DRAFT_TOKENS = 256;
// Kept row forms for `--kv-dtype`.
const KEPT_FORMS = ["f32", "bf16", "fp8", "int4", "nvfp4"];
const ENGINE = ["batch", "kv", "spec"];
const RANKED = ["ranks", "arx_sum", "grid_sum", "p2p_sum", "shard"];
// Work that `tesserax tune` leaves to other steps.
const BOUNDARY = [
  { field: "weights", reason: "weight forms need other files and a KL gate", next: "dtype sweep with KL" },
  { field: "kept_rows", reason: "capacity, not speed", next: "tesserax size and the KV max rule" },
  { field: "sums", reason: "needs more than one rank", next: "tune on the ranked server" },
  { field: "sampling", reason: "changes answers, not speed", next: "sampling sweep" },
  { field: "draft", reason: "drafter choice is a boot flag", next: "tune once for each drafter" },
  { field: "spec", reason: "draft depth changes acceptance", next: "long A/B runs per depth" },
];

function same(a, b) {
  return JSON.stringify(a) === JSON.stringify(b);
}

function tunedOf(recipe) {
  const out = {};
  for (const f of TUNED) out[f] = recipe && recipe[f] !== undefined ? recipe[f] : null;
  out.shape = (out.shape || []).map((e) => [e[0], e[1]]);
  out.barred = out.barred || [];
  return out;
}

// The drafter shape from `/tune/recipe`, or null without a drafter.
function draftShapeOf(reply) {
  const d = reply && reply.draft;
  if (!d) return null;
  return (d.shape || []).map((e) => [e[0], e[1]]);
}

// The drafter patch that turns `now` into `next`, if any.
function draftPatch(now, next) {
  if (next.draft_shape == null || same(now.draft_shape, next.draft_shape)) return null;
  return { shape: next.draft_shape };
}

function withFields(state, patch) {
  return Object.assign({}, state, patch);
}

// The fields of `next` that differ from `now`.
function changed(now, next) {
  const out = {};
  for (const f of TUNED) {
    if (!same(now[f], next[f])) out[f] = next[f];
  }
  return out;
}

// One stream, up to four, all slots, and one full prefill chunk.
function autoRegimes(config, schema) {
  const { prompt_tokens, tokens } = config;
  const slots = schema.slots || config.streams;
  const out = [{ prompt_tokens, tokens, streams: 1, target: "decode" }];
  for (const streams of [Math.min(4, slots), slots]) {
    if (streams > out[out.length - 1].streams) out.push({ prompt_tokens, tokens, streams, target: "decode" });
  }
  const pf = { prompt_tokens: schema.prefill_rows || prompt_tokens, tokens: 1, streams: 1, target: "prefill" };
  if (config.target === "prefill") out.unshift(pf);
  else out.push(pf);
  return out;
}

function sortedRegimes(config, schema) {
  const list = (config.regimes || []).map((r) => Object.assign({}, r));
  if (config.regimes_auto) list.push(...autoRegimes(config, schema));
  if (list.length === 0) {
    const { prompt_tokens, tokens, streams, target } = config;
    list.push({ prompt_tokens, tokens, streams, target });
  }
  const decode = list.filter((r) => r.target !== "prefill").sort((a, b) => a.streams - b.streams);
  const prefill = list.filter((r) => r.target === "prefill").sort((a, b) => a.prompt_tokens - b.prompt_tokens);
  return { list, decode, prefill, top: schema.prefill_rows || config.prompt_tokens };
}

// Splits rows 1..top so each regime owns one span.
function regimesOf(config, schema) {
  const { list, decode, prefill, top } = sortedRegimes(config, schema);
  let lo = 1;
  for (let i = 0; i < decode.length; i++) {
    const last = i === decode.length - 1 && prefill.length === 0;
    decode[i].rows = [lo, last ? top : decode[i].streams];
    lo = decode[i].streams + 1;
  }
  for (let i = 0; i < prefill.length; i++) {
    const last = i === prefill.length - 1;
    prefill[i].rows = [lo, last ? top : prefill[i].prompt_tokens];
    lo = prefill[i].prompt_tokens + 1;
  }
  const all = decode.concat(prefill);
  for (const r of all) r.label = guardLabel(r);
  return { all, primary: all.indexOf(list[0]) };
}

function spanKey(key, regime, ctx) {
  if (ctx.regimes.length > 1) return `${key},rows=${regime.rows[0]}..${regime.rows[1]}`;
  return spotKey(key, ctx.config);
}

// Natural prompts for drafted decode. Filler text drafts too easily.
const PROMPTS = [
  "Explain how a refrigerator keeps food cold, step by step.",
  "Write a short story about a lighthouse keeper who finds a map.",
  "Compare the causes of the First and Second World Wars.",
  "Describe how to plan a vegetable garden for a small backyard.",
];

// Uses real prompts when a drafter runs a decode regime.
function regimeAsk(regime, ctx, tokensOverride) {
  const reuse = Boolean(ctx.config.args && ctx.config.args.reuse_prefix);
  const own = ctx.config.args && ctx.config.args.prompts;
  const list = Array.isArray(own) && own.length ? own : PROMPTS;
  if (!ctx.drafted || regime.target !== "decode" || regime.streams > 4) {
    return makeWorkloadAsk(regime, reuse, tokensOverride);
  }
  // Enough verify steps for a steady step rate.
  const tokens = Math.max(DRAFT_TOKENS, tokensOverride != null ? tokensOverride : regime.tokens);
  ctx.promptTurn = (ctx.promptTurn || 0) + 1;
  const prompts = [];
  // Same text every leg keeps drafter acceptance comparable.
  for (let i = 0; i < regime.streams; i++) {
    const text = list[i % list.length];
    prompts.push(reuse ? text : `(${ctx.promptTurn}) ${text}`);
  }
  return { prompts, tokens };
}

function measureRegime(regime, ctx) {
  const warm = ctx.drafted && regime.target === "decode" ? regime.tokens : Math.min(2, regime.tokens);
  host("measure", regimeAsk(regime, ctx, warm));
  return parseMetric(host("measure", regimeAsk(regime, ctx)));
}

// Sends the fields that differ from what the server runs.
// A rejected trial stays live, so the next send diffs it away.
function send(ctx, state) {
  const ask = changed(ctx.live, state);
  const draft = draftPatch(ctx.live, state);
  if (Object.keys(ask).length === 0 && !draft) return {};
  const body = Object.assign({ recipe: ask }, ctx.lowerAsk);
  if (draft) body.draft = draft;
  const applied = host("apply", body);
  // A failed reload keeps the last recipe.
  if (applied && applied.error) return applied;
  ctx.live = state;
  return applied || {};
}

function guardRegimes(ctx) {
  const out = [];
  for (let i = 0; i < ctx.regimes.length; i++) {
    if (i !== ctx.at) out.push({ i, w: ctx.regimes[i], ref: ctx.scores[i] });
  }
  const user = ctx.config.guards || [];
  for (let j = 0; j < user.length; j++) out.push({ i: -1, w: user[j], ref: ctx.userGuards[j] });
  return out;
}

// Measures every guard. Fails on the first drop past the bar.
function guardCheck(ctx) {
  const results = [];
  let failed = null;
  for (const g of guardRegimes(ctx)) {
    const m = measureRegime(g.w, ctx);
    const score = scoreOf(m, g.w.target);
    const ref = g.ref;
    const drop = ref > 0 ? (ref - score) / ref : 0;
    const row = { label: guardLabel(g.w), index: g.i, score, ref_score: ref, delta_pct: -drop * 100 };
    results.push(row);
    if (drop > ctx.maxDrop && !failed) failed = row;
  }
  return { ok: !failed, failed, results };
}

function lowerAsk(ctx, cand) {
  const ask = Object.assign({ recipe: changed(ctx.live, cand) }, ctx.lowerAsk);
  const draft = draftPatch(ctx.live, cand);
  if (draft) ask.draft = draft;
  return host("explain", ask);
}

function emit(ctx, kind, payload) {
  if (!ctx || !ctx.config || !ctx.config.ui) return;
  host("event", Object.assign({ kind }, payload || {}));
}

function note(ctx, text) {
  if (!ctx.config.json && !ctx.config.ui) host("note", text);
}

function record(ctx, rec) {
  ctx.trials.push(rec);
  if (!ctx.config.json && !ctx.config.ui && rec.score != null) host("record", rec);
  return rec;
}

// One gated trial: lower, apply, spill, speed, parity, guards, ABBA.
function trial(ctx, label, value, cand, opts) {
  if (ctx.maxTrials != null && ctx.evaluated >= ctx.maxTrials) return null;
  const base = { knob: label, value, stage: opts.stage };
  emit(ctx, "trying", {
    stage: opts.stage,
    regime_index: ctx.at,
    knob: label,
    value,
    evaluated: ctx.evaluated,
    max_trials: ctx.maxTrials,
    skipped: ctx.skipped,
  });
  let explained = null;
  if (!opts.engine) {
    try {
      explained = lowerAsk(ctx, cand);
    } catch (e) {
      ctx.skipped += 1;
      emit(ctx, "trial", { stage: opts.stage, regime_index: ctx.at, knob: label, value, status: "invalid", reason: e.message, evaluated: ctx.evaluated, skipped: ctx.skipped });
      return record(ctx, Object.assign(base, { status: "invalid", error: e.message }));
    }
    if (fallbackInfo(explained).count > ctx.bestFallbacks) {
      ctx.skipped += 1;
      emit(ctx, "trial", { stage: opts.stage, regime_index: ctx.at, knob: label, value, status: "fallback", evaluated: ctx.evaluated, skipped: ctx.skipped });
      return record(ctx, Object.assign(base, { status: "fallback" }));
    }
    const sig = planSignature(explained) + (explained.draft ? planSignature(explained.draft) : "") + JSON.stringify([cand.launch, cand.compute]);
    if (ctx.seen.has(sig)) {
      ctx.skipped += 1;
      emit(ctx, "trial", { stage: opts.stage, regime_index: ctx.at, knob: label, value, status: "noop", evaluated: ctx.evaluated, skipped: ctx.skipped });
      return record(ctx, Object.assign(base, { status: "noop" }));
    }
    ctx.seen.add(sig);
    base.sig = sig;
  }
  ctx.evaluated += 1;
  let applied;
  try {
    applied = send(ctx, cand);
  } catch (e) {
    send(ctx, ctx.best);
    emit(ctx, "trial", { stage: opts.stage, regime_index: ctx.at, knob: label, value, status: "refused", evaluated: ctx.evaluated, skipped: ctx.skipped });
    return record(ctx, Object.assign(base, { status: "refused", error: e.message }));
  }
  if (applied.error) {
    emit(ctx, "trial", { stage: opts.stage, regime_index: ctx.at, knob: label, value, status: "error", evaluated: ctx.evaluated, skipped: ctx.skipped });
    return record(ctx, Object.assign(base, { status: "error", error: applied.error }));
  }
  return gate(ctx, base, cand, explained, opts);
}

function gate(ctx, base, cand, explained, opts) {
  const target = ctx.regimes[ctx.at].target;
  const b1 = measureRegime(ctx.regimes[ctx.at], ctx);
  const ref = ctx.scores[ctx.at];
  const rec = (status, score, refScore, reason) => {
    const out = Object.assign(trialRecord(base.knob, base.value, status, score, refScore, b1), { stage: base.stage });
    emit(ctx, "trial", {
      regime_index: ctx.at,
      knob: base.knob,
      value: base.value,
      status,
      gain_pct: out.gain_pct,
      evaluated: ctx.evaluated,
      skipped: ctx.skipped,
    });
    return record(ctx, out);
  };
  if (hasNewSpills(ctx.baseSpills, b1.spills_by_family)) {
    note(ctx, `rejected ${base.knob}=${base.value}: new register spill`);
    return rec("spill", scoreOf(b1, target), ref, "new register spill");
  }
  let score = scoreOf(b1, target);
  if (!(score > ref * (1 + MIN_GAIN))) {
    return rec("rejected", score, ref);
  }
  if (ctx.parity != null && !idsEqual(ctx.parity, parityIds(ctx.config))) {
    const status = opts.precision ? "quality" : "parity";
    const r = rec(status, score, ref, "output changed");
    if (opts.precision) ctx.pending.push(r);
    note(ctx, `rejected ${base.knob}=${base.value}: greedy token_ids mismatch (${ref.toFixed(1)} -> ${score.toFixed(1)} tok/s ${target}, +${r.gain_pct.toFixed(2)}%)`);
    return r;
  }
  const guards = guardCheck(ctx);
  if (!guards.ok) {
    note(ctx, `rejected ${base.knob}=${base.value}: guard ${guards.failed.label} regressed ${guards.failed.delta_pct.toFixed(2)}%`);
    emit(ctx, "trial", {
      regime_index: ctx.at,
      knob: base.knob,
      value: base.value,
      status: "regression",
      gain_pct: ref > 0 ? ((score - ref) / ref) * 100 : 0,
      evaluated: ctx.evaluated,
      skipped: ctx.skipped,
    });
    return record(ctx, Object.assign(base, { status: "regression", score, ref_tps: ref, guards: guards.results }));
  }
  let refScore = ref;
  let kept = true;
  let last = b1;
  if (ctx.config.abba) {
    const b2 = measureRegime(ctx.regimes[ctx.at], ctx);
    send(ctx, ctx.best);
    const a2 = measureRegime(ctx.regimes[ctx.at], ctx);
    score = (scoreOf(b1, target) + scoreOf(b2, target)) / 2;
    refScore = (ref + scoreOf(a2, target)) / 2;
    kept = score > refScore * (1 + MIN_GAIN);
    if (kept) send(ctx, cand);
    else ctx.scores[ctx.at] = scoreOf(a2, target);
    last = b2;
  }
  if (kept) {
    const gain = refScore > 0 ? ((score - refScore) / refScore) * 100 : 0;
    const r = Object.assign(trialRecord(base.knob, base.value, "accepted", score, refScore, last), { stage: base.stage, gain_pct: gain });
    accept(ctx, cand, explained, last, guards, r, base);
    emit(ctx, "trial", {
      regime_index: ctx.at,
      knob: base.knob,
      value: base.value,
      status: "accepted",
      gain_pct: gain,
      evaluated: ctx.evaluated,
      skipped: ctx.skipped,
      scores: ctx.scores.slice(),
    });
    return record(ctx, r);
  }
  return rec("rejected", score, refScore);
}

function accept(ctx, cand, explained, metrics, guards, r, base) {
  ctx.best = cand;
  ctx.scores[ctx.at] = scoreOf(metrics, ctx.regimes[ctx.at].target);
  for (const g of guards.results) {
    if (g.index >= 0) ctx.scores[g.index] = g.score;
  }
  if (explained) {
    ctx.bestExplain = explained;
    ctx.bestFallbacks = fallbackInfo(explained).count;
  }
  ctx.accepted.push({ knob: base.knob, value: base.value, stage: base.stage, gain_pct: r.gain_pct });
  note(ctx, `accepted ${base.knob}=${base.value}: +${r.gain_pct.toFixed(2)}%`);
  save(ctx);
}

function stageRules(ctx, metrics) {
  for (const c of rejectedRules(ctx.bestExplain)) {
    if (ctx.best.favor === c.rule) continue;
    trial(ctx, "favor", c.rule, withFields(ctx.best, { favor: c.rule }), { stage: "rules" });
  }
  let covered = 0;
  for (const fam of rankSpent(metrics.spent, Infinity)) {
    if (covered >= 90) break;
    covered += fam.pct;
    if (ctx.best.barred.includes(fam.name)) continue;
    const barred = ctx.best.barred.concat([fam.name]);
    trial(ctx, "barred", fam.name, withFields(ctx.best, { barred }), { stage: "rules" });
  }
}

function stageLaunch(ctx) {
  const launch = ctx.best.launch || {};
  for (const key of Object.keys(launch)) {
    if (typeof launch[key] !== "boolean") continue;
    const next = Object.assign({}, ctx.best.launch, { [key]: !ctx.best.launch[key] });
    trial(ctx, `launch.${key}`, next[key], withFields(ctx.best, { launch: next }), { stage: "launch" });
  }
  for (const c of COMPUTE) {
    if (c === ctx.best.compute) continue;
    trial(ctx, "compute", c, withFields(ctx.best, { compute: c }), { stage: "launch", precision: true });
  }
}

// One knob over its candidate values, at the span of the active regime.
function sweepKnob(ctx, knob, regime, opts) {
  const spot = opts.engine ? knob.key : spanKey(knob.key, regime, ctx);
  let won = false;
  for (const val of candidateValues(knob)) {
    if (ctx.maxTrials != null && ctx.evaluated >= ctx.maxTrials) break;
    const shape = withKnob(ctx.best.shape, spot, val);
    const r = trial(ctx, spot, val, withFields(ctx.best, { shape }), opts);
    if (r && r.status === "accepted") {
      won = true;
      knob.current = val;
    }
  }
  return won;
}

// Sweeps chosen knobs, then sweeps again the kernels that moved.
function stageShape(ctx, filters) {
  const regime = ctx.regimes[ctx.at];
  const streams = regime.target === "prefill" ? regime.prompt_tokens : regime.streams;
  const passes = (ctx.config.args && ctx.config.args.passes) || 2;
  let kernels = null;
  for (let pass = 0; pass < passes; pass++) {
    const tried = new Set();
    const moved = new Set();
    for (;;) {
      if (ctx.maxTrials != null && ctx.evaluated >= ctx.maxTrials) return;
      const knob = pickNextKnob(ctx.schema, ctx.bestExplain, ctx.metrics, filters, regime.target, streams, tried);
      if (!knob) break;
      tried.add(knob.key);
      if (kernels && !kernels.has(knob.kernel)) continue;
      if (sweepKnob(ctx, knob, regime, { stage: "shape" })) moved.add(knob.kernel);
    }
    if (moved.size === 0) return;
    kernels = moved;
  }
}

function engineKnobs(ctx, filters) {
  const kinds = ctx.schema.ranked ? ENGINE.concat(RANKED) : ENGINE;
  const set = new Map(ctx.best.shape);
  const out = [];
  for (const k of ctx.schema.knobs || []) {
    if (!kinds.includes(k.kernel)) continue;
    // Step rate cannot score spec depth acceptance changes.
    if (k.kernel === "spec") continue;
    const key = knobKey(k.kernel, k.name);
    if (filters.length > 0 && !filters.some((f) => key === f || k.kernel === f)) continue;
    const current = set.has(key) ? set.get(key) : k.default;
    // Engine ranges reach u64 max: search near the default.
    const most = Math.min(k.most, Math.max(16 * (k.default || 1), k.least + 1));
    out.push({ key, kernel: k.kernel, name: k.name, least: k.least, most, current, entries: [], live: k.live });
  }
  return out;
}

function stageEngine(ctx, filters) {
  for (const knob of engineKnobs(ctx, filters)) {
    sweepKnob(ctx, knob, ctx.regimes[ctx.at], { stage: "engine", engine: true });
  }
}

function stageKept(ctx) {
  const pins = ctx.best.pins;
  if (!pins || !pins.kept) return;
  for (const form of KEPT_FORMS) {
    if (form === pins.kept) continue;
    const next = Object.assign({}, pins, { kept: form });
    trial(ctx, "kv_dtype", form, withFields(ctx.best, { pins: next }), { stage: "kept", precision: true, engine: true });
  }
}

// Drafter kernel knobs, sent as a `draft` patch. Needs a drafter.
function stageDraft(ctx, filters) {
  if (!ctx.drafted || ctx.best.draft_shape == null) return;
  const block = (ctx.schema.draft && ctx.schema.draft.block) || 1;
  const ex = host("explain", Object.assign({ recipe: {}, draft: { shape: ctx.best.draft_shape } }, ctx.lowerAsk));
  for (const knob of activeKnobs(ctx.schema, ex.draft, filters, "decode", block)) {
    for (const val of candidateValues(knob)) {
      if (ctx.maxTrials != null && ctx.evaluated >= ctx.maxTrials) return;
      const draft_shape = withKnob(ctx.best.draft_shape, knob.key, val);
      trial(ctx, `draft.${knob.key}`, val, withFields(ctx.best, { draft_shape }), { stage: "draft" });
    }
  }
}

function save(ctx) {
  const lower = changed(ctx.start, ctx.best);
  const serve = {};
  if (lower.pins) {
    serve.kv_dtype = lower.pins.kept;
    delete lower.pins;
  }
  const ask = { lower, serve };
  const draft = draftPatch(ctx.start, ctx.best);
  if (draft) ask.draft = { lower: draft };
  ctx.saved = host("save", ask);
  return ctx.saved;
}

function newContext(config, schema, current, baseExplain) {
  const start = tunedOf(current && current.recipe);
  start.draft_shape = draftShapeOf(current);
  const { all, primary } = regimesOf(config, schema);
  return {
    config,
    schema,
    regimes: all,
    at: primary,
    start,
    best: start,
    live: start,
    lowerAsk: lowerRows(config, all),
    bestExplain: baseExplain,
    bestFallbacks: fallbackInfo(baseExplain).count,
    seen: new Set([planSignature(baseExplain) + JSON.stringify([start.launch, start.compute])]),
    trials: [],
    accepted: [],
    pending: [],
    evaluated: 0,
    skipped: 0,
    maxTrials: config.max_trials,
    maxDrop: config.args && typeof config.args.guard_max_drop === "number" ? config.args.guard_max_drop : DEFAULT_GUARD_MAX_DROP,
  };
}

function lowerRows(config, regimes) {
  const rows = new Set(explainRows(config));
  let prefill = explainPrefillRows(config);
  for (const r of regimes) {
    if (r.target === "prefill") prefill = Math.max(prefill, r.prompt_tokens);
    else rows.add(r.streams);
  }
  return { rows: Array.from(rows).sort((a, b) => a - b), prefill_rows: prefill };
}

// Whether a drafter ran: any speculation counter moved.
function drafted(metrics) {
  const spec = metrics.spec_metrics;
  if (!spec || typeof spec !== "object") return false;
  return Object.values(spec).some((v) => typeof v === "number" && v > 0);
}

function baselineScores(ctx) {
  const out = [];
  for (const r of ctx.regimes) out.push(measureRegime(r, ctx));
  return out;
}

function runStage(ctx, stage, index, total, regimeIndex, fn) {
  const beforeAcc = ctx.accepted.length;
  const beforeEval = ctx.evaluated;
  const beforeSkip = ctx.skipped;
  const reg = ctx.regimes[regimeIndex];
  emit(ctx, "stage_start", {
    stage,
    index,
    total,
    regime_index: regimeIndex,
    regime_label: reg ? reg.label : "",
  });
  fn();
  emit(ctx, "stage_done", {
    stage,
    index,
    total,
    regime_index: regimeIndex,
    kept: ctx.accepted.length - beforeAcc,
    evaluated: ctx.evaluated - beforeEval,
    skipped: ctx.skipped - beforeSkip,
  });
}

function runStages(ctx, stages, filters) {
  const order = [ctx.at].concat(ctx.regimes.map((_, i) => i).filter((i) => i !== ctx.at));
  const total = stages.length;
  let index = 0;
  for (const s of stages) {
    if (s === "rules") {
      runStage(ctx, "rules", index, total, ctx.at, () => stageRules(ctx, ctx.metrics));
    } else if (s === "launch") {
      runStage(ctx, "launch", index, total, ctx.at, () => stageLaunch(ctx));
    } else if (s === "shape") {
      runStage(ctx, "shape", index, total, ctx.at, () => {
        for (const at of order) {
          ctx.at = at;
          ctx.metrics = ctx.before[at];
          emit(ctx, "regime", { regime_index: at, regime_label: ctx.regimes[at].label });
          stageShape(ctx, filters);
        }
        ctx.at = order[0];
        ctx.metrics = ctx.before[ctx.at];
      });
    } else if (s === "engine") {
      runStage(ctx, "engine", index, total, ctx.at, () => stageEngine(ctx, filters));
    } else if (s === "kept") {
      runStage(ctx, "kept", index, total, ctx.at, () => stageKept(ctx));
    } else if (s === "draft") {
      runStage(ctx, "draft", index, total, ctx.at, () => stageDraft(ctx, filters));
    }
    index += 1;
  }
}

function regimeUnit(r, metrics) {
  return r.target !== "prefill" && metrics && metrics.step_rate != null ? "step/s" : "tok/s";
}

function scorecard(ctx, before, after) {
  return ctx.regimes.map((r, i) => {
    const useStep = regimeUnit(r, before[i]) === "step/s" && regimeUnit(r, after[i]) === "step/s";
    const a = r.target === "prefill" ? before[i].prefill_tps : (useStep ? before[i].step_rate : before[i].decode_tps);
    const b = r.target === "prefill" ? after[i].prefill_tps : (useStep ? after[i].step_rate : after[i].decode_tps);
    return {
      regime: r.label,
      rows: r.rows,
      unit: useStep ? "step/s" : "tok/s",
      before: a,
      after: b,
      gain_pct: a > 0 ? ((b - a) / a) * 100 : 0,
      spills_before: before[i].spill_kernels,
      spills_after: after[i].spill_kernels,
    };
  });
}

function sayCard(ctx, card) {
  if (ctx.config.json) return;
  if (ctx.config.ui) {
    if (!ctx.config.tern && ctx.saved && !ctx.saved.path && ctx.accepted.length > 0 && ctx.saved.text) {
      host("say", `\n${ctx.saved.text}`);
    }
    return;
  }
  host("say", "\nScorecard:\n");
  for (const c of card) {
    const sign = c.gain_pct >= 0 ? "+" : "";
    host("say", `  ${c.regime} rows ${c.rows[0]}..${c.rows[1]}: ${c.before.toFixed(1)} -> ${c.after.toFixed(1)} ${c.unit} (${sign}${c.gain_pct.toFixed(2)}%) spills ${c.spills_after}\n`);
  }
  host("say", `${ctx.accepted.length} accepted of ${ctx.evaluated} measured\n`);
  for (const p of ctx.pending) {
    host("say", `  needs a quality gate: ${p.knob}=${p.value} (+${p.gain_pct.toFixed(2)}%)\n`);
  }
  host("say", "Left to other steps:\n");
  for (const b of BOUNDARY) host("say", `  ${b.field}: ${b.reason}. Next: ${b.next}\n`);
  if (ctx.saved && ctx.saved.text) host("say", `\n${ctx.saved.text}`);
  if (ctx.saved && ctx.saved.path) host("note", `saved recipe to ${ctx.saved.path}`);
}

export function run(config) {
  const schema = host("schema", null);
  const current = host("recipe", null);
  const filters = config.knobs || [];
  const { all } = regimesOf(config, schema);
  const baseExplain = host("explain", Object.assign({ recipe: {} }, lowerRows(config, all)));
  const ctx = newContext(config, schema, current, baseExplain);
  const stages = config.stages && config.stages.length > 0 ? config.stages : STAGES.filter((s) => s !== "draft");
  emit(ctx, "init", {
    model: schema.model,
    device: schema.device,
    ranked: Boolean(schema.ranked),
    regimes: ctx.regimes.map((r) => ({
      label: r.label,
      target: r.target,
      streams: r.streams,
      prompt_tokens: r.prompt_tokens,
      rows: r.rows,
    })),
    stages,
    max_trials: config.max_trials,
    output: config.output_path || null,
  });
  emit(ctx, "phase", { name: "baseline", detail: "Measuring starting speeds" });
  let before = baselineScores(ctx);
  ctx.drafted = before.some((m) => drafted(m));
  // A drafter needs real prompts, so measure the baseline again.
  if (ctx.drafted) before = baselineScores(ctx);
  if (ctx.drafted) note(ctx, "drafter active: decode varies about 6% between boots, so small decode gains are not proven");
  const metrics = before[ctx.at];
  ctx.before = before;
  ctx.metrics = metrics;
  ctx.scores = before.map((m, i) => scoreOf(m, ctx.regimes[i].target));
  const target = ctx.regimes[ctx.at].target;
  const knobs = activeKnobs(schema, baseExplain, filters, target, config.streams);
  const ranked = rankSpent(metrics.spent, 40);
  knobs.sort((a, b) => knobPriority(b, ranked) - knobPriority(a, ranked));
  const probes = config.probe_rules && config.profile_only ? probeRejectedRules(baseExplain, metrics, ctx.start.shape, config, target) : [];
  const guardBase = measureGuards(config.guards, config);
  ctx.userGuards = guardBase.map((g) => g.score);
  // Guards share the trial prompts under a drafter.
  if (ctx.drafted) ctx.userGuards = (config.guards || []).map((g) => scoreOf(measureRegime(g, ctx), g.target));
  emit(ctx, "baseline", {
    drafted: ctx.drafted,
    regimes: ctx.regimes.map((r, i) => ({
      unit: regimeUnit(r, before[i]),
      score: scoreOf(before[i], r.target),
      spills: before[i].spill_kernels,
    })),
  });
  if (!config.ui) emitProfile(schema, metrics, baseExplain, knobs, guardBase, probes, config);
  if (config.profile_only) return profileResult(schema, metrics, baseExplain, knobs, guardBase, probes, target);

  ctx.baseSpills = metrics.spills_by_family;
  emit(ctx, "phase", { name: "parity", detail: "Locking exact output baseline" });
  ctx.parity = parityIds(config);
  if (ctx.parity != null && !idsEqual(ctx.parity, parityIds(config))) {
    ctx.parity = null;
    note(ctx, "baseline greedy token_ids are non-deterministic; skipping parity guard");
  }
  emit(ctx, "parity", { enabled: ctx.parity != null });
  runStages(ctx, stages, filters);
  // Rejected trials stay live until the next apply: restore the best.
  emit(ctx, "phase", { name: "final", detail: "Verifying final speedup" });
  send(ctx, ctx.best);
  const after = baselineScores(ctx);
  const card = scorecard(ctx, before, after);
  save(ctx);
  emit(ctx, "done", {
    scorecard: card,
    evaluated: ctx.evaluated,
    skipped: ctx.skipped,
    saved: ctx.saved ? ctx.saved.path : null,
    saved_text: ctx.saved && !ctx.saved.path && ctx.accepted.length > 0 ? ctx.saved.text || null : null,
  });
  sayCard(ctx, card);
  const p = card[ctx.at];
  return {
    mode: "tune",
    target,
    model: schema.model,
    device: schema.device,
    stages,
    baseline: { decode_tps: before[ctx.at].decode_tps, prefill_tps: before[ctx.at].prefill_tps, ttft_ms: before[ctx.at].ttft_ms },
    best: { decode_tps: after[ctx.at].decode_tps, prefill_tps: after[ctx.at].prefill_tps, ttft_ms: after[ctx.at].ttft_ms, gain_pct: p.gain_pct },
    scorecard: card,
    recipe: changed(ctx.start, ctx.best),
    shape: ctx.best.shape,
    accepted: ctx.accepted,
    pending: ctx.pending,
    boundary: BOUNDARY,
    trials: ctx.trials,
    saved: ctx.saved ? ctx.saved.path : null,
    toml: ctx.saved ? ctx.saved.text : null,
    top_kernels: rankSpent(after[ctx.at].spent, 20),
    spills: after[ctx.at].spills_list,
    fallbacks: fallbackInfo(ctx.bestExplain).count > 0,
  };
}
