// Search stages for `tesserax tune`: rules, launch, shape, engine and kept-row knobs.
// Every stage tries recipe candidates through one gated trial.

const TUNED = ["shape", "favor", "barred", "compute", "launch", "pins"];
const STAGES = ["rules", "launch", "shape", "engine", "kept", "draft"];
const COMPUTE = ["exact", "bf16"];
// Decode tokens per drafted measure.
const DRAFT_TOKENS = 256;
// Kept row forms for `--kv-dtype`.
const KEPT_FORMS = ["f32", "bf16", "fp8", "int4", "nvfp4"];
const ENGINE = ["batch", "kv", "spec", "cuda_l2_persist"];
const RANKED = ["ranks", "arx_sum", "grid_sum", "p2p_sum", "shard"];
const BUNDLE_MAX_ROUNDS = 6;
const BUNDLE_KERNEL_GAIN = 0.02;
const DEFAULT_MIN_KERNEL_PCT = 1.0;
const DEFAULT_EARLY_STOP = 8;
const REF_HISTORY_MAX = 5;
const SKIP_NOTE_EVERY = 10;
const ENGINE_BYTES_GRID = [0, 8192, 12288, 16384, 32768, 65536, 98304, 131072, 196608, 262144, 524288, 1048576];
const ENGINE_MIB_GRID = [0, 128, 256, 512, 1024, 2048, 4096];
const ENGINE_L2_MIB_GRID = [0, 4, 8, 12, 16, 24, 32, 48, 64];
const ENGINE_ROWS_GRID = [0, 64, 128, 256, 512, 1024, 1536, 2048, 4096, 8192, 16384];
const ENGINE_SMALL_ROWS_GRID = [0, 4, 8, 16, 32, 64, 128, 256];
const ENGINE_GRID_GRID = [1, 2, 4, 8, 12, 16, 24, 32, 48, 64, 128, 256];
const ENGINE_THREADS_GRID = [32, 64, 128, 192, 256, 384, 512, 768, 1024];
const ENGINE_WIDTH_GRID = [256, 512, 1024, 1536, 2048, 3072, 4096, 6144, 8192];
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

function measureRegimeTokens(regime, ctx, tokensOverride) {
  const tok = tokensOverride != null ? tokensOverride : regime.tokens;
  const warm = ctx.drafted && regime.target === "decode" ? tok : Math.min(2, tok);
  host("measure", regimeAsk(regime, ctx, warm));
  return parseMetric(host("measure", regimeAsk(regime, ctx, tok)));
}

function measureRegime(regime, ctx) {
  return measureRegimeTokens(regime, ctx, null);
}

function budgetLeft(ctx) {
  let cap = ctx.maxTrials;
  if (ctx.budgetCap != null) cap = cap == null ? ctx.budgetCap : Math.min(cap, ctx.budgetCap);
  return cap == null ? Infinity : Math.max(0, cap - ctx.evaluated);
}

function minGainFor(ctx, idx) {
  const noise = (ctx.noise && ctx.noise[idx]) || 0;
  return Math.max(MIN_GAIN, Math.min(0.05, noise * 1.5));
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

function sendChecked(ctx, state, label) {
  const applied = send(ctx, state);
  if (applied && applied.error) {
    throw new Error(`${label} failed: ${applied.error}`);
  }
  return applied;
}

function guardRegimes(ctx) {
  const out = [];
  for (let i = 0; i < ctx.regimes.length; i++) {
    if (i !== ctx.at) {
      out.push({
        i,
        w: ctx.regimes[i],
        ref: ctx.scores[i],
        spills: (ctx.spillsByRegime && ctx.spillsByRegime[i]) || {},
      });
    }
  }
  const user = ctx.config.guards || [];
  for (let j = 0; j < user.length; j++) {
    out.push({
      i: -1,
      w: user[j],
      ref: ctx.userGuards[j],
      spills: (ctx.userGuardSpills && ctx.userGuardSpills[j]) || {},
    });
  }
  return out;
}

// Measures every guard. Fails on the first spill or drop past the bar.
function guardCheck(ctx) {
  const results = [];
  let failed = null;
  let spillFailed = null;
  for (const g of guardRegimes(ctx)) {
    let m = measureRegime(g.w, ctx);
    let score = scoreOf(m, g.w.target);
    if (hasNewSpills(g.spills, m.spills_by_family)) {
      const ref = g.ref;
      const drop = ref > 0 ? (ref - score) / ref : 0;
      const row = { label: guardLabel(g.w), index: g.i, score, ref_score: ref, delta_pct: -drop * 100, spill: true, metrics: m };
      results.push(row);
      if (!spillFailed) spillFailed = row;
      continue;
    }
    const ref = g.ref;
    let drop = ref > 0 ? (ref - score) / ref : 0;
    const gNoise = g.i >= 0 ? ((ctx.noise && ctx.noise[g.i]) || 0) : 0;
    if (drop > ctx.maxDrop && gNoise > 0 && drop <= ctx.maxDrop + gNoise * 2) {
      const m2 = measureRegime(g.w, ctx);
      if (hasNewSpills(g.spills, m2.spills_by_family)) {
        const row = { label: guardLabel(g.w), index: g.i, score: scoreOf(m2, g.w.target), ref_score: ref, delta_pct: -drop * 100, spill: true, metrics: m2 };
        results.push(row);
        if (!spillFailed) spillFailed = row;
        continue;
      }
      score = (score + scoreOf(m2, g.w.target)) / 2;
      drop = ref > 0 ? (ref - score) / ref : 0;
      m = m2;
    }
    const row = { label: guardLabel(g.w), index: g.i, score, ref_score: ref, delta_pct: -drop * 100, metrics: m };
    results.push(row);
    if (drop > ctx.maxDrop && !failed) failed = row;
  }
  return { ok: !failed && !spillFailed, failed, spillFailed, results };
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
  if (!ctx.config.json && !ctx.config.ui) {
    if (rec.score != null) {
      host("record", rec);
    } else if (
      (rec.status === "noop" || rec.status === "fallback" || rec.status === "invalid") &&
      ctx.skipped - ctx.skipNoteAt >= SKIP_NOTE_EVERY
    ) {
      ctx.skipNoteAt = ctx.skipped;
      host(
        "note",
        `skipped ${ctx.skipped} candidates (latest: ${rec.status} ${rec.knob}=${rec.value}; measured ${ctx.evaluated}, accepted ${ctx.accepted.length})`,
      );
    }
  }
  return rec;
}

function fastScreenTokens(ctx, regime, opts) {
  const fastOn =
    regime.target === "decode" &&
    !ctx.drafted &&
    regime.tokens >= 48 &&
    !(ctx.config.args && ctx.config.args.fast_screen === false) &&
    !opts.noFastScreen;
  if (!fastOn) return null;
  const screenTokens = Math.max(16, Math.floor(regime.tokens / 2));
  return screenTokens < regime.tokens ? screenTokens : null;
}

function ensureFastRef(ctx, regime, screenTokens) {
  if (!screenTokens) return null;
  const cur = ctx.fastRef[ctx.at];
  if (cur && cur.ver === ctx.bestVer && cur.tokens === screenTokens) return cur.score;
  // One short-token baseline per incumbent/regime; intentionally outside ctx.evaluated.
  sendChecked(ctx, ctx.best, "restore best for fast screen baseline");
  const m = measureRegimeTokens(regime, ctx, screenTokens);
  const sc = scoreOf(m, regime.target);
  ctx.fastRef[ctx.at] = { ver: ctx.bestVer, tokens: screenTokens, score: sc };
  return sc;
}

// One gated trial: lower, apply, spill, speed, parity, guards, ABBA.
function trial(ctx, label, value, cand, opts) {
  if (budgetLeft(ctx) <= 0) return null;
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
    const sig = explainSig(explained, cand);
    if (ctx.seen.has(sig)) {
      ctx.skipped += 1;
      emit(ctx, "trial", { stage: opts.stage, regime_index: ctx.at, knob: label, value, status: "noop", evaluated: ctx.evaluated, skipped: ctx.skipped });
      return record(ctx, Object.assign(base, { status: "noop" }));
    }
    ctx.seen.add(sig);
    base.sig = sig;
  }
  const regime = ctx.regimes[ctx.at];
  const screenTokens = fastScreenTokens(ctx, regime, opts);
  const fastRef = ensureFastRef(ctx, regime, screenTokens);
  ctx.evaluated += 1;
  let applied;
  try {
    applied = send(ctx, cand);
  } catch (e) {
    if (isFatalReloadError(e)) throw e;
    sendChecked(ctx, ctx.best, "restore best after refused apply");
    note(ctx, `refused ${label}=${value}: ${e.message}`);
    emit(ctx, "trial", { stage: opts.stage, regime_index: ctx.at, knob: label, value, status: "refused", evaluated: ctx.evaluated, skipped: ctx.skipped });
    return record(ctx, Object.assign(base, { status: "refused", error: e.message }));
  }
  if (applied.error) {
    note(ctx, `error ${label}=${value}: ${applied.error}`);
    emit(ctx, "trial", { stage: opts.stage, regime_index: ctx.at, knob: label, value, status: "error", evaluated: ctx.evaluated, skipped: ctx.skipped });
    return record(ctx, Object.assign(base, { status: "error", error: applied.error }));
  }
  try {
    return gate(ctx, base, cand, explained, opts, screenTokens, fastRef);
  } catch (e) {
    sendChecked(ctx, ctx.best, "restore best after measurement error");
    throw e;
  }
}

function gate(ctx, base, cand, explained, opts, screenTokens, fastRef) {
  const regime = ctx.regimes[ctx.at];
  const target = regime.target;
  const ref = ctx.scores[ctx.at];
  const minGain = minGainFor(ctx, ctx.at);
  const baseSpills = (ctx.spillsByRegime && ctx.spillsByRegime[ctx.at]) || ctx.baseSpills;
  if (screenTokens && fastRef != null && fastRef > 0) {
    const fast = measureRegimeTokens(regime, ctx, screenTokens);
    const fastScore = scoreOf(fast, target);
    const screenRec = (status, reason) => {
      const out = Object.assign(trialRecord(base.knob, base.value, status, fastScore, fastRef, fast), {
        stage: base.stage,
        fast_screen: true,
      });
      emit(ctx, "trial", {
        regime_index: ctx.at,
        knob: base.knob,
        value: base.value,
        status,
        gain_pct: out.gain_pct,
        evaluated: ctx.evaluated,
        skipped: ctx.skipped,
      });
      if (reason) note(ctx, `rejected ${base.knob}=${base.value}: ${reason}`);
      return record(ctx, out);
    };
    if (hasNewSpills(baseSpills, fast.spills_by_family)) {
      return screenRec("spill", "new register spill");
    }
    const margin = Math.max(0.03, ((ctx.noise && ctx.noise[ctx.at]) || 0) * 2);
    if (fastScore < fastRef * (1 - margin)) {
      return screenRec("rejected");
    }
  }
  const b1 = measureRegime(regime, ctx);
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
  if (hasNewSpills(baseSpills, b1.spills_by_family)) {
    note(ctx, `rejected ${base.knob}=${base.value}: new register spill`);
    return rec("spill", scoreOf(b1, target), ref, "new register spill");
  }
  let score = scoreOf(b1, target);
  if (!(score > ref * (1 + minGain))) {
    return rec("rejected", score, ref);
  }
  if (opts.precision && ctx.parity == null) {
    const r = rec("quality", score, ref, "parity unavailable for precision knob");
    ctx.pending.push(r);
    note(ctx, `deferred ${base.knob}=${base.value}: parity disabled; needs quality gate (+${r.gain_pct.toFixed(2)}%)`);
    return r;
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
    if (guards.spillFailed) {
      note(ctx, `rejected ${base.knob}=${base.value}: guard ${guards.spillFailed.label} new register spill`);
      return rec("spill", score, ref, "guard register spill");
    }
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
  let acceptedScores = [score];
  if (ctx.config.abba) {
    const b2 = measureRegime(regime, ctx);
    if (hasNewSpills(baseSpills, b2.spills_by_family)) {
      note(ctx, `rejected ${base.knob}=${base.value}: new register spill on ABBA recheck`);
      return rec("spill", scoreOf(b2, target), ref, "new register spill");
    }
    sendChecked(ctx, ctx.best, "restore best for ABBA A2");
    const a2 = measureRegime(regime, ctx);
    const s1 = scoreOf(b1, target);
    const s2 = scoreOf(b2, target);
    score = (s1 + s2) / 2;
    const a2Score = scoreOf(a2, target);
    refScore = (ref + a2Score) / 2;
    kept = score > refScore * (1 + minGain);
    if (kept) {
      sendChecked(ctx, cand, "reapply accepted candidate after ABBA");
      acceptedScores = [s1, s2];
    } else {
      const hist = ctx.refHistory[ctx.at] || [ref];
      hist.push(a2Score);
      while (hist.length > REF_HISTORY_MAX) hist.shift();
      ctx.refHistory[ctx.at] = hist;
      ctx.scores[ctx.at] = median(hist);
    }
    last = b2;
  }
  if (kept) {
    const gain = refScore > 0 ? ((score - refScore) / refScore) * 100 : 0;
    const r = Object.assign(trialRecord(base.knob, base.value, "accepted", score, refScore, last), { stage: base.stage, gain_pct: gain });
    accept(ctx, cand, explained, last, guards, r, base, score, acceptedScores);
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

function accept(ctx, cand, explained, metrics, guards, r, base, nextScore, scoreSamples) {
  ctx.best = cand;
  ctx.bestVer += 1;
  ctx.metrics = metrics;
  ctx.regimeMetrics[ctx.at] = metrics;
  ctx.regimeMetricsVer[ctx.at] = ctx.bestVer;
  const sc = typeof nextScore === "number" ? nextScore : scoreOf(metrics, ctx.regimes[ctx.at].target);
  ctx.scores[ctx.at] = sc;
  ctx.refHistory[ctx.at] = Array.isArray(scoreSamples) && scoreSamples.length > 0 ? scoreSamples.slice(-REF_HISTORY_MAX) : [sc];
  for (const g of guards.results) {
    if (g.index >= 0) {
      ctx.scores[g.index] = g.score;
      ctx.refHistory[g.index] = [g.score];
      if (g.metrics) {
        ctx.regimeMetrics[g.index] = g.metrics;
        ctx.regimeMetricsVer[g.index] = ctx.bestVer;
      }
    }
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

function lossyAllowed(knob, filters, config) {
  const raw = config && config.args ? config.args.allow_lossy : false;
  if (raw === true || raw === "true" || raw === "1") return true;
  return (filters || []).some((f) => f === knob.key || f === `draft.${knob.key}`);
}

function checkLossy(ctx, knob, filters, label) {
  if (!isLossyKnob(knob)) return "ok";
  if (lossyAllowed(knob, filters, ctx.config)) return "precision";
  const key = label || knob.key;
  if (!ctx.quarantined.includes(key)) {
    ctx.quarantined.push(key);
    note(ctx, `quarantined lossy knob ${key} (pass --arg allow_lossy=true or --knobs ${key} to test)`);
  }
  return "skip";
}

function hotspotCap(ctx, knob) {
  const spent = spentByFamily(ctx.metrics && ctx.metrics.spent);
  const fams = matchedFamilies(knob, spent.byFamily);
  const pct = familyMs(fams, spent.byFamily).pct;
  if (pct === 0 || pct >= 15) return MAX_CANDIDATES;
  if (pct >= 5) return 8;
  return 5;
}

// One knob over its candidate values, at the span of the active regime.
function sweepKnob(ctx, knob, regime, opts) {
  const spot = opts.engine ? knob.key : spanKey(knob.key, regime, ctx);
  const cfgStop =
    ctx.config.args && typeof ctx.config.args.early_stop === "number"
      ? Math.max(1, Math.floor(ctx.config.args.early_stop))
      : DEFAULT_EARLY_STOP;
  const cap = opts.stage === "shape" ? hotspotCap(ctx, knob) : MAX_CANDIDATES;
  const stopAfter = opts.stage === "shape" ? Math.min(cap, cfgStop) : MAX_CANDIDATES;
  let won = false;
  let misses = 0;
  for (const val of candidateValues(knob, cap)) {
    if (budgetLeft(ctx) <= 0) break;
    if (opts.stage === "shape" && misses >= stopAfter) break;
    const shape = withKnob(ctx.best.shape, spot, val);
    const r = trial(ctx, spot, val, withFields(ctx.best, { shape }), opts);
    if (!r) break;
    if (r.status === "noop" || r.status === "fallback" || r.status === "invalid") continue;
    if (r.status === "accepted") {
      won = true;
      knob.current = val;
      misses = 0;
    } else {
      misses += 1;
    }
  }
  return won;
}

function explainSig(explained, cand) {
  return (
    planSignature(explained) +
    (explained && explained.draft ? planSignature(explained.draft) : "") +
    JSON.stringify([cand.launch, cand.compute])
  );
}

// Prefilters candidate values for one knob via zero-GPU `/tune/explain`.
function prefilterCandidates(ctx, knob, spot, baseSig) {
  const localSeen = new Set([baseSig]);
  const valid = [];
  for (const val of candidateValues(knob)) {
    const cand = withFields(ctx.best, { shape: withKnob(ctx.best.shape, spot, val) });
    let ex;
    try {
      ex = lowerAsk(ctx, cand);
    } catch (e) {
      ctx.skipped += 1;
      emit(ctx, "trial", { stage: "shape", regime_index: ctx.at, knob: spot, value: val, status: "invalid", reason: e.message, evaluated: ctx.evaluated, skipped: ctx.skipped });
      record(ctx, { knob: spot, value: val, stage: "shape", status: "invalid", error: e.message });
      continue;
    }
    if (fallbackInfo(ex).count > ctx.bestFallbacks) {
      ctx.skipped += 1;
      emit(ctx, "trial", { stage: "shape", regime_index: ctx.at, knob: spot, value: val, status: "fallback", evaluated: ctx.evaluated, skipped: ctx.skipped });
      record(ctx, { knob: spot, value: val, stage: "shape", status: "fallback" });
      continue;
    }
    const sig = explainSig(ex, cand);
    if (ctx.seen.has(sig) || localSeen.has(sig)) {
      ctx.skipped += 1;
      emit(ctx, "trial", { stage: "shape", regime_index: ctx.at, knob: spot, value: val, status: "noop", evaluated: ctx.evaluated, skipped: ctx.skipped });
      record(ctx, { knob: spot, value: val, stage: "shape", status: "noop" });
      continue;
    }
    localSeen.add(sig);
    valid.push(val);
  }
  return valid;
}

// Sweeps independent hot kernel families in parallel using on-GPU `spent`.
function parallelSweepShape(ctx, regime, streams, filters, kernels, tried, bundled, moved) {
  if (ctx.config.args && ctx.config.args.parallel_sweep === false) return false;
  if (budgetLeft(ctx) < 4) return false;
  const minPct =
    ctx.config.args && typeof ctx.config.args.min_kernel_pct === "number"
      ? ctx.config.args.min_kernel_pct
      : DEFAULT_MIN_KERNEL_PCT;
  if (ctx.regimeMetricsVer[ctx.at] !== ctx.bestVer) {
    sendChecked(ctx, ctx.best, "restore best before parallel sweep baseline");
    const fresh = measureRegime(regime, ctx);
    ctx.metrics = fresh;
    ctx.regimeMetrics[ctx.at] = fresh;
    ctx.regimeMetricsVer[ctx.at] = ctx.bestVer;
  }
  const spent = spentByFamily(ctx.metrics && ctx.metrics.spent);
  if (spent.totalMs <= 0) return false;
  const active = activeKnobs(ctx.schema, ctx.bestExplain, filters, regime.target, streams).filter(
    (k) => !tried.has(k.key) && !bundled.has(k.key) && !isLossyKnob(k) && (!kernels || kernels.has(k.kernel)),
  );
  const candidates = [];
  for (const knob of active) {
    const fams = matchedFamilies(knob, spent.byFamily);
    if (fams.length === 0) continue;
    const stats = familyMs(fams, spent.byFamily);
    if (stats.ms <= 0 || stats.pct < minPct) continue;
    candidates.push({ knob, fams, baseMs: stats.ms, pct: stats.pct, spot: spanKey(knob.key, regime, ctx) });
  }
  candidates.sort((a, b) => b.baseMs - a.baseMs);
  const usedFams = new Set();
  const usedKernels = new Set();
  const picked = [];
  for (const c of candidates) {
    if (usedKernels.has(c.knob.kernel)) continue;
    if (c.fams.some((f) => usedFams.has(f))) continue;
    usedKernels.add(c.knob.kernel);
    for (const f of c.fams) usedFams.add(f);
    picked.push(c);
  }
  if (picked.length < 2) return false;
  const baseSig = explainSig(ctx.bestExplain, ctx.best);
  const groups = [];
  for (const g of picked) {
    g.allValidVals = prefilterCandidates(ctx, g.knob, g.spot, baseSig);
    g.bestVal = null;
    g.bestMs = g.baseMs;
    g.estSavedMs = 0;
    g.measured = 0;
    if (g.allValidVals.length > 0) groups.push(g);
    else tried.add(g.knob.key);
  }
  if (groups.length < 2) return false;
  const reserve = 1 + groups.length;
  if (budgetLeft(ctx) < 1 + reserve) return false;
  const maxVals = groups.reduce((acc, g) => Math.max(acc, g.allValidVals.length), 0);
  const rounds = Math.min(BUNDLE_MAX_ROUNDS, maxVals, budgetLeft(ctx) - reserve);
  for (const g of groups) {
    g.validVals = capCandidates(g.allValidVals, g.knob.current, rounds);
  }
  const baseSpills = (ctx.spillsByRegime && ctx.spillsByRegime[ctx.at]) || ctx.baseSpills;
  for (let r = 0; r < rounds; r++) {
    if (budgetLeft(ctx) <= reserve) break;
    let shape = ctx.best.shape;
    const pairs = [];
    for (const g of groups) {
      if (r < g.validVals.length) {
        shape = withKnob(shape, g.spot, g.validVals[r]);
        pairs.push({ g, val: g.validVals[r] });
      }
    }
    if (pairs.length === 0) break;
    const label = `bundle:${pairs.map((p) => `${p.g.spot}=${p.val}`).join("+")}`;
    const cand = withFields(ctx.best, { shape });
    let ex;
    try {
      ex = lowerAsk(ctx, cand);
    } catch (e) {
      ctx.skipped += 1;
      emit(ctx, "trial", { stage: "shape", regime_index: ctx.at, knob: label, value: pairs.length, status: "invalid", reason: e.message, evaluated: ctx.evaluated, skipped: ctx.skipped });
      record(ctx, { knob: label, value: pairs.length, stage: "shape", status: "invalid", error: e.message });
      continue;
    }
    if (fallbackInfo(ex).count > ctx.bestFallbacks) {
      ctx.skipped += 1;
      emit(ctx, "trial", { stage: "shape", regime_index: ctx.at, knob: label, value: pairs.length, status: "fallback", evaluated: ctx.evaluated, skipped: ctx.skipped });
      record(ctx, { knob: label, value: pairs.length, stage: "shape", status: "fallback" });
      continue;
    }
    emit(ctx, "trying", {
      stage: "shape",
      regime_index: ctx.at,
      knob: label,
      value: pairs.length,
      evaluated: ctx.evaluated,
      max_trials: ctx.maxTrials,
      skipped: ctx.skipped,
    });
    ctx.evaluated += 1;
    let applied;
    try {
      applied = send(ctx, cand);
    } catch (e) {
      if (isFatalReloadError(e)) throw e;
      sendChecked(ctx, ctx.best, "restore best after refused bundle");
      note(ctx, `refused ${label}: ${e.message}`);
      emit(ctx, "trial", { stage: "shape", regime_index: ctx.at, knob: label, value: pairs.length, status: "refused", evaluated: ctx.evaluated, skipped: ctx.skipped });
      record(ctx, { knob: label, value: pairs.length, stage: "shape", status: "refused", error: e.message });
      continue;
    }
    if (applied && applied.error) {
      note(ctx, `error ${label}: ${applied.error}`);
      emit(ctx, "trial", { stage: "shape", regime_index: ctx.at, knob: label, value: pairs.length, status: "error", evaluated: ctx.evaluated, skipped: ctx.skipped });
      record(ctx, { knob: label, value: pairs.length, stage: "shape", status: "error", error: applied.error });
      continue;
    }
    let m;
    try {
      m = measureRegime(regime, ctx);
    } catch (e) {
      sendChecked(ctx, ctx.best, "restore best after bundle measure error");
      throw e;
    }
    const mSpent = spentByFamily(m.spent).byFamily;
    for (const p of pairs) {
      p.g.measured += 1;
      const spilled = p.g.fams.some((f) => (m.spills_by_family[f] || 0) > (baseSpills[f] || 0));
      if (spilled) continue;
      const curMs = familyMs(p.g.fams, mSpent).ms;
      if (curMs > 0 && curMs <= p.g.baseMs * (1 - BUNDLE_KERNEL_GAIN) && curMs < p.g.bestMs) {
        p.g.bestMs = curMs;
        p.g.bestVal = p.val;
        p.g.estSavedMs = p.g.baseMs - curMs;
      }
    }
    const sc = scoreOf(m, regime.target);
    const rec = Object.assign(trialRecord(label, pairs.length, "bundle", sc, ctx.scores[ctx.at], m), { stage: "shape" });
    emit(ctx, "trial", {
      regime_index: ctx.at,
      knob: label,
      value: pairs.length,
      status: "bundle",
      gain_pct: rec.gain_pct,
      evaluated: ctx.evaluated,
      skipped: ctx.skipped,
    });
    record(ctx, rec);
  }
  let anyMeasured = false;
  for (const g of groups) {
    bundled.add(g.knob.key);
    if (g.measured > 0) anyMeasured = true;
    if (g.measured === g.allValidVals.length) tried.add(g.knob.key);
  }
  const winners = groups.filter((g) => g.bestVal != null).sort((a, b) => b.estSavedMs - a.estSavedMs);
  if (winners.length === 0) {
    sendChecked(ctx, ctx.best, "restore best after empty bundle");
    return anyMeasured;
  }
  if (winners.length === 1) {
    const w = winners[0];
    const cand = withFields(ctx.best, { shape: withKnob(ctx.best.shape, w.spot, w.bestVal) });
    const r = trial(ctx, w.spot, w.bestVal, cand, { stage: "shape" });
    if (r && r.status === "accepted") moved.add(w.knob.kernel);
    return true;
  }
  let combined = ctx.best.shape;
  for (const w of winners) combined = withKnob(combined, w.spot, w.bestVal);
  const bundleLabel = winners.map((w) => `${w.spot}=${w.bestVal}`).join("+");
  const prom = trial(ctx, bundleLabel, winners.length, withFields(ctx.best, { shape: combined }), {
    stage: "shape",
    bundle: true,
  });
  if (prom && prom.status === "accepted") {
    for (const w of winners) moved.add(w.knob.kernel);
    return true;
  }
  // Combined bundle hit a gate: restore best and validate winners individually.
  sendChecked(ctx, ctx.best, "restore best before bundle bisect");
  for (const w of winners) {
    if (budgetLeft(ctx) <= 0) break;
    const cand = withFields(ctx.best, { shape: withKnob(ctx.best.shape, w.spot, w.bestVal) });
    const r = trial(ctx, w.spot, w.bestVal, cand, { stage: "shape" });
    if (r && r.status === "accepted") moved.add(w.knob.kernel);
  }
  return true;
}

// Sweeps chosen knobs, then sweeps again the kernels that moved.
function stageShape(ctx, filters) {
  const regime = ctx.regimes[ctx.at];
  const streams = regime.target === "prefill" ? regime.prompt_tokens : regime.streams;
  const passes = (ctx.config.args && ctx.config.args.passes) || 2;
  let kernels = null;
  for (let pass = 0; pass < passes; pass++) {
    const tried = new Set();
    const bundled = new Set();
    const moved = new Set();
    while (budgetLeft(ctx) > 0 && parallelSweepShape(ctx, regime, streams, filters, kernels, tried, bundled, moved)) {
      // Continue bundling remaining untried independent kernels.
    }
    for (;;) {
      if (budgetLeft(ctx) <= 0) return;
      const knob = pickNextKnob(ctx.schema, ctx.bestExplain, ctx.metrics, filters, regime.target, streams, tried);
      if (!knob) break;
      tried.add(knob.key);
      if (kernels && !kernels.has(knob.kernel)) continue;
      const lossyState = checkLossy(ctx, knob, filters, knob.key);
      if (lossyState === "skip") continue;
      const opts = lossyState === "precision" ? { stage: "shape", precision: true } : { stage: "shape" };
      if (sweepKnob(ctx, knob, regime, opts)) moved.add(knob.kernel);
    }
    if (moved.size === 0) return;
    kernels = moved;
  }
}

function engineKnobSpec(k, current) {
  const name = k.name || "";
  const hasDef = typeof k.default === "number" && k.default > 0;
  let most = k.most;
  let candidates = null;
  if (/_bytes$/.test(name) || name === "crossover" || name === "scatter_crossover") {
    most = Math.min(k.most, hasDef ? Math.max(k.default * 16, 1048576) : 1048576);
    candidates = ENGINE_BYTES_GRID.slice();
  } else if (/_width$/.test(name)) {
    most = Math.min(k.most, hasDef ? Math.max(k.default * 4, 8192) : 8192);
    candidates = ENGINE_WIDTH_GRID.slice();
  } else if (/(^|_)mib$/.test(name) || /_mb$/.test(name)) {
    if (k.kernel === "cuda_l2_persist") {
      most = Math.min(k.most, 64);
      candidates = ENGINE_L2_MIB_GRID.slice();
    } else {
      most = Math.min(k.most, hasDef ? Math.max(k.default * 8, 4096) : 4096);
      candidates = ENGINE_MIB_GRID.slice();
    }
  } else if (/_rows$/.test(name) || name === "rows") {
    most = Math.min(k.most, hasDef ? Math.max(k.default * 4, 16384) : 16384);
    candidates = (most <= 256 ? ENGINE_SMALL_ROWS_GRID : ENGINE_ROWS_GRID).slice();
  } else if (/(^|_)threads$/.test(name)) {
    most = Math.min(k.most, 1024);
    candidates = ENGINE_THREADS_GRID.slice();
  } else if (/(^|_)(grid|blocks|warps|share)$/.test(name)) {
    most = Math.min(k.most, hasDef ? Math.max(k.default * 8, 256) : 256);
    candidates = ENGINE_GRID_GRID.slice();
  } else if (/_percent$/.test(name) || name === "tail_fold") {
    most = Math.min(k.most, 1000);
  } else if (k.most - k.least <= 64) {
    most = k.most;
  } else {
    most = Math.min(k.most, hasDef ? Math.max(k.default * 16, 256) : 4096);
  }
  if (candidates && typeof current === "number" && current > 0) {
    for (const mult of [0.5, 0.75, 1.5, 2]) {
      const v = Math.round(current * mult);
      if (v >= k.least && v <= most) candidates.push(v);
    }
  }
  return { most: Math.max(most, k.least), candidates };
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
    const spec = engineKnobSpec(k, current);
    out.push({
      key,
      kernel: k.kernel,
      name: k.name,
      least: k.least,
      most: spec.most,
      current,
      candidates: spec.candidates,
      entries: [],
      live: k.live,
      lossy: k.lossy === true,
    });
  }
  return out;
}

function stageEngine(ctx, filters) {
  for (const knob of engineKnobs(ctx, filters)) {
    if (budgetLeft(ctx) <= 0) break;
    const lossyState = checkLossy(ctx, knob, filters, knob.key);
    if (lossyState === "skip") continue;
    const opts = lossyState === "precision" ? { stage: "engine", engine: true, precision: true } : { stage: "engine", engine: true };
    sweepKnob(ctx, knob, ctx.regimes[ctx.at], opts);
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
  if (ctx.schema && (ctx.schema.draft_reload === false || Boolean(ctx.schema.ranked))) {
    note(ctx, "skipping draft stage: server cannot reload the drafter");
    return;
  }
  const block = (ctx.schema.draft && ctx.schema.draft.block) || 1;
  const ex = host("explain", Object.assign({ recipe: {}, draft: { shape: ctx.best.draft_shape } }, ctx.lowerAsk));
  const draftFilters = (filters || []).map((f) => (f.startsWith("draft.") ? f.slice("draft.".length) : f));
  for (const knob of activeKnobs(ctx.schema, ex.draft, draftFilters, "decode", block)) {
    const label = `draft.${knob.key}`;
    const lossyState = checkLossy(ctx, knob, filters, label);
    if (lossyState === "skip") continue;
    const opts = lossyState === "precision" ? { stage: "draft", precision: true } : { stage: "draft" };
    for (const val of candidateValues(knob)) {
      if (budgetLeft(ctx) <= 0) return;
      const draft_shape = withKnob(ctx.best.draft_shape, knob.key, val);
      trial(ctx, label, val, withFields(ctx.best, { draft_shape }), opts);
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
    bestVer: 0,
    live: start,
    lowerAsk: lowerRows(config, all),
    bestExplain: baseExplain,
    bestFallbacks: fallbackInfo(baseExplain).count,
    seen: new Set([planSignature(baseExplain) + JSON.stringify([start.launch, start.compute])]),
    trials: [],
    accepted: [],
    pending: [],
    quarantined: [],
    noise: all.map(() => 0),
    noiseSamples: 1,
    refHistory: all.map(() => []),
    fastRef: all.map(() => null),
    regimeMetrics: all.map(() => null),
    regimeMetricsVer: all.map(() => -1),
    spillsByRegime: all.map(() => ({})),
    userGuardSpills: [],
    evaluated: 0,
    skipped: 0,
    skipNoteAt: 0,
    maxTrials: config.max_trials,
    budgetCap: null,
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

function calibrateBaselines(ctx, firstPass) {
  const argN = ctx.config.args && typeof ctx.config.args.noise_samples === "number" ? ctx.config.args.noise_samples : null;
  const samples = ctx.config.profile_only
    ? 1
    : argN != null
      ? Math.max(1, Math.min(7, Math.floor(argN)))
      : ctx.schema.ranked
        ? 3
        : 1;
  ctx.noiseSamples = samples;
  const all = firstPass.map((m) => [m]);
  for (let s = 1; s < samples; s++) {
    const pass = baselineScores(ctx);
    for (let i = 0; i < pass.length; i++) all[i].push(pass[i]);
  }
  const medians = [];
  const scores = [];
  for (let i = 0; i < ctx.regimes.length; i++) {
    const target = ctx.regimes[i].target;
    const rows = all[i].map((m) => ({ m, score: scoreOf(m, target) }));
    const vals = rows.map((x) => x.score);
    ctx.refHistory[i] = vals.slice(-REF_HISTORY_MAX);
    rows.sort((a, b) => a.score - b.score);
    const medScore = median(vals);
    const mid = rows[Math.floor(rows.length / 2)];
    const lo = rows[0].score;
    const hi = rows[rows.length - 1].score;
    ctx.noise[i] = medScore > 0 ? (hi - lo) / (2 * medScore) : 0;
    const cal = Object.assign({}, mid.m, {
      decode_tps: median(all[i].map((m) => m.decode_tps || 0)),
      prefill_tps: median(all[i].map((m) => m.prefill_tps || 0)),
      ttft_ms: median(all[i].map((m) => m.ttft_ms || 0)),
    });
    if (all[i].every((m) => typeof m.step_rate === "number")) {
      cal.step_rate = median(all[i].map((m) => m.step_rate));
    }
    if (target === "prefill") cal.prefill_tps = medScore;
    else if (cal.step_rate != null) cal.step_rate = medScore;
    else cal.decode_tps = medScore;
    medians.push(cal);
    scores.push(medScore);
  }
  return { medians, scores };
}

function stageWeight(stage, ctx) {
  if (stage === "shape") return Math.max(4, 3 * ctx.regimes.length);
  if (stage === "engine") return ctx.schema.ranked ? 3 : 2;
  if (stage === "draft") return 2;
  return 1;
}

function runStage(ctx, stage, index, total, regimeIndex, fn) {
  const beforeAcc = ctx.accepted.length;
  const beforeEval = ctx.evaluated;
  const beforeSkip = ctx.skipped;
  const reg = ctx.regimes[regimeIndex];
  note(ctx, `stage ${stage} (${index + 1}/${total})${reg ? ` ${reg.label}` : ""}`);
  emit(ctx, "stage_start", {
    stage,
    index,
    total,
    regime_index: regimeIndex,
    regime_label: reg ? reg.label : "",
  });
  fn();
  const kept = ctx.accepted.length - beforeAcc;
  const evald = ctx.evaluated - beforeEval;
  const skipped = ctx.skipped - beforeSkip;
  note(ctx, `stage ${stage} done: ${kept} accepted, ${evald} measured, ${skipped} skipped`);
  emit(ctx, "stage_done", {
    stage,
    index,
    total,
    regime_index: regimeIndex,
    kept,
    evaluated: evald,
    skipped,
  });
}

function runStages(ctx, stages, filters) {
  const order = [ctx.at].concat(ctx.regimes.map((_, i) => i).filter((i) => i !== ctx.at));
  const total = stages.length;
  for (let index = 0; index < stages.length; index++) {
    const s = stages[index];
    let stageCap = null;
    if (ctx.maxTrials != null) {
      const rem = Math.max(0, ctx.maxTrials - ctx.evaluated);
      if (rem === 0) break;
      const later = stages.length - 1 - index;
      const remW = stages.slice(index).reduce((acc, st) => acc + stageWeight(st, ctx), 0);
      const laterMin = Math.min(later, Math.max(0, rem - 1));
      const share =
        later === 0
          ? rem
          : Math.max(1, Math.min(rem - laterMin, Math.round((rem * stageWeight(s, ctx)) / remW)));
      stageCap = ctx.evaluated + share;
      ctx.budgetCap = stageCap;
    }
    if (s === "rules") {
      runStage(ctx, "rules", index, total, ctx.at, () => stageRules(ctx, ctx.metrics));
    } else if (s === "launch") {
      runStage(ctx, "launch", index, total, ctx.at, () => stageLaunch(ctx));
    } else if (s === "shape") {
      runStage(ctx, "shape", index, total, ctx.at, () => {
        for (let rIdx = 0; rIdx < order.length; rIdx++) {
          const at = order[rIdx];
          if (stageCap != null) {
            const remShape = Math.max(0, stageCap - ctx.evaluated);
            if (remShape === 0) break;
            const remReg = order.length - rIdx;
            const regShare = remReg === 1 ? remShape : Math.max(1, Math.floor(remShape / remReg));
            ctx.budgetCap = ctx.evaluated + regShare;
          }
          ctx.at = at;
          ctx.metrics = ctx.regimeMetrics[at] || ctx.before[at];
          note(ctx, `shape regime ${ctx.regimes[at].label} (rows ${ctx.regimes[at].rows[0]}..${ctx.regimes[at].rows[1]})`);
          emit(ctx, "regime", { regime_index: at, regime_label: ctx.regimes[at].label });
          stageShape(ctx, filters);
        }
        ctx.budgetCap = stageCap;
        ctx.at = order[0];
        ctx.metrics = ctx.regimeMetrics[ctx.at] || ctx.before[ctx.at];
      });
    } else if (s === "engine") {
      runStage(ctx, "engine", index, total, ctx.at, () => stageEngine(ctx, filters));
    } else if (s === "kept") {
      runStage(ctx, "kept", index, total, ctx.at, () => stageKept(ctx));
    } else if (s === "draft") {
      runStage(ctx, "draft", index, total, ctx.at, () => stageDraft(ctx, filters));
    }
  }
  ctx.budgetCap = null;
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
  if (schema && schema.can_reload === false) {
    const reason = schema.reload_refusal || "server cannot reload recipes: restart it with the recipe";
    if (!config.profile_only) throw new Error(reason);
    if (config.probe_rules) throw new Error(`cannot use --probe-rules: ${reason}`);
  }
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
  const cal = calibrateBaselines(ctx, before);
  before = cal.medians;
  if (ctx.drafted) note(ctx, "drafter active: decode varies about 6% between boots, so small decode gains are not proven");
  const metrics = before[ctx.at];
  ctx.before = before;
  ctx.metrics = metrics;
  ctx.regimeMetrics = before.slice();
  ctx.regimeMetricsVer = before.map(() => 0);
  ctx.spillsByRegime = before.map((m) => m.spills_by_family);
  ctx.scores = cal.scores;
  const target = ctx.regimes[ctx.at].target;
  const knobs = activeKnobs(schema, baseExplain, filters, target, config.streams);
  const ranked = rankSpent(metrics.spent, 40);
  knobs.sort((a, b) => knobPriority(b, ranked) - knobPriority(a, ranked));
  const probes =
    config.probe_rules && config.profile_only
      ? probeRejectedRules(baseExplain, metrics, ctx.start.shape, config, target, ctx.start.favor)
      : [];
  const guardBase = measureGuards(config.guards, config);
  ctx.userGuards = guardBase.map((g) => g.score);
  ctx.userGuardSpills = guardBase.map((g) => g.spills_by_family || {});
  // Guards share the trial prompts under a drafter.
  if (ctx.drafted) {
    const gm = (config.guards || []).map((g) => measureRegime(g, ctx));
    ctx.userGuards = gm.map((m, j) => scoreOf(m, config.guards[j].target));
    ctx.userGuardSpills = gm.map((m) => m.spills_by_family);
  }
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
  sendChecked(ctx, ctx.best, "restore best before final verification");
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
    quarantined: ctx.quarantined,
    noise_floor: ctx.regimes.map((r, i) => ({
      regime: r.label,
      samples: ctx.noiseSamples,
      half_spread_pct: (ctx.noise[i] || 0) * 100,
      min_gain_pct: minGainFor(ctx, i) * 100,
    })),
    boundary: BOUNDARY,
    trials: ctx.trials,
    saved: ctx.saved ? ctx.saved.path : null,
    toml: ctx.saved ? ctx.saved.text : null,
    top_kernels: rankSpent(after[ctx.at].spent, 20),
    spills: after[ctx.at].spills_list,
    fallbacks: fallbackInfo(ctx.bestExplain).count > 0,
  };
}
