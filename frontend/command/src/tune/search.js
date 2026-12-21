// Search stages for `tesserax tune`: rules, launch, shape, engine and kept-row knobs.
// Every stage tries recipe candidates through one gated trial.

const TUNED = ["shape", "favor", "barred", "compute", "launch", "pins"];
const STAGES = ["rules", "launch", "shape", "engine", "kept", "draft"];
const COMPUTE = ["exact", "bf16"];
// Decode tokens per drafted measure.
const DRAFT_TOKENS = 256;
// Kept row forms for `--kv-dtype`.
const KEPT_FORMS = ["f32", "bf16", "fp8", "int4", "nvfp4"];
const ENGINE = ["batch", "kv", "spec", "cuda_l2_persist", "marks", "l2_strip", "metal_replay"];
// Exact engine keys whose family name collides with a linear kernel (`lanes`).
const ENGINE_KEYS = ["lanes:router"];
const RANKED = ["ranks", "arx_sum", "grid_sum", "p2p_sum", "shard"];
const ENGINE_UNSAFE = new Set(["batch:reserve_mib", "batch:held_mib"]);
const BUNDLE_MAX_ROUNDS = 6;
const BUNDLE_KERNEL_GAIN = 0.02;
const DEFAULT_MIN_KERNEL_PCT = 1.0;
const DEFAULT_EARLY_STOP = 8;
const REF_HISTORY_MAX = 5;
const PAIR_LOGS_MAX = 8;
const TWINS = [["trellis_turned", "trellis_mma"], ["lane_norm", "layer_norm", "add_rms_norm"]];
const SKIP_NOTE_EVERY = 10;
const ENGINE_BYTES_GRID = [
  0, 8192, 12288, 16384, 32768, 65536, 98304, 131072, 196608, 262144, 524288, 1048576, 2097152, 4194304, 8388608,
  16777216,
];
const ENGINE_MIB_GRID = [0, 128, 256, 512, 1024, 2048, 4096];
const ENGINE_L2_MIB_GRID = [0, 4, 8, 12, 16, 24, 32, 48, 64];
const ENGINE_L2_STRIP_MIB_GRID = [0, 4, 8, 12, 16, 24, 32, 48, 64, 96, 128, 192, 256];
const ENGINE_CHUNK_GRID = [8, 16, 32, 64, 128, 256, 512, 1024, 2048, 4096];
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

const modeOf = (state) => (state && typeof state.draft_custom === "boolean" ? state.draft_custom : null);

// The drafter ask turning `now` into `next`: shape, reset or null.
// An inherited MTP draft follows its target, so only mode counts.
function draftAsk(now, next) {
  if (modeOf(next) === false) return now && modeOf(now) === false ? null : { draft_reset: true };
  if (next.draft_shape == null) return null;
  const pinned = modeOf(next) === null || modeOf(now) === true;
  if (now && pinned && same(now.draft_shape, next.draft_shape)) return null;
  return { draft: { shape: next.draft_shape } };
}

// Server control state: target, drafter mode, explicit shape.
function controlOf(state) {
  const mode = modeOf(state);
  return TUNED.map((f) => state[f]).concat([mode, mode === false ? null : state.draft_shape]);
}

function recipeKey(state) {
  return JSON.stringify(controlOf(state));
}

function sameState(a, b) {
  return a != null && b != null && recipeKey(a) === recipeKey(b);
}

function withFields(state, patch) {
  return Object.assign({}, state, patch);
}

// The fields of `next` that differ from `now`. Unknown `now` sends all.
function changed(now, next) {
  const out = {};
  for (const f of TUNED) {
    if (now == null || !same(now[f], next[f])) out[f] = next[f];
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

function regimeRows(r, schema) {
  return Math.max(1, r.target === "prefill" ? r.prompt_tokens : verifyRowsOf(r.streams, schema));
}

// Splits 1..top across distinct target rows, sharing ties.
function regimesOf(config, schema) {
  const { list, decode, prefill, top } = sortedRegimes(config, schema);
  const all = decode.concat(prefill);
  const targets = Array.from(new Set(all.map((r) => regimeRows(r, schema)))).sort((a, b) => a - b);
  const cap = Math.max(1, top, targets[targets.length - 1] || 1);
  const spans = new Map();
  let lo = 1;
  for (let i = 0; i < targets.length; i++) {
    const hi = i === targets.length - 1 ? cap : targets[i];
    spans.set(targets[i], [lo, hi]);
    lo = hi + 1;
  }
  for (const r of all) {
    r.rows = spans.get(regimeRows(r, schema)).slice();
    r.label = guardLabel(r);
  }
  return { all, primary: all.indexOf(list[0]) };
}

function spanKey(key, regime, ctx) {
  if (ctx.regimes.length > 1) return `${key},rows=${regime.rows[0]}..${regime.rows[1]}`;
  return spotKey(key, ctx.config, ctx.schema);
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
  if (!ctx.drafted || regime.target !== "decode") {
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

function numArg(ctx, key, def) {
  const v = ctx.config.args && ctx.config.args[key];
  return typeof v === "number" && v > 0 ? v : def;
}

function budgetStop(ctx) {
  ctx.exhausted = true;
  return new BudgetError(`resource cap: ${ctx.reloads} reloads, ${ctx.measures} measures, ${elapsedS(ctx).toFixed(0)}s`);
}

function checkLate(ctx) {
  if (ctx.phase !== "restore" && remainingS(ctx) != null && remainingS(ctx) <= 0) throw budgetStop(ctx);
}

// Thrown when the host signals cooperative cancellation (SIGTERM/SIGINT).
class CancelError extends Error {}

function isCancelled() {
  try {
    return host("cancelled", null) === true;
  } catch (_) {
    return false;
  }
}

function checkCancel(ctx) {
  if (ctx && ctx.phase !== "restore" && isCancelled()) {
    ctx.cancelled = true;
    throw new CancelError("cancelled");
  }
}

function timedCall(ctx, call) {
  checkCancel(ctx);
  try {
    const out = call();
    checkLate(ctx);
    return out;
  } catch (e) {
    if (e instanceof BudgetError || e instanceof CancelError) throw e;
    checkLate(ctx);
    throw e;
  }
}

function measureRegimeTokens(regime, ctx, tokensOverride) {
  checkCancel(ctx);
  const tok = tokensOverride != null ? tokensOverride : regime.tokens;
  const ranked = Boolean(ctx.schema && ctx.schema.ranked);
  const warmTok = Math.min(numArg(ctx, "warm_tokens", ranked ? 16 : 4), tok);
  const warm = ctx.drafted && regime.target === "decode" ? tok : warmTok;
  spend(ctx, 0, 2);
  const t0 = clock();
  ctx.measures += 1;
  try {
    timedCall(ctx, () => host("measure", withTimeout(ctx, regimeAsk(regime, ctx, warm))));
    // Recheck cancel and hard deadline between warm and timed RPCs.
    checkCancel(ctx);
    spend(ctx, 0, 1);
    ctx.measures += 1;
    return parseMetric(timedCall(ctx, () => host("measure", withTimeout(ctx, regimeAsk(regime, ctx, tok)))));
  } finally {
    ctx.measureS += clock() - t0;
  }
}

// Greedy ids of the parity probe: one counted measure.
function parityOf(ctx) {
  spend(ctx, 0, 1);
  const t0 = clock();
  ctx.measures += 1;
  try {
    return timedCall(ctx, () => parityIds(ctx.config, rpcTimeout(ctx, 0)));
  } finally {
    ctx.measureS += clock() - t0;
  }
}

function measureRegime(regime, ctx) {
  return measureRegimeTokens(regime, ctx, null);
}

// Monotonic seconds from the host.
function clock() {
  return Number(host("clock", null)) || 0;
}

// Thrown when an optional reload or measure would pass a cap.
class BudgetError extends Error {}

// Worst-case reloads per leg or restore (two on split retune).
function legReloads(ctx) {
  return ctx.hasDraft && ctx.schema && ctx.schema.reload_mode === "retune" ? 2 : 1;
}

function remainingS(ctx) {
  const maxSeconds = numArg(ctx, "max_seconds", 0);
  return maxSeconds > 0 ? maxSeconds - elapsedS(ctx) : null;
}

function rpcTimeout(ctx, userTimeout) {
  const rem = ctx.phase === "restore" ? null : remainingS(ctx);
  if (rem != null) {
    if (rem <= 0) throw budgetStop(ctx);
    return userTimeout > 0 ? Math.min(userTimeout, rem) : rem;
  }
  return userTimeout > 0 ? userTimeout : 0;
}

function withTimeout(ctx, ask) {
  const t = rpcTimeout(ctx, 0);
  return t > 0 ? Object.assign({}, ask, { timeout_s: t }) : ask;
}

// Final pairs plus one restore, kept spare during search.
function finalCost(ctx) {
  const lanes = ctx.regimes.length + (ctx.config.guards || []).length;
  const leg = legReloads(ctx);
  const n = ctx.config.abba !== false ? finalPairCount(ctx) : 0;
  return n > 0 ? { r: 2 * n * leg + leg, m: 4 * n * lanes } : { r: leg + leg, m: 2 * lanes };
}

// Whether `r` reloads and `m` measures still fit every cap.
function fits(ctx, r, m, dest) {
  // Restore uses its pre-reserved reload budget.
  if (ctx.phase === "restore") return true;
  const rest = legReloads(ctx);
  const needBack = dest !== undefined ? !sameState(dest, ctx.start) : !sameState(ctx.live, ctx.start);
  const keep =
    ctx.phase === "setup" || ctx.phase === "final"
      ? { r: needBack ? rest : 0, m: 0 }
      : finalCost(ctx);
  const maxReloads = numArg(ctx, "max_reloads", 0);
  const maxMeasures = numArg(ctx, "max_measures", 0);
  const maxSeconds = numArg(ctx, "max_seconds", 0);
  if (maxReloads && ctx.reloads + r + keep.r > maxReloads) return false;
  if (maxMeasures && ctx.measures + m + keep.m > maxMeasures) return false;
  if (!maxSeconds) return true;
  const el = elapsedS(ctx);
  if (el >= maxSeconds) return false;
  if (ctx.phase === "setup") return true;
  const perR = ctx.reloads > 0 ? ctx.reloadS / ctx.reloads : 0;
  const perM = ctx.measures > 0 ? ctx.measureS / ctx.measures : 0;
  return el + (r + keep.r) * perR + (m + keep.m) * perM < maxSeconds;
}

// Checks a cap before one optional reload or measure.
function spend(ctx, r, m, dest) {
  if (fits(ctx, r, m, dest)) return;
  throw budgetStop(ctx);
}

function budgetLeft(ctx) {
  if (ctx.exhausted || !fits(ctx, 1, 2)) return 0;
  let cap = ctx.maxTrials;
  if (ctx.budgetCap != null) cap = cap == null ? ctx.budgetCap : Math.min(cap, ctx.budgetCap);
  return cap == null ? Infinity : Math.max(0, cap - ctx.evaluated);
}

// Paired noise for regime `i`: anchor pairs, else boot spread.
function sigmaOf(ctx, i) {
  const s = ctx.sigmaPair && ctx.sigmaPair[i];
  return s > 0 ? s : ((ctx.noise && ctx.noise[i]) || 0) * Math.SQRT2;
}

// Observations behind `sigmaOf`, lent to the paired test as df.
function priorNOf(ctx, i) {
  if (ctx.sigmaPair && ctx.sigmaPair[i] > 0) return ctx.pairLogs[i].length;
  return ctx.noise && ctx.noise[i] > 0 ? Math.max(0, ctx.noiseSamples - 1) : 0;
}

// Adds one best-recipe score to the rolling anchor of regime `i`.
function pushAnchor(ctx, i, score, m, quiet) {
  const list = ctx.anchors[i];
  const prev = list.length > 0 ? list[list.length - 1] : null;
  const sigma = sigmaOf(ctx, i);
  list.push({ score, ver: ctx.bestVer, evaluated: ctx.evaluated, reloads: ctx.reloads });
  while (list.length > REF_HISTORY_MAX) list.shift();
  const age = ctx.evaluated - ctx.anchorAt[i];
  ctx.anchorAt[i] = ctx.evaluated;
  ctx.scores[i] = median(list.slice(-3).map((a) => a.score));
  if (m) mergeSpills(ctx.spillsByRegime[i], m.spills_by_family);
  const boot = ctx.boot[i];
  ctx.driftPct[i] = boot > 0 ? ((ctx.scores[i] - boot) / boot) * 100 : 0;
  if (prev && prev.score > 0 && score > 0) {
    const step = Math.log(score / prev.score);
    const logs = ctx.pairLogs[i];
    // Only steps across a reload estimate paired noise.
    if (ctx.reloads > prev.reloads) logs.push(step);
    while (logs.length > PAIR_LOGS_MAX) logs.shift();
    if (logs.length >= 2) ctx.sigmaPair[i] = Math.sqrt(logs.reduce((a, r) => a + r * r, 0) / logs.length);
    if (!quiet && sigma > 0 && Math.abs(step) > 2 * sigma) {
      note(ctx, `drift: ${ctx.regimes[i].label} anchor moved ${pctOf(step).toFixed(2)}% (sigma ${(sigma * 100).toFixed(2)}%), drift since boot ${ctx.driftPct[i].toFixed(2)}%`);
    }
  }
  if (!quiet) {
    emit(ctx, "anchor", { regime_index: i, score, ref: ctx.scores[i], drift_pct: ctx.driftPct[i], anchor_age: age });
  }
}

// Restarts an anchor for a new best, keeping drift continuous.
function rebase(ctx, i, scores, m) {
  const drift = ctx.driftPct[i] / 100;
  ctx.anchors[i] = [];
  ctx.spillsByRegime[i] = {};
  for (const sc of scores) pushAnchor(ctx, i, sc, m, true);
  ctx.boot[i] = ctx.scores[i] / (1 + drift);
  ctx.driftPct[i] = drift * 100;
}

// Re-measures best so refs never go stale.
function anchor(ctx, i) {
  sendChecked(ctx, ctx.best, "restore best for anchor");
  const m = measureRegime(ctx.regimes[i], ctx);
  pushAnchor(ctx, i, scoreOf(m, ctx.regimes[i].target), m);
  return m;
}

// Anchors unless the last anchor already reflects the current best.
function freshAnchor(ctx, i) {
  const list = ctx.anchors[i];
  const last = list.length > 0 ? list[list.length - 1] : null;
  if (last && last.ver === ctx.bestVer && ctx.evaluated === ctx.anchorAt[i]) return;
  anchor(ctx, i);
}

function journal(ctx, rec) {
  if (ctx.journal) host("journal_append", rec);
}

// Sends the fields that differ from what the server runs.
// `force` reloads even an unchanged state, for an independent leg.
function send(ctx, state, force) {
  const ask = changed(ctx.live, state);
  const draft = draftAsk(ctx.live, state);
  const both = Object.keys(ask).length > 0;
  if (!both && !draft && !force) return {};
  if (!(both && draft && ctx.live && ctx.schema.reload_mode === "retune")) return applyOnce(ctx, state, ask, draft, force);
  // A retune server takes target and drafter in two steps.
  spend(ctx, 2, 0, state);
  const prev = ctx.live;
  const mid = applyOnce(ctx, withFields(state, { draft_shape: prev.draft_shape, draft_custom: prev.draft_custom }), ask, null, force);
  if (mid.error) return mid;
  const rest = draftAsk(ctx.live, state);
  if (!rest) return mid;
  let done;
  try {
    done = applyOnce(ctx, state, {}, rest);
  } catch (e) {
    if (isFatalReloadError(e) || e instanceof CancelError) throw e;
    done = { error: e.message, thrown: e };
  }
  if (!done.error) return done;
  const oldPhase = ctx.phase;
  ctx.phase = "restore";
  let back;
  try {
    back = applyOnce(ctx, prev, changed(ctx.live, prev), draftAsk(ctx.live, prev));
  } catch (e) {
    throw new Error(`rollback failed: ${e.message}`);
  } finally {
    ctx.phase = oldPhase;
  }
  if (back.error || !sameState(ctx.live, prev)) throw new Error(`rollback failed: ${back.error || "state unknown"}`);
  if (done.thrown) throw done.thrown;
  return done;
}

function applyOnce(ctx, state, ask, draft, force) {
  checkCancel(ctx);
  const body = Object.assign({ recipe: ask }, ctx.lowerAsk, draft || {});
  if (force) body.force = true;
  spend(ctx, 1, 0, state);
  const userT = numArg(ctx, "reload_timeout_s", 0);
  const rem = ctx.phase === "restore" ? null : remainingS(ctx);
  const byBudget = rem != null && !(userT > 0 && userT <= rem);
  const timeout = rpcTimeout(ctx, userT);
  if (timeout > 0) body.timeout_s = timeout;
  const t0 = clock();
  let applied;
  try {
    applied = host("apply", body);
  } catch (e) {
    ctx.reloadS += clock() - t0;
    if (/did not settle|superseded/.test(e.message)) ctx.reloads += 1;
    ctx.live = null;
    ctx.liveLowered = null;
    // Acknowledged budget-clamped settle timeout: wait for exact load_id.
    const lm = /^reload #(\d+) did not settle/.exec(e.message);
    if (byBudget && lm && remainingS(ctx) != null && remainingS(ctx) <= 0) {
      const want = Number(lm[1]);
      let cur = null;
      try {
        cur = host("recipe", { wait_s: userT > 0 ? userT : 600, wait_load_id: want });
      } catch (_) {}
      const gotId = cur && (typeof cur.load_id === "number" ? cur.load_id : cur.loads);
      if (validSnap(cur) && gotId === want) {
        adoptLive(ctx, cur.recipe, cur.draft, cur.draft_custom);
        throw budgetStop(ctx);
      }
    }
    // An unknown outcome stops at once: no further reads.
    if (isFatalReloadError(e)) throw e;
    syncLive(ctx);
    throw e;
  }
  ctx.reloadS += clock() - t0;
  applied = applied || {};
  // Only a started reload counts, failed ones included.
  if (applied.applying !== false) ctx.reloads += 1;
  if (applied.error) {
    ctx.live = null;
    ctx.liveLowered = null;
    if (isFatalReloadError(applied.error)) throw new Error(applied.error);
    // A failed reload keeps some recipe: ask which.
    syncLive(ctx);
    return applied;
  }
  if (applied.applying === false) {
    if (!ctx.live) syncLive(ctx);
    if (!sameState(ctx.live, state)) {
      ctx.live = null;
      throw new Error("control state mismatch: unchanged apply kept different state");
    }
    return applied;
  }
  ctx.liveLowered = applied.lowered ? { key: recipeKey(state), rep: applied.lowered } : null;
  if (applied.settled_recipe) {
    adoptLive(ctx, applied.settled_recipe, applied.settled_draft, applied.draft_custom);
  } else {
    ctx.live = state;
    // A target reload may reset the drafter shape.
    const d = ctx.drafted ? host("recipe", null).draft : null;
    if (d) ctx.live = withFields(state, { draft_shape: draftShapeOf({ draft: d }) });
  }
  if (draft && draft.draft_reset && modeOf(ctx.live) !== false) {
    ctx.live = null;
    throw new Error("draft reset refused: drafter still explicit");
  }
  if (!sameState(ctx.live, state)) {
    ctx.live = null;
    throw new Error("control state mismatch: settled state differs from request");
  }
  if (ctx.liveLowered && recipeKey(ctx.live) !== ctx.liveLowered.key) ctx.liveLowered = null;
  return applied;
}

function adoptLive(ctx, recipe, draft, custom) {
  const live = tunedOf(recipe);
  live.draft_shape = draft ? draftShapeOf({ draft }) : null;
  live.draft_custom = typeof custom === "boolean" ? custom : null;
  ctx.live = live;
}

// Explicit idle snapshot with valid recipe and no unrecovered error.
function validSnap(cur) {
  if (!cur || cur.applying !== false || cur.closed === true) return false;
  if (!cur.recipe || typeof cur.recipe !== "object") return false;
  return cur.error == null || cur.recovered === true;
}

// Re-reads the live recipe. An unsettled or unrecovered server is unknown.
function syncLive(ctx) {
  let cur = null;
  try {
    cur = host("recipe", null);
  } catch (e) {
    note(ctx, `recipe sync failed: ${e.message}`);
  }
  if (!validSnap(cur)) {
    ctx.live = null;
    ctx.liveLowered = null;
    return;
  }
  adoptLive(ctx, cur.recipe, cur.draft, cur.draft_custom);
}

// Restores start under the reserved restore phase and verifies state.
function restoreStart(ctx, label) {
  if (sameState(ctx.live, ctx.start)) return true;
  const oldPhase = ctx.phase;
  ctx.phase = "restore";
  try {
    sendChecked(ctx, ctx.start, label);
    return sameState(ctx.live, ctx.start);
  } finally {
    ctx.phase = oldPhase;
  }
}

// Restores start without masking the caller's original non-fatal error.
function safeRestore(ctx, label) {
  try {
    return restoreStart(ctx, label);
  } catch (re) {
    if (isFatalReloadError(re)) throw re;
    note(ctx, `${label} failed: ${re.message}`);
    return false;
  }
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
    if (i !== ctx.at) out.push({ i, j: -1, w: ctx.regimes[i] });
  }
  const user = ctx.config.guards || [];
  for (let j = 0; j < user.length; j++) out.push({ i: -1, j, w: user[j] });
  return out;
}

// Measures user guards the way regime guards are measured.
function measureUserGuards(ctx) {
  const list = ctx.config.guards || [];
  const gm = list.map((g) => measureRegime(g, ctx));
  ctx.userGuards = gm.map((m, j) => scoreOf(m, list[j].target));
  ctx.userGuardSpills = gm.map((m) => m.spills_by_family || {});
  ctx.userGuardAt = ctx.evaluated;
  return gm;
}

// Skips a regime guard only when its plan provably did not change.
function guardSkippable(ctx, g, explained, cand, opts) {
  if (g.i < 0 || ctx.drafted || ctx.hasDraft || (opts.stage !== "shape" && opts.stage !== "rules")) return false;
  // Batched prefill rows need not match one planned row set.
  if (g.w.target === "prefill" && g.w.streams > 1) return false;
  if (!same(cand.launch, ctx.best.launch) || !same(cand.compute, ctx.best.compute)) return false;
  if (draftAsk(ctx.best, cand)) return false;
  const chunkMax = (ctx.schema && ctx.schema.prefill_rows) || 0;
  const reuse = Boolean(ctx.config.args && ctx.config.args.reuse_prefix);
  if (g.w.target === "prefill" && (reuse || g.w.prompt_tokens > chunkMax || g.w.prompt_tokens !== ctx.lowerAsk.prefill_rows)) return false;
  const plan = regimePlan(explained, g.w);
  return plan != null && plan === regimePlan(ctx.bestExplain, g.w);
}

// Re-measures stale guard refs on best, then reapplies `cand`.
function refreshGuards(ctx, live, cand) {
  const stale = (g) => ctx.evaluated - (g.i >= 0 ? ctx.anchorAt[g.i] : ctx.userGuardAt) >= ctx.anchorEvery;
  if (!live.some(stale)) return;
  sendChecked(ctx, ctx.best, "restore best for guard anchors");
  if (live.some((g) => g.i < 0 && stale(g))) measureUserGuards(ctx);
  for (const g of live) {
    if (g.i < 0 || !stale(g)) continue;
    const m = measureRegime(g.w, ctx);
    pushAnchor(ctx, g.i, scoreOf(m, g.w.target), m);
  }
  sendChecked(ctx, cand, "reapply candidate after guard anchors");
}

// Measures each guard whose plan changed. Fails on spill or drop.
function guardCheck(ctx, explained, cand, opts) {
  const results = [];
  const live = [];
  let failed = null;
  let spillFailed = null;
  for (const g of guardRegimes(ctx)) {
    if (guardSkippable(ctx, g, explained, cand, opts)) {
      results.push({ label: guardLabel(g.w), index: g.i, skipped: "plan unchanged" });
    } else live.push(g);
  }
  refreshGuards(ctx, live, cand);
  for (const g of live) {
    const label = guardLabel(g.w);
    const ref = g.i >= 0 ? ctx.scores[g.i] : ctx.userGuards[g.j];
    const spills = (g.i >= 0 ? ctx.spillsByRegime[g.i] : ctx.userGuardSpills[g.j]) || {};
    let m = measureRegime(g.w, ctx);
    let score = scoreOf(m, g.w.target);
    let drop = ref > 0 ? (ref - score) / ref : 0;
    let sp = newSpill(spills, m.spills_by_family);
    const gNoise = g.i >= 0 ? sigmaOf(ctx, g.i) : 0;
    if (!sp && drop > ctx.maxDrop && gNoise > 0 && drop <= ctx.maxDrop + gNoise * 2) {
      const m2 = measureRegime(g.w, ctx);
      sp = newSpill(spills, m2.spills_by_family);
      score = (score + scoreOf(m2, g.w.target)) / 2;
      drop = ref > 0 ? (ref - score) / ref : 0;
      m = m2;
    }
    const row = { label, index: g.i, user: g.j, score, ref_score: ref, delta_pct: -drop * 100, metrics: m };
    if (sp) {
      row.spill = true;
      row.reason = spillReason(sp);
      if (!spillFailed) spillFailed = row;
    } else if (drop > ctx.maxDrop && !failed) failed = row;
    results.push(row);
  }
  return { ok: !failed && !spillFailed, failed, spillFailed, results };
}

// Explain extras: one phase for a single regime when the server can.
function explainAsk(ctx) {
  if (!(ctx.schema && ctx.schema.explain_phase === true) || ctx.regimes.length !== 1) return ctx.lowerAsk;
  const r = ctx.regimes[0];
  if (r.target === "prefill") return { phase: "prefill", prefill_rows: r.prompt_tokens };
  return { phase: "decode", rows: [r.streams] };
}

function lowerAsk(ctx, cand, full) {
  spend(ctx, 0, 0);
  const ask = Object.assign({ recipe: changed(ctx.live, cand) }, full ? ctx.lowerAsk : explainAsk(ctx));
  const draft = draftAsk(ctx.live, cand);
  if (draft && draft.draft) ask.draft = draft.draft;
  return timedCall(ctx, () => host("explain", withTimeout(ctx, ask)));
}

function emit(ctx, kind, payload) {
  if (!ctx || !ctx.config || (!ctx.config.ui && !ctx.config.events_jsonl)) return;
  host("event", Object.assign({ kind }, payload || {}));
}

function note(ctx, text) {
  if (!ctx.config.json && !ctx.config.ui && !ctx.config.events_jsonl) host("note", text);
}

function record(ctx, rec) {
  ctx.trials.push(rec);
  if (rec.status === "noop") ctx.noopSkipped += 1;
  if (!ctx.config.json && !ctx.config.ui && !ctx.config.events_jsonl) {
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

// Records a candidate skipped before any reload.
function skip(ctx, stage, knob, value, status, error) {
  ctx.skipped += 1;
  emit(ctx, "trial", { stage, regime_index: ctx.at, knob, value, status, reason: error, evaluated: ctx.evaluated, skipped: ctx.skipped });
  const rec = { knob, value, stage, status };
  if (error) rec.error = error;
  return record(ctx, rec);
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
  const age = cur ? ctx.evaluated - cur.at : 0;
  if (cur && cur.ver === ctx.bestVer && cur.tokens === screenTokens && age < ctx.anchorEvery) return cur.score;
  // Short-token baseline per incumbent, outside `ctx.evaluated`.
  sendChecked(ctx, ctx.best, "restore best for fast screen baseline");
  const m = measureRegimeTokens(regime, ctx, screenTokens);
  const sc = scoreOf(m, regime.target);
  ctx.fastRef[ctx.at] = { ver: ctx.bestVer, tokens: screenTokens, score: sc, at: ctx.evaluated };
  return sc;
}

// One gated trial: lower, apply, spill, speed, confirm, parity, guards.
function trial(ctx, label, value, cand, opts) {
  checkCancel(ctx);
  if (budgetLeft(ctx) <= 0) return null;
  try {
    return trialBody(ctx, label, value, cand, opts);
  } catch (e) {
    if (!(e instanceof BudgetError)) throw e;
    note(ctx, `stopped at ${label}=${value}: ${e.message}`);
    return record(ctx, { knob: label, value, stage: opts.stage, status: "budget", error: e.message });
  }
}

// Full target and drafter fallbacks of the live `cand`, gated.
function fallbackGate(ctx, cand, applied, explained) {
  ctx.liveDraftFallbacks = null;
  let full = explainAsk(ctx) === ctx.lowerAsk && explained ? explained : applied.lowered;
  if (!full) full = lowerAsk(ctx, cand, true);
  ctx.liveLowered = { key: recipeKey(cand), rep: full };
  if (fallbackInfo(full).count > ctx.bestFullFallbacks) return "fallback outside the tuned phase";
  const live = ctx.live || cand;
  if (live.draft_shape == null || (modeOf(live) === modeOf(ctx.best) && same(live.draft_shape, ctx.best.draft_shape))) return null;
  let dl = applied.draft_lowered;
  if (!dl) {
    dl = timedCall(ctx, () => {
      spend(ctx, 0, 0);
      return host(
        "explain",
        withTimeout(ctx, Object.assign({ recipe: {}, draft: { shape: live.draft_shape } }, ctx.lowerAsk)),
      ).draft;
    });
  }
  ctx.liveDraftFallbacks = fallbackInfo(dl).count;
  return ctx.liveDraftFallbacks > ctx.bestDraftFallbacks ? "drafter fallback" : null;
}

function trialBody(ctx, label, value, cand, opts) {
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
      if (e instanceof BudgetError || e instanceof CancelError) throw e;
      return skip(ctx, opts.stage, label, value, "invalid", e.message);
    }
    if (fallbackInfo(explained).count > ctx.bestFallbacks) return skip(ctx, opts.stage, label, value, "fallback");
    const sig = explainSig(explained, cand);
    if (ctx.seen.has(sig)) return skip(ctx, opts.stage, label, value, "noop");
    ctx.seen.add(sig);
    base.sig = sig;
  }
  const regime = ctx.regimes[ctx.at];
  if (ctx.evaluated - ctx.anchorAt[ctx.at] >= ctx.anchorEvery) anchor(ctx, ctx.at);
  const screenTokens = fastScreenTokens(ctx, regime, opts);
  const fastRef = ensureFastRef(ctx, regime, screenTokens);
  checkCancel(ctx);
  ctx.evaluated += 1;
  let applied;
  try {
    applied = send(ctx, cand);
  } catch (e) {
    if (isFatalReloadError(e) || e instanceof BudgetError || e instanceof CancelError) throw e;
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
  // Every stage: no new target or drafter fallback, before measuring.
  let fb;
  try {
    fb = fallbackGate(ctx, cand, applied, explained);
  } catch (e) {
    if (isFatalReloadError(e) || e instanceof BudgetError || e instanceof CancelError) throw e;
    return skip(ctx, opts.stage, label, value, "invalid", e.message);
  }
  if (fb) return skip(ctx, opts.stage, label, value, "fallback", fb);
  try {
    return gate(ctx, base, cand, explained, opts, screenTokens, fastRef);
  } catch (e) {
    if (isFatalReloadError(e) || e instanceof BudgetError || e instanceof CancelError) throw e;
    sendChecked(ctx, ctx.best, "restore best after measurement error");
    throw e;
  }
}

// Applies `state` on a forced full load so legs stay independent.
function freshLoad(ctx, state, label) {
  let applied = send(ctx, state, true);
  if (applied && applied.applying === false) applied = send(ctx, state, true);
  if (applied && applied.error) throw new Error(`${label} failed: ${applied.error}`);
  if (!sameState(ctx.live, state)) throw new Error(`${label} failed: live state mismatch`);
}

// Paired log-ratio test with early exit, excluding the B1 screen.
// Every leg is its own load, so pairs stay independent.
function confirm(ctx, cand, regime, baseSpills) {
  const i = ctx.at;
  const target = regime.target;
  // Freeze prior before confirm legs so pairs stay independent of the prior.
  const priorSigma = sigmaOf(ctx, i);
  const priorN = priorNOf(ctx, i);
  const ratios = [];
  const toks = [];
  const bs = [];
  const as = [];
  let last = null;
  let spill = null;
  let unit = null;
  const leg = (m) => ({ score: scoreOf(m, target), unit: regimeUnit(regime, m), tps: m.decode_tps });
  const legB = () => {
    checkCancel(ctx);
    freshLoad(ctx, cand, "apply candidate for confirm");
    const m = measureRegime(regime, ctx);
    spill = spill || newSpill(baseSpills, m.spills_by_family);
    last = m;
    return leg(m);
  };
  const legA = () => {
    checkCancel(ctx);
    freshLoad(ctx, ctx.best, "restore best for confirm");
    const m = measureRegime(regime, ctx);
    pushAnchor(ctx, i, scoreOf(m, target), m);
    return leg(m);
  };
  const maxPairs = Math.max(3, ctx.confirmMax);
  let st = null;
  let decision = "continue";
  for (let k = 0; decision === "continue" && !spill; k++) {
    let a;
    let b;
    if (k % 2 === 0) {
      a = legA();
      b = legB();
    } else {
      b = legB();
      a = legA();
    }
    if (spill) break;
    unit = unit || a.unit;
    // One unit across every pair, not only within one.
    if (!(a.score > 0 && b.score > 0) || a.unit !== unit || b.unit !== unit) {
      decision = "reject";
      break;
    }
    bs.push(b.score);
    as.push(a.score);
    ratios.push(Math.log(b.score / a.score));
    if (unit === "step/s") toks.push(a.tps > 0 && b.tps > 0 ? Math.log(b.tps / a.tps) : -Infinity);
    st = pairStats(ratios, priorSigma, priorN);
    decision = pairDecision(st, ctx.minGain, maxPairs);
  }
  // Drafted runs must also deliver tokens, not just verify steps.
  const tokMean = toks.length ? toks.reduce((x, y) => x + y, 0) / toks.length : 0;
  if (decision === "accept" && !(tokMean >= Math.log(1 - ctx.maxDrop))) decision = "reject";
  if (decision === "accept") sendChecked(ctx, cand, "reapply accepted candidate after confirm");
  const mean = (v) => v.reduce((x, y) => x + y, 0) / Math.max(1, v.length);
  return { decision, st, bs, score: mean(bs), ref: mean(as), last, spill };
}

function gate(ctx, base, cand, explained, opts, screenTokens, fastRef) {
  const i = ctx.at;
  const regime = ctx.regimes[i];
  const target = regime.target;
  const ref = ctx.scores[i];
  const sigma = sigmaOf(ctx, i);
  const baseSpills = ctx.spillsByRegime[i] || ctx.baseSpills;
  const info = { phase: "full", ref_kind: "anchor", ref_age: ctx.evaluated - 1 - ctx.anchorAt[i], drift_pct: ctx.driftPct[i], pairs: 0 };
  const out = (status, score, refScore, m, extra) => {
    const r = Object.assign(trialRecord(base.knob, base.value, status, score, refScore, m), { stage: base.stage }, info, extra || {});
    emit(ctx, "trial", {
      regime_index: i,
      knob: base.knob,
      value: base.value,
      status,
      reason: r.reason,
      phase: r.phase,
      gain_pct: r.gain_pct,
      evaluated: ctx.evaluated,
      skipped: ctx.skipped,
      scores: status === "accepted" ? ctx.scores.slice() : undefined,
    });
    journal(ctx, Object.assign({ kind: "trial", sig: base.sig }, r));
    return record(ctx, r);
  };
  if (screenTokens && fastRef != null && fastRef > 0) {
    const fast = measureRegimeTokens(regime, ctx, screenTokens);
    const fastScore = scoreOf(fast, target);
    const sx = { phase: "screen", ref_kind: "fast_anchor", ref_age: ctx.evaluated - 1 - ctx.fastRef[i].at, fast_screen: true };
    const sp = newSpill(baseSpills, fast.spills_by_family);
    if (sp) {
      note(ctx, `rejected ${base.knob}=${base.value}: ${spillReason(sp)}`);
      return out("spill", fastScore, fastRef, fast, Object.assign(sx, { reason: spillReason(sp) }));
    }
    if (fastScore < fastRef * (1 - Math.max(0.03, 3 * sigma))) {
      return out("rejected", fastScore, fastRef, fast, Object.assign(sx, { reason: "fast screen regression" }));
    }
  }
  const b1 = measureRegime(regime, ctx);
  let score = scoreOf(b1, target);
  const sp = newSpill(baseSpills, b1.spills_by_family);
  if (sp) {
    note(ctx, `rejected ${base.knob}=${base.value}: ${spillReason(sp)}`);
    return out("spill", score, ref, b1, { reason: spillReason(sp) });
  }
  if (score < ref * (1 - Math.max(0.02, 2 * sigma))) return out("rejected", score, ref, b1, { reason: "clear regression" });
  if (!(score > ref * (1 - 0.5 * sigma))) return out("rejected", score, ref, b1, { reason: "no gain" });
  // Parity is cheap: check it before paired legs.
  if (ctx.parity != null && !idsEqual(ctx.parity, parityOf(ctx))) {
    const status = opts.precision ? "quality" : "parity";
    const r = out(status, score, ref, b1, { reason: "output changed" });
    if (opts.precision) ctx.pending.push(r);
    note(ctx, `rejected ${base.knob}=${base.value}: greedy token_ids mismatch (${ref.toFixed(1)} -> ${score.toFixed(1)} tok/s ${target}, +${r.gain_pct.toFixed(2)}%)`);
    return r;
  }
  let refScore = ref;
  let last = b1;
  let samples = [score];
  if (ctx.config.abba !== false) {
    const c = confirm(ctx, cand, regime, baseSpills);
    const pinfo = { phase: "confirm", pairs: c.st ? c.st.n : 0 };
    if (c.st) Object.assign(pinfo, { ci_lo_pct: pctOf(c.st.lo), ci_hi_pct: pctOf(c.st.hi) });
    if (c.st && c.decision === "accept") pinfo.gain_pct = pctOf(c.st.m);
    Object.assign(info, pinfo);
    if (c.spill) {
      note(ctx, `rejected ${base.knob}=${base.value}: ${spillReason(c.spill)} on confirm`);
      return out("spill", c.score, c.ref, c.last || b1, { reason: spillReason(c.spill) });
    }
    if (c.last) last = c.last;
    if (c.decision !== "accept") {
      const reason = c.decision === "reject" ? "confirmed below min gain" : "inconclusive";
      return out("rejected", c.score, c.ref, last, { reason });
    }
    score = c.score;
    refScore = c.ref;
    samples = c.bs;
  } else if (!(score > ref * (1 + ctx.minGain))) {
    return out("rejected", score, ref, b1, { reason: "no gain" });
  }
  if (opts.precision && ctx.parity == null) {
    const r = out("quality", score, refScore, last, { reason: "parity unavailable for precision knob" });
    ctx.pending.push(r);
    note(ctx, `deferred ${base.knob}=${base.value}: parity disabled; needs quality gate (+${r.gain_pct.toFixed(2)}%)`);
    return r;
  }
  const guards = guardCheck(ctx, explained, cand, opts);
  const skippedGuards = guards.results.filter((g) => g.skipped).length;
  if (!guards.ok) {
    const gx = { phase: "guard", skipped_guards: skippedGuards, guards: guards.results.map((g) => Object.assign({}, g, { metrics: undefined })) };
    if (guards.spillFailed) {
      note(ctx, `rejected ${base.knob}=${base.value}: guard ${guards.spillFailed.label} ${guards.spillFailed.reason}`);
      return out("spill", score, refScore, last, Object.assign(gx, { reason: `guard ${guards.spillFailed.label} ${guards.spillFailed.reason}` }));
    }
    note(ctx, `rejected ${base.knob}=${base.value}: guard ${guards.failed.label} regressed ${guards.failed.delta_pct.toFixed(2)}%`);
    return out("regression", score, refScore, last, Object.assign(gx, { reason: `guard ${guards.failed.label} regressed` }));
  }
  info.skipped_guards = skippedGuards;
  const r = Object.assign(trialRecord(base.knob, base.value, "accepted", score, refScore, last), { stage: base.stage }, info);
  accept(ctx, cand, explained, last, guards, r, base, samples);
  return out("accepted", score, refScore, last, { skipped_guards: skippedGuards });
}

// `cand` with the drafter shape the server settled on.
function settled(ctx, cand) {
  if (!ctx.live || recipeKey(ctx.live) !== recipeKey(cand)) return cand;
  return withFields(cand, { draft_shape: ctx.live.draft_shape });
}

function accept(ctx, cand, explained, metrics, guards, r, base, samples) {
  ctx.best = settled(ctx, cand);
  ctx.bestVer += 1;
  if (base.stage === "draft") ctx.draftTuned = true;
  if (ctx.liveDraftFallbacks != null) ctx.bestDraftFallbacks = ctx.liveDraftFallbacks;
  ctx.metrics = metrics;
  ctx.regimeMetrics[ctx.at] = metrics;
  ctx.regimeMetricsVer[ctx.at] = ctx.bestVer;
  rebase(ctx, ctx.at, samples.slice(-REF_HISTORY_MAX), metrics);
  for (const g of guards.results) {
    if (g.skipped) continue;
    if (g.index < 0) {
      ctx.userGuards[g.user] = g.score;
      ctx.userGuardSpills[g.user] = (g.metrics && g.metrics.spills_by_family) || {};
      ctx.userGuardAt = ctx.evaluated;
      continue;
    }
    rebase(ctx, g.index, [g.score], g.metrics);
    if (g.metrics) {
      ctx.regimeMetrics[g.index] = g.metrics;
      ctx.regimeMetricsVer[g.index] = ctx.bestVer;
    }
  }
  if (explained) {
    ctx.bestExplain = explained;
    ctx.bestFallbacks = fallbackInfo(explained).count;
    ctx.bestSig = base.sig || ctx.bestSig;
    const tagged = ctx.liveLowered && ctx.liveLowered.key === recipeKey(cand) ? ctx.liveLowered.rep : null;
    const full = explainAsk(ctx) === ctx.lowerAsk ? explained : tagged || lowerAsk(ctx, cand, true);
    ctx.bestFullFallbacks = fallbackInfo(full).count;
  } else refreshBestPlan(ctx);
  const row = {
    knob: base.knob,
    value: base.value,
    stage: base.stage,
    regime: ctx.regimes[ctx.at] ? ctx.regimes[ctx.at].label : null,
    gain_pct: r.gain_pct,
  };
  ctx.accepted.push(row);
  journal(ctx, Object.assign({ kind: "accept", best: ctx.best }, row));
  note(ctx, `accepted ${base.knob}=${base.value}: +${r.gain_pct.toFixed(2)}%`);
  try {
    anchor(ctx, ctx.at);
  } catch (e) {
    if (!(e instanceof BudgetError)) throw e;
  }
}

// Reads the best plan, signature and phase-matched fallbacks.
function refreshBestPlan(ctx) {
  ctx.bestExplain = lowerAsk(ctx, ctx.best, true);
  ctx.bestFullFallbacks = fallbackInfo(ctx.bestExplain).count;
  if (ctx.best.draft_shape != null) {
    const dex = timedCall(ctx, () => {
      spend(ctx, 0, 0);
      return host(
        "explain",
        withTimeout(ctx, Object.assign({ recipe: {}, draft: { shape: ctx.best.draft_shape } }, ctx.lowerAsk)),
      );
    });
    ctx.bestDraftFallbacks = fallbackInfo(dex && dex.draft).count;
  }
  const ex = explainAsk(ctx) === ctx.lowerAsk ? ctx.bestExplain : lowerAsk(ctx, ctx.best);
  ctx.bestSig = explainSig(ex, ctx.best);
  ctx.bestFallbacks = fallbackInfo(ex).count;
  ctx.seen.add(ctx.bestSig);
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
  const named = (ctx.config.knobs || []).includes("launch.graphs");
  for (const key of Object.keys(launch)) {
    if (typeof launch[key] !== "boolean") continue;
    // Graphs off is a known loss on ranked servers.
    if (key === "graphs" && launch[key] === true && ctx.schema.ranked && !named) continue;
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

// Values outward from `current`: up side, then down side.
function outward(vals, current) {
  if (typeof current !== "number") return vals.map((v) => ({ v, side: 1 }));
  const up = vals.filter((v) => v > current).sort((a, b) => a - b);
  const down = vals.filter((v) => v < current).sort((a, b) => b - a);
  return up.map((v) => ({ v, side: 1 })).concat(down.map((v) => ({ v, side: -1 })));
}

function twinKeys(knob) {
  const group = TWINS.find((g) => g.includes(knob.kernel));
  return group ? group.filter((k) => k !== knob.kernel).map((k) => knobKey(k, knob.name)) : [];
}

// One knob over its candidate values, at the span of the active regime.
function sweepKnob(ctx, knob, regime, opts) {
  const spot = opts.engine ? knob.key : spanKey(knob.key, regime, ctx);
  const done = `${opts.stage}:${spot}`;
  if (ctx.resumeDone.delete(done)) return false;
  const cfgStop =
    ctx.config.args && typeof ctx.config.args.early_stop === "number"
      ? Math.max(1, Math.floor(ctx.config.args.early_stop))
      : DEFAULT_EARLY_STOP;
  const cap = opts.stage === "shape" ? hotspotCap(ctx, knob) : MAX_CANDIDATES;
  const stopAfter = opts.stage === "shape" ? Math.min(cap, cfgStop) : MAX_CANDIDATES;
  let vals = candidateValues(knob, cap);
  const twin = ctx.twins.get(knob.key);
  if (twin != null && twin !== knob.current && twin >= knob.least && twin <= knob.most) {
    vals = [twin].concat(vals.filter((v) => v !== twin));
  }
  if (!opts.engine) vals = prefilterCandidates(ctx, knob, spot, ctx.bestSig, opts.stage, vals);
  let order = outward(vals, knob.current);
  if (twin != null && vals[0] === twin) order = [{ v: twin, side: 0 }].concat(order.filter((o) => o.v !== twin));
  let won = false;
  let misses = 0;
  const clear = { "-1": 0, 0: 0, 1: 0 };
  for (const { v: val, side } of order) {
    if (budgetLeft(ctx) <= 0) break;
    if (opts.stage === "shape" && misses >= stopAfter) break;
    if (side !== 0 && clear[side] >= 2 && typeof knob.current === "number") continue;
    const shape = withKnob(ctx.best.shape, spot, val);
    const r = trial(ctx, spot, val, withFields(ctx.best, { shape }), opts);
    if (!r) break;
    if (r.status === "noop" || r.status === "fallback" || r.status === "invalid") continue;
    const bad = r.reason === "clear regression" || r.reason === "fast screen regression";
    clear[side] = bad ? clear[side] + 1 : 0;
    if (r.status === "accepted") {
      won = true;
      knob.current = val;
      misses = 0;
      for (const k of twinKeys(knob)) ctx.twins.set(k, val);
    } else {
      misses += 1;
    }
  }
  if (budgetLeft(ctx) > 0) journal(ctx, { kind: "tried", key: done });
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
function prefilterCandidates(ctx, knob, spot, baseSig, stage, values) {
  const st = stage || "shape";
  const localSeen = new Set([baseSig]);
  const valid = [];
  for (const val of values || candidateValues(knob)) {
    checkCancel(ctx);
    const cand = withFields(ctx.best, { shape: withKnob(ctx.best.shape, spot, val) });
    let ex;
    try {
      ex = lowerAsk(ctx, cand);
    } catch (e) {
      if (e instanceof BudgetError || e instanceof CancelError) throw e;
      skip(ctx, st, spot, val, "invalid", e.message);
      continue;
    }
    if (fallbackInfo(ex).count > ctx.bestFallbacks) {
      skip(ctx, st, spot, val, "fallback");
      continue;
    }
    const sig = explainSig(ex, cand);
    if (ctx.seen.has(sig) || localSeen.has(sig)) {
      skip(ctx, st, spot, val, "noop");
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
  const baseSig = ctx.bestSig;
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
    checkCancel(ctx);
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
      if (e instanceof BudgetError || e instanceof CancelError) throw e;
      skip(ctx, "shape", label, pairs.length, "invalid", e.message);
      continue;
    }
    if (fallbackInfo(ex).count > ctx.bestFallbacks) {
      skip(ctx, "shape", label, pairs.length, "fallback");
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
    checkCancel(ctx);
    ctx.evaluated += 1;
    let applied;
    try {
      applied = send(ctx, cand);
    } catch (e) {
      if (isFatalReloadError(e) || e instanceof BudgetError || e instanceof CancelError) throw e;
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
    let fb;
    try {
      fb = fallbackGate(ctx, cand, applied, ex);
    } catch (e) {
      if (isFatalReloadError(e) || e instanceof BudgetError || e instanceof CancelError) throw e;
      skip(ctx, "shape", label, pairs.length, "invalid", e.message);
      continue;
    }
    if (fb) {
      skip(ctx, "shape", label, pairs.length, "fallback", fb);
      continue;
    }
    let m;
    try {
      m = measureRegime(regime, ctx);
    } catch (e) {
      if (isFatalReloadError(e) || e instanceof BudgetError || e instanceof CancelError) throw e;
      sendChecked(ctx, ctx.best, "restore best after bundle measure error");
      throw e;
    }
    const mSpent = spentByFamily(m.spent).byFamily;
    for (const p of pairs) {
      p.g.measured += 1;
      const spilled = p.g.fams.some((f) => {
        const key = spillKey(f);
        return spillValue(m.spills_by_family, key) > spillValue(baseSpills, key);
      });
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
    most = Math.min(k.most, hasDef ? Math.max(k.default * 16, 16777216) : 16777216);
    candidates = ENGINE_BYTES_GRID.slice();
  } else if (/_width$/.test(name)) {
    most = Math.min(k.most, hasDef ? Math.max(k.default * 4, 8192) : 8192);
    candidates = ENGINE_WIDTH_GRID.slice();
  } else if (/(^|_)mib$/.test(name) || /_mb$/.test(name)) {
    if (k.kernel === "cuda_l2_persist") {
      most = Math.min(k.most, 64);
      candidates = ENGINE_L2_MIB_GRID.slice();
    } else if (k.kernel === "l2_strip") {
      most = Math.min(k.most, 256);
      candidates = ENGINE_L2_STRIP_MIB_GRID.slice();
    } else {
      most = Math.min(k.most, hasDef ? Math.max(k.default * 8, 4096) : 4096);
      candidates = ENGINE_MIB_GRID.slice();
    }
  } else if (/_chunk$/.test(name)) {
    most = Math.min(k.most, hasDef ? Math.max(k.default * 8, 4096) : 4096);
    candidates = ENGINE_CHUNK_GRID.slice();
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
    const key = knobKey(k.kernel, k.name);
    if (!kinds.includes(k.kernel) && !ENGINE_KEYS.includes(key)) continue;
    const explicit = filters.length > 0 && filters.some((f) => key === f || k.kernel === f);
    if (filters.length > 0 && !explicit) continue;
    if (ENGINE_UNSAFE.has(key) && !explicit) continue;
    if (k.kernel === "spec" && !explicit && (!ctx.drafted || !k.live)) continue;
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

// Whether a ranked communicator family runs at all.
function commActive(ctx, kernel) {
  if (!/_sum$/.test(kernel)) return true;
  const fams = Array.from(spentByFamily(ctx.metrics && ctx.metrics.spent).byFamily.keys());
  if (fams.some((f) => familyMatches(f, kernel))) return true;
  if (typeof ctx.sums === "string" && ctx.sums) {
    const s = ctx.sums.toLowerCase();
    if (s !== "auto") return s.startsWith(kernel.replace(/_sum$/, ""));
  }
  return !fams.some((f) => /^(arx|grid|p2p)_sum(_|:|$)|^tessera_arx(_|:|$)/.test(f));
}

// Whether a backend-specific engine family matches the server backend.
function engineBackendActive(ctx, kernel) {
  const backend = String((ctx.schema && ctx.schema.backend) || "").toLowerCase();
  if (!backend) return true;
  if (kernel.startsWith("cuda_")) return backend === "cuda";
  if (kernel.startsWith("metal_")) return backend === "metal";
  return true;
}

function stageEngine(ctx, filters) {
  for (const knob of engineKnobs(ctx, filters)) {
    if (budgetLeft(ctx) <= 0) break;
    if (!engineBackendActive(ctx, knob.kernel) && !filters.includes(knob.key) && !filters.includes(knob.kernel)) continue;
    if (!commActive(ctx, knob.kernel) && !filters.includes(knob.key)) continue;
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
  // Candidates start from the drafter shape the best really runs.
  sendChecked(ctx, ctx.best, "restore best for draft stage");
  ctx.best = settled(ctx, ctx.best);
  const ex = timedCall(ctx, () => {
    spend(ctx, 0, 0);
    return host("explain", withTimeout(ctx, Object.assign({ recipe: {}, draft: { shape: ctx.best.draft_shape } }, ctx.lowerAsk)));
  });
  const draftFilters = (filters || []).map((f) => (f.startsWith("draft.") ? f.slice("draft.".length) : f));
  for (const knob of activeKnobs(ctx.schema, ex.draft, draftFilters, "decode", block)) {
    const label = `draft.${knob.key}`;
    const lossyState = checkLossy(ctx, knob, filters, label);
    if (lossyState === "skip") continue;
    const opts = lossyState === "precision" ? { stage: "draft", precision: true } : { stage: "draft" };
    for (const val of candidateValues(knob)) {
      if (budgetLeft(ctx) <= 0) return;
      const draft_shape = withKnob(ctx.best.draft_shape, knob.key, val);
      const custom = modeOf(ctx.best) === null ? null : true;
      if (!trial(ctx, label, val, withFields(ctx.best, { draft_shape, draft_custom: custom }), opts)) return;
    }
  }
}

function overlayOf(ctx) {
  if (!ctx || ctx.accepted.length === 0 || ctx.rolledBack) return null;
  const lower = changed(ctx.start, ctx.best);
  const serve = {};
  if (lower.pins) {
    serve.kv_dtype = lower.pins.kept;
    delete lower.pins;
  }
  const out = {};
  if (Object.keys(lower).length > 0) out.lower = lower;
  if (Object.keys(serve).length > 0) out.serve = serve;
  const b = ctx.best;
  // A mode change pins the drafter even when the shape matches.
  const moved = modeOf(b) !== modeOf(ctx.start) || !same(b.draft_shape, ctx.start.draft_shape);
  if (b.draft_shape != null && modeOf(b) !== false && moved) out.draft = { lower: { shape: b.draft_shape } };
  return Object.keys(out).length > 0 ? out : null;
}

function guardStatsOf(ctx) {
  let spill_blocks = 0;
  let parity_blocks = 0;
  let regression_blocks = 0;
  for (const t of (ctx && ctx.trials) || []) {
    if (t.status === "spill") spill_blocks += 1;
    else if (t.status === "parity" || t.status === "quality") parity_blocks += 1;
    else if (t.status === "regression") regression_blocks += 1;
  }
  return {
    parity_enabled: ctx && ctx.parity !== undefined ? ctx.parity != null : null,
    spill_blocks,
    parity_blocks,
    regression_blocks,
  };
}

function metaOf(ctx) {
  const s = (ctx && ctx.schema) || {};
  const c = (ctx && ctx.config) || {};
  const head = sessionHeader(ctx);
  const version =
    typeof s.tesserax_version === "string" && s.tesserax_version
      ? s.tesserax_version
      : typeof c.tesserax_version === "string" && c.tesserax_version
        ? c.tesserax_version
        : typeof s.build === "string"
          ? s.build.split("+")[0]
          : null;
  return {
    backend: typeof s.backend === "string" ? s.backend : null,
    chip: typeof s.chip === "string" ? s.chip : null,
    vram_bytes: typeof s.vram_bytes === "number" ? s.vram_bytes : null,
    tesserax_version: version,
    base_hash: head.base_hash || hashOf(JSON.stringify(ctx.start)),
    schema_hash: head.schema_hash,
  };
}

function save(ctx) {
  const lower = changed(ctx.start, ctx.best);
  const serve = {};
  if (lower.pins) {
    serve.kv_dtype = lower.pins.kept;
    delete lower.pins;
  }
  const ask = { lower, serve };
  const b = ctx.best;
  // A mode change pins the drafter even when the shape matches.
  const moved = modeOf(b) !== modeOf(ctx.start) || !same(b.draft_shape, ctx.start.draft_shape);
  if (b.draft_shape != null && modeOf(b) !== false && moved) ask.draft = { lower: { shape: b.draft_shape } };
  ctx.saved = host("save", ask);
  return ctx.saved;
}

function newContext(config, schema, current, baseExplain, startedS) {
  const start = tunedOf(current && current.recipe);
  start.draft_shape = draftShapeOf(current);
  start.draft_custom = start.draft_shape != null && typeof current.draft_custom === "boolean" ? current.draft_custom : null;
  const { all, primary } = regimesOf(config, schema);
  const args = config.args || {};
  const num = (k, d) => (typeof args[k] === "number" && args[k] > 0 ? args[k] : d);
  const ranked = Boolean(schema.ranked);
  const bestSig = baseExplain ? explainSig(baseExplain, start) : null;
  return {
    config,
    schema,
    regimes: all,
    at: primary,
    start,
    best: start,
    bestVer: 0,
    live: start,
    draftTuned: false,
    phase: "setup",
    exhausted: false,
    rolledBack: false,
    rejected: null,
    guardStart: [],
    reloadS: 0,
    measureS: 0,
    bestDraftFallbacks: fallbackInfo(baseExplain && baseExplain.draft).count,
    hasDraft: start.draft_shape != null || Boolean(schema.draft),
    startExplain: baseExplain,
    lowerAsk: lowerRows(config, all, schema),
    bestExplain: baseExplain,
    bestFallbacks: fallbackInfo(baseExplain).count,
    bestFullFallbacks: fallbackInfo(baseExplain).count,
    bestSig,
    seen: new Set(bestSig ? [bestSig] : []),
    trials: [],
    accepted: [],
    pending: [],
    quarantined: [],
    noise: all.map(() => 0),
    noiseSamples: 1,
    scores: all.map(() => 0),
    boot: all.map(() => 0),
    anchors: all.map(() => []),
    anchorAt: all.map(() => 0),
    pairLogs: all.map(() => []),
    sigmaPair: all.map(() => 0),
    driftPct: all.map(() => 0),
    reloadPenalty: all.map(() => null),
    anchorEvery: Math.floor(num("anchor_every", ranked ? 4 : 6)),
    confirmMax: Math.min(11, Math.max(3, Math.floor(num("confirm_max", ranked ? 6 : 4)))),
    minGain: num("min_gain", MIN_GAIN),
    noopSkipped: 0,
    twins: new Map(),
    resumeDone: new Set(),
    journal: config.journal || null,
    fastRef: all.map(() => null),
    regimeMetrics: all.map(() => null),
    regimeMetricsVer: all.map(() => -1),
    spillsByRegime: all.map(() => ({})),
    userGuards: [],
    userGuardSpills: [],
    userGuardAt: 0,
    reloads: 0,
    measures: 0,
    startedS: startedS != null ? startedS : clock(),
    evaluated: 0,
    skipped: 0,
    skipNoteAt: 0,
    maxTrials: config.max_trials,
    budgetCap: null,
    maxDrop: config.args && typeof config.args.guard_max_drop === "number" ? config.args.guard_max_drop : DEFAULT_GUARD_MAX_DROP,
  };
}

function lowerRows(config, regimes, schema) {
  const rows = new Set(explainRows(config));
  const width = verifyWidth(schema);
  if (width > 1) {
    for (const r of Array.from(rows)) rows.add(r * width);
  }
  let prefill = explainPrefillRows(config);
  for (const r of regimes) {
    if (r.target === "prefill") prefill = Math.max(prefill, r.prompt_tokens);
    else {
      rows.add(r.streams);
      if (width > 1) rows.add(r.streams * width);
    }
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

function noiseSamplesOf(ctx) {
  const argN = ctx.config.args && typeof ctx.config.args.noise_samples === "number" ? ctx.config.args.noise_samples : null;
  if (ctx.config.profile_only) return 1;
  if (argN != null) return Math.max(1, Math.min(7, Math.floor(argN)));
  return ctx.schema.ranked ? 3 : 1;
}

function calibrateBaselines(ctx, firstPass) {
  const samples = noiseSamplesOf(ctx);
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
    rows.sort((a, b) => a.score - b.score);
    const medScore = median(vals);
    ctx.boot[i] = medScore;
    for (let k = 0; k < vals.length; k++) pushAnchor(ctx, i, vals[k], all[i][k], true);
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

// Forces one reload so baseline A legs match reloaded B legs.
function reloadBaseline(ctx, before) {
  ctx.prePenalty = before.map((m, i) => scoreOf(m, ctx.regimes[i].target));
  const was = ctx.live;
  const applied = applyOnce(ctx, was, {}, null, true);
  if (applied.error) throw new Error(`forced reload failed: ${applied.error}`);
  // The baseline diff base must be what the reload settled on.
  if (!sameState(ctx.live, was)) throw new Error("forced reload settled on a different recipe");
  return baselineScores(ctx);
}

function notePenalty(ctx) {
  const parts = [];
  for (let i = 0; i < ctx.regimes.length; i++) {
    const pre = ctx.prePenalty[i];
    ctx.reloadPenalty[i] = pre > 0 ? ((ctx.scores[i] - pre) / pre) * 100 : 0;
    parts.push(`${ctx.regimes[i].label} ${ctx.reloadPenalty[i].toFixed(2)}%`);
  }
  note(ctx, `reload penalty: ${parts.join(", ")}`);
}

// FNV-1a hash of `text`, as hex.
function hashOf(text) {
  let h = 0x811c9dc5;
  for (let i = 0; i < text.length; i++) h = Math.imul(h ^ text.charCodeAt(i), 0x01000193) >>> 0;
  return h.toString(16);
}

// Schema fields that do not move with the live recipe.
const SCHEMA_BOUND = ["knobs", "rules", "sites", "layouts", "forms", "prefill_rows", "slots", "layers", "reload_mode", "draft"];
const HEAD_BOUND = ["model", "device", "ranked", "world_size", "build", "base_hash", "regimes", "primary", "guards", "stages", "knobs", "schema_hash", "policy"];
const TRIAL_STATUSES = new Set(["accepted", "rejected", "spill", "parity", "quality", "regression", "bundle"]);

function finalPairCount(ctx) {
  return Math.max(1, Math.floor(numArg(ctx, "final_pairs", 3)));
}

// Every option that changes what a trial or final gate decides.
function policyOf(ctx) {
  const a = ctx.config.args || {};
  const ranked = Boolean(ctx.schema && ctx.schema.ranked);
  return {
    min_gain: ctx.minGain,
    guard_max_drop: ctx.maxDrop,
    confirm_max: ctx.confirmMax,
    abba: ctx.config.abba !== false,
    final_pairs: finalPairCount(ctx),
    fast_screen: a.fast_screen !== false,
    anchor_every: ctx.anchorEvery,
    noise_samples: noiseSamplesOf(ctx),
    strict_final: a.strict_final === true,
    scope_rows: Boolean(ctx.config.scope_rows),
    allow_lossy: a.allow_lossy === true || a.allow_lossy === "true" || a.allow_lossy === "1",
    tokens: ctx.config.tokens,
    warm_tokens: numArg(ctx, "warm_tokens", ranked ? 16 : 4),
    early_stop: numArg(ctx, "early_stop", DEFAULT_EARLY_STOP),
    max_trials: ctx.maxTrials != null ? ctx.maxTrials : null,
    prompts: hashOf(JSON.stringify([a.prompts || null, Boolean(a.reuse_prefix)])),
  };
}

function sessionHeader(ctx) {
  const s = ctx.schema;
  const c = ctx.config;
  const bound = SCHEMA_BOUND.map((k) => (s[k] === undefined ? null : s[k]));
  return {
    kind: "header",
    v: 1,
    model: s.model,
    device: s.device,
    ranked: Boolean(s.ranked),
    world_size: typeof s.world_size === "number" ? s.world_size : null,
    build: typeof s.build === "string" ? s.build : null,
    base_hash: typeof c.base_text === "string" ? hashOf(c.base_text) : null,
    regimes: ctx.regimes.map((r) => r.label),
    primary: ctx.regimes[ctx.at].label,
    guards: (c.guards || []).map(guardLabel),
    stages: ctx.stages || [],
    knobs: c.knobs || [],
    schema_hash: hashOf(JSON.stringify(bound)),
    policy: policyOf(ctx),
    start: ctx.start,
  };
}

const isShape = (x) => Array.isArray(x) && x.every((e) => Array.isArray(e) && e.length === 2 && typeof e[0] === "string");
const isState = (x) =>
  Boolean(x && typeof x === "object" && isShape(x.shape) && Array.isArray(x.barred)) &&
  (x.draft_shape === null || isShape(x.draft_shape)) &&
  (x.draft_custom === null || typeof x.draft_custom === "boolean");

// Checks that one replayed knob+value matches bound schema & policy.
function replayKnobOk(ctx, spot, val) {
  if (!Number.isInteger(val)) return false;
  if (!ctx || !ctx.schema) return true;
  const rm = /,rows=(\d+)\.\.(\d+)$/.exec(spot);
  let base = spot;
  if (rm) {
    const lo = Number(rm[1]);
    const hi = Number(rm[2]);
    if (!(lo >= 1 && lo <= hi)) return false;
    base = spot.slice(0, rm.index);
  }
  const meta = (ctx.schema.knobs || []).find((k) => knobKey(k.kernel, k.name) === base);
  if (!meta) return false;
  if (typeof meta.least === "number" && val < meta.least) return false;
  if (typeof meta.most === "number" && val > meta.most) return false;
  const knob = { key: base, name: meta.name, lossy: Boolean(meta.lossy) };
  if (isLossyKnob(knob) && !lossyAllowed(knob, ctx.config && ctx.config.knobs, ctx.config)) return false;
  return true;
}

// Exact expected next state for one legal accept step.
function expectedAccept(prev, stage, knob, value, ctx) {
  if (stage === "rules") {
    if (knob === "favor" && (typeof value === "string" || value === null)) {
      const rules = ctx && ctx.schema && Array.isArray(ctx.schema.rules) ? ctx.schema.rules : null;
      if (value !== null && rules && !rules.some((r) => (typeof r === "string" ? r : r && r.name) === value)) return null;
      return withFields(prev, { favor: value });
    }
    if (knob === "barred" && typeof value === "string" && value.length > 0 && !prev.barred.includes(value)) {
      return withFields(prev, { barred: prev.barred.concat([value]) });
    }
    return null;
  }
  if (stage === "launch") {
    if (knob === "compute" && COMPUTE.includes(value)) return withFields(prev, { compute: value });
    if (knob.startsWith("launch.") && knob.length > 7 && typeof value === "boolean") {
      const key = knob.slice(7);
      if (prev.launch && typeof prev.launch[key] !== "boolean") return null;
      return withFields(prev, { launch: Object.assign({}, prev.launch || {}, { [key]: value }) });
    }
    return null;
  }
  if (stage === "kept") {
    if (knob === "kv_dtype" && KEPT_FORMS.includes(value) && prev.pins) {
      return withFields(prev, { pins: Object.assign({}, prev.pins, { kept: value }) });
    }
    return null;
  }
  if (stage === "shape" || stage === "engine") {
    if (typeof value === "number" && Number.isFinite(value) && !knob.includes("+")) {
      if (!replayKnobOk(ctx, knob, value)) return null;
      return withFields(prev, { shape: withKnob(prev.shape, knob, value) });
    }
    const parts = knob.split("+").map((p) => [p.slice(0, p.lastIndexOf("=")), Number(p.slice(p.lastIndexOf("=") + 1))]);
    if (parts.length > 1 && value === parts.length && parts.every(([k, v]) => k && Number.isFinite(v) && replayKnobOk(ctx, k, v))) {
      let sh = prev.shape;
      for (const [k, v] of parts) sh = withKnob(sh, k, v);
      return withFields(prev, { shape: sh });
    }
    return null;
  }
  if (stage === "draft") {
    if (!knob.startsWith("draft.") || typeof value !== "number" || !Number.isFinite(value) || prev.draft_shape == null) return null;
    const base = knob.slice(6);
    if (!replayKnobOk(ctx, base, value)) return null;
    return withFields(prev, {
      draft_shape: withKnob(prev.draft_shape, base, value),
      draft_custom: modeOf(prev) === null ? null : true,
    });
  }
  return null;
}

// One accept record: typed, exact delta from `prev`.
function acceptOk(prev, rec, stages, ctx) {
  const b = rec.best;
  if (!isState(b) || typeof rec.knob !== "string" || !Number.isFinite(rec.gain_pct) || rec.gain_pct < 0 || !stages.includes(rec.stage)) return false;
  const exp = expectedAccept(prev, rec.stage, rec.knob, rec.value, ctx);
  return exp != null && sameState(exp, b);
}

// Validates ordered typed records; returns the replayed best.
function checkRecords(head, lines, ctx) {
  let best = head.start;
  let at = 0;
  for (let n = 1; n < lines.length; n++) {
    const rec = lines[n];
    const bad = (why) => new Error(`resume journal record ${n + 1} ${why}`);
    if (!rec || typeof rec !== "object") throw bad("is not an object");
    if (rec.kind === "resume") {
      if (rec.at !== n) throw bad("has a wrong resume index");
      at = 0;
      continue;
    }
    const stage = rec.kind === "tried" && typeof rec.key === "string" ? rec.key.slice(0, rec.key.indexOf(":")) : rec.stage;
    const idx = head.stages.indexOf(stage);
    if (idx < 0) throw bad(`has unknown stage ${JSON.stringify(stage)}`);
    if (idx < at) throw bad("is out of stage order");
    at = idx;
    if (rec.kind === "tried") {
      const rest = rec.key.slice(stage.length + 1);
      if (!/^[^:+]+:[^:,+]+(?:,rows=\d+\.\.\d+)?$/.test(rest)) throw bad("has invalid knob key");
    } else if (rec.kind === "trial") {
      if (typeof rec.knob !== "string" || !TRIAL_STATUSES.has(rec.status)) throw bad("is not a trial");
      if (!(rec.sig === undefined || typeof rec.sig === "string")) throw bad("has a bad signature");
    } else if (rec.kind === "accept") {
      if (!acceptOk(best, rec, head.stages, ctx)) throw bad("is not a legal accept");
      best = rec.best;
    } else throw bad(`has unknown kind ${JSON.stringify(rec.kind)}`);
  }
  return best;
}

// Reads and checks a resume journal. Mutates nothing, on host or ctx.
function resumeRead(ctx) {
  if (!ctx.journal || !ctx.config.resume) return null;
  const got = host("journal_read", null) || {};
  const lines = Array.isArray(got.records) ? got.records : [];
  if (lines.length === 0) return null;
  const head = lines[0];
  const want = sessionHeader(ctx);
  if (!head || head.kind !== "header" || head.v !== 1) throw new Error("resume journal has no v1 session header");
  for (const k of HEAD_BOUND) {
    if (!same(head[k], want[k])) throw new Error(`resume journal ${k} ${JSON.stringify(head[k])} != ${JSON.stringify(want[k])}`);
  }
  if (!isState(head.start)) throw new Error("resume journal start is not a recipe");
  checkRecords(head, lines, ctx);
  const known = [head.start].concat(lines.filter((r) => r.kind === "accept").map((r) => r.best));
  if (!known.some((k) => sameState(ctx.live, k))) throw new Error("live recipe is neither the journal start nor a replayed best");
  return { head, lines, bytes: got.bytes, digest: got.digest };
}

// Locks greedy output on what runs now, unless non-deterministic.
function lockParity(ctx) {
  ctx.parity = parityOf(ctx);
  if (ctx.parity != null && !idsEqual(ctx.parity, parityOf(ctx))) {
    ctx.parity = null;
    note(ctx, "baseline greedy token_ids are non-deterministic; skipping parity guard");
  }
}

// Commits a checked journal, then replays it from parity on start.
function resumeApply(ctx, replay) {
  const { head, lines } = replay;
  host("journal_commit", { records: lines.length, bytes: replay.bytes, digest: replay.digest });
  journal(ctx, { kind: "resume", at: lines.length });
  ctx.start = head.start;
  ctx.best = head.start;
  for (const rec of lines) {
    if (rec.kind === "trial" && rec.sig) ctx.seen.add(rec.sig);
    else if (rec.kind === "tried") ctx.resumeDone.add(rec.key);
    else if (rec.kind === "accept") {
      ctx.best = rec.best;
      ctx.accepted.push({ knob: rec.knob, value: rec.value, stage: rec.stage, regime: rec.regime || null, gain_pct: rec.gain_pct });
    }
  }
  note(ctx, `resumed ${lines.length} journal lines: ${ctx.accepted.length} accepted, ${ctx.resumeDone.size} knobs done`);
  // Parity comes from the original start, never from a replayed winner.
  sendChecked(ctx, ctx.start, "apply journal start for parity");
  ctx.startExplain = lowerAsk(ctx, ctx.start, true);
  lockParity(ctx);
  if (sameState(ctx.start, ctx.best)) return;
  ctx.bestVer += 1;
  sendChecked(ctx, ctx.best, "apply resumed best");
  if (ctx.parity != null && !idsEqual(ctx.parity, parityOf(ctx))) {
    restoreStart(ctx, "restore start after resumed parity mismatch");
    throw new Error("resumed best changes greedy output");
  }
  refreshBestPlan(ctx);
  for (let i = 0; i < ctx.regimes.length; i++) {
    ctx.anchors[i] = [];
    ctx.spillsByRegime[i] = {};
    ctx.regimeMetrics[i] = anchor(ctx, i);
    ctx.regimeMetricsVer[i] = ctx.bestVer;
    ctx.boot[i] = ctx.scores[i];
    ctx.driftPct[i] = 0;
  }
  ctx.metrics = ctx.regimeMetrics[ctx.at];
  measureUserGuards(ctx);
}

// Paired start versus best over every regime and user guard.
// Each leg is a fresh load, forced when the state already runs.
function finalPairs(ctx) {
  const n = finalPairCount(ctx);
  const guards = ctx.config.guards || [];
  const out = { a: [], b: [], ga: [], gb: [] };
  for (let p = 0; p < n; p++) {
    for (const isBest of p % 2 === 0 ? [true, false] : [false, true]) {
      checkCancel(ctx);
      freshLoad(ctx, isBest ? ctx.best : ctx.start, "final verification");
      (isBest ? out.b : out.a).push(baselineScores(ctx));
      (isBest ? out.gb : out.ga).push(guards.map((g) => measureRegime(g, ctx)));
    }
  }
  out.after = out.b[out.b.length - 1];
  out.start = out.a[out.a.length - 1];
  return out;
}

// Paired stats over valid legs. A bad leg fails, never scores zero.
// The first valid leg locks the unit for every pair.
function pairedRow(ctx, w, as, bs, sigma, priorN, spills) {
  const ratios = [];
  const toks = [];
  let failed = as.length !== bs.length;
  let unit = null;
  for (let k = 0; k < Math.min(as.length, bs.length); k++) {
    const [x, y] = [as[k], bs[k]];
    const [sa, sb] = [scoreOf(x, w.target), scoreOf(y, w.target)];
    const [ua, ub] = [regimeUnit(w, x), regimeUnit(w, y)];
    if (sa > 0 && sb > 0) unit = unit || ua;
    if (!(sa > 0 && sb > 0) || ua !== unit || ub !== unit) {
      failed = true;
      continue;
    }
    ratios.push(Math.log(sb / sa));
    if (unit === "step/s") toks.push(x.decode_tps > 0 && y.decode_tps > 0 ? Math.log(y.decode_tps / x.decode_tps) : -Infinity);
  }
  const st = pairStats(ratios, sigma, priorN);
  // Two-sided 90%, so the CI label is exact.
  const half = tCrit95(st.df) * st.se;
  const row = {
    n: st.n,
    unit: unit || regimeUnit(w, as[0]),
    before: median(as.map((x) => scoreOf(x, w.target))),
    after: median(bs.map((x) => scoreOf(x, w.target))),
    gain_pct: pctOf(st.m),
    ci_lo_pct: pctOf(st.m - half),
    ci_hi_pct: pctOf(st.m + half),
    paired: true,
    failed: failed || st.n === 0,
  };
  // Drafted legs must keep delivered tokens, not only verify steps.
  if (toks.length > 0) {
    row.delivered_pct = pctOf(toks.reduce((p, q) => p + q, 0) / toks.length);
    if (!(row.delivered_pct >= -100 * ctx.maxDrop)) row.failed = true;
  }
  if (spills) {
    // Compare B against A per pair so alternating spills cannot hide.
    let sp = null;
    for (let k = 0; k < Math.min(as.length, bs.length); k++) {
      sp = newSpill(as[k].spills_by_family, bs[k].spills_by_family);
      if (sp) break;
    }
    if (sp) Object.assign(row, { failed: true, reason: spillReason(sp) });
  }
  return row;
}

// One unpaired row: `a` then `b`, gated on units, delivery and spills.
function plainRow(ctx, w, a, b) {
  const [ua, ub] = [regimeUnit(w, a), regimeUnit(w, b)];
  const [sa, sb] = [scoreOf(a, w.target), scoreOf(b, w.target)];
  const sp = newSpill(a.spills_by_family, b.spills_by_family);
  const row = {
    unit: ua,
    before: sa,
    after: sb,
    gain_pct: sa > 0 ? ((sb - sa) / sa) * 100 : 0,
    paired: false,
    failed: !(sa > 0 && sb > 0) || ua !== ub || Boolean(sp),
  };
  if (ua !== ub) row.reason = `unit mismatch (${ua} vs ${ub})`;
  else if (sp) row.reason = spillReason(sp);
  if (!row.failed && ua === "step/s") {
    row.delivered_pct = a.decode_tps > 0 && b.decode_tps > 0 ? ((b.decode_tps - a.decode_tps) / a.decode_tps) * 100 : -100;
    if (!(row.delivered_pct >= -100 * ctx.maxDrop)) {
      row.failed = true;
      row.reason = `delivered tokens ${row.delivered_pct.toFixed(2)}%`;
    }
  }
  return row;
}

// Final rows for explicit `--guard` workloads.
// Without pairs, `gm` holds best runs against the startup runs.
function guardCard(ctx, paired, gm) {
  const pick = (runs, j) => runs.map((r) => r[j]);
  return (ctx.config.guards || []).map((g, j) => {
    let row = null;
    if (paired) row = pairedRow(ctx, g, pick(paired.ga, j), pick(paired.gb, j), 0, 0, true);
    else if (gm) row = plainRow(ctx, g, ctx.guardStart[j], gm[j]);
    return row && Object.assign({ guard: guardLabel(g) }, row);
  }).filter(Boolean);
}

// Restores start, keeping the rejected winner apart.
function rollback(ctx, v, gain, card) {
  ctx.rejected = { recipe: changed(ctx.start, ctx.best), draft: { shape: ctx.best.draft_shape, custom: modeOf(ctx.best) }, verdict: v, gain_pct: gain, best: null, scorecard: card };
  ctx.phase = "restore";
  sendChecked(ctx, ctx.start, "restore start after final check");
  ctx.best = ctx.start;
  ctx.bestExplain = ctx.startExplain;
  ctx.saved = null;
  ctx.rolledBack = true;
}

// Proven, inconclusive, regressed or unchanged; writes output only if kept.
function finalGate(ctx, card, paired, guardRows) {
  const c = card[ctx.at];
  const g = `${c.gain_pct >= 0 ? "+" : ""}${c.gain_pct.toFixed(2)}%`;
  if (ctx.accepted.length === 0) {
    ctx.finalVerdict = "unchanged";
    ctx.verdict = `no change accepted; final vs boot ${g} is drift (anchor drift ${ctx.driftPct[ctx.at].toFixed(2)}%)`;
    ctx.saved = null;
    note(ctx, ctx.verdict);
    note(ctx, "recipe unchanged, not written");
    return;
  }
  const ci = paired ? ` (90% CI ${c.ci_lo_pct.toFixed(2)}..${c.ci_hi_pct.toFixed(2)}%, ${c.n} pairs)` : " (no paired final check)";
  const md = 100 * ctx.maxDrop;
  const others = card.filter((_, i) => i !== ctx.at).concat(guardRows || []);
  // Observed drops veto with or without pairs.
  const bad = others.find((r) => r.failed || r.gain_pct < -md || (r.paired && r.ci_hi_pct < -md));
  let v = "inconclusive";
  if (bad || c.failed || (paired && c.ci_hi_pct < 0)) v = "regressed";
  else if (paired && c.n >= 2 && c.ci_lo_pct > 0) v = "proven";
  ctx.finalVerdict = v;
  const strict = Boolean(ctx.config.args && ctx.config.args.strict_final === true);
  if (v === "proven" || (v === "inconclusive" && !strict && c.gain_pct > 0)) {
    ctx.phase = "restore";
    sendChecked(ctx, ctx.best, "restore best after final check");
    ctx.verdict = `${v}: final ${g}${ci}`;
    save(ctx);
  } else {
    rollback(ctx, v, c.gain_pct, card);
    const who = bad ? ` (${bad.guard || bad.regime} ${bad.reason || `${bad.gain_pct.toFixed(2)}%`})` : "";
    ctx.verdict = `${v}: final ${g}${ci}${who}${strict ? ", strict_final" : ""}; restored start, output not written`;
  }
  note(ctx, ctx.verdict);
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
  const beforeNoop = ctx.noopSkipped;
  const reg = ctx.regimes[regimeIndex];
  note(ctx, `stage ${stage} (${index + 1}/${total})${reg ? ` ${reg.label}` : ""}`);
  emit(ctx, "stage_start", {
    stage,
    index,
    total,
    regime_index: regimeIndex,
    regime_label: reg ? reg.label : "",
  });
  freshAnchor(ctx, regimeIndex);
  fn();
  const kept = ctx.accepted.length - beforeAcc;
  const evald = ctx.evaluated - beforeEval;
  const skipped = ctx.skipped - beforeSkip;
  const noop = ctx.noopSkipped - beforeNoop;
  const same = noop > 0 ? `, skipped ${noop} identical plans` : "";
  note(ctx, `stage ${stage} done: ${kept} accepted, ${evald} measured, ${skipped} skipped${same}`);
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
    try {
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
            freshAnchor(ctx, at);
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
    } catch (e) {
      if (!(e instanceof BudgetError)) throw e;
      note(ctx, `search stopped: ${e.message}`);
      ctx.at = order[0];
      ctx.metrics = ctx.regimeMetrics[ctx.at] || ctx.before[ctx.at];
      break;
    }
  }
  ctx.budgetCap = null;
}

function regimeUnit(r, metrics) {
  return r.target !== "prefill" && metrics && metrics.step_rate != null ? "step/s" : "tok/s";
}

function scorecard(ctx, before, after, paired) {
  return ctx.regimes.map((r, i) => {
    const base = { regime: r.label, rows: r.rows, spills_before: before[i].spill_kernels, spills_after: after[i].spill_kernels };
    if (paired) {
      const legs = (runs) => runs.map((run) => run[i]);
      const a = scoreOf(before[i], r.target);
      return Object.assign(base, { boot: a }, pairedRow(ctx, r, legs(paired.a), legs(paired.b), sigmaOf(ctx, i), priorNOf(ctx, i), true));
    }
    return Object.assign(base, plainRow(ctx, r, before[i], after[i]));
  });
}

function elapsedS(ctx) {
  return clock() - ctx.startedS;
}

function sayCard(ctx, card, guardRows) {
  if (ctx.config.json || ctx.config.events_jsonl) return;
  if (ctx.config.ui) {
    if (!ctx.config.tern && ctx.saved && !ctx.saved.path && ctx.accepted.length > 0 && ctx.saved.text) {
      host("say", `\n${ctx.saved.text}`);
    }
    return;
  }
  host("say", "\nScorecard:\n");
  for (const c of card) {
    const sign = c.gain_pct >= 0 ? "+" : "";
    const ci = c.paired ? ` paired, 90% CI ${c.ci_lo_pct.toFixed(2)}..${c.ci_hi_pct.toFixed(2)}%` : "";
    host("say", `  ${c.regime} rows ${c.rows[0]}..${c.rows[1]}: ${c.before.toFixed(1)} -> ${c.after.toFixed(1)} ${c.unit} (${sign}${c.gain_pct.toFixed(2)}%${ci}) spills ${c.spills_after}\n`);
  }
  for (const r of guardRows) {
    const ci = r.paired ? ` (90% CI ${r.ci_lo_pct.toFixed(2)}..${r.ci_hi_pct.toFixed(2)}%)` : " (unpaired)";
    host("say", `  guard ${r.guard}: ${r.gain_pct.toFixed(2)}%${ci}${r.failed ? " FAILED" : ""}\n`);
  }
  if (ctx.verdict) host("say", `${ctx.verdict}\n`);
  host("say", `${ctx.finalVerdict || "unchanged"}: ${ctx.accepted.length} accepted of ${ctx.evaluated} measured, ${ctx.reloads} reloads, ${ctx.measures} measures, ${elapsedS(ctx).toFixed(0)}s\n`);
  for (const p of ctx.pending) {
    host("say", `  needs a quality gate: ${p.knob}=${p.value} (+${p.gain_pct.toFixed(2)}%)\n`);
  }
  host("say", "Left to other steps:\n");
  for (const b of BOUNDARY) host("say", `  ${b.field}: ${b.reason}. Next: ${b.next}\n`);
  if (ctx.saved && ctx.saved.text) host("say", `\n${ctx.saved.text}`);
  if (ctx.saved && ctx.saved.path) host("note", `saved recipe to ${ctx.saved.path}`);
}

function finishCancelled(ctx, schema, target, stages) {
  if (ctx.config && ctx.config.remote) {
    safeRestore(ctx, "restore start after cancel");
  }
  ctx.finalVerdict = "cancelled";
  ctx.verdict = "cancelled";
  ctx.saved = null;
  const meta = metaOf(ctx);
  const guards = guardStatsOf(ctx);
  emit(
    ctx,
    "cancelled",
    Object.assign(
      {
        verdict: "cancelled",
        final_verdict: "cancelled",
        evaluated: ctx.evaluated,
        skipped: ctx.skipped,
        wins: ctx.accepted,
        pending: ctx.pending,
        guards,
      },
      meta,
    ),
  );
  return Object.assign(
    {
      mode: "tune",
      target,
      model: schema.model,
      device: schema.device,
      stages,
      cancelled: true,
      baseline: null,
      best: null,
      scorecard: [],
      guard_card: [],
      recipe: {},
      rejected: null,
      shape: ctx.start.shape,
      accepted: ctx.accepted,
      wins: ctx.accepted,
      pending: ctx.pending,
      guards,
      quarantined: ctx.quarantined,
      verdict: "cancelled",
      final_verdict: "cancelled",
      evaluated: ctx.evaluated,
      skipped: ctx.skipped,
      reloads: ctx.reloads,
      measures: ctx.measures,
      elapsed_s: elapsedS(ctx),
      noop_skipped: ctx.noopSkipped,
      journal: ctx.journal,
      noise_floor: [],
      boundary: BOUNDARY,
      trials: ctx.trials,
      saved: null,
      saved_text: null,
      toml: null,
      overlay: null,
      top_kernels: [],
      spills: [],
      fallbacks: ctx.startExplain ? fallbackInfo(ctx.startExplain).count > 0 : false,
    },
    meta,
  );
}

export function run(config) {
  const startedS = clock();
  const schema = host("schema", null);
  if (schema && schema.can_reload === false) {
    const reason = schema.reload_refusal || "server cannot reload recipes: restart it with the recipe";
    if (!config.profile_only) throw new Error(reason);
    if (config.probe_rules) throw new Error(`cannot use --probe-rules: ${reason}`);
  }
  const current = host("recipe", null);
  // Only an explicit idle, open, recovered server is a known start.
  if (!validSnap(current)) {
    const why = !current
      ? "no recipe"
      : current.error != null
        ? `error: ${current.error}`
        : current.closed
          ? "worker closed"
          : current.applying !== false
            ? "reload in flight"
            : "missing recipe";
    throw new Error(`server recipe is not settled (${why})`);
  }
  const filters = config.knobs || [];
  const ctx = newContext(config, schema, current, null, startedS);
  const stages = config.stages && config.stages.length > 0 ? config.stages : STAGES.filter((s) => s !== "draft");
  ctx.stages = stages;
  // Checks a resume journal before any reload or file change.
  const replay = config.profile_only ? null : resumeRead(ctx);
  emit(
    ctx,
    "init",
    Object.assign(
      {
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
      },
      metaOf(ctx),
    ),
  );
  emit(ctx, "phase", { name: "baseline", detail: "Measuring starting speeds" });
  const target = ctx.regimes[ctx.at].target;
  let baseExplain;
  let before;
  let metrics;
  let knobs;
  let guardBase;
  let probes;
  try {
    checkCancel(ctx);
    const initAsk = Object.assign({ recipe: {} }, ctx.lowerAsk);
    if (current.draft) initAsk.draft = { shape: draftShapeOf(current) };
    baseExplain = timedCall(ctx, () => {
      spend(ctx, 0, 0);
      return host("explain", withTimeout(ctx, initAsk));
    });
    ctx.startExplain = baseExplain;
    ctx.bestExplain = baseExplain;
    ctx.bestFallbacks = fallbackInfo(baseExplain).count;
    ctx.bestFullFallbacks = ctx.bestFallbacks;
    ctx.bestDraftFallbacks = fallbackInfo(baseExplain && baseExplain.draft).count;
    ctx.bestSig = explainSig(baseExplain, ctx.start);
    ctx.seen.add(ctx.bestSig);
    // Reconnecting on a prior winner restores original start before baselines.
    if (replay && !sameState(ctx.live, replay.head.start)) {
      ctx.start = replay.head.start;
      ctx.best = replay.head.start;
      sendChecked(ctx, ctx.start, "apply journal start for baseline");
      refreshBestPlan(ctx);
      ctx.startExplain = ctx.bestExplain;
      baseExplain = ctx.startExplain;
    }
    before = baselineScores(ctx);
    ctx.drafted = before.some((m) => drafted(m));
    // A drafter needs real prompts, so measure the baseline again.
    if (ctx.drafted) before = baselineScores(ctx);
    const force = schema.apply_force === true && !config.profile_only;
    if (force) before = reloadBaseline(ctx, before);
    const cal = calibrateBaselines(ctx, before);
    before = cal.medians;
    if (ctx.drafted) note(ctx, "drafter active: decode varies about 6% between boots, so small decode gains are not proven");
    metrics = before[ctx.at];
    ctx.before = before;
    ctx.metrics = metrics;
    ctx.regimeMetrics = before.slice();
    ctx.regimeMetricsVer = before.map(() => 0);
    ctx.scores = cal.scores;
    if (force) notePenalty(ctx);
    ctx.sums =
      typeof schema.sums === "string"
        ? schema.sums
        : typeof (current && current.recipe && current.recipe.sums) === "string"
          ? current.recipe.sums
          : null;
    knobs = activeKnobs(schema, baseExplain, filters, target, config.streams);
    const ranked = rankSpent(metrics.spent, 40);
    knobs.sort((a, b) => knobPriority(b, ranked) - knobPriority(a, ranked));
    probes = config.probe_rules && config.profile_only ? probeRejectedRules(ctx, baseExplain, metrics, target) : [];
    ctx.guardStart = measureUserGuards(ctx);
    guardBase = ctx.guardStart.map((m, j) => guardRow(config.guards[j], m));
    emit(ctx, "baseline", {
      drafted: ctx.drafted,
      regimes: ctx.regimes.map((r, i) => ({
        unit: regimeUnit(r, before[i]),
        score: scoreOf(before[i], r.target),
        spills: before[i].spill_kernels,
      })),
    });
    if (!config.ui && !config.events_jsonl) emitProfile(schema, metrics, baseExplain, knobs, guardBase, probes, config);
    if (config.profile_only) {
      const meta = metaOf(ctx);
      const guards = guardStatsOf(ctx);
      emit(
        ctx,
        "done",
        Object.assign(
          {
            scorecard: [],
            guard_card: [],
            verdict: "profile_only",
            final_verdict: "profile_only",
            verdict_detail: "profile only",
            primary_gain_pct: 0,
            wins: [],
            pending: [],
            guards,
            evaluated: 0,
            skipped: 0,
            saved: null,
            saved_text: null,
            overlay: null,
          },
          meta,
        ),
      );
      return Object.assign(
        profileResult(schema, metrics, baseExplain, knobs, guardBase, probes, target),
        {
          verdict: "profile_only",
          final_verdict: "profile_only",
          wins: [],
          pending: [],
          guards,
          saved_text: null,
          overlay: null,
        },
        meta,
      );
    }

    ctx.baseSpills = metrics.spills_by_family;
    if (explainAsk(ctx) !== ctx.lowerAsk) refreshBestPlan(ctx);
    emit(ctx, "phase", { name: "parity", detail: "Locking exact output baseline" });
    if (replay) resumeApply(ctx, replay);
    else {
      journal(ctx, sessionHeader(ctx));
      lockParity(ctx);
    }
  } catch (e) {
    if (e instanceof CancelError) return finishCancelled(ctx, schema, target, stages);
    if (!(e instanceof BudgetError)) {
      if (!isFatalReloadError(e)) safeRestore(ctx, "restore start after setup error");
      throw e;
    }
    const restored = safeRestore(ctx, "restore start after setup cap");
    ctx.finalVerdict = "setup_budget_exceeded";
    ctx.verdict = `setup_budget_exceeded: ${e.message}${restored ? "; restored start" : ""}; output not written`;
    note(ctx, ctx.verdict);
    const meta = metaOf(ctx);
    const guards = guardStatsOf(ctx);
    emit(
      ctx,
      "done",
      Object.assign(
        {
          scorecard: [],
          guard_card: [],
          verdict: ctx.finalVerdict,
          final_verdict: ctx.finalVerdict,
          verdict_detail: ctx.verdict,
          primary_gain_pct: 0,
          wins: [],
          pending: [],
          guards,
          evaluated: 0,
          skipped: 0,
          saved: null,
          saved_text: null,
          overlay: null,
        },
        meta,
      ),
    );
    return Object.assign(
      {
        mode: "tune",
        target,
        model: schema.model,
        device: schema.device,
        stages,
        baseline: null,
        best: null,
        scorecard: [],
        guard_card: [],
        recipe: {},
        rejected: null,
        shape: ctx.start.shape,
        accepted: [],
        wins: [],
        pending: [],
        guards,
        quarantined: [],
        verdict: ctx.verdict,
        final_verdict: ctx.finalVerdict,
        reloads: ctx.reloads,
        measures: ctx.measures,
        elapsed_s: elapsedS(ctx),
        noop_skipped: 0,
        journal: ctx.journal,
        noise_floor: [],
        boundary: BOUNDARY,
        trials: [],
        saved: null,
        saved_text: null,
        toml: null,
        overlay: null,
        top_kernels: [],
        spills: [],
        fallbacks: fallbackInfo(ctx.startExplain).count > 0,
      },
      meta,
    );
  }
  emit(ctx, "parity", { enabled: ctx.parity != null });
  ctx.phase = "search";
  try {
    runStages(ctx, stages, filters);
  } catch (e) {
    if (e instanceof CancelError) return finishCancelled(ctx, schema, target, stages);
    if (!isFatalReloadError(e)) safeRestore(ctx, "restore start after search error");
    throw e;
  }
  // Rejected trials stay live until the next apply: restore the best.
  emit(ctx, "phase", { name: "final", detail: "Verifying final speedup" });
  ctx.phase = "final";
  let paired = null;
  let after = null;
  let gm = null;
  try {
    checkCancel(ctx);
    if (ctx.accepted.length > 0 && config.abba !== false) {
      paired = finalPairs(ctx);
      after = paired.after;
    } else {
      sendChecked(ctx, ctx.best, "restore best before final verification");
      after = baselineScores(ctx);
      gm = (config.guards || []).map((g) => measureRegime(g, ctx));
    }
  } catch (e) {
    if (e instanceof CancelError) return finishCancelled(ctx, schema, target, stages);
    if (!(e instanceof BudgetError)) {
      if (!isFatalReloadError(e)) safeRestore(ctx, "restore start after final error");
      throw e;
    }
    note(ctx, `final check stopped: ${e.message}`);
    paired = null;
    after = null;
  }
  let card;
  let guardRows = [];
  if (after) {
    card = scorecard(ctx, before, after, paired);
    guardRows = guardCard(ctx, paired, gm);
    finalGate(ctx, card, paired, guardRows);
  } else {
    // No final evidence within the caps: restore start, write nothing.
    card = scorecard(ctx, before, before, null);
    ctx.finalVerdict = "inconclusive";
    if (ctx.accepted.length > 0) rollback(ctx, "inconclusive", null, null);
    const restored = restoreStart(ctx, "restore start after resource cap");
    ctx.verdict = restored
      ? "inconclusive: resource cap before final check; restored start, output not written"
      : "inconclusive: resource cap before final check; output not written";
    note(ctx, ctx.verdict);
  }
  // On rollback, top-level metrics describe the start kept running.
  const kept = ctx.rolledBack ? (paired ? paired.start : before) : after || before;
  if (ctx.rolledBack && after) {
    const p = card[ctx.at];
    ctx.rejected.best = { decode_tps: after[ctx.at].decode_tps, prefill_tps: after[ctx.at].prefill_tps, ttft_ms: after[ctx.at].ttft_ms, gain_pct: p.gain_pct };
  }
  const gain = ctx.rolledBack ? 0 : card[ctx.at].gain_pct;
  const meta = metaOf(ctx);
  const guards = guardStatsOf(ctx);
  const overlay = ctx.saved ? overlayOf(ctx) : null;
  const savedText = ctx.saved && ctx.accepted.length > 0 ? ctx.saved.text || null : null;
  emit(
    ctx,
    "done",
    Object.assign(
      {
        scorecard: card,
        guard_card: guardRows,
        verdict: ctx.finalVerdict || "unchanged",
        final_verdict: ctx.finalVerdict || "unchanged",
        verdict_detail: ctx.verdict || null,
        primary_gain_pct: gain,
        wins: ctx.accepted,
        pending: ctx.pending,
        guards,
        evaluated: ctx.evaluated,
        skipped: ctx.skipped,
        saved: ctx.saved ? ctx.saved.path : null,
        saved_text: savedText,
        overlay,
      },
      meta,
    ),
  );
  sayCard(ctx, card, guardRows);
  return Object.assign(
    {
      mode: "tune",
      target,
      model: schema.model,
      device: schema.device,
      stages,
      baseline: { decode_tps: before[ctx.at].decode_tps, prefill_tps: before[ctx.at].prefill_tps, ttft_ms: before[ctx.at].ttft_ms },
      best: { decode_tps: kept[ctx.at].decode_tps, prefill_tps: kept[ctx.at].prefill_tps, ttft_ms: kept[ctx.at].ttft_ms, gain_pct: gain },
      scorecard: card,
      guard_card: guardRows,
      recipe: changed(ctx.start, ctx.best),
      rejected: ctx.rejected || null,
      shape: ctx.best.shape,
      accepted: ctx.accepted,
      wins: ctx.accepted,
      pending: ctx.pending,
      guards,
      quarantined: ctx.quarantined,
      verdict: ctx.verdict || null,
      final_verdict: ctx.finalVerdict,
      reloads: ctx.reloads,
      measures: ctx.measures,
      elapsed_s: elapsedS(ctx),
      noop_skipped: ctx.noopSkipped,
      journal: ctx.journal,
      noise_floor: ctx.regimes.map((r, i) => ({
        regime: r.label,
        samples: ctx.noiseSamples,
        half_spread_pct: (ctx.noise[i] || 0) * 100,
        min_gain_pct: ctx.minGain * 100,
        sigma_pair_pct: sigmaOf(ctx, i) * 100,
        min_detectable_pct: ((tPocock(ctx.confirmMax - 1, ctx.confirmMax) * sigmaOf(ctx, i)) / Math.sqrt(ctx.confirmMax)) * 100,
        reload_penalty_pct: ctx.reloadPenalty[i],
        drift_pct: ctx.driftPct[i],
      })),
      boundary: BOUNDARY,
      trials: ctx.trials,
      saved: ctx.saved ? ctx.saved.path : null,
      saved_text: savedText,
      toml: ctx.saved ? ctx.saved.text : null,
      overlay,
      top_kernels: rankSpent(kept[ctx.at].spent, 20),
      spills: kept[ctx.at].spills_list,
      fallbacks: fallbackInfo(ctx.bestExplain).count > 0,
    },
    meta,
  );
}
