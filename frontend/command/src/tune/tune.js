// Shared helpers for `tesserax tune`. `search.js` holds the stages.
// Host calls: schema, recipe, explain, apply, measure, save, say, note, record.

const MIN_GAIN = 0.005;
const DEFAULT_GUARD_MAX_DROP = 0.015;
const MAX_CANDIDATES = 12;
const LOSSY_KNOBS = new Set([
  "a4",
  "a8_scale",
  "fp8_q",
  "fp8_mma",
  "fp8_score",
  "mx8",
  "mx8_f16",
  "mx8_tc",
  "mx8_tc_min_rpe",
  "mx8_dual_ob",
  "mla_mx8",
  "gqa_mx8",
  "qt_mx8",
  "tc_mx8",
  "gqa_mx8",
  "mla_mx8",
  "qt_mx8",
  "mx8_tc",
  "mx8_tc_min_rpe",
  "fast_math",
  "fast_exp2",
  "fast_tanh",
  "fast_sig",
  "down_acc",
  "atomic_mix",
  "pf_atomic_mix",
  "w8a16_rows",
  "mxint8_bf16_x",
]);
const FILLER =
  "alpha beta gamma delta epsilon zeta eta theta iota kappa lambda mu nu xi omicron pi rho sigma tau upsilon phi chi psi omega ";
const PARITY_TEXT = "parity check: " + FILLER;
const FIXED_RELOAD_REFUSAL = "a speculative server cannot reload; restart with the edited recipe";
const FIXED_REFUSALS = [FIXED_RELOAD_REFUSAL, "a speculative server cannot reload: restart it with the recipe"];
// Unknown or broken server state: stop rather than guess.
const FATAL_RELOAD = /did not settle|superseded|worker stopped|reload aborted|rollback failed|rollback needs a full reload|draft reset refused|control state mismatch/;

function isFatalReloadError(err) {
  const raw = (err && err.message ? String(err.message) : String(err || "")).trim();
  const body = raw.replace(/^HTTP\s+\d+:\s*/, "");
  return FIXED_REFUSALS.includes(body) || FATAL_RELOAD.test(body);
}

let measureNonce = 0;

function isSyntheticKey(name) {
  return /^(engine|gpu|plan):/.test(name);
}

function kernelFamily(name) {
  const idx = name.indexOf(" ");
  return idx >= 0 ? name.slice(0, idx) : name;
}

function isLossyKnob(knob) {
  return Boolean(knob && (knob.lossy === true || LOSSY_KNOBS.has(knob.name)));
}

function median(values) {
  if (!values || values.length === 0) return 0;
  const sorted = values.slice().sort((a, b) => a - b);
  const mid = Math.floor(sorted.length / 2);
  return sorted.length % 2 === 1 ? sorted[mid] : (sorted[mid - 1] + sorted[mid]) / 2;
}

function spentByFamily(spent) {
  const byFamily = new Map();
  let totalMs = 0;
  for (const [name, s] of Object.entries(spent || {})) {
    if (isSyntheticKey(name) || !s) continue;
    const fam = kernelFamily(name);
    const ms = (s.seconds || 0) * 1000;
    totalMs += ms;
    const cur = byFamily.get(fam) || { name: fam, ms: 0, count: 0 };
    cur.ms += ms;
    cur.count += s.count || 0;
    byFamily.set(fam, cur);
  }
  for (const row of byFamily.values()) {
    row.pct = totalMs > 0 ? (row.ms / totalMs) * 100 : 0;
  }
  return { byFamily, totalMs };
}

const FAMILY_ALIASES = {
  arx_sum: ["tessera_arx"],
  cuda_screened_head: ["cuda_dh"],
  dualhead: ["cuda_dh"],
};

function familyMatches(fam, name) {
  if (!name) return false;
  if (fam === name || fam.startsWith(`${name}_`) || fam.startsWith(`${name}:`)) return true;
  const aliases = FAMILY_ALIASES[name];
  return Boolean(aliases && aliases.some((a) => fam === a || fam.startsWith(`${a}_`) || fam.startsWith(`${a}:`)));
}

function matchedFamilies(knob, byFamily) {
  const out = [];
  for (const fam of byFamily.keys()) {
    if (familyMatches(fam, knob.kernel) || familyMatches(fam, knob.rule)) {
      out.push(fam);
    }
  }
  return out;
}

function familyMs(fams, byFamily) {
  let ms = 0;
  let pct = 0;
  for (const fam of fams) {
    const row = byFamily.get(fam);
    if (row) {
      ms += row.ms;
      pct += row.pct;
    }
  }
  return { ms, pct };
}

// Drops row-scope suffixes so scoped kernels share one spill key.
function spillKey(name) {
  return kernelFamily(String(name).replace(/[,_]rows=\d+\.\.\d+/g, ""));
}

function spillValue(map, fam) {
  return map && Object.prototype.hasOwnProperty.call(map, fam) ? map[fam] : 0;
}

function setSpill(map, fam, value) {
  Object.defineProperty(map, fam, {
    value,
    enumerable: true,
    configurable: true,
    writable: true,
  });
}

function collectSpills(spent) {
  const byFamily = {};
  const details = new Map();
  for (const [name, row] of Object.entries(spent || {})) {
    if (isSyntheticKey(name) || !row || !row.attrs || !(row.attrs.local > 0)) continue;
    const fam = spillKey(name);
    const local = row.attrs.local;
    if (local > spillValue(byFamily, fam)) setSpill(byFamily, fam, local);
    const cur = details.get(fam) || {
      name: fam,
      local: 0,
      regs: 0,
      shared: 0,
      ctas: 0,
      sites: 0,
      ms: 0,
    };
    cur.sites += 1;
    cur.ms += (row.seconds || 0) * 1000;
    if (local >= cur.local) {
      cur.local = local;
      cur.regs = row.attrs.regs || 0;
      cur.shared = row.attrs.shared || 0;
      cur.ctas = row.attrs.ctas || 0;
    }
    details.set(fam, cur);
  }
  const list = Array.from(details.values()).sort((a, b) => b.local - a.local || b.ms - a.ms);
  return { byFamily, list };
}

// The first family whose local bytes grew, or null.
function newSpill(baseMap, candMap) {
  for (const [fam, local] of Object.entries(candMap || {})) {
    const was = spillValue(baseMap, fam);
    if (local > was) return { fam, a: was, b: local };
  }
  return null;
}

function spillReason(sp) {
  return `new spill: ${sp.fam} lmem ${sp.a}->${sp.b}`;
}

// Merges spill maps, keeping the largest local bytes.
function mergeSpills(into, from) {
  for (const [fam, local] of Object.entries(from || {})) {
    if (local > spillValue(into, fam)) setSpill(into, fam, local);
  }
  return into;
}

// One-sided 90% Student-t critical values by degrees of freedom.
const T90 = [3.078, 1.886, 1.638, 1.533, 1.476, 1.44, 1.415, 1.397, 1.383, 1.372];
const T95 = [6.314, 2.92, 2.353, 2.132, 2.015, 1.943, 1.895, 1.86, 1.833, 1.812];

function tCrit90(df) {
  if (!(df >= 1)) return T90[0];
  if (df <= T90.length) return T90[Math.floor(df) - 1];
  return df >= 30 ? 1.282 : 1.33;
}

// One-sided 95%, which is also the two-sided 90% critical value.
function tCrit95(df) {
  if (!(df >= 1)) return T95[0];
  if (df <= T95.length) return T95[Math.floor(df) - 1];
  return df >= 30 ? 1.645 : 1.796;
}

// Largest df a learned sigma prior may lend.
const PRIOR_DF_MAX = 8;

// Mean and t bounds of paired log ratios.
// From three pairs, half the prior floors sd and lends its df.
function pairStats(ratios, sigmaPrior, priorN) {
  const n = ratios.length;
  const m = n > 0 ? ratios.reduce((a, b) => a + b, 0) / n : 0;
  let sd = 0;
  if (n > 1) sd = Math.sqrt(ratios.reduce((a, r) => a + (r - m) * (r - m), 0) / (n - 1));
  let df = n - 1;
  const floor = n >= 3 ? 0.5 * (sigmaPrior || 0) : 0;
  if (floor > sd) {
    sd = floor;
    df = Math.min(PRIOR_DF_MAX, Math.max(n - 1, Math.floor(priorN || 0)));
  }
  const se = n > 0 ? sd / Math.sqrt(n) : Infinity;
  const t = tCrit90(df);
  return { n, m, sd, se, df, t, lo: m - t * se, hi: m + t * se };
}

// Per-look one-sided alpha for 5% overall over looks 2..K.
const POCOCK = [0.05, 0.0285, 0.0213, 0.0175, 0.0152, 0.0137, 0.0125, 0.0115, 0.0107, 0.0102];

// Upper tail of Student t with integer `nu` degrees of freedom.
function tTail(t, nu) {
  const th = Math.atan(t / Math.sqrt(nu));
  const c2 = Math.cos(th) * Math.cos(th);
  const odd = nu % 2 === 1;
  let term = odd ? Math.cos(th) : 1;
  let sum = odd && nu === 1 ? 0 : term;
  for (let k = odd ? 3 : 2; k <= nu - 2; k += 2) {
    term *= (c2 * (k - 1)) / k;
    sum += term;
  }
  const a = odd ? (2 / Math.PI) * (th + Math.sin(th) * sum) : Math.sin(th) * sum;
  return (1 - a) / 2;
}

// Pocock critical t at `df` when up to `max` pairs run.
function tPocock(df, max) {
  const alpha = POCOCK[Math.min(11, Math.max(2, Math.floor(max))) - 2];
  const nu = Math.max(1, Math.floor(df));
  let lo = 0;
  let hi = 1e4;
  for (let i = 0; i < 64; i++) {
    const mid = (lo + hi) / 2;
    if (tTail(mid, nu) > alpha) lo = mid;
    else hi = mid;
  }
  return hi;
}

// Accept, reject, continue, or inconclusive for a paired test.
// One Pocock bar at every look, the last included.
function pairDecision(st, minGain, max) {
  const bar = Math.log(1 + minGain);
  if (st.n < 2) return "continue";
  const df = st.df != null ? st.df : st.n - 1;
  if (st.m - tPocock(df, max) * st.se > bar) return "accept";
  if (st.m + tCrit95(df) * st.se < bar) return "reject";
  return st.n >= max ? "inconclusive" : "continue";
}

function pctOf(logRatio) {
  return (Math.exp(logRatio) - 1) * 100;
}

function parseMetric(m) {
  const streams = m.streams || [];
  let decodeTokens = 0;
  let decodeSecs = 0;
  let firstSum = 0;
  let firstCount = 0;
  let cachedTokens = 0;
  let steps = 0;
  for (const s of streams) {
    if (s.spec && s.spec.steps > 0) steps += s.spec.steps;
    cachedTokens += s.cached || 0;
    if (s.first != null) {
      firstSum += s.first;
      firstCount += 1;
    }
    if (s.tokens > 1 && s.first != null && s.last != null && s.last > s.first) {
      decodeTokens += s.tokens - 1;
      decodeSecs += s.last - s.first;
    }
  }
  const totalSecs = m.seconds > 0 ? m.seconds : 1e-9;
  const decodeTps = decodeSecs > 0 ? decodeTokens / decodeSecs : m.tokens / totalSecs;
  // Under a drafter, verify steps per second ignore acceptance noise.
  const stepRate = steps > 0 && decodeSecs > 0 ? steps / decodeSecs : null;
  const ttftMs = firstCount > 0 ? (firstSum / firstCount) * 1000 : 0;
  const prefillTps = ttftMs > 0 ? m.prompt_tokens / (ttftMs / 1000) : 0;
  const finite = (v) => Number.isFinite(v);
  if (
    ![
      decodeTokens,
      decodeSecs,
      firstSum,
      firstCount,
      cachedTokens,
      steps,
      totalSecs,
      decodeTps,
      ttftMs,
      prefillTps,
    ].every(finite) ||
    (stepRate !== null && !finite(stepRate))
  ) {
    throw new Error("measure returned non-finite metrics");
  }
  const spent = m.spent || {};
  const spills = collectSpills(spent);
  return {
    decode_tps: decodeTps,
    step_rate: stepRate,
    prefill_tps: prefillTps,
    ttft_ms: ttftMs,
    seconds: m.seconds,
    tokens: m.tokens,
    prompt_tokens: m.prompt_tokens,
    cached_tokens: cachedTokens,
    launches: m.launches,
    spill_kernels: spills.list.reduce((acc, r) => acc + r.sites, 0),
    spills_by_family: spills.byFamily,
    spills_list: spills.list,
    spec_metrics: m.spec_metrics || null,
    spent,
  };
}

function rankSpent(spent, limit) {
  const byFamily = new Map();
  for (const [name, s] of Object.entries(spent || {})) {
    if (isSyntheticKey(name) || !s) continue;
    const fam = kernelFamily(name);
    const cur = byFamily.get(fam) || {
      name: fam,
      seconds: 0,
      count: 0,
      sites: 0,
      attrs: null,
    };
    cur.seconds += s.seconds || 0;
    cur.count += s.count || 0;
    cur.sites += 1;
    if (s.attrs) {
      if (!cur.attrs || (s.attrs.local || 0) > (cur.attrs.local || 0)) {
        cur.attrs = s.attrs;
      }
    }
    byFamily.set(fam, cur);
  }
  const rows = Array.from(byFamily.values());
  rows.sort((a, b) => b.seconds - a.seconds);
  const total = rows.reduce((acc, r) => acc + r.seconds, 0) || 1e-9;
  return rows.slice(0, limit).map((r) => ({
    name: r.name,
    ms: r.seconds * 1000,
    pct: (r.seconds / total) * 100,
    count: r.count,
    sites: r.sites,
    attrs: r.attrs,
  }));
}

function formatAttrs(a) {
  if (!a) return "";
  const spill = a.local > 0 ? ` lmem=${a.local} SPILL` : "";
  return ` [regs=${a.regs} smem=${a.shared} ctas=${a.ctas}${spill}]`;
}

function knobKey(kernel, name) {
  return `${kernel}:${name}`;
}

function verifyWidth(schema) {
  const d = schema && schema.draft;
  if (!d) return 1;
  if (typeof d.draft_k === "number" && d.draft_k >= 0) return d.draft_k + 1;
  if (typeof d.block === "number" && d.block > 0) return d.block + 1;
  return 1;
}

function verifyRowsOf(streams, schema) {
  return streams * verifyWidth(schema);
}

const THRESHOLD_KNOB =
  /^(enable|enabled|fuse_|min_rows|max_rows|min_rows_per_expert|dual_ob)|_(min|max)_rows($|_)|_(min|max)_rpe($|_)/;

function targetReports(explained, target, streams, schema) {
  const reports = [];
  if (!explained) return reports;
  if (target === "prefill") {
    if (explained.prefill) reports.push(explained.prefill);
    return reports;
  }
  if (explained.decode) {
    const all = Array.isArray(explained.decode) ? explained.decode : [explained.decode];
    const verifyRows = verifyRowsOf(streams, schema);
    const primary = all.filter(
      (r) => r && r.target && (r.target.rows === streams || (verifyRows > 0 && r.target.rows === verifyRows)),
    );
    reports.push(...(primary.length > 0 ? primary : all));
  }
  if (reports.length === 0 && explained.prefill) reports.push(explained.prefill);
  return reports;
}

function activeKnobs(schema, explained, filters, target, streams) {
  const byKey = new Map();
  for (const k of schema.knobs || []) {
    byKey.set(knobKey(k.kernel, k.name), k);
  }
  const found = new Map();
  for (const rep of targetReports(explained, target, streams, schema)) {
    for (const v of rep.values || []) {
      const key = knobKey(v.kernel, v.name);
      const explicit = Boolean(
        filters && filters.length > 0 && filters.some((f) => key === f || key.startsWith(`${f}:`) || v.kernel === f),
      );
      if (v.chosen === false && !explicit && !THRESHOLD_KNOB.test(v.name)) continue;
      const meta = byKey.get(key);
      if (!meta || found.has(key)) continue;
      if (filters && filters.length > 0 && !explicit) continue;
      found.set(key, {
        key,
        kernel: v.kernel,
        name: v.name,
        rule: v.rule || "",
        current: v.value,
        from: v.from || "default",
        least: meta.least,
        most: meta.most,
        default: meta.default != null ? meta.default : meta.base,
        entries: meta.entries || [],
        lossy: Boolean(meta.lossy),
      });
    }
  }
  return Array.from(found.values());
}

function knobPriority(knob, ranked) {
  let score = 0;
  for (const r of ranked) {
    if (r.name.includes(knob.kernel) || (knob.rule && r.name.includes(knob.rule))) {
      score += r.ms;
    }
  }
  return score;
}

function capCandidates(sorted, current, limit) {
  if (sorted.length <= limit) return sorted;
  const keep = new Set([0, sorted.length - 1]);
  if (typeof current === "number") {
    let near = 0;
    for (let i = 1; i < sorted.length; i++) {
      if (Math.abs(sorted[i] - current) < Math.abs(sorted[near] - current)) near = i;
    }
    keep.add(near);
    if (near > 0) keep.add(near - 1);
    if (near + 1 < sorted.length) keep.add(near + 1);
  }
  const need = limit - keep.size;
  if (need > 0) {
    const step = (sorted.length - 1) / (need + 1);
    for (let i = 1; i <= need; i++) {
      let idx = Math.round(i * step);
      while (keep.has(idx) && idx + 1 < sorted.length) idx += 1;
      while (keep.has(idx) && idx > 0) idx -= 1;
      keep.add(idx);
    }
  }
  return Array.from(keep)
    .sort((a, b) => a - b)
    .slice(0, limit)
    .map((i) => sorted[i]);
}

function candidateValues(knob, limit) {
  const cap = typeof limit === "number" && limit > 0 ? Math.min(limit, MAX_CANDIDATES) : MAX_CANDIDATES;
  const vals = new Set();
  if (Array.isArray(knob.candidates) && knob.candidates.length > 0) {
    for (const v of knob.candidates) {
      if (v >= knob.least && v <= knob.most) vals.add(v);
    }
    if (typeof knob.current === "number") vals.delete(knob.current);
    const sorted = Array.from(vals).sort((a, b) => a - b);
    return capCandidates(sorted, knob.current, cap);
  }
  const span = knob.most - knob.least;
  if (span <= 6) {
    for (let v = knob.least; v <= knob.most; v++) vals.add(v);
  } else {
    vals.add(knob.least);
    vals.add(knob.most);
    for (let p = 1; p <= knob.most; p *= 2) {
      if (p >= knob.least) vals.add(p);
      if ((p * 3) / 2 <= knob.most && (p * 3) / 2 >= knob.least && Number.isInteger((p * 3) / 2)) {
        vals.add((p * 3) / 2);
      }
    }
    for (const e of knob.entries || []) {
      if (e.value >= knob.least && e.value <= knob.most) vals.add(e.value);
    }
    if (typeof knob.current === "number") {
      for (const mult of [0.5, 0.75, 1.25, 1.5, 2]) {
        const v = Math.round(knob.current * mult);
        if (v >= knob.least && v <= knob.most) vals.add(v);
      }
    }
  }
  if (typeof knob.current === "number") vals.delete(knob.current);
  const sorted = Array.from(vals).sort((a, b) => a - b);
  return capCandidates(sorted, knob.current, cap);
}

function spotKey(key, config, schema) {
  if (!config.scope_rows) return key;
  const rows = config.target === "prefill" ? config.prompt_tokens : verifyRowsOf(config.streams, schema);
  return `${key},rows=${rows}..${rows}`;
}

function withKnob(shape, spot, value) {
  const next = shape.filter(([k]) => k !== spot);
  next.push([spot, value]);
  return next;
}

function planStrip(rep) {
  if (!rep) return null;
  if (typeof rep.fingerprint === "string" && rep.fingerprint.length > 0) {
    return {
      fallbacks: Boolean(rep.fallbacks),
      fingerprint: rep.fingerprint,
    };
  }
  return {
    fallbacks: Boolean(rep.fallbacks),
    kernels: rep.kernels,
    values: rep.values,
  };
}

// The fingerprinted plan one regime runs, or null when unknown.
function regimePlan(explained, regime) {
  if (!explained) return null;
  let rep = null;
  if (regime.target === "prefill") rep = explained.prefill;
  else {
    const all = Array.isArray(explained.decode) ? explained.decode : [explained.decode];
    rep = all.find((r) => r && r.target && r.target.rows === regime.streams);
  }
  if (!rep || typeof rep.fingerprint !== "string" || rep.fingerprint.length === 0) return null;
  return JSON.stringify(planStrip(rep));
}

function planSignature(explained) {
  const strip = planStrip;
  const dec = Array.isArray(explained.decode)
    ? explained.decode.map(strip)
    : strip(explained.decode);
  return JSON.stringify({ decode: dec, prefill: strip(explained.prefill) });
}

function fallbackInfo(explained) {
  const items = [];
  let count = 0;
  const add = (rep) => {
    if (!rep) return;
    if (Array.isArray(rep.findings) && rep.findings.length > 0) {
      for (const f of rep.findings) {
        const c = f.count || 1;
        count += c;
        items.push({
          rule: f.rule,
          kernel: f.kernel,
          count: c,
          ms: f.ms || 0,
          site: f.site || "",
          rejections: Array.isArray(f.rejections) ? f.rejections : [],
        });
      }
    } else if (rep.fallbacks) {
      count += 1;
    }
  };
  if (explained) {
    if (Array.isArray(explained.decode)) explained.decode.forEach(add);
    else add(explained.decode);
    add(explained.prefill);
  }
  return { count, items };
}

function rejectedRules(explained) {
  const byRule = new Map();
  const fb = fallbackInfo(explained);
  for (const item of fb.items) {
    for (const rej of item.rejections || []) {
      if (!rej || !rej.rule) continue;
      if (!byRule.has(rej.rule)) {
        byRule.set(rej.rule, {
          rule: rej.rule,
          fallback_rule: item.rule,
          fallback_kernel: item.kernel,
          count: item.count,
          reason: rej.reason || "",
        });
      }
    }
  }
  return Array.from(byRule.values());
}

function makeWorkloadAsk(w, reuse, tokensOverride) {
  const ask = {
    prompt_tokens: w.prompt_tokens,
    tokens: tokensOverride != null ? tokensOverride : w.tokens,
    streams: w.streams,
  };
  if (!reuse) {
    measureNonce += 1;
    ask.text = `t${measureNonce} ${FILLER}`;
  }
  return ask;
}

function makeMeasureAsk(config, tokensOverride) {
  const reuse = Boolean(config.args && config.args.reuse_prefix);
  return makeWorkloadAsk(config, reuse, tokensOverride);
}

function guardLabel(g) {
  return `${g.prompt_tokens}x${g.tokens}x${g.streams}:${g.target}`;
}

function parityIds(config, timeoutS) {
  const ask = {
    prompt_tokens: Math.min(32, config.prompt_tokens),
    tokens: Math.min(16, config.tokens),
    streams: 1,
    text: PARITY_TEXT,
  };
  if (timeoutS > 0) ask.timeout_s = timeoutS;
  const res = host("measure", ask);
  const s = res && res.streams && res.streams[0];
  if (!s || !Array.isArray(s.token_ids) || s.token_ids.length === 0) return null;
  return s.token_ids;
}

function idsEqual(a, b) {
  if (!a || !b || a.length !== b.length) return false;
  for (let i = 0; i < a.length; i++) {
    if (a[i] !== b[i]) return false;
  }
  return true;
}

function scoreOf(metrics, target) {
  if (target === "prefill") return metrics.prefill_tps;
  return metrics.step_rate != null ? metrics.step_rate : metrics.decode_tps;
}

function trialRecord(knob, value, status, candScore, refScore, metrics) {
  const gain = refScore > 0 ? (candScore - refScore) / refScore : 0;
  return {
    knob,
    value,
    status,
    score: candScore,
    decode_tps: metrics.decode_tps,
    prefill_tps: metrics.prefill_tps,
    ref_tps: refScore,
    gain_pct: gain * 100,
  };
}

function explainRows(config) {
  const rows = new Set([config.streams]);
  for (const g of config.guards || []) rows.add(g.streams);
  return Array.from(rows).sort((a, b) => a - b);
}

function explainPrefillRows(config) {
  let maxP = config.prompt_tokens;
  for (const g of config.guards || []) {
    if (g.prompt_tokens > maxP) maxP = g.prompt_tokens;
  }
  return maxP;
}

function applyRecipeAndWarm(recipe, config, extra) {
  const ask = Object.assign({ recipe }, extra || {});
  const applied = host("apply", ask);
  if (applied && applied.error) return applied;
  host("measure", makeMeasureAsk(config, Math.min(2, config.tokens)));
  return applied;
}

// One profile row for a user guard and its metrics.
function guardRow(g, m) {
  return {
    label: guardLabel(g),
    target: g.target,
    score: scoreOf(m, g.target),
    decode_tps: m.decode_tps,
    prefill_tps: m.prefill_tps,
    ttft_ms: m.ttft_ms,
    spills_by_family: m.spills_by_family,
  };
}

function probeRejectedRules(ctx, baseExplain, baseMetrics, target) {
  const candidates = rejectedRules(baseExplain);
  const probes = [];
  const baseScore = scoreOf(baseMetrics, target);
  let fatal = false;
  let threw = false;
  try {
    for (const c of candidates) {
      const cand = withFields(ctx.start, { favor: c.rule });
      let applied;
      try {
        applied = send(ctx, cand);
      } catch (e) {
        if (e instanceof BudgetError || e instanceof CancelError) throw e;
        if (isFatalReloadError(e)) {
          fatal = true;
          throw e;
        }
        probes.push({ rule: c.rule, status: "invalid", error: e.message, fallback: c.fallback_kernel });
        continue;
      }
      if (applied && applied.error) {
        probes.push({ rule: c.rule, status: "error", error: applied.error, fallback: c.fallback_kernel });
        continue;
      }
      const m = measureRegimeTokens(ctx.regimes[ctx.at], ctx);
      const score = scoreOf(m, target);
      const gainPct = baseScore > 0 ? ((score - baseScore) / baseScore) * 100 : 0;
      probes.push({
        rule: c.rule,
        status: "ok",
        fallback_rule: c.fallback_rule,
        fallback_kernel: c.fallback_kernel,
        fallback_count: c.count,
        reason: c.reason,
        score,
        ref_score: baseScore,
        gain_pct: gainPct,
      });
    }
  } catch (e) {
    threw = true;
    if (isFatalReloadError(e)) fatal = true;
    throw e;
  } finally {
    if (!fatal && !sameState(ctx.live, ctx.start)) {
      if (!threw) {
        if (!restoreStart(ctx, "restore start after rule probe")) {
          throw new Error("restore after rule probe failed: state mismatch");
        }
      } else {
        safeRestore(ctx, "restore start after rule probe");
      }
    }
  }
  return probes;
}

function emitProfile(schema, metrics, explained, knobs, guardBase, ruleProbes, config) {
  if (config.json || config.events_jsonl) return;
  const top = rankSpent(metrics.spent, 15);
  const fb = fallbackInfo(explained);
  host("say", `Model: ${schema.model} (${schema.device})\n`);
  host(
    "say",
    `Measure: ${metrics.decode_tps.toFixed(1)} tok/s decode, ` +
      `${metrics.prefill_tps.toFixed(1)} tok/s prefill, ` +
      `TTFT ${metrics.ttft_ms.toFixed(1)} ms ` +
      `(${metrics.launches} launches, ${metrics.cached_tokens} cached, ${metrics.spill_kernels} spilling)\n`,
  );
  if (guardBase.length > 0) {
    host("say", "Guard baselines:\n");
    for (const g of guardBase) {
      host("say", `  ${g.label}: ${g.score.toFixed(1)} tok/s ${g.target} (TTFT ${g.ttft_ms.toFixed(1)} ms)\n`);
    }
  }
  if (top.length > 0) {
    host("say", "Top kernel families:\n");
    for (const r of top) {
      host(
        "say",
        `  ${r.pct.toFixed(1).padStart(5)}%  ${r.ms.toFixed(2).padStart(8)} ms  x${String(r.count).padEnd(5)} (${String(r.sites).padStart(3)} sites) ${r.name}${formatAttrs(r.attrs)}\n`,
      );
    }
  }
  if (metrics.spills_list.length > 0) {
    host("say", `Spilling kernel families (${metrics.spills_list.length}):\n`);
    for (const s of metrics.spills_list.slice(0, 10)) {
      host(
        "say",
        `  lmem=${s.local} regs=${s.regs} smem=${s.shared} ctas=${s.ctas} (${s.sites} sites, ${s.ms.toFixed(2)} ms) ${s.name}\n`,
      );
    }
  }
  if (fb.items.length > 0) {
    host("say", `Lowering fallbacks (${fb.count} sites):\n`);
    for (const f of fb.items.slice(0, 10)) {
      host("say", `  ${f.count}x ${f.rule}/${f.kernel} (${f.ms.toFixed(2)} ms) ${f.site}\n`);
    }
  }
  if (ruleProbes.length > 0) {
    host("say", `Rule probes (${ruleProbes.length}):\n`);
    for (const p of ruleProbes) {
      if (p.status === "ok") {
        const sign = p.gain_pct >= 0 ? "+" : "";
        host(
          "say",
          `  favor=${p.rule}: ${p.ref_score.toFixed(1)} -> ${p.score.toFixed(1)} tok/s (${sign}${p.gain_pct.toFixed(2)}%) [${p.fallback_count}x ${p.fallback_rule}/${p.fallback_kernel}: ${p.reason}]\n`,
        );
      } else {
        host("say", `  favor=${p.rule}: ${p.status} (${p.error || ""})\n`);
      }
    }
  }
  if (knobs.length > 0) {
    host("say", `Active chosen knobs (${knobs.length}):\n`);
    for (const k of knobs) {
      host("say", `  ${k.key} = ${k.current} (${k.from}, range ${k.least}..=${k.most})\n`);
    }
  }
}

function pickNextKnob(schema, explained, metrics, filters, target, streams, tried) {
  const active = activeKnobs(schema, explained, filters, target, streams).filter((k) => !tried.has(k.key));
  if (active.length === 0) return null;
  const ranked = rankSpent(metrics.spent, 40);
  active.sort((a, b) => knobPriority(b, ranked) - knobPriority(a, ranked));
  return active[0];
}

function profileResult(schema, metrics, explained, knobs, guards, probes, target) {
  return {
    mode: "profile",
    target,
    model: schema.model,
    device: schema.device,
    metrics: {
      decode_tps: metrics.decode_tps,
      prefill_tps: metrics.prefill_tps,
      ttft_ms: metrics.ttft_ms,
      seconds: metrics.seconds,
      cached_tokens: metrics.cached_tokens,
      launches: metrics.launches,
      spill_kernels: metrics.spill_kernels,
    },
    guards,
    rule_probes: probes,
    top_kernels: rankSpent(metrics.spent, 20),
    spills: metrics.spills_list,
    fallbacks: fallbackInfo(explained),
    knobs,
  };
}
