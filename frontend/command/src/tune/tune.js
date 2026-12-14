// Shared helpers for `tesserax tune`. `search.js` holds the stages.
// Host calls: schema, recipe, explain, apply, measure, save, say, note, record.

const MIN_GAIN = 0.005;
const DEFAULT_GUARD_MAX_DROP = 0.015;
const MAX_CANDIDATES = 12;
const LOSSY_KNOBS = new Set([
  "fp8_q",
  "fp8_mma",
  "fp8_score",
  "mx8",
  "mx8_f16",
  "tc_mx8",
  "fast_math",
  "down_acc",
  "atomic_mix",
  "a8",
  "a8_scale",
  "w8a16_rows",
]);
const FILLER =
  "alpha beta gamma delta epsilon zeta eta theta iota kappa lambda mu nu xi omicron pi rho sigma tau upsilon phi chi psi omega ";
const PARITY_TEXT = "parity check: " + FILLER;
const FIXED_RELOAD_REFUSAL = "a speculative server cannot reload; restart with the edited recipe";

function isFatalReloadError(err) {
  const raw = (err && err.message ? String(err.message) : String(err || "")).trim();
  const body = raw.replace(/^HTTP\s+\d+:\s*/, "");
  return body === FIXED_RELOAD_REFUSAL;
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

function familyMatches(fam, name) {
  return Boolean(name && (fam === name || fam.startsWith(`${name}_`) || fam.startsWith(`${name}:`)));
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

function collectSpills(spent) {
  const byFamily = {};
  const details = new Map();
  for (const [name, row] of Object.entries(spent || {})) {
    if (isSyntheticKey(name) || !row || !row.attrs || !(row.attrs.local > 0)) continue;
    const fam = kernelFamily(name);
    const local = row.attrs.local;
    if (!byFamily[fam] || local > byFamily[fam]) byFamily[fam] = local;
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

function hasNewSpills(baseMap, candMap) {
  for (const [fam, local] of Object.entries(candMap || {})) {
    if (local > (baseMap[fam] || 0)) return true;
  }
  return false;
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

function targetReports(explained, target, streams) {
  const reports = [];
  if (!explained) return reports;
  if (target === "prefill") {
    if (explained.prefill) reports.push(explained.prefill);
    return reports;
  }
  if (explained.decode) {
    const all = Array.isArray(explained.decode) ? explained.decode : [explained.decode];
    const primary = all.filter((r) => r && r.target && r.target.rows === streams);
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
  for (const rep of targetReports(explained, target, streams)) {
    for (const v of rep.values || []) {
      if (v.chosen === false) continue;
      const key = knobKey(v.kernel, v.name);
      const meta = byKey.get(key);
      if (!meta || found.has(key)) continue;
      if (filters && filters.length > 0) {
        const matched = filters.some((f) => key === f || key.startsWith(`${f}:`) || v.kernel === f);
        if (!matched) continue;
      }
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

function spotKey(key, config) {
  if (!config.scope_rows) return key;
  const rows = config.target === "prefill" ? config.prompt_tokens : config.streams;
  return `${key},rows=${rows}..${rows}`;
}

function withKnob(shape, spot, value) {
  const next = shape.filter(([k]) => k !== spot);
  next.push([spot, value]);
  return next;
}

function planSignature(explained) {
  const strip = (rep) => {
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
  };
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

function parityIds(config) {
  const ask = {
    prompt_tokens: Math.min(32, config.prompt_tokens),
    tokens: Math.min(16, config.tokens),
    streams: 1,
    text: PARITY_TEXT,
  };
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

function measureGuards(guards, config) {
  const reuse = Boolean(config.args && config.args.reuse_prefix);
  const out = [];
  for (const g of guards || []) {
    host("measure", makeWorkloadAsk(g, reuse, Math.min(2, g.tokens)));
    const m = parseMetric(host("measure", makeWorkloadAsk(g, reuse)));
    out.push({
      label: guardLabel(g),
      target: g.target,
      score: scoreOf(m, g.target),
      decode_tps: m.decode_tps,
      prefill_tps: m.prefill_tps,
      ttft_ms: m.ttft_ms,
      spills_by_family: m.spills_by_family,
    });
  }
  return out;
}

function probeRejectedRules(baseExplain, baseMetrics, baseShape, config, target, baseFavor) {
  const candidates = rejectedRules(baseExplain);
  const probes = [];
  const baseScore = scoreOf(baseMetrics, target);
  const extra = { rows: explainRows(config), prefill_rows: explainPrefillRows(config) };
  let changed = false;
  let failed = false;
  try {
    for (const c of candidates) {
      let applied;
      try {
        applied = host("apply", Object.assign({ recipe: { shape: baseShape, favor: c.rule } }, extra));
      } catch (e) {
        if (isFatalReloadError(e)) throw e;
        probes.push({ rule: c.rule, status: "invalid", error: e.message, fallback: c.fallback_kernel });
        continue;
      }
      if (applied && applied.error) {
        probes.push({ rule: c.rule, status: "error", error: applied.error, fallback: c.fallback_kernel });
        continue;
      }
      changed = true;
      host("measure", makeMeasureAsk(config, Math.min(2, config.tokens)));
      const m = parseMetric(host("measure", makeMeasureAsk(config)));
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
    failed = true;
    throw e;
  } finally {
    if (changed) {
      const restore = { shape: baseShape, favor: baseFavor != null ? baseFavor : null };
      const restored = host("apply", Object.assign({ recipe: restore }, extra));
      if (restored && restored.error && !failed) {
        throw new Error(`restore after rule probe failed: ${restored.error}`);
      }
      if (!failed && !(restored && restored.error)) {
        host("measure", makeMeasureAsk(config, Math.min(2, config.tokens)));
      }
    }
  }
  return probes;
}

function emitProfile(schema, metrics, explained, knobs, guardBase, ruleProbes, config) {
  if (config.json) return;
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
