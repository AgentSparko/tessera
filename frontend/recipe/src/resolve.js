// Recipe v2 resolver (schema 2.0.0).
// Dependency-free ES module for QuickJS and JS runtimes.

export const SCHEMA_VERSION = "2.0.0";
const SCHEMA_MAJOR = 2;
const SCHEMA_MINOR = 0;

export const RAM_STEPS = [8, 12, 16, 24, 32, 48, 64, 96, 128, 192, 256, 512];
export const KV_PAGE_ROWS = 64;
export const DEFAULT_MIN_CONTEXT = 131072;
export const DEFAULT_TARGET_CONTEXT = 262144;
export const DEFAULT_MAX_SLOTS = 16;
export const SLIDER_SLOTS = [1, 2, 4, 8, 16];

const MIB = 1024 * 1024;
const GIB = 1024 * MIB;
const PATCH_KEYS = ["weights", "lower", "draft", "serve", "config"];
const UNIFIED_ARCHES = ["sm_121", "gfx1151"];
const SCHEMA_RE = /^(0|[1-9]\d*)\.(0|[1-9]\d*)\.(0|[1-9]\d*)$/;
const SEMVER_RE =
  /^(0|[1-9]\d*)\.(0|[1-9]\d*)\.(0|[1-9]\d*)(?:-((?:0|[1-9]\d*|\d*[a-zA-Z-][0-9a-zA-Z-]*)(?:\.(?:0|[1-9]\d*|\d*[a-zA-Z-][0-9a-zA-Z-]*))*))?(?:\+([0-9a-zA-Z-]+(?:\.[0-9a-zA-Z-]+)*))?$/;

const PROTO_KEYS = new Set(["__proto__", "constructor", "prototype"]);
const hasOwn = (o, k) => Object.prototype.hasOwnProperty.call(o, k);
const SIZE_FIELDS = ["device_bytes", "host_bytes", "disk_bytes"];

function setOwn(obj, key, value) {
  Object.defineProperty(obj, key, {
    value,
    enumerable: true,
    configurable: true,
    writable: true,
  });
}

function sizeValue(value, label) {
  if (value === undefined) return 0;
  if (typeof value !== "number" || !Number.isFinite(value) || value < 0) {
    throw new Error(`${label}: expected a finite nonnegative number`);
  }
  return value;
}

function safeKey(k) {
  if (PROTO_KEYS.has(k)) throw new Error(`disallowed key ${JSON.stringify(k)}`);
  return k;
}

function assertSafeKeys(v) {
  if (Array.isArray(v)) { for (const x of v) assertSafeKeys(x); return; }
  if (isObj(v)) for (const k of Object.keys(v)) { safeKey(k); assertSafeKeys(v[k]); }
}

function isObj(v) {
  return v !== null && typeof v === "object" && !Array.isArray(v);
}

function deepClone(v) {
  if (Array.isArray(v)) return v.map(deepClone);
  if (isObj(v)) {
    const out = {};
    for (const k of Object.keys(v)) { safeKey(k); setOwn(out, k, deepClone(v[k])); }
    return out;
  }
  return v;
}

// Merges patch into base: objects recurse, null removes keys.
export function mergePatch(base, patch) {
  if (!isObj(patch)) return deepClone(patch);
  const out = isObj(base) ? deepClone(base) : {};
  for (const k of Object.keys(patch)) {
    safeKey(k);
    const v = patch[k];
    if (v === null) {
      delete out[k];
    } else if (isObj(v) && hasOwn(out, k) && isObj(out[k])) {
      setOwn(out, k, mergePatch(out[k], v));
    } else {
      setOwn(out, k, deepClone(v));
    }
  }
  return out;
}

// Case-insensitive wildcard matcher supporting `*`.
export function globMatch(pattern, text) {
  const p = String(pattern ?? "").toLowerCase();
  const t = String(text ?? "").toLowerCase();
  let pi = 0;
  let ti = 0;
  let starP = -1;
  let starT = 0;
  while (ti < t.length) {
    if (pi < p.length && p[pi] === t[ti]) {
      pi++;
      ti++;
    } else if (pi < p.length && p[pi] === "*") {
      starP = pi++;
      starT = ti;
    } else if (starP !== -1) {
      pi = starP + 1;
      ti = ++starT;
    } else {
      return false;
    }
  }
  while (pi < p.length && p[pi] === "*") pi++;
  return pi === p.length;
}

function parseSemver(v) {
  const m = SEMVER_RE.exec(String(v ?? "").trim());
  if (!m) return null;
  return [Number(m[1]), Number(m[2]), Number(m[3]), m[4] ? m[4].split(".") : []];
}

export function compareSemver(a, b) {
  const pa = parseSemver(a);
  const pb = parseSemver(b);
  if (!pa || !pb) return null;
  const core = pa[0] - pb[0] || pa[1] - pb[1] || pa[2] - pb[2];
  if (core !== 0) return core;
  const [preA, preB] = [pa[3], pb[3]];
  if (preA.length === 0 && preB.length === 0) return 0;
  if (preA.length === 0) return 1;
  if (preB.length === 0) return -1;
  const n = Math.min(preA.length, preB.length);
  for (let i = 0; i < n; i++) {
    if (preA[i] === preB[i]) continue;
    const na = /^\d+$/.test(preA[i]);
    const nb = /^\d+$/.test(preB[i]);
    if (na && nb) return preA[i].length - preB[i].length || (preA[i] < preB[i] ? -1 : 1);
    if (na !== nb) return na ? -1 : 1;
    return preA[i] < preB[i] ? -1 : 1;
  }
  return preA.length - preB.length;
}

// Checks whether version satisfies a `>=X.Y.Z` gate.
export function satisfiesGate(version, gate) {
  if (!gate || version == null || version === "") return true;
  const g = String(gate).trim();
  if (!g.startsWith(">=") || /^\s/.test(g.slice(2))) return false;
  const c = compareSemver(version, g.slice(2));
  return c !== null && c >= 0;
}

function assertSchemaVersion(doc, label) {
  if (!isObj(doc)) throw new Error(`${label}: expected an object`);
  const m = typeof doc.schema === "string" ? SCHEMA_RE.exec(doc.schema) : null;
  if (!m) throw new Error(`${label}: invalid schema version ${JSON.stringify(doc.schema)}`);
  if (Number(m[1]) !== SCHEMA_MAJOR || Number(m[2]) > SCHEMA_MINOR) {
    throw new Error(
      `${label}: schema ${doc.schema} requires a newer resolver (supports ${SCHEMA_MAJOR}.${SCHEMA_MINOR}.x)`,
    );
  }
}

function defaultReserveBytes(roomBytes) {
  if (!(roomBytes > 0) || !Number.isFinite(roomBytes)) return 0;
  return Math.min(
    2 * GIB,
    Math.max(Math.min(512 * MIB, Math.floor(roomBytes * 0.05)), Math.floor(roomBytes * 0.03)),
  );
}

function defaultHostRoom(hostMem) {
  if (!(hostMem > 0) || !Number.isFinite(hostMem)) return hostMem;
  return Math.max(0, hostMem - Math.min(2 * GIB, Math.floor(hostMem * 0.05)));
}

function parseReserve(raw, roomBytes) {
  if (raw === undefined || raw === null) return defaultReserveBytes(roomBytes);
  if (typeof raw !== "number" || !Number.isFinite(raw) || raw < 0) {
    throw new Error(`machine: invalid reserve_bytes ${JSON.stringify(raw)}`);
  }
  return Math.floor(raw);
}

// Builds a synthetic machine from backend and memory in GiB.
export function syntheticMachine(spec) {
  if (!isObj(spec) || typeof spec.backend !== "string" || !spec.backend) {
    throw new Error("machine: backend is required");
  }
  const gib = spec.memory_gib;
  if (typeof gib !== "number" || !Number.isFinite(gib) || gib < 0) {
    throw new Error(`machine: invalid memory_gib ${JSON.stringify(gib)}`);
  }
  const hasHost = spec.host_memory_gib !== undefined && spec.host_memory_gib !== null;
  if (hasHost && (typeof spec.host_memory_gib !== "number" || !Number.isFinite(spec.host_memory_gib) || spec.host_memory_gib < 0)) {
    throw new Error(`machine: invalid host_memory_gib ${JSON.stringify(spec.host_memory_gib)}`);
  }
  const backend = spec.backend;
  const shares = typeof spec.shares_host_memory === "boolean"
    ? spec.shares_host_memory
    : backend === "metal" || backend === "host" || UNIFIED_ARCHES.includes(spec.device_arch);
  const bytes = Math.round(gib * GIB);
  let room = bytes;
  if (shares && backend === "metal") {
    room = Math.max(0, bytes - Math.min(20 * GIB, Math.max(Math.round(bytes * 0.28), Math.min(Math.round(4.5 * GIB), Math.round(bytes * 0.35)))));
  } else if (shares) {
    room = Math.max(0, bytes - Math.min(8 * GIB, Math.max(Math.min(2 * GIB, Math.round(bytes * 0.1)), Math.round(bytes * 0.05))));
  }
  const hostBytes = hasHost
    ? Math.round(spec.host_memory_gib * GIB)
    : shares ? bytes : Math.round(Math.max(64, gib * 2) * GIB);
  const hostRoom = shares && (!hasHost || hostBytes === bytes) ? room : defaultHostRoom(hostBytes);
  const nodes = Number.isInteger(spec.nodes) && spec.nodes >= 1 ? spec.nodes : 1;
  const fabric = typeof spec.fabric === "string" && spec.fabric ? spec.fabric : null;
  const tesserax = typeof spec.tesserax === "string" && spec.tesserax ? spec.tesserax : null;
  const out = {
    backend,
    device_arch: spec.device_arch ?? "",
    device: "",
    nodes,
    fabric,
    shares_host_memory: shares,
    device_memory_bytes: bytes,
    host_memory_bytes: hostBytes,
    room_bytes: room,
    host_room_bytes: hostRoom,
    tesserax,
  };
  if (spec.reserve_bytes !== undefined && spec.reserve_bytes !== null) {
    out.reserve_bytes = parseReserve(spec.reserve_bytes, room);
  }
  return out;
}

// Computes nearest ram_step and canonical class for a machine.
export function classifyMachine(machine) {
  if (!isObj(machine) || typeof machine.backend !== "string" || !machine.backend) {
    throw new Error("machine: backend is required");
  }
  const backend = machine.backend;
  const deviceArch = machine.device_arch ?? "";
  const nodes = Number.isInteger(machine.nodes) && machine.nodes >= 1 ? machine.nodes : 1;
  const fabric = typeof machine.fabric === "string" && machine.fabric ? machine.fabric : null;
  const sharesHost = machine.shares_host_memory === true || backend === "host";
  const deviceMem = Number(machine.device_memory_bytes ?? 0);
  const hostMem = Number(machine.host_memory_bytes ?? 0);
  const installedGib = (sharesHost ? hostMem || deviceMem : deviceMem || hostMem) / GIB;

  let ramStep = RAM_STEPS[0];
  let bestDiff = Math.abs(installedGib - ramStep);
  for (let i = 1; i < RAM_STEPS.length; i++) {
    const diff = Math.abs(installedGib - RAM_STEPS[i]);
    if (diff < bestDiff) {
      bestDiff = diff;
      ramStep = RAM_STEPS[i];
    }
  }

  const roomBytes = Number(machine.room_bytes ?? (sharesHost ? deviceMem || hostMem : deviceMem));
  const hostRoomBytes =
    machine.host_room_bytes !== undefined && machine.host_room_bytes !== null
      ? Number(machine.host_room_bytes)
      : !sharesHost && hostMem > 0
        ? defaultHostRoom(hostMem)
        : hostMem;
  const reserveBytes = parseReserve(machine.reserve_bytes, roomBytes);
  const cls =
    `${backend}.${deviceArch || "unknown"}.${ramStep}g.${nodes}x` +
    (nodes > 1 && fabric ? `.${fabric}` : "");

  return {
    backend,
    device_arch: deviceArch,
    device: machine.device ?? "",
    nodes,
    fabric,
    shares_host_memory: sharesHost,
    device_memory_bytes: deviceMem,
    host_memory_bytes: hostMem,
    room_bytes: roomBytes,
    host_room_bytes: hostRoomBytes,
    reserve_bytes: reserveBytes,
    tesserax: machine.tesserax ?? null,
    ram_step: ramStep,
    class: cls,
  };
}

function matchesNames(spec, value) {
  if (spec === undefined) return true;
  return Array.isArray(spec) ? spec.includes(value) : spec === value;
}

function matchesScope(scope, variantName, nodes, fabric) {
  if (!isObj(scope)) return false;
  if (scope.variant !== undefined && !matchesNames(scope.variant, variantName)) return false;
  if (scope.nodes !== undefined && !matchesNames(scope.nodes, nodes)) return false;
  if (scope.fabric !== undefined && (fabric === null || !matchesNames(scope.fabric, fabric))) {
    return false;
  }
  return true;
}

function applyRecipePatch(recipe, patch) {
  let changed = false;
  for (const k of PATCH_KEYS) {
    if (!hasOwn(patch, k) || patch[k] === undefined) continue;
    changed = true;
    if (patch[k] === null) { delete recipe[k]; continue; }
    recipe[k] = mergePatch(hasOwn(recipe, k) ? recipe[k] : undefined, patch[k]);
    if (k === "weights") {
      for (const ek of ["extra", "extra_magnets"]) {
        if (hasOwn(recipe.weights, ek) && isObj(recipe.weights[ek]) && Object.keys(recipe.weights[ek]).length === 0) {
          delete recipe.weights[ek];
        }
      }
    }
    if (isObj(recipe[k]) && Object.keys(recipe[k]).length === 0) delete recipe[k];
  }
  return changed;
}

function applyKvPatch(kv, patch) {
  if (!isObj(patch)) return kv;
  const out = kv ? deepClone(kv) : { ladder: [], opt_in: [], bytes_per_token: {} };
  if (hasOwn(patch, "ladder") && Array.isArray(patch.ladder)) out.ladder = [...patch.ladder];
  if (hasOwn(patch, "opt_in") && Array.isArray(patch.opt_in)) out.opt_in = [...patch.opt_in];
  if (hasOwn(patch, "bytes_per_token") && isObj(patch.bytes_per_token)) {
    out.bytes_per_token = mergePatch(out.bytes_per_token ?? {}, patch.bytes_per_token);
  }
  return out;
}

function applySizePatch(size, patch) {
  if (!isObj(patch)) return size;
  const out = { ...size };
  for (const k of SIZE_FIELDS) {
    if (hasOwn(patch, k) && patch[k] !== undefined) out[k] = sizeValue(patch[k], `size.${k}`);
  }
  return out;
}

function applyComponentOverrides(components, compMap, origin, overrideLog) {
  for (const compName of Object.keys(compMap)) {
    safeKey(compName);
    const comp = components.find((c) => c.name === compName);
    const rungMap = compMap[compName];
    if (!comp || !isObj(rungMap)) continue;
    for (const rungName of Object.keys(rungMap)) {
      safeKey(rungName);
      const rung = comp.ladder.find((r) => r.name === rungName);
      const patch = rungMap[rungName];
      if (!rung || !isObj(patch)) continue;
      if (hasOwn(patch, "size") && isObj(patch.size)) rung.size = applySizePatch(rung.size ?? {}, patch.size);
      if (applyRecipePatch(rung, patch) && origin && overrideLog) {
        (overrideLog.get(rung) ?? overrideLog.set(rung, []).get(rung)).push(origin);
      }
    }
  }
}

function roundDownPage(rows) {
  if (rows <= 0 || !Number.isFinite(rows)) return 0;
  return Math.floor(Math.floor(rows) / KV_PAGE_ROWS) * KV_PAGE_ROWS;
}

function poolFor(budgetBytes, kv, dtype) {
  if (budgetBytes <= 0 || !kv || !isObj(kv.bytes_per_token) || !hasOwn(kv.bytes_per_token, dtype)) return 0;
  const bpt = kv.bytes_per_token[dtype];
  if (typeof bpt !== "number" || !(bpt > 0)) return 0;
  return roundDownPage(budgetBytes / bpt);
}

function allocatedPool(pool, slots, nativeMax) {
  return roundDownPage(Math.min(pool, slots * nativeMax));
}

function contextFor(pool, slots, nativeMax) {
  const cap = allocatedPool(pool, slots, nativeMax);
  return cap > 0 ? Math.min(nativeMax, Math.floor(cap / slots)) : 0;
}

function bestContext(pool, slotList, nativeMax) {
  let best = 0;
  for (const s of slotList) {
    const c = contextFor(pool, s, nativeMax);
    if (c > best) best = c;
  }
  return best;
}

function makePoint(slots, pool, dtype, nativeMax, lossy) {
  const kv_cache_tokens = allocatedPool(pool, slots, nativeMax);
  const context = kv_cache_tokens > 0 ? Math.min(nativeMax, Math.floor(kv_cache_tokens / slots)) : 0;
  return { slots, context, kv_dtype: dtype, kv_cache_tokens, lossy, opt_in: lossy };
}

function globSpecificity(pattern) {
  let literal = 0;
  for (let i = 0; i < pattern.length; i++) {
    if (pattern[i] !== "*") literal++;
  }
  return literal;
}

// Step 1: walk each overlay document matching device_arch.
function collectOverlayPaths(overlayDocs, modelId, knownVariants, m, notes) {
  const paths = [];
  for (let i = 0; i < overlayDocs.length; i++) {
    const doc = overlayDocs[i];
    if (!doc) continue;
    const docLabel = doc._label ?? doc.source ?? (i === 0 ? "overlays" : `overlays[${i}]`);
    assertSchemaVersion(doc, docLabel);
    if (doc.kind !== "overlays") {
      throw new Error(`${docLabel}: expected kind "overlays", got ${JSON.stringify(doc.kind)}`);
    }
    if (doc.model_id && modelId && doc.model_id !== modelId) {
      notes.push({ kind: "overlay_model_mismatch", doc: docLabel, expected: modelId, got: doc.model_id });
      continue;
    }
    const root = isObj(doc.overlays) && hasOwn(doc.overlays, m.backend) ? doc.overlays[m.backend] : null;
    if (!isObj(root)) continue;

    const nodes = [];
    let current = root;
    let currentPath = m.backend;

    while (current) {
      if (current.status === "retired") {
        notes.push({ kind: "overlay_skipped_retired", doc: docLabel, path: currentPath });
        break;
      }
      if (!satisfiesGate(m.tesserax, current.min_tesserax)) {
        notes.push({
          kind: "overlay_skipped_tesserax",
          doc: docLabel,
          path: currentPath,
          min_tesserax: current.min_tesserax,
        });
        break;
      }
      if (Array.isArray(current.scoped)) {
        for (let si = 0; si < current.scoped.length; si++) {
          const vSpec = current.scoped[si]?.for?.variant;
          if (vSpec === undefined) continue;
          const names = Array.isArray(vSpec) ? vSpec : [vSpec];
          for (const vn of names) {
            if (!knownVariants.has(vn)) {
              notes.push({
                kind: "unknown_variant_in_overlay",
                doc: docLabel,
                path: `${currentPath}/scoped[${si}]`,
                variant: vn,
              });
            }
          }
        }
      }
      nodes.push({ path: currentPath, node: current });

      const children = current.overlays;
      if (!isObj(children) || !m.device_arch) break;
      const matched = Object.keys(children).filter((k) => globMatch(k, m.device_arch));
      if (matched.length === 0) break;
      if (matched.length > 1) {
        notes.push({ kind: "overlapping_overlays", doc: docLabel, path: currentPath, keys: matched });
        matched.sort((a, b) => globSpecificity(b) - globSpecificity(a) || a.localeCompare(b));
      }
      const nextKey = matched[0];
      currentPath = `${currentPath}/${nextKey}`;
      current = children[nextKey];
    }

    if (nodes.length > 0) {
      paths.push({ doc: docLabel, defaultSource: doc.source ?? "hand", nodes });
    }
  }
  return paths;
}

function sliderSlotList(maxSlots) {
  const out = SLIDER_SLOTS.filter((s) => s <= maxSlots);
  if (out.length === 0 && maxSlots >= 1) out.push(maxSlots);
  return out;
}

function resolveVariant(modelDoc, variant, overlayPaths, m, ask, notes) {
  const modelMeta = modelDoc.model;
  const vName = variant.name;
  if (variant.status === "retired") return null;

  if (isObj(variant.requires)) {
    if (variant.requires.backend && variant.requires.backend !== m.backend) return null;
    if (variant.requires.arch && !globMatch(variant.requires.arch, m.device_arch)) return null;
  }

  for (const gate of [modelDoc.base?.min_tesserax, variant.min_tesserax]) {
    if (gate && !satisfiesGate(m.tesserax, gate)) {
      notes.push({ kind: "upgrade_tesserax", variant: vName, min_tesserax: gate, have: m.tesserax });
      return null;
    }
  }

  // Step 2: compute effective size, kv, components, and overlay patches.
  let size = { device_bytes: 0, host_bytes: 0, disk_bytes: 0 };
  if (isObj(variant.size)) size = applySizePatch(size, variant.size);

  let kv = modelDoc.kv
    ? {
        ladder: [...(modelDoc.kv.ladder ?? [])],
        opt_in: [...(modelDoc.kv.opt_in ?? [])],
        bytes_per_token: deepClone(modelDoc.kv.bytes_per_token ?? {}),
      }
    : null;

  const applicableComponents = (modelDoc.components ?? [])
    .filter((c) => !c.for || matchesNames(c.for.variant, vName))
    .map((c) => ({ ...c, ladder: (c.ladder ?? []).map((r) => deepClone(r)) }));

  let hasMultiNodeSize = false;
  const matchedOverlayEntries = [];
  const compOverrideLog = new Map();

  for (const docPath of overlayPaths) {
    for (const { path, node } of docPath.nodes) {
      const src = node.source ?? docPath.defaultSource;
      if (hasOwn(node, "kv") && isObj(node.kv)) kv = applyKvPatch(kv, node.kv);
      if (PATCH_KEYS.some((k) => hasOwn(node, k) && node[k] !== undefined)) {
        matchedOverlayEntries.push({ doc: docPath.doc, path, source: src, patch: node });
      }
      if (Array.isArray(node.scoped)) {
        for (let si = 0; si < node.scoped.length; si++) {
          const sp = node.scoped[si];
          if (!matchesScope(sp.for, vName, m.nodes, m.fabric)) continue;
          if (hasOwn(sp, "kv") && isObj(sp.kv)) kv = applyKvPatch(kv, sp.kv);
          if (hasOwn(sp, "components") && isObj(sp.components)) {
            applyComponentOverrides(applicableComponents, sp.components, { doc: docPath.doc, path: `${path}/scoped[${si}]`, source: src }, compOverrideLog);
          }
          if (hasOwn(sp, "size") && isObj(sp.size)) {
            size = applySizePatch(size, sp.size);
            if (m.nodes > 1 && sp.for.nodes !== undefined && sp.size.device_bytes > 0) {
              hasMultiNodeSize = true;
            }
          }
          if (PATCH_KEYS.some((k) => hasOwn(sp, k) && sp[k] !== undefined)) {
            matchedOverlayEntries.push({ doc: docPath.doc, path: `${path}/scoped[${si}]`, source: src, patch: sp });
          }
        }
      }
    }
  }

  if (m.nodes > 1 && !hasMultiNodeSize) {
    notes.push({ kind: "missing_multinode_size", variant: vName, nodes: m.nodes });
    return null;
  }
  if (!(size.device_bytes > 0)) {
    notes.push({ kind: "missing_size", variant: vName });
    return null;
  }

  const usableRoom = Math.max(0, m.room_bytes - m.reserve_bytes);
  const totalsFor = (selection) => {
    let dev = sizeValue(size.device_bytes, "size.device_bytes");
    let host = sizeValue(size.host_bytes, "size.host_bytes");
    let disk = sizeValue(size.disk_bytes, "size.disk_bytes");
    for (const comp of applicableComponents) {
      const rung = selection.get(comp.name);
      if (!rung || !isObj(rung.size)) continue;
      dev += sizeValue(rung.size.device_bytes, `component ${comp.name}.device_bytes`);
      host += sizeValue(rung.size.host_bytes, `component ${comp.name}.host_bytes`);
      disk += sizeValue(rung.size.disk_bytes, `component ${comp.name}.disk_bytes`);
    }
    const fixedOnDevice = m.shares_host_memory ? dev + host : dev;
    const budget = usableRoom - fixedOnDevice;
    if (![dev, host, disk, fixedOnDevice, budget].every((v) => Number.isFinite(v))) {
      throw new Error("size arithmetic overflow");
    }
    return {
      dev,
      host,
      disk,
      fixedOnDevice,
      budget,
      hostOk: m.shares_host_memory ? true : host <= m.host_room_bytes,
    };
  };

  const askComps = isObj(ask.components) ? ask.components : {};
  const compNames = new Set(applicableComponents.map((c) => c.name));
  for (const ck of Object.keys(askComps)) {
    if (!compNames.has(ck)) notes.push({ kind: "unknown_component_in_ask", variant: vName, component: ck });
  }

  // Non-KV models (embedding, image, detect, speech).
  if (!kv) {
    const maxSlots = modelMeta?.max_slots;
    const askedSlots = ask.slots !== undefined && ask.slots !== null ? Number(ask.slots) : null;
    if (askedSlots !== null && (!Number.isInteger(askedSlots) || askedSlots < 1 || (maxSlots && askedSlots > maxSlots))) {
      notes.push({ kind: "invalid_slots_in_ask", variant: vName, slots: askedSlots, max_slots: maxSlots ?? null });
      return null;
    }
    const selection = new Map();
    for (const comp of applicableComponents) {
      selection.set(comp.name, comp.required ? comp.ladder[comp.ladder.length - 1] : null);
    }
    const smallest = totalsFor(selection);
    if (!smallest.hostOk || smallest.budget < 0) return null;

    for (const comp of applicableComponents) {
      const asked = hasOwn(askComps, comp.name) ? askComps[comp.name] : undefined;
      if (asked !== undefined) {
        if (asked === "none" || asked === null) {
          if (comp.required) notes.push({ kind: "required_component_cannot_be_none", variant: vName, component: comp.name });
          else selection.set(comp.name, null);
          continue;
        }
        const rung = comp.ladder.find((r) => r.name === asked);
        if (!rung) {
          notes.push({ kind: "unknown_component_rung_in_ask", variant: vName, component: comp.name, rung: asked });
        } else {
          const prev = selection.get(comp.name);
          selection.set(comp.name, rung);
          const t = totalsFor(selection);
          if (!t.hostOk || t.budget < 0) {
            selection.set(comp.name, prev);
            notes.push({ kind: "asked_component_does_not_fit", variant: vName, component: comp.name, rung: asked });
          }
          continue;
        }
      }
      for (const rung of comp.ladder) {
        const prev = selection.get(comp.name);
        selection.set(comp.name, rung);
        const t = totalsFor(selection);
        if (t.hostOk && t.budget >= 0) break;
        selection.set(comp.name, prev);
      }
    }

    const finalMem = totalsFor(selection);
    const { recipe, layers } = buildFlatRecipe(modelDoc, variant, applicableComponents, selection, matchedOverlayEntries, compOverrideLog);
    if (askedSlots !== null) recipe.serve = { ...(recipe.serve ?? {}), slots: askedSlots };
    return {
      variant: vName,
      label: variant.label ?? vName,
      default: variant.default === true,
      role: null,
      below_target: false,
      components: summarizeComponents(applicableComponents, selection),
      envelope: [],
      kv_dtype: null,
      slots: recipe.serve?.slots ?? null,
      kv_cache_tokens: null,
      max_model_len: null,
      need_bytes: finalMem.fixedOnDevice,
      host_bytes: finalMem.host,
      disk_bytes: finalMem.disk,
      headroom_bytes: m.room_bytes - finalMem.fixedOnDevice,
      recipe,
      layers,
    };
  }

  // KV-bearing models: Steps 3-7 and 9.
  const nativeMax = modelMeta?.native_max_model_len;
  if (!Number.isInteger(nativeMax) || nativeMax <= 0) {
    notes.push({ kind: "invalid_native_max_model_len", variant: vName });
    return null;
  }
  const floor =
    Number.isInteger(ask.min_context) && ask.min_context > 0
      ? Math.min(ask.min_context, nativeMax)
      : ask.allow_below_floor === true
        ? Math.min(KV_PAGE_ROWS, nativeMax)
        : Math.min(modelMeta.min_context ?? DEFAULT_MIN_CONTEXT, nativeMax);
  const target = Math.min(modelMeta.target_context ?? DEFAULT_TARGET_CONTEXT, nativeMax);
  const maxSlots = modelMeta.max_slots ?? DEFAULT_MAX_SLOTS;

  const ladder = kv.ladder ?? [];
  const optIn = kv.opt_in ?? [];
  let allowedLadder = ladder;
  if (variant.min_kv) {
    const idx = ladder.indexOf(variant.min_kv);
    if (idx < 0) {
      notes.push({ kind: "min_kv_not_in_ladder", variant: vName, min_kv: variant.min_kv });
      return null;
    }
    allowedLadder = ladder.slice(0, idx + 1);
  }
  if (allowedLadder.length === 0) return null;
  const lowestAllowedKv = allowedLadder[allowedLadder.length - 1];

  const askedSlots = ask.slots !== undefined && ask.slots !== null ? Number(ask.slots) : null;
  const askedKv = ask.kv_dtype !== undefined && ask.kv_dtype !== null ? String(ask.kv_dtype) : null;
  let invalidAsk = false;
  if (askedKv !== null) {
    const inAllowed = allowedLadder.includes(askedKv) || optIn.includes(askedKv);
    if (!inAllowed) {
      notes.push(
        ladder.includes(askedKv)
          ? { kind: "asked_kv_below_min_kv", variant: vName, kv_dtype: askedKv, min_kv: variant.min_kv }
          : { kind: "unknown_kv_dtype_in_ask", variant: vName, kv_dtype: askedKv },
      );
      invalidAsk = true;
    } else if (!(hasOwn(kv.bytes_per_token ?? {}, askedKv) && kv.bytes_per_token[askedKv] > 0)) {
      notes.push({ kind: "unknown_kv_dtype_in_ask", variant: vName, kv_dtype: askedKv });
      invalidAsk = true;
    }
  }
  if (askedSlots !== null && (!Number.isInteger(askedSlots) || askedSlots < 1 || askedSlots > maxSlots)) {
    notes.push({ kind: "invalid_slots_in_ask", variant: vName, slots: askedSlots, max_slots: maxSlots });
    invalidAsk = true;
  }
  if (invalidAsk) return null;

  // Step 3: smallest build (required last rungs, optional out).
  const slotCandidates = sliderSlotList(maxSlots);
  const checkSlots =
    askedSlots !== null && !slotCandidates.includes(askedSlots)
      ? [askedSlots, ...slotCandidates]
      : slotCandidates;
  const selection = new Map();
  for (const comp of applicableComponents) {
    selection.set(comp.name, comp.required ? comp.ladder[comp.ladder.length - 1] : null);
  }
  const smallest = totalsFor(selection);
  const baseCtx = bestContext(poolFor(smallest.budget, kv, lowestAllowedKv), checkSlots, nativeMax);
  const askedCtx = askedKv ? bestContext(poolFor(smallest.budget, kv, askedKv), checkSlots, nativeMax) : 0;
  const smallestCtx = Math.max(baseCtx, askedCtx);
  if (!smallest.hostOk || !(smallestCtx > 0) || smallestCtx < floor) return null;

  // Step 4: bar and promotion targets.
  const bar = smallestCtx >= target ? Math.max(target, floor) : floor;
  const promoKv = askedKv ?? lowestAllowedKv;
  const promoCtxFor = (budget) => {
    const p = poolFor(budget, kv, promoKv);
    return askedSlots !== null
      ? contextFor(p, askedSlots, nativeMax)
      : bestContext(p, slotCandidates, nativeMax);
  };
  const smallestPromoCtx = promoCtxFor(smallest.budget);
  const promoBar = smallestPromoCtx >= bar ? bar : floor;

  // Step 5: lock explicit ask.components, then promote remaining.
  const locked = new Set();
  for (const comp of applicableComponents) {
    const asked = hasOwn(askComps, comp.name) ? askComps[comp.name] : undefined;
    if (asked === undefined) continue;
    if (asked === "none" || asked === null) {
      if (comp.required) {
        notes.push({ kind: "required_component_cannot_be_none", variant: vName, component: comp.name });
      } else {
        selection.set(comp.name, null);
        locked.add(comp.name);
      }
      continue;
    }
    const rung = comp.ladder.find((r) => r.name === asked);
    if (!rung) {
      notes.push({ kind: "unknown_component_rung_in_ask", variant: vName, component: comp.name, rung: asked });
      continue;
    }
    const prev = selection.get(comp.name);
    selection.set(comp.name, rung);
    const t = totalsFor(selection);
    if (t.hostOk && promoCtxFor(t.budget) >= floor) {
      locked.add(comp.name);
    } else {
      selection.set(comp.name, prev);
      notes.push({ kind: "asked_component_does_not_fit", variant: vName, component: comp.name, rung: asked });
    }
  }

  for (const comp of applicableComponents) {
    if (locked.has(comp.name)) continue;
    const current = selection.get(comp.name);
    let chosen = current;
    for (const rung of comp.ladder) {
      if (rung === current) break;
      selection.set(comp.name, rung);
      const t = totalsFor(selection);
      if (t.hostOk && promoCtxFor(t.budget) >= promoBar) {
        chosen = rung;
        break;
      }
    }
    selection.set(comp.name, chosen);
  }

  const finalMem = totalsFor(selection);

  // Step 6: safe slider envelope.
  const envelope = [];
  for (const slots of slotCandidates) {
    let pickedDtype = lowestAllowedKv;
    for (const dtype of allowedLadder) {
      if (contextFor(poolFor(finalMem.budget, kv, dtype), slots, nativeMax) >= bar) {
        pickedDtype = dtype;
        break;
      }
    }
    const pt = makePoint(slots, poolFor(finalMem.budget, kv, pickedDtype), pickedDtype, nativeMax, false);
    if (pt.kv_cache_tokens > 0 && pt.context >= floor) envelope.push(pt);
  }

  // Step 7: opt-in lossy points past safe envelope.
  for (const dtype of optIn) {
    const p = poolFor(finalMem.budget, kv, dtype);
    if (p <= 0) continue;
    for (const slots of slotCandidates) {
      const pt = makePoint(slots, p, dtype, nativeMax, true);
      if (pt.kv_cache_tokens > 0 && pt.context >= floor) envelope.push(pt);
    }
  }

  if (envelope.length === 0 && askedKv === null && askedSlots === null) return null;

  const activePoint = pickActivePoint({
    envelope, askedSlots, askedKv, allowedLadder, lowestAllowedKv,
    optIn, kv, budget: finalMem.budget, bar, floor, nativeMax, maxSlots, vName, notes,
  });
  if (!activePoint) return null;

  const { kv_dtype: kvDtype, slots, kv_cache_tokens: kvCacheTokens } = activePoint;
  const maxModelLen = Math.min(nativeMax, kvCacheTokens);
  if (!(maxModelLen > 0) || maxModelLen < floor) return null;
  const belowTarget = activePoint.context < target;
  const needBytes = finalMem.fixedOnDevice + Math.ceil(kvCacheTokens * kv.bytes_per_token[kvDtype]);

  // Step 9: emit flat recipe and provenance.
  const { recipe, layers } = buildFlatRecipe(modelDoc, variant, applicableComponents, selection, matchedOverlayEntries, compOverrideLog);
  recipe.serve = {
    ...(recipe.serve ?? {}),
    kv_dtype: kvDtype,
    slots,
    kv_cache_tokens: kvCacheTokens,
    max_model_len: maxModelLen,
  };

  return {
    variant: vName,
    label: variant.label ?? vName,
    default: variant.default === true,
    role: null,
    below_target: belowTarget,
    components: summarizeComponents(applicableComponents, selection),
    envelope,
    kv_dtype: kvDtype,
    slots,
    kv_cache_tokens: kvCacheTokens,
    max_model_len: maxModelLen,
    need_bytes: needBytes,
    host_bytes: finalMem.host,
    disk_bytes: finalMem.disk,
    headroom_bytes: m.room_bytes - needBytes,
    recipe,
    layers,
  };
}

function pickActivePoint(ctx) {
  const {
    envelope, askedSlots, askedKv, allowedLadder, lowestAllowedKv,
    optIn, kv, budget, bar, floor, nativeMax, maxSlots, vName, notes,
  } = ctx;
  const safePoints = envelope.filter((pt) => !pt.opt_in);

  if (askedKv !== null) {
    const p = poolFor(budget, kv, askedKv);
    const lossy = optIn.includes(askedKv);
    if (askedSlots !== null) {
      const pt = makePoint(askedSlots, p, askedKv, nativeMax, lossy);
      if (!(pt.kv_cache_tokens > 0) || pt.context < floor) {
        notes.push({ kind: "asked_point_below_floor", variant: vName, slots: askedSlots, kv_dtype: askedKv, context: pt.context, floor });
        return null;
      }
      return pt;
    }
    const candidates = sliderSlotList(maxSlots)
      .map((s) => makePoint(s, p, askedKv, nativeMax, lossy))
      .filter((pt) => pt.kv_cache_tokens > 0 && pt.context >= floor);
    if (candidates.length === 0) {
      notes.push({ kind: "asked_kv_below_floor", variant: vName, kv_dtype: askedKv });
      return null;
    }
    const atBar = candidates.filter((pt) => pt.context >= bar);
    const pool = atBar.length > 0 ? atBar : candidates;
    return pool[pool.length - 1];
  }

  if (askedSlots !== null) {
    const existing = safePoints.find((pt) => pt.slots === askedSlots);
    if (existing) return existing;
    let pickedDtype = lowestAllowedKv;
    for (const dtype of allowedLadder) {
      if (contextFor(poolFor(budget, kv, dtype), askedSlots, nativeMax) >= bar) {
        pickedDtype = dtype;
        break;
      }
    }
    const pt = makePoint(askedSlots, poolFor(budget, kv, pickedDtype), pickedDtype, nativeMax, false);
    if (!(pt.kv_cache_tokens > 0) || pt.context < floor) {
      notes.push({ kind: "asked_slots_below_floor", variant: vName, slots: askedSlots, context: pt.context, floor });
      return null;
    }
    return pt;
  }

  const atBar = safePoints.filter((pt) => pt.context >= bar);
  return atBar.length > 0 ? atBar[atBar.length - 1] : (safePoints[safePoints.length - 1] ?? null);
}

function buildFlatRecipe(modelDoc, variant, applicableComponents, selection, matchedOverlayEntries, compOverrideLog) {
  const recipe = { name: modelDoc.model.id };
  const layers = [];
  const seen = new Set();
  const push = (e) => { const k = `${e.doc}\0${e.path}`; if (!seen.has(k)) { seen.add(k); layers.push(e); } };
  if (isObj(modelDoc.base) && applyRecipePatch(recipe, modelDoc.base)) push({ doc: "model", path: "base", source: "model" });
  if (applyRecipePatch(recipe, variant)) push({ doc: "model", path: `variants/${variant.name}`, source: "model" });
  for (const comp of applicableComponents) {
    const rung = selection.get(comp.name);
    if (rung && applyRecipePatch(recipe, rung)) {
      push({ doc: "model", path: `components/${comp.name}/${rung.name}`, source: "model" });
      for (const ov of compOverrideLog?.get(rung) ?? []) push(ov);
    }
  }
  for (const entry of matchedOverlayEntries) {
    if (applyRecipePatch(recipe, entry.patch)) push({ doc: entry.doc, path: entry.path, source: entry.source });
  }
  return { recipe, layers };
}

function summarizeComponents(applicableComponents, selection) {
  const out = {};
  for (const comp of applicableComponents) {
    const rung = selection.get(comp.name);
    const value = rung ? { rung: rung.name, ...(rung.note ? { note: rung.note } : {}) } : { rung: null };
    setOwn(out, comp.name, value);
  }
  return out;
}

function resolveImpl(modelDoc, overlaysInput, machine, askInput) {
  assertSafeKeys(modelDoc);
  assertSchemaVersion(modelDoc, "model");
  if (modelDoc.kind !== "model") {
    throw new Error(`model: expected kind "model", got ${JSON.stringify(modelDoc.kind)}`);
  }
  const m = classifyMachine(machine);
  const ask = isObj(askInput) ? askInput : {};
  const overlayDocs = Array.isArray(overlaysInput) ? overlaysInput : overlaysInput ? [overlaysInput] : [];
  assertSafeKeys(overlayDocs);
  assertSafeKeys(ask);
  const notes = [];
  const knownVariants = new Set((modelDoc.variants ?? []).map((v) => v.name));
  const overlayPaths = collectOverlayPaths(overlayDocs, modelDoc.model?.id, knownVariants, m, notes);

  const fitting = [];
  for (const variant of modelDoc.variants ?? []) {
    const res = resolveVariant(modelDoc, variant, overlayPaths, m, ask, notes);
    if (res) fitting.push(res);
  }

  if (fitting.length === 0) {
    return { machine: m, options: [], all_options: [], chosen: null, notes };
  }

  // Step 8: two curated options plus full all_options list.
  const R = fitting.find((v) => v.default) ?? fitting[0];
  const rIdx = fitting.indexOf(R);
  const options =
    rIdx > 0
      ? [
          { ...fitting[0], role: "quality" },
          { ...R, role: "fast" },
        ]
      : fitting.length > 1
        ? [
            { ...R, role: "quality" },
            { ...fitting[1], role: "fast" },
          ]
        : [{ ...R, role: null }];

  const roleByVariant = new Map(options.map((o) => [o.variant, o.role]));
  const allOptions = fitting.map((v) => ({ ...v, role: roleByVariant.get(v.variant) ?? null }));

  let chosen;
  if (ask.variant !== undefined && ask.variant !== null) {
    const asked = allOptions.find((v) => v.variant === ask.variant);
    if (asked) {
      chosen = asked;
    } else {
      notes.push({ kind: "asked_variant_unavailable", variant: ask.variant });
      chosen = null;
    }
  } else {
    chosen = options.find((o) => o.variant === R.variant) ?? R;
  }

  return { machine: m, options, all_options: allOptions, chosen, notes };
}

// Resolves a model and overlays for a machine and ask.
export function resolve(modelOrInput, overlays, machine, ask) {
  if (
    arguments.length === 1 &&
    isObj(modelOrInput) &&
    modelOrInput.kind !== "model" &&
    hasOwn(modelOrInput, "model") &&
    hasOwn(modelOrInput, "machine")
  ) {
    return resolveImpl(
      modelOrInput.model,
      modelOrInput.overlays ?? [],
      modelOrInput.machine,
      modelOrInput.ask ?? {},
    );
  }
  return resolveImpl(modelOrInput, overlays ?? [], machine, ask ?? {});
}
