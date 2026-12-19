// Recipe v2 resolver (schema 2.0.0).
//
// Dependency-free ES module executed in-process by tessera-script (QuickJS)
// and importable by any JavaScript runtime.

export const SCHEMA_VERSION = "2.0.0";
const SCHEMA_MAJOR = 2;
const SCHEMA_MINOR = 0;

export const RAM_STEPS = [8, 12, 16, 24, 32, 48, 64, 96, 128, 192, 256, 512];
export const KV_PAGE_ROWS = 64;
export const DEFAULT_MIN_CONTEXT = 131072;
export const DEFAULT_TARGET_CONTEXT = 262144;
export const DEFAULT_MAX_SLOTS = 16;
export const SLIDER_SLOTS = [1, 2, 4, 8, 16];

const GIB = 1024 * 1024 * 1024;
const PATCH_KEYS = ["weights", "lower", "draft", "serve", "config"];

function isObj(v) {
  return v !== null && typeof v === "object" && !Array.isArray(v);
}

function deepClone(v) {
  if (Array.isArray(v)) return v.map(deepClone);
  if (isObj(v)) {
    const out = {};
    for (const k of Object.keys(v)) out[k] = deepClone(v[k]);
    return out;
  }
  return v;
}

/**
 * Merges `patch` into `base`: objects merge key-by-key, arrays and scalars replace,
 * and `null` removes a key.
 */
export function mergePatch(base, patch) {
  if (!isObj(patch)) return deepClone(patch);
  const out = isObj(base) ? deepClone(base) : {};
  for (const k of Object.keys(patch)) {
    const v = patch[k];
    if (v === null) {
      delete out[k];
    } else if (isObj(v) && isObj(out[k])) {
      out[k] = mergePatch(out[k], v);
    } else {
      out[k] = deepClone(v);
    }
  }
  return out;
}

/** Case-insensitive wildcard matcher supporting `*` (mirrors profile.rs::glob_match). */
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
  const m = /^(\d+)\.(\d+)\.(\d+)$/.exec(String(v ?? "").trim());
  if (!m) return null;
  return [Number(m[1]), Number(m[2]), Number(m[3])];
}

export function compareSemver(a, b) {
  const pa = parseSemver(a);
  const pb = parseSemver(b);
  if (!pa || !pb) return null;
  return pa[0] - pb[0] || pa[1] - pb[1] || pa[2] - pb[2];
}

/** Checks whether `version` satisfies a `>=X.Y.Z` gate. Null/absent version skips the gate. */
export function satisfiesGate(version, gate) {
  if (!gate || version == null || version === "") return true;
  const m = /^>=(\d+\.\d+\.\d+)$/.exec(String(gate).trim());
  if (!m) return false;
  const c = compareSemver(version, m[1]);
  return c !== null && c >= 0;
}

function assertSchemaVersion(doc, label) {
  if (!isObj(doc)) throw new Error(`${label}: expected an object`);
  const parsed = parseSemver(doc.schema);
  if (!parsed) {
    throw new Error(`${label}: invalid schema version ${JSON.stringify(doc.schema)}`);
  }
  if (parsed[0] !== SCHEMA_MAJOR || parsed[1] > SCHEMA_MINOR) {
    throw new Error(
      `${label}: schema ${doc.schema} requires a newer resolver (supports ${SCHEMA_MAJOR}.${SCHEMA_MINOR}.x)`,
    );
  }
}

// Device architectures with no separate device memory.
const UNIFIED_ARCHES = ["sm_121", "gfx1151"];

/** Builds a machine from a backend and a memory size in GiB. */
export function syntheticMachine(spec) {
  if (!isObj(spec) || typeof spec.backend !== "string" || !spec.backend) {
    throw new Error("machine: backend is required");
  }
  const gib = spec.memory_gib;
  if (typeof gib !== "number" || !Number.isFinite(gib) || gib < 0) {
    throw new Error(`machine: invalid memory_gib ${JSON.stringify(gib)}`);
  }
  const backend = spec.backend;
  const shares =
    typeof spec.shares_host_memory === "boolean"
      ? spec.shares_host_memory
      : backend === "metal" || backend === "host" || UNIFIED_ARCHES.includes(spec.device_arch);
  const bytes = Math.round(gib * GIB);
  const room = shares && backend === "metal" ? Math.floor(bytes / 4) * 3 : bytes;
  return {
    backend,
    device_arch: spec.device_arch ?? "",
    device: "",
    nodes: 1,
    fabric: null,
    shares_host_memory: shares,
    device_memory_bytes: bytes,
    host_memory_bytes: bytes,
    room_bytes: room,
    host_room_bytes: bytes,
    tesserax: null,
  };
}

/** Computes nearest `ram_step` (GiB) and canonical `class` string for a machine. */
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
  const installedBytes = sharesHost ? (hostMem || deviceMem) : (deviceMem || hostMem);
  const installedGib = installedBytes / GIB;

  let ramStep = RAM_STEPS[0];
  let bestDiff = Math.abs(installedGib - ramStep);
  for (let i = 1; i < RAM_STEPS.length; i++) {
    const diff = Math.abs(installedGib - RAM_STEPS[i]);
    if (diff < bestDiff) {
      bestDiff = diff;
      ramStep = RAM_STEPS[i];
    }
  }

  const roomBytes = Number(
    machine.room_bytes ?? (sharesHost ? (deviceMem || hostMem) : deviceMem),
  );
  const hostRoomBytes = Number(machine.host_room_bytes ?? hostMem);
  const archPart = deviceArch || "unknown";
  const cls =
    `${backend}.${archPart}.${ramStep}g.${nodes}x` +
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
    tesserax: machine.tesserax ?? null,
    ram_step: ramStep,
    class: cls,
  };
}

function matchesNames(spec, value) {
  if (spec === undefined) return true;
  if (Array.isArray(spec)) return spec.includes(value);
  return spec === value;
}

function matchesScope(scope, variantName, nodes, fabric) {
  if (!isObj(scope)) return false;
  if (scope.variant !== undefined && !matchesNames(scope.variant, variantName)) return false;
  if (scope.nodes !== undefined && !matchesNames(scope.nodes, nodes)) return false;
  if (scope.fabric !== undefined) {
    if (fabric === null) return false;
    if (!matchesNames(scope.fabric, fabric)) return false;
  }
  return true;
}

function applyRecipePatch(recipe, patch) {
  let changed = false;
  for (const k of PATCH_KEYS) {
    if (patch[k] !== undefined) {
      changed = true;
      if (patch[k] === null) {
        delete recipe[k];
      } else {
        recipe[k] = mergePatch(recipe[k], patch[k]);
        if (k === "weights" && isObj(recipe.weights?.extra) && Object.keys(recipe.weights.extra).length === 0) {
          delete recipe.weights.extra;
        }
        if (k === "weights" && isObj(recipe.weights?.extra_magnets) && Object.keys(recipe.weights.extra_magnets).length === 0) {
          delete recipe.weights.extra_magnets;
        }
        if (isObj(recipe[k]) && Object.keys(recipe[k]).length === 0) {
          delete recipe[k];
        }
      }
    }
  }
  return changed;
}

function applyKvPatch(kv, patch) {
  if (!isObj(patch)) return kv;
  const out = kv ? deepClone(kv) : { ladder: [], opt_in: [], bytes_per_token: {} };
  if (Array.isArray(patch.ladder)) out.ladder = [...patch.ladder];
  if (Array.isArray(patch.opt_in)) out.opt_in = [...patch.opt_in];
  if (isObj(patch.bytes_per_token)) {
    out.bytes_per_token = mergePatch(out.bytes_per_token ?? {}, patch.bytes_per_token);
  }
  return out;
}

function applySizePatch(size, patch) {
  if (!isObj(patch)) return size;
  const out = { ...size };
  if (patch.device_bytes !== undefined) out.device_bytes = patch.device_bytes;
  if (patch.host_bytes !== undefined) out.host_bytes = patch.host_bytes;
  if (patch.disk_bytes !== undefined) out.disk_bytes = patch.disk_bytes;
  return out;
}

function roundDownPage(rows) {
  if (rows <= 0 || !Number.isFinite(rows)) return 0;
  return Math.floor(Math.floor(rows) / KV_PAGE_ROWS) * KV_PAGE_ROWS;
}

function poolFor(budgetBytes, kv, dtype) {
  if (budgetBytes <= 0 || !kv || !isObj(kv.bytes_per_token)) return 0;
  const bpt = kv.bytes_per_token[dtype];
  if (typeof bpt !== "number" || !(bpt > 0)) return 0;
  return roundDownPage(budgetBytes / bpt);
}

function globSpecificity(pattern) {
  let literal = 0;
  for (let i = 0; i < pattern.length; i++) {
    if (pattern[i] !== "*") literal++;
  }
  return literal;
}

/** Step 1: walk each overlay document from backend down matching device_arch nodes. */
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
      notes.push({
        kind: "overlay_model_mismatch",
        doc: docLabel,
        expected: modelId,
        got: doc.model_id,
      });
      continue;
    }
    const root = doc.overlays?.[m.backend];
    if (!isObj(root)) continue;

    const nodes = [];
    let current = root;
    let currentPath = m.backend;

    while (current) {
      if (!satisfiesGate(m.tesserax, current.min_tesserax)) {
        notes.push({
          kind: "overlay_skipped_tesserax",
          doc: docLabel,
          path: currentPath,
          min_tesserax: current.min_tesserax,
        });
        break;
      }
      // Warn about unknown variant names in scoped patches (Section 4.2).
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
        notes.push({
          kind: "overlapping_overlays",
          doc: docLabel,
          path: currentPath,
          keys: matched,
        });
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

  if (variant.status === "retired") {
    return null;
  }

  // Hardware capability requirements on weights (Section 4.4).
  if (isObj(variant.requires)) {
    if (variant.requires.backend && variant.requires.backend !== m.backend) {
      return null;
    }
    if (variant.requires.arch && !globMatch(variant.requires.arch, m.device_arch)) {
      return null;
    }
  }

  // min_tesserax gates on base and variant.
  for (const gate of [modelDoc.base?.min_tesserax, variant.min_tesserax]) {
    if (gate && !satisfiesGate(m.tesserax, gate)) {
      notes.push({
        kind: "upgrade_tesserax",
        variant: vName,
        min_tesserax: gate,
        have: m.tesserax,
      });
      return null;
    }
  }

  // Step 2: compute effective size, kv, and overlay patches for this variant.
  let size = { device_bytes: 0, host_bytes: 0, disk_bytes: 0 };
  if (isObj(variant.size)) size = applySizePatch(size, variant.size);

  let kv = modelDoc.kv
    ? {
        ladder: [...(modelDoc.kv.ladder ?? [])],
        opt_in: [...(modelDoc.kv.opt_in ?? [])],
        bytes_per_token: deepClone(modelDoc.kv.bytes_per_token ?? {}),
      }
    : null;

  let hasMultiNodeSize = false;
  const matchedOverlayEntries = [];

  for (const docPath of overlayPaths) {
    for (const { path, node } of docPath.nodes) {
      const src = node.source ?? docPath.defaultSource;
      if (isObj(node.kv)) kv = applyKvPatch(kv, node.kv);
      if (PATCH_KEYS.some((k) => node[k] !== undefined)) {
        matchedOverlayEntries.push({ doc: docPath.doc, path, source: src, patch: node });
      }
      if (Array.isArray(node.scoped)) {
        for (let si = 0; si < node.scoped.length; si++) {
          const sp = node.scoped[si];
          if (!matchesScope(sp.for, vName, m.nodes, m.fabric)) continue;
          if (isObj(sp.kv)) kv = applyKvPatch(kv, sp.kv);
          if (isObj(sp.size)) {
            size = applySizePatch(size, sp.size);
            if (m.nodes > 1 && sp.for.nodes !== undefined && sp.size.device_bytes > 0) {
              hasMultiNodeSize = true;
            }
          }
          if (PATCH_KEYS.some((k) => sp[k] !== undefined)) {
            matchedOverlayEntries.push({
              doc: docPath.doc,
              path: `${path}/scoped[${si}]`,
              source: src,
              patch: sp,
            });
          }
        }
      }
    }
  }

  // Multi-node rule (Section 4.6): never extrapolate from 1x.
  if (m.nodes > 1 && !hasMultiNodeSize) {
    notes.push({
      kind: "missing_multinode_size",
      variant: vName,
      nodes: m.nodes,
    });
    return null;
  }

  if (!(size.device_bytes > 0)) {
    notes.push({
      kind: "missing_size",
      variant: vName,
    });
    return null;
  }

  const applicableComponents = (modelDoc.components ?? []).filter(
    (c) => !c.for || matchesNames(c.for.variant, vName),
  );

  // Memory math helper for a selection of component rungs (Map<compName, rung | null>).
  const totalsFor = (selection) => {
    let dev = size.device_bytes;
    let host = size.host_bytes ?? 0;
    let disk = size.disk_bytes ?? 0;
    for (const comp of applicableComponents) {
      const rung = selection.get(comp.name);
      if (!rung || !isObj(rung.size)) continue;
      dev += rung.size.device_bytes ?? 0;
      host += rung.size.host_bytes ?? 0;
      disk += rung.size.disk_bytes ?? 0;
    }
    const fixedOnDevice = m.shares_host_memory ? dev + host : dev;
    const budget = m.room_bytes - fixedOnDevice;
    const hostOk = m.shares_host_memory ? true : host <= m.host_room_bytes;
    return { dev, host, disk, fixedOnDevice, budget, hostOk };
  };

  // Validate ask.components keys.
  const askComps = isObj(ask.components) ? ask.components : {};
  const compNames = new Set(applicableComponents.map((c) => c.name));
  for (const ck of Object.keys(askComps)) {
    if (!compNames.has(ck)) {
      notes.push({ kind: "unknown_component_in_ask", variant: vName, component: ck });
    }
  }

  // Non-KV models (embedding, image, detect, speech — Section 4.4).
  if (!kv) {
    const selection = new Map();
    for (const comp of applicableComponents) {
      selection.set(comp.name, comp.required ? comp.ladder[comp.ladder.length - 1] : null);
    }
    const smallest = totalsFor(selection);
    if (!smallest.hostOk || smallest.budget < 0) return null;

    // Promote components in list order while fitting room_bytes and host memory.
    for (const comp of applicableComponents) {
      const asked = askComps[comp.name];
      if (asked !== undefined) {
        if (asked === "none" || asked === null) {
          if (!comp.required) selection.set(comp.name, null);
          continue;
        }
        const rung = comp.ladder.find((r) => r.name === asked);
        if (rung) {
          const prev = selection.get(comp.name);
          selection.set(comp.name, rung);
          const t = totalsFor(selection);
          if (!t.hostOk || t.budget < 0) selection.set(comp.name, prev);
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
    const { recipe, layers } = buildFlatRecipe(modelDoc, variant, applicableComponents, selection, matchedOverlayEntries);
    const chosenComponents = summarizeComponents(applicableComponents, selection);

    return {
      variant: vName,
      label: variant.label ?? vName,
      default: variant.default === true,
      role: null,
      below_target: false,
      components: chosenComponents,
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

  // KV-bearing models: Steps 3–7 and 9.
  const nativeMax = modelMeta.native_max_model_len;
  const floor = Math.min(modelMeta.min_context ?? DEFAULT_MIN_CONTEXT, nativeMax);
  const target = Math.min(modelMeta.target_context ?? DEFAULT_TARGET_CONTEXT, nativeMax);
  const maxSlots = modelMeta.max_slots ?? DEFAULT_MAX_SLOTS;

  const ladder = kv.ladder ?? [];
  const optIn = kv.opt_in ?? [];
  let allowedLadder = ladder;
  if (variant.min_kv) {
    const idx = ladder.indexOf(variant.min_kv);
    if (idx >= 0) allowedLadder = ladder.slice(0, idx + 1);
  }
  if (allowedLadder.length === 0) return null;
  const lowestAllowedKv = allowedLadder[allowedLadder.length - 1];

  // Step 3: smallest build (last rung of each required component, optional components out).
  const selection = new Map();
  for (const comp of applicableComponents) {
    selection.set(comp.name, comp.required ? comp.ladder[comp.ladder.length - 1] : null);
  }
  const smallest = totalsFor(selection);
  const smallestPool = poolFor(smallest.budget, kv, lowestAllowedKv);
  if (!smallest.hostOk || smallestPool < floor) {
    return null;
  }

  // Step 4: bar.
  const bar = smallestPool >= target ? target : floor;
  const belowTarget = smallestPool < target;

  // Step 5: components.
  // First lock explicit ask.components (allowed as long as pool stays >= floor).
  const locked = new Set();
  for (const comp of applicableComponents) {
    const asked = askComps[comp.name];
    if (asked === undefined) continue;
    if (asked === "none" || asked === null) {
      if (comp.required) {
        notes.push({
          kind: "required_component_cannot_be_none",
          variant: vName,
          component: comp.name,
        });
      } else {
        selection.set(comp.name, null);
        locked.add(comp.name);
      }
      continue;
    }
    const rung = comp.ladder.find((r) => r.name === asked);
    if (!rung) {
      notes.push({
        kind: "unknown_component_rung_in_ask",
        variant: vName,
        component: comp.name,
        rung: asked,
      });
      continue;
    }
    const prev = selection.get(comp.name);
    selection.set(comp.name, rung);
    const t = totalsFor(selection);
    if (t.hostOk && poolFor(t.budget, kv, lowestAllowedKv) >= floor) {
      locked.add(comp.name);
    } else {
      selection.set(comp.name, prev);
      notes.push({
        kind: "asked_component_does_not_fit",
        variant: vName,
        component: comp.name,
        rung: asked,
      });
    }
  }

  // Then promote remaining components in list order while keeping pool >= bar.
  for (const comp of applicableComponents) {
    if (locked.has(comp.name)) continue;
    const current = selection.get(comp.name);
    let chosen = current;
    for (const rung of comp.ladder) {
      if (rung === current) break;
      selection.set(comp.name, rung);
      const t = totalsFor(selection);
      if (t.hostOk && poolFor(t.budget, kv, lowestAllowedKv) >= bar) {
        chosen = rung;
        break;
      }
    }
    selection.set(comp.name, chosen);
  }

  const finalMem = totalsFor(selection);

  // Step 6: envelope (the slider).
  const slotCandidates = sliderSlotList(maxSlots);
  const envelope = [];

  for (const slots of slotCandidates) {
    let pickedDtype = lowestAllowedKv;
    for (const dtype of allowedLadder) {
      const p = poolFor(finalMem.budget, kv, dtype);
      if (Math.min(nativeMax, Math.floor(p / slots)) >= bar) {
        pickedDtype = dtype;
        break;
      }
    }
    const p = poolFor(finalMem.budget, kv, pickedDtype);
    const context = Math.min(nativeMax, Math.floor(p / slots));
    if (context < floor) continue;
    const cappedPool = roundDownPage(Math.min(p, slots * nativeMax));
    envelope.push({
      slots,
      context,
      kv_dtype: pickedDtype,
      kv_cache_tokens: cappedPool,
      lossy: false,
      opt_in: false,
    });
  }

  // Step 7: opt-in points past the end of the slider, marked as lossy.
  for (const dtype of optIn) {
    const p = poolFor(finalMem.budget, kv, dtype);
    if (p < floor) continue;
    for (const slots of slotCandidates) {
      const context = Math.min(nativeMax, Math.floor(p / slots));
      if (context < floor) continue;
      const cappedPool = roundDownPage(Math.min(p, slots * nativeMax));
      envelope.push({
        slots,
        context,
        kv_dtype: dtype,
        kv_cache_tokens: cappedPool,
        lossy: true,
        opt_in: true,
      });
    }
  }

  if (envelope.length === 0) return null;

  // Choose the active slider point for Step 9.
  const activePoint = pickActivePoint({
    envelope,
    ask,
    allowedLadder,
    lowestAllowedKv,
    ladder,
    optIn,
    kv,
    budget: finalMem.budget,
    bar,
    floor,
    nativeMax,
    maxSlots,
    vName,
    notes,
  });
  if (!activePoint) return null;

  const kvDtype = activePoint.kv_dtype;
  const slots = activePoint.slots;
  const kvCacheTokens = activePoint.kv_cache_tokens;
  const maxModelLen = Math.min(nativeMax, kvCacheTokens);
  const kvBytes = Math.ceil(kvCacheTokens * kv.bytes_per_token[kvDtype]);
  const needBytes = finalMem.fixedOnDevice + kvBytes;
  const headroomBytes = m.room_bytes - needBytes;

  // Step 9: emit flat recipe and provenance.
  const { recipe, layers } = buildFlatRecipe(modelDoc, variant, applicableComponents, selection, matchedOverlayEntries);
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
    headroom_bytes: headroomBytes,
    recipe,
    layers,
  };
}

function pickActivePoint({
  envelope,
  ask,
  allowedLadder,
  lowestAllowedKv,
  ladder,
  optIn,
  kv,
  budget,
  bar,
  floor,
  nativeMax,
  maxSlots,
  vName,
  notes,
}) {
  const safePoints = envelope.filter((pt) => !pt.opt_in);
  const askedSlots = ask.slots !== undefined && ask.slots !== null ? Number(ask.slots) : null;
  const askedKv = ask.kv_dtype !== undefined && ask.kv_dtype !== null ? String(ask.kv_dtype) : null;

  if (askedKv !== null) {
    const validKv = ladder.includes(askedKv) || optIn.includes(askedKv);
    if (!validKv || !(kv.bytes_per_token?.[askedKv] > 0)) {
      notes.push({ kind: "unknown_kv_dtype_in_ask", variant: vName, kv_dtype: askedKv });
      return null;
    }
    const p = poolFor(budget, kv, askedKv);
    if (askedSlots !== null) {
      if (!Number.isInteger(askedSlots) || askedSlots < 1 || askedSlots > maxSlots) {
        notes.push({ kind: "invalid_slots_in_ask", variant: vName, slots: askedSlots, max_slots: maxSlots });
        return null;
      }
      const context = Math.min(nativeMax, Math.floor(p / askedSlots));
      if (context < floor) {
        notes.push({ kind: "asked_point_below_floor", variant: vName, slots: askedSlots, kv_dtype: askedKv, context, floor });
        return null;
      }
      return {
        slots: askedSlots,
        context,
        kv_dtype: askedKv,
        kv_cache_tokens: roundDownPage(Math.min(p, askedSlots * nativeMax)),
        lossy: optIn.includes(askedKv),
        opt_in: optIn.includes(askedKv),
      };
    }
    // No askedSlots: pick highest slider slot for askedKv that reaches bar, else highest >= floor.
    const candidates = sliderSlotList(maxSlots)
      .map((s) => ({
        slots: s,
        context: Math.min(nativeMax, Math.floor(p / s)),
        kv_dtype: askedKv,
        kv_cache_tokens: roundDownPage(Math.min(p, s * nativeMax)),
        lossy: optIn.includes(askedKv),
        opt_in: optIn.includes(askedKv),
      }))
      .filter((pt) => pt.context >= floor);
    if (candidates.length === 0) {
      notes.push({ kind: "asked_kv_below_floor", variant: vName, kv_dtype: askedKv });
      return null;
    }
    const atBar = candidates.filter((pt) => pt.context >= bar);
    return (atBar.length > 0 ? atBar : candidates)[(atBar.length > 0 ? atBar : candidates).length - 1];
  }

  if (askedSlots !== null) {
    if (!Number.isInteger(askedSlots) || askedSlots < 1 || askedSlots > maxSlots) {
      notes.push({ kind: "invalid_slots_in_ask", variant: vName, slots: askedSlots, max_slots: maxSlots });
      return null;
    }
    const existing = safePoints.find((pt) => pt.slots === askedSlots);
    if (existing) return existing;
    let pickedDtype = lowestAllowedKv;
    for (const dtype of allowedLadder) {
      const p = poolFor(budget, kv, dtype);
      if (Math.min(nativeMax, Math.floor(p / askedSlots)) >= bar) {
        pickedDtype = dtype;
        break;
      }
    }
    const p = poolFor(budget, kv, pickedDtype);
    const context = Math.min(nativeMax, Math.floor(p / askedSlots));
    if (context < floor) {
      notes.push({ kind: "asked_slots_below_floor", variant: vName, slots: askedSlots, context, floor });
      return null;
    }
    return {
      slots: askedSlots,
      context,
      kv_dtype: pickedDtype,
      kv_cache_tokens: roundDownPage(Math.min(p, askedSlots * nativeMax)),
      lossy: false,
      opt_in: false,
    };
  }

  // Default: highest safe slots that still gives every session at least `bar`, else highest safe point.
  const atBar = safePoints.filter((pt) => pt.context >= bar);
  if (atBar.length > 0) return atBar[atBar.length - 1];
  return safePoints[safePoints.length - 1] ?? null;
}

function buildFlatRecipe(modelDoc, variant, applicableComponents, selection, matchedOverlayEntries) {
  const recipe = { name: modelDoc.model.id };
  const layers = [];

  if (isObj(modelDoc.base) && applyRecipePatch(recipe, modelDoc.base)) {
    layers.push({ doc: "model", path: "base", source: "model" });
  }
  if (applyRecipePatch(recipe, variant)) {
    layers.push({ doc: "model", path: `variants/${variant.name}`, source: "model" });
  }
  for (const comp of applicableComponents) {
    const rung = selection.get(comp.name);
    if (!rung) continue;
    if (applyRecipePatch(recipe, rung)) {
      layers.push({
        doc: "model",
        path: `components/${comp.name}/${rung.name}`,
        source: "model",
      });
    }
  }
  for (const entry of matchedOverlayEntries) {
    if (applyRecipePatch(recipe, entry.patch)) {
      layers.push({ doc: entry.doc, path: entry.path, source: entry.source });
    }
  }
  return { recipe, layers };
}

function summarizeComponents(applicableComponents, selection) {
  const out = {};
  for (const comp of applicableComponents) {
    const rung = selection.get(comp.name);
    out[comp.name] = rung
      ? { rung: rung.name, ...(rung.note ? { note: rung.note } : {}) }
      : { rung: null };
  }
  return out;
}

function resolveImpl(modelDoc, overlaysInput, machine, askInput) {
  assertSchemaVersion(modelDoc, "model");
  if (modelDoc.kind !== "model") {
    throw new Error(`model: expected kind "model", got ${JSON.stringify(modelDoc.kind)}`);
  }
  const m = classifyMachine(machine);
  const ask = isObj(askInput) ? askInput : {};
  const overlayDocs = Array.isArray(overlaysInput)
    ? overlaysInput
    : overlaysInput
      ? [overlaysInput]
      : [];

  const notes = [];
  const knownVariants = new Set((modelDoc.variants ?? []).map((v) => v.name));
  const overlayPaths = collectOverlayPaths(overlayDocs, modelDoc.model?.id, knownVariants, m, notes);

  // Resolve every variant in quality order (array order).
  const fitting = [];
  for (const variant of modelDoc.variants ?? []) {
    const res = resolveVariant(modelDoc, variant, overlayPaths, m, ask, notes);
    if (res) fitting.push(res);
  }

  if (fitting.length === 0) {
    return {
      machine: m,
      options: [],
      chosen: null,
      notes,
    };
  }

  // Step 8: two options (`quality` and `fast`), no middle option.
  const defaultVar = fitting.find((v) => v.default);
  const R = defaultVar ?? fitting[0];
  const rIdx = fitting.indexOf(R);

  let options;
  if (rIdx > 0) {
    options = [
      { ...fitting[0], role: "quality" },
      { ...R, role: "fast" },
    ];
  } else if (fitting.length > 1) {
    options = [
      { ...R, role: "quality" },
      { ...fitting[1], role: "fast" },
    ];
  } else {
    options = [{ ...R, role: null }];
  }

  // Chosen option: asked variant if given, else R.
  let chosen;
  if (ask.variant !== undefined && ask.variant !== null) {
    const asked = fitting.find((v) => v.variant === ask.variant);
    if (asked) {
      const inOptions = options.find((o) => o.variant === asked.variant);
      chosen = inOptions ?? asked;
    } else {
      notes.push({ kind: "asked_variant_unavailable", variant: ask.variant });
      chosen = null;
    }
  } else {
    chosen = options.find((o) => o.variant === R.variant) ?? R;
  }

  return {
    machine: m,
    options,
    chosen,
    notes,
  };
}

/**
 * Resolves a model definition + ordered overlay documents for a machine and optional ask.
 * Supports both `resolve(model, overlays, machine, ask)` and single-object
 * `resolve({ model, overlays, machine, ask })` (used by Tessera's QuickJS script runner).
 */
export function resolve(modelOrInput, overlays, machine, ask) {
  if (
    arguments.length === 1 &&
    isObj(modelOrInput) &&
    modelOrInput.kind !== "model" &&
    "model" in modelOrInput &&
    "machine" in modelOrInput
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
