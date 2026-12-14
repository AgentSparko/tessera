//! Standalone bounded-KV benchmark and evaluation harness (`kv_bench`).

mod helpers;

use helpers::{Failure, detect_bos, prepend_bos};
use serde::{Deserialize, Serialize};
use std::fs::{File, OpenOptions};
use std::io::{BufRead, BufReader, Write};
use std::path::{Path, PathBuf};
use std::process::ExitCode;
use std::time::Instant;
use tessera_engine::{
    BoundedKvConfig, BoundedKvMode, Engine, MoeShard, Parts, PleStore, Recipe, Row, Steps, form,
};

#[derive(Clone, Copy, Default, PartialEq, Eq)]
enum KvArm {
    #[default]
    Full,
    Streaming,
    Merge,
}

#[derive(Clone, Copy, Default, PartialEq, Eq)]
enum BenchMode {
    #[default]
    Speed,
    Ppl,
    Tasks,
    Multiturn,
}

#[derive(Default)]
struct Args {
    model: PathBuf,
    manifest: Option<String>,
    recipe: Option<PathBuf>,
    kv_dtype: Option<String>,
    head_dtype: Option<String>,
    weight_dtype: Option<String>,
    kv_mode: KvArm,
    budget: [usize; 4],
    pinned: usize,
    r_nbr: usize,
    weight_penalty: f32,
    bias_scale: f32,
    cos_norm_gate: Option<f32>,
    chunk: usize,
    context: usize,
    mode: BenchMode,
    arm: Option<String>,
    corpus: Option<PathBuf>,
    prompt: String,
    lengths: Vec<usize>,
    depths: Vec<usize>,
    eval_window: usize,
    logits_chunk: usize,
    new_tokens: usize,
    max_new: Option<usize>,
    runs: usize,
    warmup: usize,
    input: Option<PathBuf>,
    out: Option<PathBuf>,
    append: bool,
    tier: Option<String>,
    limit: Option<usize>,
    paged: bool,
    chat_gemma4: bool,
    no_bos: bool,
    replay_ref: bool,
    explain: bool,
}

fn parse_csv(s: &str) -> Option<Vec<usize>> {
    s.split(',').map(|v| v.trim().parse().ok()).collect()
}

fn parse_args() -> Option<Args> {
    let mut a = Args {
        budget: [64, 1024, 512, 512],
        r_nbr: 4,
        weight_penalty: 0.0,
        bias_scale: 1.0,
        chunk: 512,
        context: 4096,
        prompt: "The quick brown fox jumps over the lazy dog. ".into(),
        depths: vec![3584],
        eval_window: 512,
        logits_chunk: 64,
        new_tokens: 64,
        runs: 1,
        warmup: 1,
        ..Args::default()
    };
    let mut it = std::env::args().skip(1);
    while let Some(flag) = it.next() {
        let on = match flag.as_str() {
            "--append" => Some(&mut a.append),
            "--paged" => Some(&mut a.paged),
            "--chat-gemma4" => Some(&mut a.chat_gemma4),
            "--no-bos" => Some(&mut a.no_bos),
            "--replay-reference" => Some(&mut a.replay_ref),
            "--explain-lowering" => Some(&mut a.explain),
            _ => None,
        };
        if let Some(slot) = on {
            *slot = true;
            continue;
        }
        let val = it.next()?;
        match flag.as_str() {
            "--model" => a.model = val.into(),
            "--manifest" => a.manifest = Some(val),
            "--recipe" | "--recipe-toml" => a.recipe = Some(val.into()),
            "--kv-dtype" => a.kv_dtype = Some(val),
            "--head-dtype" => a.head_dtype = Some(val),
            "--weight-dtype" => a.weight_dtype = Some(val),
            "--kv-mode" => match val.as_str() {
                "full" => a.kv_mode = KvArm::Full,
                "streaming" => a.kv_mode = KvArm::Streaming,
                "merge" => a.kv_mode = KvArm::Merge,
                _ => return None,
            },
            "--kv-budget" => a.budget = parse_csv(&val)?.try_into().ok()?,
            "--bounded-kv-prefix" => a.pinned = val.parse().ok()?,
            "--r-nbr" => a.r_nbr = val.parse().ok()?,
            "--weight-penalty" => a.weight_penalty = val.parse().ok()?,
            "--bias-scale" => a.bias_scale = val.parse().ok()?,
            "--cos-norm-gate" => {
                a.cos_norm_gate = (val != "none").then(|| val.parse().ok()).flatten();
                if val != "none" && a.cos_norm_gate.is_none() {
                    return None;
                }
            }
            "--chunk" => a.chunk = val.parse().ok()?,
            "--context" => a.context = val.parse().ok()?,
            "--mode" => match val.as_str() {
                "speed" => a.mode = BenchMode::Speed,
                "ppl" => a.mode = BenchMode::Ppl,
                "tasks" => a.mode = BenchMode::Tasks,
                "multiturn" => a.mode = BenchMode::Multiturn,
                _ => return None,
            },
            "--arm" => a.arm = Some(val),
            "--corpus" => a.corpus = Some(val.into()),
            "--prompt" => a.prompt = val,
            "--lengths" => a.lengths = parse_csv(&val)?,
            "--depths" => a.depths = parse_csv(&val)?,
            "--eval-window" => a.eval_window = val.parse().ok()?,
            "--logits-chunk" => a.logits_chunk = val.parse().ok()?,
            "--new" => a.new_tokens = val.parse().ok()?,
            "--max-new" => a.max_new = Some(val.parse().ok()?),
            "--runs" => a.runs = val.parse().ok()?,
            "--warmup" => a.warmup = val.parse().ok()?,
            "--input" => a.input = Some(val.into()),
            "--out" => a.out = Some(val.into()),
            "--tier" => a.tier = Some(val),
            "--limit" => a.limit = Some(val.parse().ok()?),
            _ => return None,
        }
    }
    if a.chunk == 0 || a.logits_chunk == 0 || a.eval_window == 0 || a.runs == 0 || a.context == 0 {
        return None;
    }
    if a.mode == BenchMode::Speed && a.new_tokens < 2 {
        return None;
    }
    (!a.model.as_os_str().is_empty()).then_some(a)
}

fn c_max_bytes(engine: &Engine) -> Option<u64> {
    let plan = engine.bounded_plan()?;
    let elem = match engine.kept() {
        "bf16" | "f16" => 2u64,
        "fp8" | "e4m3" => 1u64,
        _ => 4u64,
    };
    let c_max = plan.config.c_max() as u64;
    let sum: u64 = plan
        .layers
        .iter()
        .map(|l| c_max * l.kv_heads as u64 * (l.k_head_dim + l.v_head_dim) as u64 * elem)
        .sum();
    Some(sum)
}

fn make_rows(tokens: &[u32], start_pos: usize) -> Vec<Row> {
    tokens
        .iter()
        .enumerate()
        .map(|(i, &token)| Row {
            slot: 0,
            token,
            position: (start_pos + i) as u32,
        })
        .collect()
}

/// Prefills `tokens` aligned to bounded-KV chunk caps.
fn prefill_chunks(
    engine: &mut Engine,
    tokens: &[u32],
    start_pos: usize,
    chunk: usize,
    want_last: bool,
) -> Result<Option<u32>, Failure> {
    let n = tokens.len();
    if n == 0 {
        return Ok(None);
    }
    let mut off = 0;
    while off < n {
        let cap = engine.bounded_chunk_cap(0).unwrap_or(chunk);
        let take = chunk.min(cap).min(n - off);
        let end = off + take;
        let rows = make_rows(&tokens[off..end], start_pos + off);
        if end == n && want_last {
            let ids = engine.last(&rows)?;
            return Ok(Some(ids[0]));
        }
        engine.fill(&rows)?;
        off = end;
    }
    Ok(None)
}

/// Greedily decodes up to `max_new` tokens, returning `(ids, step_ms, fed)`.
fn decode_greedy(
    engine: &mut Engine,
    first: u32,
    start_pos: usize,
    max_new: usize,
    stop: &[u32],
) -> Result<(Vec<u32>, Vec<f64>, usize), Failure> {
    let mut ids = Vec::with_capacity(max_new);
    let mut step_ms = Vec::with_capacity(max_new);
    let mut cur = first;
    let mut fed = 0usize;
    for i in 0..max_new {
        if stop.contains(&cur) {
            break;
        }
        ids.push(cur);
        if i + 1 == max_new {
            break;
        }
        let t0 = Instant::now();
        let next = engine.step(&[Row {
            slot: 0,
            token: cur,
            position: (start_pos + i) as u32,
        }])?;
        step_ms.push(t0.elapsed().as_secs_f64() * 1e3);
        fed += 1;
        cur = next[0];
    }
    Ok((ids, step_ms, fed))
}

fn quantile_f64(vals: &mut [f64], num: usize, den: usize) -> f64 {
    if vals.is_empty() {
        return 0.0;
    }
    vals.sort_by(f64::total_cmp);
    vals[((vals.len() * num) / den).min(vals.len() - 1)]
}

fn write_lines(out: Option<&Path>, append: bool, lines: &[String]) -> Result<(), Failure> {
    let Some(path) = out else {
        for l in lines {
            println!("{l}");
        }
        return Ok(());
    };
    let mut f = OpenOptions::new()
        .create(true)
        .write(true)
        .append(append)
        .truncate(!append)
        .open(path)?;
    for l in lines {
        writeln!(f, "{l}")?;
    }
    Ok(())
}

fn load_tokens(
    tok: &tessera_tokenize::hf::Hf,
    corpus: Option<&Path>,
    prompt: &str,
    need: usize,
    bos: Option<u32>,
) -> Result<Vec<u32>, Failure> {
    let text = match corpus {
        Some(p) => std::fs::read_to_string(p)?,
        None => prompt.to_string(),
    };
    let base = prepend_bos(tok.encode(&text)?, bos);
    if base.is_empty() {
        return Err("empty prompt/corpus tokenization".into());
    }
    if need == 0 || base.len() >= need {
        return Ok(base);
    }
    let mut out = Vec::with_capacity(need);
    while out.len() < need {
        let take = (need - out.len()).min(base.len());
        out.extend_from_slice(&base[..take]);
    }
    Ok(out)
}

#[derive(Serialize)]
struct SpeedRow {
    arm: String,
    length: usize,
    prompt_tokens: usize,
    new_tokens: usize,
    prefill_ms: f64,
    prefill_tok_s: f64,
    decode_ms: f64,
    decode_tok_s: f64,
    per_token_ms: f64,
    p99_step_ms: f64,
    compactions: u64,
    total_compact_ms: f64,
    max_compact_ms: f64,
    kv_bytes: u64,
    #[serde(skip_serializing_if = "Option::is_none")]
    c_max_bytes: Option<u64>,
    kv_dtype: String,
    device: String,
}

fn run_speed(
    args: &Args,
    arm: &str,
    engine: &mut Engine,
    tok: &tessera_tokenize::hf::Hf,
    bos: Option<u32>,
) -> Result<Vec<String>, Failure> {
    let lengths = if args.lengths.is_empty() {
        vec![0]
    } else {
        args.lengths.clone()
    };
    let max_need = lengths.iter().copied().max().unwrap_or(0);
    let base_toks = load_tokens(tok, args.corpus.as_deref(), &args.prompt, max_need, bos)?;
    let mut lines = Vec::new();

    for req_len in lengths {
        let prompt = if req_len == 0 {
            &base_toks[..]
        } else {
            &base_toks[..req_len]
        };
        let n_prompt = prompt.len();
        let total_passes = args.warmup + args.runs;
        let mut pf_list = Vec::new();
        let mut dec_list = Vec::new();
        let mut p99_list = Vec::new();
        let mut last_stats = (0u64, 0.0f64, 0.0f64, 0u64);

        for pass in 0..total_passes {
            engine.reset_slot(0);
            let t0 = Instant::now();
            let first =
                prefill_chunks(engine, prompt, 0, args.chunk, true)?.ok_or("empty prompt")?;
            let pf_ms = t0.elapsed().as_secs_f64() * 1e3;

            let t1 = Instant::now();
            let (_, mut step_ms, _) = decode_greedy(engine, first, n_prompt, args.new_tokens, &[])?;
            let dec_ms = t1.elapsed().as_secs_f64() * 1e3;

            if pass >= args.warmup {
                pf_list.push(pf_ms);
                dec_list.push(dec_ms);
                p99_list.push(quantile_f64(&mut step_ms, 99, 100));
                let st = engine.bounded_stats(0);
                last_stats = (
                    st.map_or(0, |s| s.compactions),
                    st.map_or(0.0, |s| s.total_compact_ms),
                    st.map_or(0.0, |s| s.max_compact_ms),
                    engine.global_kv_bytes(),
                );
            }
        }

        let pf_med = quantile_f64(&mut pf_list, 1, 2);
        let dec_med = quantile_f64(&mut dec_list, 1, 2);
        let p99_med = quantile_f64(&mut p99_list, 1, 2);
        let dec_steps = args.new_tokens - 1;
        let row = SpeedRow {
            arm: arm.to_string(),
            length: n_prompt,
            prompt_tokens: n_prompt,
            new_tokens: args.new_tokens,
            prefill_ms: pf_med,
            prefill_tok_s: n_prompt as f64 / (pf_med * 1e-3).max(1e-9),
            decode_ms: dec_med,
            decode_tok_s: dec_steps as f64 / (dec_med * 1e-3).max(1e-9),
            per_token_ms: dec_med / dec_steps as f64,
            p99_step_ms: p99_med,
            compactions: last_stats.0,
            total_compact_ms: last_stats.1,
            max_compact_ms: last_stats.2,
            kv_bytes: last_stats.3,
            c_max_bytes: c_max_bytes(engine),
            kv_dtype: engine.kept().to_string(),
            device: engine.device(),
        };
        lines.push(serde_json::to_string(&row)?);
    }
    Ok(lines)
}

fn row_nll(logits: &[f32], target: usize) -> f64 {
    let max_v = logits.iter().copied().fold(f32::NEG_INFINITY, f32::max) as f64;
    let sum_exp: f64 = logits.iter().map(|&x| ((x as f64) - max_v).exp()).sum();
    max_v + sum_exp.ln() - (logits[target] as f64)
}

#[derive(Serialize)]
struct PplRow {
    arm: String,
    length: usize,
    eval_tokens: usize,
    nll: f64,
    ppl: f64,
    prefill_ms: f64,
    eval_ms: f64,
    compactions: u64,
    max_compact_ms: f64,
    kv_bytes: u64,
    #[serde(skip_serializing_if = "Option::is_none")]
    c_max_bytes: Option<u64>,
}

fn run_ppl(
    args: &Args,
    arm: &str,
    engine: &mut Engine,
    tok: &tessera_tokenize::hf::Hf,
    bos: Option<u32>,
) -> Result<Vec<String>, Failure> {
    let max_depth = args.depths.iter().copied().max().unwrap_or(4096);
    let need = max_depth
        .checked_add(args.eval_window)
        .ok_or("evaluation window overflow")?;
    let tokens = load_tokens(tok, args.corpus.as_deref(), &args.prompt, need, bos)?;
    let picks: Vec<u32> = (0..u32::try_from(args.logits_chunk.min(args.eval_window))?).collect();
    let mut lines = Vec::new();

    for &depth in &args.depths {
        if depth == 0 {
            continue;
        }
        engine.reset_slot(0);
        let t0 = Instant::now();
        prefill_chunks(engine, &tokens[..depth - 1], 0, args.chunk, false)?;
        let pf_ms = t0.elapsed().as_secs_f64() * 1e3;

        let t1 = Instant::now();
        let mut total_nll = 0.0f64;
        let eval_n = args.eval_window;
        let step = args.logits_chunk;
        let mut off = 0usize;
        while off < eval_n {
            let cap = engine.bounded_chunk_cap(0).unwrap_or(step);
            let take = (eval_n - off).min(step).min(cap);
            let pos0 = depth - 1 + off;
            let rows = make_rows(&tokens[pos0..pos0 + take], pos0);
            let (logits, vocab) = engine.logits_for(&rows, &picks[..take])?;
            for i in 0..take {
                let target = tokens[pos0 + i + 1] as usize;
                total_nll += row_nll(&logits[i * vocab..(i + 1) * vocab], target);
            }
            off += take;
        }
        let eval_ms = t1.elapsed().as_secs_f64() * 1e3;
        let mean_nll = total_nll / eval_n as f64;
        let ppl = mean_nll.exp();
        if !ppl.is_finite() {
            return Err("non-finite perplexity".into());
        }
        let st = engine.bounded_stats(0);
        let row = PplRow {
            arm: arm.to_string(),
            length: depth,
            eval_tokens: eval_n,
            nll: mean_nll,
            ppl,
            prefill_ms: pf_ms,
            eval_ms,
            compactions: st.map_or(0, |s| s.compactions),
            max_compact_ms: st.map_or(0.0, |s| s.max_compact_ms),
            kv_bytes: engine.global_kv_bytes(),
            c_max_bytes: c_max_bytes(engine),
        };
        lines.push(serde_json::to_string(&row)?);
    }
    Ok(lines)
}

#[derive(Deserialize)]
struct RecallMeta {
    total_recall_ms: Option<f64>,
    query_ms: Option<f64>,
}

#[derive(Deserialize)]
struct TaskSpec {
    id: String,
    prompt: String,
    tier: Option<String>,
    recall_ms: Option<f64>,
    recall_meta: Option<RecallMeta>,
}

#[derive(Serialize)]
struct TaskPred {
    id: String,
    arm: String,
    prediction: String,
    prompt_tokens: usize,
    gen_tokens: usize,
    prefill_ms: f64,
    decode_ms: f64,
    compactions: u64,
    max_compact_ms: f64,
    kv_bytes: u64,
    #[serde(skip_serializing_if = "Option::is_none")]
    recall_ms: Option<f64>,
}

fn run_tasks(
    args: &Args,
    arm: &str,
    engine: &mut Engine,
    tok: &tessera_tokenize::hf::Hf,
    stop: &[u32],
    bos: Option<u32>,
) -> Result<Vec<String>, Failure> {
    let path = args.input.as_deref().ok_or("--input required for tasks")?;
    let max_new = args.max_new.unwrap_or(64);
    let reader = BufReader::new(File::open(path)?);
    let mut lines = Vec::new();

    for line in reader.lines() {
        let line = line?;
        if line.trim().is_empty() {
            continue;
        }
        let spec: TaskSpec = serde_json::from_str(&line)?;
        if let Some(want) = args.tier.as_deref()
            && spec.tier.as_deref() != Some(want)
        {
            continue;
        }
        if args.limit.is_some_and(|lim| lines.len() >= lim) {
            break;
        }
        let prompt_str = if args.chat_gemma4 {
            format!("<|turn>user\n{}<turn|>\n<|turn>model\n", spec.prompt)
        } else {
            spec.prompt
        };
        let tokens = prepend_bos(tok.encode(&prompt_str)?, bos);
        if tokens.len() + max_new > engine.context() {
            return Err(format!("task {} exceeds --context {}", spec.id, engine.context()).into());
        }
        engine.reset_slot(0);
        let t0 = Instant::now();
        let first =
            prefill_chunks(engine, &tokens, 0, args.chunk, true)?.ok_or("empty task prompt")?;
        let pf_ms = t0.elapsed().as_secs_f64() * 1e3;

        let t1 = Instant::now();
        let (gen_ids, _, _) = decode_greedy(engine, first, tokens.len(), max_new, stop)?;
        let dec_ms = t1.elapsed().as_secs_f64() * 1e3;

        let pred = tok.decode(&gen_ids);
        let st = engine.bounded_stats(0);
        let recall_ms = spec
            .recall_ms
            .or_else(|| spec.recall_meta.as_ref().and_then(|m| m.total_recall_ms));
        let out = TaskPred {
            id: spec.id,
            arm: arm.to_string(),
            prediction: pred,
            prompt_tokens: tokens.len(),
            gen_tokens: gen_ids.len(),
            prefill_ms: pf_ms,
            decode_ms: dec_ms,
            compactions: st.map_or(0, |s| s.compactions),
            max_compact_ms: st.map_or(0.0, |s| s.max_compact_ms),
            kv_bytes: engine.global_kv_bytes(),
            recall_ms,
        };
        lines.push(serde_json::to_string(&out)?);
    }
    Ok(lines)
}

#[derive(Deserialize)]
struct TurnSpec {
    turn_index: usize,
    arc_id: String,
    user_prompt: String,
    reference_assistant_reply: Option<String>,
    recall_meta: Option<RecallMeta>,
}

#[derive(Serialize)]
struct TurnOut {
    turn_index: usize,
    arc_id: String,
    arm: String,
    reply: String,
    prompt_tokens: usize,
    gen_tokens: usize,
    t_true: usize,
    t_frame: usize,
    prefill_ms: f64,
    decode_ms: f64,
    compactions: u64,
    max_compact_ms: f64,
    kv_bytes: u64,
    #[serde(skip_serializing_if = "Option::is_none")]
    recall_ms: Option<f64>,
}

fn run_multiturn(
    args: &Args,
    arm: &str,
    engine: &mut Engine,
    tok: &tessera_tokenize::hf::Hf,
    stop: &[u32],
    bos: Option<u32>,
) -> Result<Vec<String>, Failure> {
    let path = args
        .input
        .as_deref()
        .ok_or("--input required for multiturn")?;
    let max_new = args.max_new.unwrap_or(128);
    let reader = BufReader::new(File::open(path)?);
    engine.reset_slot(0);
    let mut cur_pos = 0usize;
    let mut history = Vec::new();
    let mut lines = Vec::new();

    for line in reader.lines() {
        let line = line?;
        if line.trim().is_empty() {
            continue;
        }
        if args.limit.is_some_and(|lim| lines.len() >= lim) {
            break;
        }
        let spec: TurnSpec = serde_json::from_str(&line)?;
        let turn_text = if args.chat_gemma4 {
            format!("<|turn>user\n{}<turn|>\n<|turn>model\n", spec.user_prompt)
        } else {
            format!("\nUser: {}\nAssistant: ", spec.user_prompt)
        };
        let raw_tokens = tok.encode(&turn_text)?;
        let tokens = if cur_pos == 0 {
            prepend_bos(raw_tokens, bos)
        } else {
            raw_tokens
        };
        let t0 = Instant::now();
        let first =
            prefill_chunks(engine, &tokens, cur_pos, args.chunk, true)?.ok_or("empty turn")?;
        let pf_ms = t0.elapsed().as_secs_f64() * 1e3;
        cur_pos += tokens.len();

        let t1 = Instant::now();
        let (gen_ids, _, fed) = decode_greedy(engine, first, cur_pos, max_new, stop)?;
        let dec_ms = t1.elapsed().as_secs_f64() * 1e3;
        cur_pos += fed;

        if args.replay_ref {
            let reference = spec
                .reference_assistant_reply
                .as_deref()
                .ok_or("missing reference reply")?;
            history.extend_from_slice(&tokens);
            history.extend(tok.encode(reference)?);
            // Compaction can change earlier rows during generation.
            engine.reset_slot(0);
            prefill_chunks(engine, &history, 0, args.chunk, false)?;
            cur_pos = history.len();
        } else if fed < gen_ids.len() {
            prefill_chunks(engine, &gen_ids[fed..], cur_pos, args.chunk, false)?;
            cur_pos += gen_ids.len() - fed;
        }
        if args.chat_gemma4 {
            let close = tok.encode("<turn|>\n")?;
            prefill_chunks(engine, &close, cur_pos, args.chunk, false)?;
            cur_pos += close.len();
            if args.replay_ref {
                history.extend(close);
            }
        }

        let reply = tok.decode(&gen_ids);
        let st = engine.bounded_stats(0);
        let recall_ms = spec.recall_meta.as_ref().and_then(|m| m.query_ms);
        let out = TurnOut {
            turn_index: spec.turn_index,
            arc_id: spec.arc_id,
            arm: arm.to_string(),
            reply,
            prompt_tokens: tokens.len(),
            gen_tokens: gen_ids.len(),
            t_true: st.map_or(cur_pos, |s| s.t_true),
            t_frame: st.map_or(cur_pos, |s| s.t_frame),
            prefill_ms: pf_ms,
            decode_ms: dec_ms,
            compactions: st.map_or(0, |s| s.compactions),
            max_compact_ms: st.map_or(0.0, |s| s.max_compact_ms),
            kv_bytes: engine.global_kv_bytes(),
            recall_ms,
        };
        lines.push(serde_json::to_string(&out)?);
    }
    Ok(lines)
}

fn run_bench(args: &Args) -> Result<(), Failure> {
    let settings = tessera_frontend_settings::read();
    let rules = match &settings.names {
        Some(p) => tessera_bundle::names::rules(&std::fs::read_to_string(p)?)?,
        None => Vec::new(),
    };
    let (json_recipe, toml_recipe) = match args.recipe.as_deref() {
        Some(p) if p.extension().is_some_and(|e| e == "json") => (Some(Recipe::load(p)?), None),
        Some(p) => (
            None,
            Some(tessera_recipe::Recipe::parse(
                &std::fs::read_to_string(p)?,
                p,
            )?),
        ),
        None => (None, None),
    };
    let tr = toml_recipe.as_ref();
    let serve = |name: &str| tr?.serve.get(name)?.as_str();
    let manifest = args.manifest.as_deref().or_else(|| serve("manifest"));
    let mut loaded = tessera_bundle::load_named(
        &args.model,
        [1, args.context as u64],
        &rules,
        Steps::Plain,
        &Default::default(),
        manifest,
    )?;
    let weight_dt = args
        .weight_dtype
        .as_deref()
        .or_else(|| serve("weight_dtype"));
    let head_dt = args.head_dtype.as_deref().or_else(|| serve("head_dtype"));
    if weight_dt.is_some() || head_dt.is_some() {
        loaded = tessera_bundle::prepare_bundle(
            loaded,
            Vec::new(),
            weight_dt,
            head_dt,
            &Parts::even(1),
            MoeShard::Ep,
        )?;
    }
    let lower = tr.and_then(|r| r.lower.as_ref());
    let mut recipe = json_recipe.unwrap_or_else(|| {
        tessera_engine::lower_recipe(
            lower,
            loaded.pins,
            tr.and_then(|r| r.kept()),
            None,
            None,
            false,
            &[],
            lower.map(|r| r.shape.clone()).unwrap_or_default(),
        )
    });
    if recipe.config.is_none() {
        recipe.config = loaded.config;
    }
    if let Some(dt) = args.kv_dtype.as_deref().or_else(|| serve("kv_dtype")) {
        let kv_form = form::named(dt).ok_or_else(|| format!("unknown --kv-dtype {dt}"))?;
        recipe.pins = recipe.pins.kept(kv_form);
    }
    if args.paged {
        recipe.kept = tessera_engine::LAYOUTS
            .iter()
            .copied()
            .find(|l| l.name() == "paged")
            .ok_or("paged layout not available")?;
    }

    let mut engine = match args.kv_mode {
        KvArm::Full => Engine::open(loaded.graph, args.context, &recipe, &settings)?,
        KvArm::Streaming | KvArm::Merge => {
            let mode = match args.kv_mode {
                KvArm::Streaming => BoundedKvMode::Streaming,
                KvArm::Merge => BoundedKvMode::Merge,
                KvArm::Full => unreachable!(),
            };
            let cfg = BoundedKvConfig {
                mode,
                sinks: args.budget[0],
                pinned: args.pinned,
                merged: args.budget[1],
                window: args.budget[2],
                slack: args.budget[3],
                r_nbr: args.r_nbr,
                weight_penalty: args.weight_penalty,
                bias_scale: args.bias_scale,
                cos_norm_gate: args.cos_norm_gate,
            };
            Engine::open_bounded(loaded.graph, args.context, &recipe, &settings, cfg)?
        }
    };
    if args.kv_mode != KvArm::Full && engine.bounded_plan().is_none() {
        return Err("bounded KV requires global causal attention".into());
    }
    if let Some(ple) = loaded.ple {
        engine.set_ple(PleStore::open(ple)?);
    }
    loaded.weights.each(|at, w| engine.load_weight(at, w))?;
    engine.ready()?;
    if args.explain
        && let Ok(rep) = engine.lowering_report(1)
        && let Some(txt) = rep.notice(true, "--explain-lowering")
    {
        eprintln!("{txt}");
    }

    let bos = detect_bos(&args.model, &loaded.tokenizer, args.no_bos);
    let def_arm = match args.kv_mode {
        KvArm::Full => "full",
        KvArm::Streaming => "streaming",
        KvArm::Merge => "merge",
    };
    let arm = args.arm.as_deref().unwrap_or(def_arm);
    let lines = match args.mode {
        BenchMode::Speed => run_speed(args, arm, &mut engine, &loaded.tokenizer, bos)?,
        BenchMode::Ppl => run_ppl(args, arm, &mut engine, &loaded.tokenizer, bos)?,
        BenchMode::Tasks => {
            run_tasks(args, arm, &mut engine, &loaded.tokenizer, &loaded.stop, bos)?
        }
        BenchMode::Multiturn => {
            run_multiturn(args, arm, &mut engine, &loaded.tokenizer, &loaded.stop, bos)?
        }
    };
    write_lines(args.out.as_deref(), args.append, &lines)
}

fn main() -> ExitCode {
    // SAFETY: called on the main thread before spawning workers.
    unsafe { tessera_engine::configure_heap() };
    let Some(args) = parse_args() else {
        eprintln!(
            "usage: kv_bench --model <path> [--manifest <name>] [--recipe <path>] [--kv-dtype f32|bf16|fp8] [--kv-mode full|streaming|merge] [--kv-budget S,M,W,H] [--bounded-kv-prefix P] [--weight-penalty F] [--bias-scale F] [--cos-norm-gate F] [--mode speed|ppl|tasks|multiturn]"
        );
        return ExitCode::from(2);
    };
    match run_bench(&args) {
        Ok(()) => ExitCode::SUCCESS,
        Err(e) => {
            eprintln!("kv_bench: {e}");
            ExitCode::FAILURE
        }
    }
}
