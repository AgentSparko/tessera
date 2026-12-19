//! Prompt echo and prompt logprob formatting for `/v1/completions`.

use crate::answer::{Kind, STOPPED};
use crate::wire::{Refusal, bad, refuse};
use crate::{Usage, take_meta};
use serde_json::{Map, Value, json};
use std::sync::mpsc;
use tessera_tasks::api::{Finish, Step, StepLogprob};

/// Step collection failure: `None` when stopped, else `(message, retryable)`.
pub(crate) type StepErr = Option<(String, bool)>;

/// Echo and prompt-logprob settings for one text completion.
pub(crate) struct EchoPrompt {
    /// Prompt text to prepend when `echo` is true.
    pub(crate) text: Option<String>,
    /// Decoded text of prompt token 0.
    pub(crate) first_token: String,
    /// Top-K limit for echoed OpenAI `logprobs`.
    pub(crate) echo_top: Option<usize>,
    /// Top-K limit for vLLM `prompt_logprobs`.
    pub(crate) prompt_top: Option<usize>,
}

impl EchoPrompt {
    /// Top-K prompt logprobs the engine must compute, if any.
    pub(crate) fn need_top(&self) -> Option<usize> {
        match (self.echo_top, self.prompt_top) {
            (Some(a), Some(b)) => Some(a.max(b)),
            (a, b) => a.or(b),
        }
    }

    /// Formats one non-streaming `/v1/completions` choice with echo and prompt logprobs.
    pub(crate) fn apply_whole(
        &self,
        text: &str,
        reason: Option<&str>,
        prompt_lps: &[StepLogprob],
        gen_lps: &[StepLogprob],
        logprobs_on: bool,
    ) -> Value {
        let full_text = match &self.text {
            Some(prefix) => format!("{prefix}{text}"),
            None => text.to_string(),
        };
        let lp = match self.echo_top {
            Some(k) => echo_logprobs(&self.first_token, prompt_lps, gen_lps, k).0,
            None if logprobs_on && !gen_lps.is_empty() => text_logprobs(gen_lps),
            None => Value::Null,
        };
        let mut choice = json!({
            "index": 0,
            "text": full_text,
            "logprobs": lp,
            "finish_reason": reason,
        });
        if let Some(k) = self.prompt_top {
            choice["prompt_logprobs"] = format_prompt_lp(prompt_lps, k);
        }
        choice
    }

    /// Collects prompt logprobs, generated text, usage and choice for `whole`.
    pub(crate) fn collect_whole(
        &self,
        steps: &mpsc::Receiver<Step>,
        peer: &crate::http::Peer,
        logprobs_on: bool,
        finish_str: fn(Finish, bool) -> &'static str,
    ) -> Result<(Value, Usage), StepErr> {
        let (mut text, mut gen_lps, mut prompt_lps) = (String::new(), Vec::new(), Vec::new());
        let (mut spec, mut end) = (None, None);
        while let Some(step) = crate::recv_step(steps, || peer.disconnected()) {
            if let Step::PromptLogprobs(chunk) = step {
                prompt_lps.extend(chunk);
                continue;
            }
            let Some(step) = take_meta(step, &mut gen_lps, &mut spec) else {
                continue;
            };
            match step {
                Step::Error { message, retryable } => return Err(Some((message, retryable))),
                Step::Token { text: t, .. } | Step::Text { text: t, .. } => text += &t,
                Step::Done {
                    text: t,
                    finish,
                    tokens,
                    cached,
                } => {
                    text += &t;
                    end = Some((finish, (tokens, 0, cached, spec.take())));
                    break;
                }
                _ => {}
            }
        }
        let Some((f, usage)) = end else {
            return Err(None);
        };
        let choice = self.apply_whole(
            &text,
            Some(finish_str(f, false)),
            &prompt_lps,
            &gen_lps,
            logprobs_on,
        );
        Ok((choice, usage))
    }

    /// Formats the leading streaming echo chunk and next char offset.
    pub(crate) fn stream_chunk(&self, prompt_lps: &[StepLogprob]) -> (Value, usize) {
        let text = self.text.as_deref().unwrap_or("");
        let (lp, next_off) = match self.echo_top {
            Some(k) => echo_logprobs(&self.first_token, prompt_lps, &[], k),
            None => (Value::Null, text.chars().count()),
        };
        let mut choice = json!({
            "index": 0,
            "text": text,
            "logprobs": lp,
            "finish_reason": Value::Null,
        });
        if let Some(k) = self.prompt_top {
            choice["prompt_logprobs"] = format_prompt_lp(prompt_lps, k);
        }
        (choice, next_off)
    }
}

/// Validates vLLM-style `prompt_logprobs` on `/v1/completions`.
pub(crate) fn parse_prompt_lp(val: Option<&Value>) -> Result<Option<usize>, Refusal> {
    match val {
        None | Some(Value::Null) | Some(Value::Bool(false)) => Ok(None),
        Some(Value::Bool(true)) => Ok(Some(0)),
        Some(Value::Number(n)) if n.as_u64().is_some_and(|k| k <= 20) => {
            Ok(n.as_u64().map(|k| k as usize))
        }
        Some(_) => Err(bad(
            "`prompt_logprobs` must be null, boolean, or in [0, 20]",
            "prompt_logprobs",
        )),
    }
}

/// Validates OpenAI `logprobs` and `top_logprobs`.
pub(crate) fn parse_logprobs(
    kind: Kind,
    logprobs: Option<&Value>,
    top_logprobs: Option<i64>,
) -> Result<Option<usize>, Refusal> {
    let enabled = match (kind, logprobs) {
        (_, None | Some(Value::Null) | Some(Value::Bool(false))) => None,
        (_, Some(Value::Bool(true))) => Some(0usize),
        (Kind::Text, Some(Value::Number(n))) if n.as_u64().is_some_and(|k| k <= 20) => {
            n.as_u64().map(|k| k as usize)
        }
        (Kind::Chat, Some(_)) => return Err(bad("`logprobs` must be a boolean", "logprobs")),
        (Kind::Text, Some(_)) => {
            return Err(bad(
                "`logprobs` must be null, boolean, or in [0, 20]",
                "logprobs",
            ));
        }
    };
    let Some(n) = top_logprobs else {
        return Ok(enabled);
    };
    if kind != Kind::Chat {
        return Err(bad(
            "`top_logprobs` is only supported on chat completions",
            "top_logprobs",
        ));
    }
    if enabled.is_none() {
        return Err(bad(
            "`top_logprobs` requires `logprobs: true`",
            "top_logprobs",
        ));
    }
    if !(0..=20).contains(&n) {
        return Err(bad("`top_logprobs` must be in [0, 20]", "top_logprobs"));
    }
    Ok(Some(n as usize))
}

/// Formats one OpenAI chat `logprobs.content` entry.
fn chat_logprob(entry: &StepLogprob) -> Value {
    let top: Vec<Value> = entry
        .top_logprobs
        .iter()
        .map(|t| json!({"token": t.token, "logprob": t.logprob, "bytes": t.bytes}))
        .collect();
    json!({
        "token": entry.token,
        "logprob": entry.logprob,
        "bytes": entry.bytes,
        "top_logprobs": top,
    })
}

/// Formats OpenAI text-completion `logprobs` for `entries`.
fn text_logprobs(entries: &[StepLogprob]) -> Value {
    let tokens: Vec<&str> = entries.iter().map(|e| e.token.as_str()).collect();
    let token_lps: Vec<f32> = entries.iter().map(|e| e.logprob).collect();
    let top: Vec<Map<String, Value>> = entries
        .iter()
        .map(|e| {
            (e.top_logprobs.iter())
                .map(|t| (t.token.clone(), json!(t.logprob)))
                .collect()
        })
        .collect();
    json!({"tokens": tokens, "token_logprobs": token_lps, "top_logprobs": top})
}

/// Formats generated `entries` for chat or text completions.
pub(crate) fn format_logprobs(kind: Kind, enabled: bool, entries: &[StepLogprob]) -> Value {
    match kind {
        _ if !enabled || entries.is_empty() => Value::Null,
        Kind::Chat => json!({"content": entries.iter().map(chat_logprob).collect::<Vec<_>>()}),
        Kind::Text => text_logprobs(entries),
    }
}

/// Sets streamed `text_offset` values starting from `delta` characters.
pub(crate) fn shift_offsets(choice: &mut Value, delta: usize) {
    let Some(obj) = choice.get_mut("logprobs").and_then(Value::as_object_mut) else {
        return;
    };
    let Some(toks) = obj.get("tokens").and_then(Value::as_array) else {
        return;
    };
    let mut off = delta;
    let offsets: Vec<usize> = toks
        .iter()
        .map(|t| {
            let cur = off;
            off += t.as_str().map_or(0, |s| s.chars().count());
            cur
        })
        .collect();
    obj.insert("text_offset".into(), json!(offsets));
}

/// Formats OpenAI echoed `logprobs` with null at position 0.
pub(crate) fn echo_logprobs(
    first_token: &str,
    prompt_lps: &[StepLogprob],
    gen_lps: &[StepLogprob],
    top_k: usize,
) -> (Value, usize) {
    let total = 1 + prompt_lps.len() + gen_lps.len();
    let mut tokens: Vec<&str> = Vec::with_capacity(total);
    let mut token_lps: Vec<Value> = Vec::with_capacity(total);
    let mut top: Vec<Value> = Vec::with_capacity(total);
    let mut offsets: Vec<usize> = Vec::with_capacity(total);
    tokens.push(first_token);
    token_lps.push(Value::Null);
    top.push(Value::Null);
    offsets.push(0);
    let mut offset = first_token.chars().count();
    for entry in prompt_lps.iter().chain(gen_lps.iter()) {
        tokens.push(entry.token.as_str());
        token_lps.push(json!(entry.logprob));
        let mut map = Map::new();
        map.insert(entry.token.clone(), json!(entry.logprob));
        for t in entry.top_logprobs.iter().take(top_k) {
            map.entry(t.token.clone())
                .or_insert_with(|| json!(t.logprob));
        }
        top.push(Value::Object(map));
        offsets.push(offset);
        offset += entry.token.chars().count();
    }
    (
        json!({
            "tokens": tokens,
            "token_logprobs": token_lps,
            "top_logprobs": top,
            "text_offset": offsets,
        }),
        offset,
    )
}

/// Formats vLLM-style `prompt_logprobs` array with position 0 null.
pub(crate) fn format_prompt_lp(prompt_lps: &[StepLogprob], top_k: usize) -> Value {
    let mut out = Vec::with_capacity(1 + prompt_lps.len());
    out.push(Value::Null);
    for entry in prompt_lps {
        let mut map = Map::new();
        map.insert(
            entry.id.to_string(),
            json!({"logprob": entry.logprob, "decoded_token": entry.token}),
        );
        for alt in entry.top_logprobs.iter().take(top_k) {
            map.entry(alt.id.to_string())
                .or_insert_with(|| json!({"logprob": alt.logprob, "decoded_token": alt.token}));
        }
        out.push(Value::Object(map));
    }
    Value::Array(out)
}

/// Maps a failed step collection to an HTTP refusal.
pub(crate) fn step_refusal(err: StepErr) -> Refusal {
    match err {
        Some((msg, true)) => refuse(503, msg, None),
        Some((msg, false)) => refuse(413, msg, None),
        None => refuse(500, STOPPED, None),
    }
}

/// Maps one generator step into token index, text, and end.
pub(crate) fn next_step(
    step: Step,
    seen: &mut usize,
) -> (Option<usize>, String, Option<(Finish, usize, usize)>) {
    match step {
        Step::Logprob(_) | Step::PromptLogprobs(_) | Step::Spec(_) | Step::Error { .. } => {
            (None, String::new(), None)
        }
        Step::Token { text, .. } => {
            *seen += 1;
            (Some(*seen), text, None)
        }
        Step::Text { token, text } => {
            *seen = (*seen).max(token);
            (Some(token), text, None)
        }
        Step::Done {
            text,
            finish,
            tokens,
            cached,
        } => {
            let tok = (!text.is_empty()).then(|| {
                if *seen < tokens {
                    *seen += 1;
                }
                *seen
            });
            (tok, text, Some((finish, tokens, cached)))
        }
    }
}

/// Inserts `speculative` totals into an API `usage` JSON object.
pub(crate) fn insert_spec(usage: &mut Value, spec: Option<&tessera_engine::SpecStats>) {
    if let Some(s) = spec {
        usage["speculative"] = json!({
            "steps": s.steps,
            "drafted": s.drafted,
            "accepted": s.accepted,
            "accepted_hist": s.accepted_hist,
        });
    }
}
