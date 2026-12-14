//! Text in, answers out: tasks adapt text to a model.

// The derive names this crate by path, even inside it.
extern crate self as tessera_tasks;

pub mod api;
pub mod audio;
pub mod clef;
pub mod detect;
#[cfg(test)]
mod detect_test;
pub mod embed;
#[cfg(test)]
mod embed_test;
pub mod features;
#[cfg(test)]
mod features_test;
pub mod flow;
#[cfg(test)]
mod flow_test;
pub mod generate;
#[cfg(test)]
mod generate_test;
pub mod guided;
pub mod klein;
#[cfg(test)]
mod klein_test;
pub mod loopguard;
pub mod paint;
pub mod pictures;
#[cfg(test)]
mod pictures_test;
pub mod png;
pub mod qwen_image;
pub mod scopes;
#[cfg(test)]
mod scopes_test;
pub mod tag;
pub mod task;
#[cfg(test)]
mod task_test;
mod text;
#[cfg(test)]
mod text_test;
pub mod tune;
pub mod vision;
#[cfg(test)]
mod vision_test;
pub mod worker;

pub use audio::AudioTower;
pub use clef::{ClefLoad, ClefWorker};
pub use embed::{Embedder, Threaded};
pub use generate::{Generate, Job, Queued, Steer};
pub use guided::{Guides, guides};
pub use tag::Tagger;
pub(crate) use text::{Spool, Stops};
pub use vision::tower::VisionTower;
pub use worker::Worker;

pub type Error = Box<dyn std::error::Error + Send + Sync>;

/// Opens the chat template and checks reasoning defaults.
pub fn open_chat(
    config: Option<&tessera_bundle::ChatConfig>,
    effort: Option<&str>,
    budget: Option<u32>,
    tokenizer: &tessera_tokenize::hf::Hf,
) -> Result<tessera_chat::Chat, String> {
    let chat = match config {
        Some(c) => tessera_chat::Chat::from_config(&c.dir, &c.text).map_err(|e| e.to_string())?,
        None => tessera_chat::Chat::default(),
    };
    if let Some(effort) = effort {
        let bad = format!("--default-reasoning-effort {effort}");
        chat.check_effort(effort)
            .map_err(|e| format!("{bad}: {e}"))?;
    }
    if let Some(budget) = budget {
        let params = api::Params {
            thinking_budget: Some(budget),
            ..api::Params::default()
        };
        scopes::think_limit(chat.response.as_ref(), tokenizer, &params)
            .map_err(|e| format!("--default-thinking-budget {budget}: {e}"))?;
    }
    Ok(chat)
}
