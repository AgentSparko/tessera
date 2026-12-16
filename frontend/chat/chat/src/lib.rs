//! Chat templates, and parsers for the replies a model writes.

mod config;
#[cfg(test)]
mod config_test;
mod dialect;
mod marks;
#[cfg(test)]
mod marks_test;
mod native;
mod parts;
#[cfg(test)]
mod parts_test;
mod pyfloat;
mod response;
mod template;

pub use config::ChatSettings;
pub use dialect::{DIALECTS, Dialect};
pub use marks::{EDGE_MARK, Marks, PLAIN_MARK};
pub use native::{RENDERERS, Renderer, Signs};
pub use parts::ContentFormat;
pub use response::{FORMATS, Format, escape_attr, pick as pick_format};
pub use response::{Markers, ResponseEvent, ResponseParser, ResponseStream, repair_tool_args};
pub use template::{FunctionCall, Message, MessagePart, RenderOptions, Template, ToolCall};
pub use template::{compact, sort_json, spaced};
#[doc(hidden)]
pub use tessera_frontend_registry::scatter;

use std::error::Error;
use std::path::Path;

/// A model's chat template and the parser for its replies.
#[derive(Default)]
pub struct Chat {
    pub template: Option<Template>,
    pub response: Option<ResponseParser>,
}

impl Chat {
    /// From `tokenizer_config.json` text. `dir` may hold the template.
    pub fn from_config(dir: &Path, text: &str) -> Result<Self, Box<dyn Error + Send + Sync>> {
        let template = Template::from_config(dir, text)?;
        Self::with_parser(template, ResponseParser::from_config(text)?)
    }

    /// `own`, else the built-in format `template` writes.
    pub fn with_parser(
        mut template: Option<Template>,
        own: Option<ResponseParser>,
    ) -> Result<Self, Box<dyn Error + Send + Sync>> {
        let response = match (own, template.as_ref()) {
            (None, Some(chat)) => ResponseParser::builtin(chat)?,
            (Some(mut own), Some(chat)) => {
                own.inherit_builtin(chat)?;
                Some(own)
            }
            (own, None) => own,
        };
        if let (Some(chat), Some(prompt)) = (
            &mut template,
            response.as_ref().and_then(|r| r.tool_prompt()),
        ) {
            chat.with_tool_prompt(prompt)?;
        }
        Ok(Self { template, response })
    }

    /// Fails when the template renders but refuses `effort`.
    pub fn check_effort(&self, effort: &str) -> Result<(), minijinja::Error> {
        let Some(template) = &self.template else {
            return Ok(());
        };
        let probe = [Message::text("user", "hi")];
        let options = RenderOptions {
            reasoning_effort: Some(effort),
            ..RenderOptions::default()
        };
        match template.render(&probe, true) {
            Ok(_) => template.render_options(&probe, &options).map(drop),
            Err(_) => Ok(()),
        }
    }
}

/// Thinking and effort for a request, after the served `fallback`.
pub fn choose_effort<'a>(
    think: Option<bool>,
    effort: Option<&'a str>,
    fallback: Option<&'a str>,
) -> (Option<bool>, Option<&'a str>) {
    let effort = effort.or(fallback);
    match (think, effort.is_some_and(zero)) {
        (None, true) => (Some(false), effort),
        // On with zero effort: a level that thinks.
        (Some(true), true) => (think, fallback.filter(|e| !zero(e))),
        _ => (think, effort),
    }
}

/// Whether `effort` asks for no thinking.
pub(crate) fn zero(effort: &str) -> bool {
    matches!(effort, "none" | "off" | "minimal" | "no_think") || effort.parse::<f64>() == Ok(0.0)
}

/// How a template interprets `reasoning_effort` and `enable_thinking`.
#[derive(Clone, Copy, Default)]
pub enum EffortStyle {
    #[default]
    Plain,
    None,
    NoThink,
    /// `max` holds the level that stands in for it.
    Off {
        medium: bool,
        max: Option<&'static str>,
    },
}

fn mentions_quoted(src: &str, word: &str) -> bool {
    src.contains(&format!("'{word}'")) || src.contains(&format!("\"{word}\""))
}

impl EffortStyle {
    pub(crate) fn of(src: &str) -> Self {
        if !src.contains("reasoning_effort") {
            return Self::Plain;
        }
        let has_enable = src.contains("enable_thinking");
        let has_none = mentions_quoted(src, "none");
        if !has_enable && mentions_quoted(src, "no_think") {
            Self::NoThink
        } else if mentions_quoted(src, "off") && !has_none {
            let top = match mentions_quoted(src, "xhigh") {
                true => "xhigh",
                false => "high",
            };
            Self::Off {
                medium: mentions_quoted(src, "medium"),
                max: (!mentions_quoted(src, "max")).then_some(top),
            }
        } else if !has_enable && has_none {
            Self::None
        } else {
            Self::Plain
        }
    }

    pub fn resolve(
        self,
        think: Option<bool>,
        effort: Option<&str>,
    ) -> (Option<bool>, Option<&str>) {
        match self {
            Self::Plain => (think, effort),
            Self::NoThink => {
                let e = if think == Some(false) || effort.is_some_and(zero) {
                    Some("no_think")
                } else if matches!(effort, Some("low" | "medium")) {
                    Some("high")
                } else {
                    effort
                };
                (think, e)
            }
            Self::None => {
                let off = think == Some(false) || matches!(effort, Some("off" | "minimal"));
                (think, if off { Some("none") } else { effort })
            }
            Self::Off { medium, max } => {
                if think == Some(false) {
                    return (None, Some("off"));
                }
                if think == Some(true) && effort.is_some_and(zero) {
                    return (Some(true), None);
                }
                let e = match effort {
                    Some(v) if zero(v) => Some("off"),
                    Some("medium") if !medium => Some("high"),
                    Some("max") => max.or(effort),
                    other => other,
                };
                (if e.is_some() { None } else { think }, e)
            }
        }
    }
}
