//! Chat formats rendered in code, not in Jinja.

use crate::marks::Marks;
use crate::template::{Flags, Kind, Message, RenderOptions, Template};
use serde_json::Value;
use std::error::Error;
use std::path::Path;

/// Tokenizer config values that a renderer reads to detect.
pub struct Signs<'a> {
    pub dir: &'a Path,
    pub added: Option<&'a Value>,
    pub auto_map: Option<&'a Value>,
    pub class: Option<&'a str>,
}

/// A chat format that code renders, not Jinja.
pub trait Renderer: Sync {
    /// The name in errors and registry checks.
    fn name(&self) -> &'static str;
    /// Whether the model with these signs uses this format.
    fn detect(&self, signs: &Signs<'_>) -> bool;
    /// The prompt for `messages`, ready for the assistant's turn.
    fn render(
        &self,
        messages: &[Message],
        options: &RenderOptions<'_>,
        marks: Option<&Marks>,
    ) -> Result<String, minijinja::Error>;
    /// Whether the format writes `text`.
    fn mentions(&self, text: &str) -> bool;
    /// Original image indices in the order `render` writes them.
    fn image_order(&self, messages: &[Message]) -> Vec<usize>;
    /// The token that ends a message.
    fn end_token(&self) -> &'static str;
    /// Whether marked message text gets edge marks.
    fn edges(&self) -> bool;
}

tessera_frontend_registry::adopt! {
    /// Every registered native renderer.
    pub static RENDERERS: Detect<&'static dyn Renderer>, key |r| r.name();
}

/// Registers a native renderer: a `&'static dyn Renderer` expression.
#[macro_export]
macro_rules! renderer {
    ($renderer:expr) => {
        const _: () = {
            $crate::scatter! {
                #[scatter($crate::RENDERERS)]
                static RENDERER: &'static dyn $crate::Renderer = $renderer;
            }
        };
    };
}

/// The one renderer that detects `signs`, if any.
pub(crate) fn detect(
    signs: &Signs<'_>,
) -> Result<Option<&'static dyn Renderer>, Box<dyn Error + Send + Sync>> {
    let mut found: Option<&'static dyn Renderer> = None;
    for &renderer in RENDERERS.iter() {
        if !renderer.detect(signs) {
            continue;
        }
        if let Some(first) = found {
            let (a, b) = (first.name(), renderer.name());
            return Err(format!("tokenizer config matches renderers {a} and {b}").into());
        }
        found = Some(renderer);
    }
    Ok(found)
}

impl Template {
    /// A template that `renderer` writes.
    pub(crate) fn native(renderer: &'static dyn Renderer) -> Self {
        let mut flags = Flags::default();
        flags.parts_roles = crate::parts::RoleMask::ALL;
        Self {
            kind: Kind::Native(renderer),
            bos_token: None,
            eos_token: None,
            flags,
            keeps_data: true,
            marks: None,
        }
    }
}
