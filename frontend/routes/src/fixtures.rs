//! Mocks that only this crate's own tests use.
use crate::Slot;
use crate::mocks::{MockChat, MockGenerator, on_chat};
use serde_json::json;
use std::sync::{Arc, Mutex, OnceLock};
use tessera_chat::{Message, RenderOptions, ResponseParser, Template};
use tessera_tasks::Error;
use tessera_tasks::api::{Chat, Finish, Generator, Params, Sink, Step};
const GLM53_TEMPLATE: &str = concat!(
    "[gMASK]<sop>",
    "{%- set effective_reasoning_effort = reasoning_effort if reasoning_effort is defined and reasoning_effort in ['low', 'high'] else 'max' -%}",
    "{%- if effective_reasoning_effort is not none -%}<|system|>Reasoning Effort: {{ effective_reasoning_effort | capitalize }}{%- endif -%}",
    "{%- if tools -%}<tool_call><arg_key>{%- endif -%}",
    "{%- for m in messages -%}",
    "{%- if m.role == 'user' -%}<|user|>",
    "{%- if m.content is string -%}{{ m.content }}",
    "{%- else -%}{%- for item in m.content -%}",
    "{%- if item.type == 'text' -%}{{ item.text }}",
    "{%- elif item.type in ['image', 'image_url'] -%}<reminder>You are unable to process this image.</reminder>",
    "{%- endif -%}{%- endfor -%}{%- endif -%}",
    "{%- endif -%}{%- endfor -%}",
    "{%- if add_generation_prompt -%}<|assistant|>{{- '<think>' -}}{%- endif -%}"
);
/// Inkling-2's layout: the effort level, then each turn's text.
const INKLING2_TEMPLATE: &str = r#"{%- set e = reasoning_effort if reasoning_effort is defined else 0.9 -%}
{{ {"none": 0, "low": 0.2}[e] if e is string else e }}{% for m in messages %} {{ m.content }}{% endfor %}
{%- if false %}<|content_invoke_tool_json|>{% endif %}"#;
/// A template, its reply parser and GLM image marks.
pub(crate) struct TemplateChat {
    template: Template,
    response: ResponseParser,
}
impl TemplateChat {
    pub fn new(source: &str, own: Option<ResponseParser>) -> Self {
        let template = Some(Template::new(source.into()).unwrap());
        let chat = tessera_chat::Chat::with_parser(template, own).unwrap();
        let (template, response) = (chat.template.unwrap(), chat.response.unwrap());
        Self { template, response }
    }
    pub fn glm53() -> Self {
        Self::new(GLM53_TEMPLATE, None)
    }
    /// Inkling-2 with its own `response_template`. It has no `thinking_off`.
    pub fn inkling2() -> Self {
        let path = std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
            .join("../../fixtures/hf/inkling2/tokenizer_config.json");
        let own = std::fs::read_to_string(&path).expect("inkling2 fixture tokenizer_config.json");
        Self::new(
            INKLING2_TEMPLATE,
            ResponseParser::from_config(&own).unwrap(),
        )
    }
}
impl Chat for TemplateChat {
    fn render(&self, messages: &[Message], think: bool) -> Result<String, Error> {
        Ok(self.template.render(messages, think)?)
    }
    fn render_options(
        &self,
        messages: &[Message],
        options: &RenderOptions<'_>,
    ) -> Result<String, Error> {
        Ok(self.template.render_options(messages, options)?)
    }
    fn render_multimodal(
        &self,
        messages: &[Message],
        options: &RenderOptions<'_>,
    ) -> Result<(String, Vec<usize>), Error> {
        Ok(self.template.render_multimodal(
            messages,
            options,
            "<|image|>",
            "<|begin_of_image|><|image|><|end_of_image|>",
        )?)
    }
    fn response(&self) -> Option<&ResponseParser> {
        Some(&self.response)
    }
}
/// Sends `steps` until the sink stops. `guides` answers `supports_guides`.
pub(crate) struct StepsMock {
    pub steps: Vec<Step>,
    pub guides: bool,
}
impl Generator for StepsMock {
    fn supports_guides(&self) -> bool {
        self.guides
    }
    fn generate(&self, _: Vec<u32>, _: Params, mut sink: Sink) -> Result<(), Error> {
        for step in &self.steps {
            if !sink(step.clone()) {
                break;
            }
        }
        Ok(())
    }
}
/// Holds `Cancel` and `Sink`, optionally emitting one step.
pub(crate) struct HoldMock(
    pub Option<Step>,
    pub Mutex<Option<(tessera_engine::Cancel, Sink)>>,
);
impl Generator for HoldMock {
    fn supports_guides(&self) -> bool {
        false
    }
    fn generate(&self, _: Vec<u32>, p: Params, mut s: Sink) -> Result<(), Error> {
        if let Some(step) = &self.0 {
            s(step.clone());
        }
        *self.1.lock().unwrap() = Some((p.cancel.unwrap(), s));
        Ok(())
    }
}
/// Model `m` on `MockChat` with `response`, 256 tokens of context.
pub(crate) fn chat_slot(generator: Arc<dyn Generator>, response: Option<ResponseParser>) -> Slot {
    let chat = Arc::new(MockChat { response });
    Arc::new(OnceLock::from(on_chat(chat, generator)))
}
/// Inkling-2's layout, served with default effort and thinking budget.
pub(crate) fn inkling(generator: &Arc<MockGenerator>, effort: &str, budget: Option<u32>) -> Slot {
    let mut model = on_chat(Arc::new(TemplateChat::inkling2()), generator.clone());
    model.default_effort = Some(effort.into());
    model.default_thinking_budget = budget;
    Arc::new(OnceLock::from(model))
}
/// Model `m` with the GLM-5.3 template and sentinel fallback.
pub(crate) fn loaded_glm53(generator: &Arc<MockGenerator>) -> Slot {
    let chat = Arc::new(TemplateChat::glm53());
    Arc::new(OnceLock::from(on_chat(chat, generator.clone())))
}
/// GLM-5.3 with a vision tower, saying `pieces`, ending on `finish`.
pub(crate) fn glm53v(pieces: &[&str], finish: Option<Finish>) -> Slot {
    let generator = MockGenerator {
        vision_model: Some("glm53v"),
        finish,
        ..MockGenerator::saying(pieces)
    };
    loaded_glm53(&Arc::new(generator))
}
/// GLM-style `<tool_call>` tags, after `<think>` blocks when `thinking`.
pub(crate) fn tags_parser(thinking: bool) -> ResponseParser {
    let mut fields = serde_json::Map::new();
    if thinking {
        let think = json!({"open": "<think>", "close": "</think>", "content": "text"});
        fields.insert("thinking".into(), think);
    }
    let pair = r"<arg_key>(?P<key>[\s\S]*?)</arg_key>\s*<arg_value>(?P<value>[\s\S]*?)</arg_value>";
    let calls = json!({
        "open_pattern": r"<tool_call>\s*(?P<name>[^<\s]+)", "close": "</tool_call>",
        "content": "tags", "content_args": {"pattern": pair},
        "transform": {"type": "function", "function": {"name": "{name}", "arguments": "{content}"}},
    });
    fields.insert("tool_calls".into(), calls);
    let cfg = json!({"response_template": {"fields": fields}}).to_string();
    ResponseParser::from_config(&cfg).unwrap().unwrap()
}
