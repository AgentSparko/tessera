//! The chat layout for `/v1/chat/completions`.
use tessera_chat::{Message, RenderOptions, ResponseParser, Template};
use tessera_tasks::Error;
use tessera_tasks::api::Chat;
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
    pub(crate) fn new(source: &str, own: Option<ResponseParser>) -> Self {
        let template = Some(Template::new(source.into()).unwrap());
        let chat = tessera_chat::Chat::with_parser(template, own).unwrap();
        let (template, response) = (chat.template.unwrap(), chat.response.unwrap());
        Self { template, response }
    }
    pub(crate) fn glm53() -> Self {
        Self::new(GLM53_TEMPLATE, None)
    }
    /// Inkling-2 with its own `response_template`. It has no `thinking_off`.
    pub(crate) fn inkling2() -> Self {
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
/// Each message as `role:content`, joined.
pub(crate) struct MockChat {
    pub(crate) response: Option<ResponseParser>,
}
impl Chat for MockChat {
    fn render(&self, messages: &[Message], _think: bool) -> Result<String, Error> {
        let mut out = String::new();
        for m in messages {
            out.push_str(&m.role);
            out.push(':');
            if let Some(content) = &m.content {
                out.push_str(content);
            }
        }
        Ok(out)
    }
    fn render_options(
        &self,
        messages: &[Message],
        options: &RenderOptions<'_>,
    ) -> Result<String, Error> {
        let mut out = self.render(messages, options.think.unwrap_or(true))?;
        if !options.tools.is_empty() {
            out.push_str("|tools");
        }
        if let Some(clear) = options.clear_thinking {
            out.push_str(&format!("|clear={clear}"));
        }
        Ok(out)
    }
    fn response(&self) -> Option<&ResponseParser> {
        self.response.as_ref()
    }
}
