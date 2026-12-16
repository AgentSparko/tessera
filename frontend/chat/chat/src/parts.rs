//! Per-role content-part detection and flattening for chat templates.

use crate::template::{FunctionCall, Message, MessagePart, RenderOptions, Template, ToolCall};
use std::borrow::Cow;

const PROBE_A: &str = "tessera_part_a";
const PROBE_B: &str = "tessera_part_b";

/// How a template receives multi-part message content.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum ContentFormat {
    /// Pass part lists where supported, join text parts elsewhere.
    #[default]
    Auto,
    /// Always join text-only parts into one string.
    String,
    /// Always pass part lists as content arrays.
    Parts,
}

/// Bitmask of roles whose template path unpacks content lists.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(crate) struct RoleMask(u8);

impl RoleMask {
    const SYSTEM: u8 = 1 << 0;
    const DEVELOPER: u8 = 1 << 1;
    const USER: u8 = 1 << 2;
    const ASSISTANT: u8 = 1 << 3;
    const TOOL: u8 = 1 << 4;
    const STANDARD: u8 = Self::SYSTEM | Self::USER | Self::ASSISTANT | Self::TOOL;
    pub(crate) const ALL: Self = Self(Self::STANDARD | Self::DEVELOPER);

    fn bit(role: &str) -> Option<u8> {
        match role {
            "system" => Some(Self::SYSTEM),
            "developer" => Some(Self::DEVELOPER),
            "user" => Some(Self::USER),
            "assistant" => Some(Self::ASSISTANT),
            "tool" => Some(Self::TOOL),
            _ => None,
        }
    }

    fn set(&mut self, bit: u8) {
        self.0 |= bit;
    }

    pub(crate) fn allows(self, role: &str) -> bool {
        match Self::bit(role) {
            Some(bit) => self.0 & bit != 0,
            None => self.0 & Self::STANDARD == Self::STANDARD,
        }
    }
}

fn dict_leaks(text: &str) -> usize {
    text.matches("\"type\"").count() + text.matches("'type'").count()
}

fn probe_parts(role: &str) -> Message {
    Message::parts(
        role,
        vec![
            MessagePart::Text {
                text: PROBE_A.into(),
            },
            MessagePart::Text {
                text: PROBE_B.into(),
            },
        ],
    )
}

fn check_pair(template: &Template, plain: &[Message], parts: &[Message]) -> bool {
    let opts = RenderOptions::default();
    let Ok(base) = template.render_raw_retry(plain, &opts) else {
        return false;
    };
    if !base.contains(PROBE_A) {
        return false;
    }
    let Ok(rendered) = template.render_raw_retry(parts, &opts) else {
        return false;
    };
    rendered.contains(PROBE_A)
        && rendered.contains(PROBE_B)
        && dict_leaks(&rendered) <= dict_leaks(&base)
}

fn probe_tool(template: &Template) -> bool {
    let opts = RenderOptions::default();
    let call = ToolCall {
        id: Some("c1".into()),
        kind: "function".into(),
        function: FunctionCall {
            name: "f".into(),
            arguments: serde_json::json!({}),
        },
    };
    let tool_msg = |base: Message| Message {
        tool_call_id: Some("c1".into()),
        name: Some("f".into()),
        ..base
    };
    for content in [Some(String::new()), None] {
        let caller = Message {
            role: "assistant".into(),
            content,
            tool_calls: Some(vec![call.clone()]),
            ..Message::default()
        };
        let plain = [
            Message::text("user", "u"),
            caller.clone(),
            tool_msg(Message::text("tool", PROBE_A)),
        ];
        let Ok(base) = template.render_raw_retry(&plain, &opts) else {
            continue;
        };
        if !base.contains(PROBE_A) {
            continue;
        }
        let parts = [
            Message::text("user", "u"),
            caller,
            tool_msg(probe_parts("tool")),
        ];
        return template
            .render_raw_retry(&parts, &opts)
            .is_ok_and(|rendered| {
                rendered.contains(PROBE_A)
                    && rendered.contains(PROBE_B)
                    && dict_leaks(&rendered) <= dict_leaks(&base)
            });
    }
    false
}

/// Probes each standard role to find which accept content lists.
pub(crate) fn detect(template: &Template, has_developer: bool) -> RoleMask {
    let mut mask = RoleMask::default();
    if check_pair(
        template,
        &[Message::text("user", PROBE_A)],
        &[probe_parts("user")],
    ) {
        mask.set(RoleMask::USER);
    }
    let sys_plain = [Message::text("system", PROBE_A), Message::text("user", "u")];
    let sys_parts = [probe_parts("system"), Message::text("user", "u")];
    if check_pair(template, &sys_plain, &sys_parts) {
        mask.set(RoleMask::SYSTEM);
    }
    if has_developer {
        let dev_plain = [
            Message::text("developer", PROBE_A),
            Message::text("user", "u"),
        ];
        let dev_parts = [probe_parts("developer"), Message::text("user", "u")];
        if check_pair(template, &dev_plain, &dev_parts) {
            mask.set(RoleMask::DEVELOPER);
        }
    }
    let asst_plain = [
        Message::text("user", "u"),
        Message::text("assistant", PROBE_A),
        Message::text("user", "u2"),
    ];
    let asst_parts = [
        Message::text("user", "u"),
        probe_parts("assistant"),
        Message::text("user", "u2"),
    ];
    if check_pair(template, &asst_plain, &asst_parts) {
        mask.set(RoleMask::ASSISTANT);
    }
    if probe_tool(template) {
        mask.set(RoleMask::TOOL);
    }
    mask
}

/// Joins text-only `parts` into `content` for unsupported roles.
pub(crate) fn normalize<'m>(template: &Template, messages: &'m [Message]) -> Cow<'m, [Message]> {
    let needs = messages
        .iter()
        .any(|m| m.parts.is_some() && !m.has_images() && !template.accepts_parts(&m.role));
    if !needs {
        return Cow::Borrowed(messages);
    }
    let mut out = messages.to_vec();
    for m in &mut out {
        if m.parts.is_none() || m.has_images() || template.accepts_parts(&m.role) {
            continue;
        }
        let parts = m.parts.take().unwrap_or_default();
        let mut joined = String::new();
        for p in parts {
            if let MessagePart::Text { text } = p {
                joined.push_str(&text);
            }
        }
        m.content = Some(joined);
    }
    Cow::Owned(out)
}

impl Message {
    /// A multi-part message for `role`.
    pub fn parts(role: impl Into<String>, parts: Vec<MessagePart>) -> Self {
        Self {
            role: role.into(),
            parts: Some(parts),
            ..Self::default()
        }
    }

    /// Whether `parts` contains an image slot.
    pub fn has_images(&self) -> bool {
        self.parts
            .as_deref()
            .is_some_and(|ps| ps.iter().any(|p| matches!(p, MessagePart::ImageUrl {})))
    }

    /// Plain text of `parts` joined, else `content`.
    pub fn joined_text(&self) -> Option<Cow<'_, str>> {
        if let Some(parts) = &self.parts {
            let mut out = String::new();
            for p in parts {
                if let MessagePart::Text { text } = p {
                    out.push_str(text);
                }
            }
            return Some(Cow::Owned(out));
        }
        self.content.as_deref().map(Cow::Borrowed)
    }

    /// Appends `suffix` to `parts` or `content`.
    pub fn push_text(&mut self, suffix: &str) {
        if let Some(parts) = &mut self.parts {
            if let Some(MessagePart::Text { text }) = parts.last_mut() {
                text.push_str(suffix);
            } else {
                parts.push(MessagePart::Text {
                    text: suffix.into(),
                });
            }
        } else {
            self.content.get_or_insert_default().push_str(suffix);
        }
    }
}

impl Template {
    /// Sets how multi-part content is passed to the template.
    pub fn with_content_format(mut self, format: ContentFormat) -> Self {
        self.flags.content_format = format;
        self
    }

    /// Configured multi-part content format for this template.
    pub fn content_format(&self) -> ContentFormat {
        self.flags.content_format
    }

    /// Whether the template accepts content part lists for `role`.
    pub fn accepts_parts(&self, role: &str) -> bool {
        let role = if !self.flags.has_developer && role == "developer" {
            "system"
        } else {
            role
        };
        match self.flags.content_format {
            ContentFormat::Auto => self.flags.parts_roles.allows(role),
            ContentFormat::String => false,
            ContentFormat::Parts => true,
        }
    }
}
