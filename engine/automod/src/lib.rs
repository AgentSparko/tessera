//! Emits `mod` declarations for entries in a directory.

use proc_macro::{Delimiter, Group, Ident, Literal, Punct, Spacing, Span, TokenStream, TokenTree};
use std::collections::BTreeSet;
use std::fs;
use std::path::Path;

/// Arguments parsed from `dir!(...)`.
struct Args {
    private: bool,
    skip: BTreeSet<String>,
    test_feature: Option<String>,
}

/// Emits `mod` items for `*.rs` files and `mod.rs` subdirectories.
#[proc_macro]
pub fn dir(input: TokenStream) -> TokenStream {
    match expand(input) {
        Ok(tokens) => tokens,
        Err(msg) => compile_error(&msg),
    }
}

fn expand(input: TokenStream) -> Result<TokenStream, String> {
    let args = parse_args(input)?;
    let file = Span::call_site()
        .local_file()
        .ok_or_else(|| "cannot determine calling source file".to_string())?;
    let dir = file
        .parent()
        .ok_or_else(|| format!("calling file `{}` has no parent", file.display()))?;
    let mods = scan_dir(dir, &args.skip)?;

    let mut out = String::new();
    for name in mods {
        if name.ends_with("_test") {
            match &args.test_feature {
                Some(feat) => {
                    out.push_str("#[cfg(feature = \"");
                    out.push_str(feat);
                    out.push_str("\")]\nmod ");
                }
                None => out.push_str("#[cfg(test)]\nmod "),
            }
        } else if args.private {
            out.push_str("mod ");
        } else {
            out.push_str("pub mod ");
        }
        out.push_str(&name);
        out.push_str(";\n");
    }
    out.parse::<TokenStream>()
        .map_err(|e| format!("failed to tokenize output: {e}"))
}

fn scan_dir(dir: &Path, skip: &BTreeSet<String>) -> Result<BTreeSet<String>, String> {
    let entries =
        fs::read_dir(dir).map_err(|e| format!("cannot read directory `{}`: {e}", dir.display()))?;
    let mut mods = BTreeSet::new();
    for entry in entries {
        let entry = entry.map_err(|e| format!("cannot read entry in `{}`: {e}", dir.display()))?;
        let path = entry.path();
        let file_name = match path.file_name().and_then(|s| s.to_str()) {
            Some(s) => s,
            None => continue,
        };
        if file_name.starts_with('.') || file_name.starts_with('_') {
            continue;
        }
        let stem = if path.is_file() {
            match file_name.strip_suffix(".rs") {
                Some(s) => s,
                None => continue,
            }
        } else if path.is_dir() && path.join("mod.rs").is_file() {
            file_name
        } else {
            continue;
        };
        if matches!(stem, "lib" | "main" | "mod") || skip.contains(stem) {
            continue;
        }
        if !is_ident(stem) {
            return Err(format!(
                "invalid module name `{stem}` in `{}`",
                dir.display()
            ));
        }
        mods.insert(stem.to_string());
    }
    Ok(mods)
}

fn parse_args(input: TokenStream) -> Result<Args, String> {
    let tokens: Vec<TokenTree> = input.into_iter().collect();
    if tokens.is_empty() {
        return Err("expected directory path string literal".to_string());
    }
    let _path = parse_string(&tokens[0])?;
    let mut args = Args {
        private: false,
        skip: BTreeSet::new(),
        test_feature: None,
    };
    let mut i = 1;
    while i < tokens.len() {
        expect_comma(&tokens[i])?;
        i += 1;
        if i >= tokens.len() {
            break;
        }
        match &tokens[i] {
            TokenTree::Ident(id) if id.to_string() == "private" => {
                args.private = true;
                i += 1;
            }
            TokenTree::Ident(id) if id.to_string() == "skip" => {
                i += 1;
                expect_punct(&tokens, i, '=')?;
                i += 1;
                let group = match tokens.get(i) {
                    Some(TokenTree::Group(g)) if g.delimiter() == Delimiter::Bracket => g,
                    _ => return Err("expected `[...]` after `skip =`".to_string()),
                };
                parse_skip(group.stream(), &mut args.skip)?;
                i += 1;
            }
            TokenTree::Ident(id) if id.to_string() == "test_feature" => {
                i += 1;
                expect_punct(&tokens, i, '=')?;
                i += 1;
                let Some(tok) = tokens.get(i) else {
                    return Err("expected string literal after `test_feature =`".to_string());
                };
                args.test_feature = Some(parse_string(tok)?);
                i += 1;
            }
            other => return Err(format!("unexpected argument `{other}`")),
        }
    }
    Ok(args)
}

fn parse_skip(stream: TokenStream, skip: &mut BTreeSet<String>) -> Result<(), String> {
    let tokens: Vec<TokenTree> = stream.into_iter().collect();
    let mut i = 0;
    while i < tokens.len() {
        skip.insert(parse_string(&tokens[i])?);
        i += 1;
        if i < tokens.len() {
            expect_comma(&tokens[i])?;
            i += 1;
        }
    }
    Ok(())
}

fn parse_string(token: &TokenTree) -> Result<String, String> {
    let TokenTree::Literal(lit) = token else {
        return Err(format!("expected string literal, found `{token}`"));
    };
    let text = lit.to_string();
    let inner = text
        .strip_prefix('"')
        .and_then(|s| s.strip_suffix('"'))
        .ok_or_else(|| format!("expected plain string literal, found `{text}`"))?;
    Ok(inner.to_string())
}

fn expect_comma(token: &TokenTree) -> Result<(), String> {
    match token {
        TokenTree::Punct(p) if p.as_char() == ',' => Ok(()),
        other => Err(format!("expected `,`, found `{other}`")),
    }
}

fn expect_punct(tokens: &[TokenTree], index: usize, ch: char) -> Result<(), String> {
    match tokens.get(index) {
        Some(TokenTree::Punct(p)) if p.as_char() == ch => Ok(()),
        Some(other) => Err(format!("expected `{ch}`, found `{other}`")),
        None => Err(format!("expected `{ch}`, found end of input")),
    }
}

fn is_ident(s: &str) -> bool {
    let mut chars = s.chars();
    let Some(first) = chars.next() else {
        return false;
    };
    if !(first.is_ascii_alphabetic() || first == '_') {
        return false;
    }
    for ch in chars {
        if !(ch.is_ascii_alphanumeric() || ch == '_') {
            return false;
        }
    }
    true
}

fn compile_error(msg: &str) -> TokenStream {
    let mut out = TokenStream::new();
    out.extend([
        TokenTree::Ident(Ident::new("compile_error", Span::call_site())),
        TokenTree::Punct(Punct::new('!', Spacing::Alone)),
        TokenTree::Group(Group::new(
            Delimiter::Parenthesis,
            TokenTree::Literal(Literal::string(msg)).into(),
        )),
        TokenTree::Punct(Punct::new(';', Spacing::Alone)),
    ]);
    out
}
