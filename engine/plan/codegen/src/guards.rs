//! Which lines of kernel text one backend can compile.

use std::path::Path;
use tessera_mem::Backend;

/// A condition's value, from the backend alone.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Tri {
    No,
    Yes,
    Maybe,
}

/// One open `#if` and its arms so far.
#[derive(Clone, Copy, Debug)]
struct Open {
    /// The enclosing text can compile.
    outer: bool,
    /// An earlier arm always compiles.
    taken: bool,
    /// The current arm can compile.
    live: bool,
}

/// The open conditionals at one line of a text.
#[derive(Debug)]
struct Guards {
    backend: Backend,
    open: Vec<Open>,
}

impl Guards {
    fn new(backend: Backend) -> Self {
        Self {
            backend,
            open: Vec::new(),
        }
    }

    fn live(&self) -> bool {
        self.open.last().is_none_or(|o| o.live)
    }

    /// Reads `code`. True when the backend can read its names.
    fn line(&mut self, code: &str) -> bool {
        let Some(rest) = code.trim_start().strip_prefix('#') else {
            return self.live();
        };
        let rest = rest.trim_start();
        let word = rest.split(|c: char| !c.is_ascii_alphanumeric()).next();
        let word = word.unwrap_or_default();
        let test = rest[word.len()..].trim();
        match word {
            "if" | "ifdef" | "ifndef" => {
                let outer = self.live();
                let value = self.value(word, test);
                self.open.push(Open {
                    outer,
                    taken: value == Tri::Yes,
                    live: outer && value != Tri::No,
                });
                outer && value == Tri::Maybe
            }
            "elif" => {
                let value = self.value(word, test);
                let Some(open) = self.open.last_mut() else {
                    return false;
                };
                let can = open.outer && !open.taken;
                open.live = can && value != Tri::No;
                open.taken |= value == Tri::Yes;
                can && value == Tri::Maybe
            }
            "else" => {
                if let Some(open) = self.open.last_mut() {
                    open.live = open.outer && !open.taken;
                }
                false
            }
            "endif" => {
                self.open.pop();
                false
            }
            _ => self.live(),
        }
    }

    fn value(&self, word: &str, test: &str) -> Tri {
        match word {
            "ifdef" => self.defined(test),
            "ifndef" => not(self.defined(test)),
            _ => self.any(test),
        }
    }

    /// `name` as a backend's macro.
    fn defined(&self, name: &str) -> Tri {
        if name == self.backend.define() {
            return Tri::Yes;
        }
        if Backend::ALL.iter().any(|b| b.define() == name) {
            return Tri::No;
        }
        Tri::Maybe
    }

    /// Terms joined by `||`. A grouped test gives `Maybe`.
    fn any(&self, test: &str) -> Tri {
        let mut out = Tri::No;
        for term in test.split("||") {
            match self.all(term) {
                Tri::Yes => return Tri::Yes,
                Tri::Maybe => out = Tri::Maybe,
                Tri::No => {}
            }
        }
        out
    }

    fn all(&self, term: &str) -> Tri {
        let mut out = Tri::Yes;
        for atom in term.split("&&") {
            match self.atom(atom.trim()) {
                Tri::No => return Tri::No,
                Tri::Maybe => out = Tri::Maybe,
                Tri::Yes => {}
            }
        }
        out
    }

    /// `defined(NAME)` or `defined NAME`, with an optional `!`.
    fn atom(&self, atom: &str) -> Tri {
        if let Some(rest) = atom.strip_prefix('!') {
            return not(self.atom(rest.trim()));
        }
        let Some(rest) = atom.strip_prefix("defined") else {
            return Tri::Maybe;
        };
        let rest = rest.trim();
        let name = match rest.strip_prefix('(') {
            Some(inner) => match inner.strip_suffix(')') {
                Some(name) => name.trim(),
                None => return Tri::Maybe,
            },
            None => rest,
        };
        if name.is_empty() || !name.bytes().all(ident) {
            return Tri::Maybe;
        }
        self.defined(name)
    }
}

fn not(value: Tri) -> Tri {
    match value {
        Tri::No => Tri::Yes,
        Tri::Yes => Tri::No,
        Tri::Maybe => Tri::Maybe,
    }
}

fn ident(b: u8) -> bool {
    b.is_ascii_alphanumeric() || b == b'_'
}

/// Whether `code` holds `name` as a whole word.
fn word(code: &str, name: &str) -> bool {
    if name.is_empty() {
        return false;
    }
    let bytes = code.as_bytes();
    let mut from = 0;
    while let Some(at) = code[from..].find(name) {
        let start = from + at;
        let end = start + name.len();
        let before = start > 0 && ident(bytes[start - 1]);
        let after = end < bytes.len() && ident(bytes[end]);
        if !before && !after {
            return true;
        }
        from = end;
    }
    false
}

/// Whether `backend` compiles a line of `text` that names `name`.
pub fn reads(text: &str, backend: Backend, name: &str) -> bool {
    let mut guards = Guards::new(backend);
    for line in text.lines() {
        let code = line.split("//").next().unwrap_or(line);
        if guards.line(code) && word(code, name) {
            return true;
        }
    }
    false
}

/// Launch bounds `backend` compiles from numbers alone.
pub fn bare_bounds(text: &str, backend: Backend) -> usize {
    let mut found = 0;
    let mut guards = Guards::new(backend);
    for line in text.lines() {
        let code = line.split("//").next().unwrap_or(line);
        if !guards.line(code) {
            continue;
        }
        for bound in code.split("__launch_bounds__(").skip(1) {
            let args = bound.split(')').next().unwrap_or(bound);
            for arg in args.split(',') {
                let digits = arg.trim().trim_end_matches(['u', 'U', 'l', 'L']);
                if !digits.is_empty() && digits.bytes().all(|b| b.is_ascii_digit()) {
                    found += 1;
                }
            }
        }
    }
    found
}

/// Rule kernel files under `rules` with bare `__launch_bounds__` literals.
pub fn bare_bounds_in(rules: &Path) -> Vec<String> {
    let mut stack = vec![rules.to_path_buf()];
    let mut out = Vec::new();
    while let Some(dir) = stack.pop() {
        let Ok(read) = std::fs::read_dir(&dir) else {
            continue;
        };
        for entry in read.flatten() {
            let path = entry.path();
            if path.is_dir() {
                stack.push(path);
                continue;
            }
            let ext = path.extension().and_then(|e| e.to_str());
            if !matches!(ext, Some("cu" | "cuh" | "metal" | "kernel")) {
                continue;
            }
            let Ok(text) = std::fs::read_to_string(&path) else {
                continue;
            };
            for backend in [Backend::Cuda, Backend::Rocm] {
                if bare_bounds(&text, backend) > 0 {
                    let rel = path.strip_prefix(rules).unwrap_or(&path);
                    out.push(format!("{}: {}", backend.name(), rel.display()));
                }
            }
        }
    }
    out.sort();
    out
}
