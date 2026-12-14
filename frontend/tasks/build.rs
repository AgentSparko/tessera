//! Stamps git commit fingerprint into `TESSERA_BUILD`.

use std::process::Command;

fn git(args: &[&str]) -> Option<String> {
    let out = Command::new("git").args(args).output().ok()?;
    if !out.status.success() {
        return None;
    }
    let text = String::from_utf8_lossy(&out.stdout).trim().to_string();
    (!text.is_empty()).then_some(text)
}

fn main() {
    if let Some(head) = git(&["rev-parse", "--git-path", "HEAD"]) {
        println!("cargo:rerun-if-changed={head}");
    }
    if let Some(sym) = git(&["symbolic-ref", "-q", "HEAD"])
        && let Some(tip) = git(&["rev-parse", "--git-path", &sym])
    {
        println!("cargo:rerun-if-changed={tip}");
    }
    if let Some(idx) = git(&["rev-parse", "--git-path", "index"]) {
        println!("cargo:rerun-if-changed={idx}");
    }
    let rev = git(&["rev-parse", "--short=12", "HEAD"]).unwrap_or_else(|| "unknown".into());
    let dirty =
        git(&["status", "--porcelain", "--untracked-files=no"]).is_some_and(|s| !s.is_empty());
    let tag = if dirty { format!("{rev}-dirty") } else { rev };
    println!("cargo:rustc-env=TESSERA_BUILD={tag}");
}
