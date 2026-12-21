//! A module crate in a recipe, built for wasm.

use crate::{Error, io};
use std::path::Path;
use std::process::Command;

const TARGET: &str = "wasm32-unknown-unknown";

/// The crate's package name, as cargo names its output.
fn package(manifest: &Path) -> Result<String, Error> {
    let text = std::fs::read_to_string(manifest).map_err(io(manifest))?;
    let table: toml::Table =
        toml::from_str(&text).map_err(|e| Error::Toml(manifest.into(), Box::new(e)))?;
    let name = table.get("package").and_then(|p| p.get("name"));
    let name = name.and_then(|n| n.as_str());
    let name =
        name.ok_or_else(|| Error::Source(manifest.display().to_string(), "no package name"))?;
    Ok(name.replace('-', "_"))
}

/// Builds the crate in `dir`. Returns the module's bytes.
pub(crate) fn module(dir: &Path, cache: &Path) -> Result<Vec<u8>, Error> {
    let manifest = dir.join("Cargo.toml");
    let target = cache.join("modules");
    let target = std::path::absolute(&target).map_err(io(&target))?;
    std::fs::create_dir_all(&target).map_err(io(&target))?;
    // Another build may change the output, so reads hold it.
    let lock = target.join("tessera.lock");
    let held = std::fs::File::create(&lock).map_err(io(&lock))?;
    held.lock().map_err(io(&lock))?;
    let mut cargo = Command::new("cargo");
    // rustup reads the crate's pinned toolchain from the working directory.
    cargo.current_dir(dir);
    cargo.args(["build", "--release", "--quiet", "--target", TARGET]);
    cargo.args(["--manifest-path", "Cargo.toml"]);
    let out = cargo.arg("--target-dir").arg(&target).output();
    let out = out.map_err(io(dir))?;
    if !out.status.success() {
        let said = String::from_utf8_lossy(&out.stderr).trim().to_string();
        return Err(Error::Command("cargo build".into(), said));
    }
    let name = package(&manifest)?;
    let file = target
        .join(TARGET)
        .join("release")
        .join(format!("{name}.wasm"));
    std::fs::read(&file).map_err(io(&file))
}
