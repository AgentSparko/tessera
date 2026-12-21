//! Writes one published crate: files, root module and manifest.

use std::cell::RefCell;
use std::collections::btree_map::Entry;
use std::collections::{BTreeMap, BTreeSet};
use std::fs;
use std::io::Write;
use std::path::{Component, Path, PathBuf};
use std::process::{Command, Stdio};
use std::sync::atomic::{AtomicUsize, Ordering};
use std::thread;

use proc_macro2::TokenStream;
use quote::{format_ident, quote};

use crate::Result;
use crate::dist::{Release, pyproject};
use crate::lint;
use crate::manifest::{Owners, manifest};
use crate::meta::Meta;
use crate::plan::{Kind, Member, Out, Role};
use crate::rewrite::{Moves, Submod, rewrite, rewrite_all};

/// Directories a published crate leaves out.
const SKIP: [&str; 4] = ["tests", "benches", "examples", "target"];

/// The file name of the crates.io page text.
pub(crate) const README: &str = "README.md";

fn reject_destination_symlink(path: &Path) -> Result<()> {
    if fs::symlink_metadata(path).is_ok_and(|m| m.file_type().is_symlink()) {
        return Err(
            format!("refusing to write through symlink {}", path.display()).into(),
        );
    }
    Ok(())
}

/// Writes `bytes` to `path` only when missing or changed.
pub(crate) fn sync_file(path: &Path, bytes: &[u8]) -> Result<()> {
    reject_destination_symlink(path)?;
    if fs::read(path).is_ok_and(|have| have == bytes) {
        return Ok(());
    }
    if let Some(parent) = path.parent() {
        fs::create_dir_all(parent)?;
    }
    fs::write(path, bytes)?;
    Ok(())
}

/// Copies `from` to `to` only when missing or changed.
pub(crate) fn sync_copy(from: &Path, to: &Path) -> Result<()> {
    reject_destination_symlink(to)?;
    let bytes = fs::read(from)?;
    if fs::read(to).is_ok_and(|have| have == bytes) {
        return Ok(());
    }
    if let Some(parent) = to.parent() {
        fs::create_dir_all(parent)?;
    }
    fs::copy(from, to)?;
    Ok(())
}

/// Removes files under `base` that are not in `keep`.
pub(crate) fn prune(base: &Path, keep: &BTreeSet<PathBuf>) -> Result<()> {
    if !base.exists() {
        return Ok(());
    }
    prune_dir(base, base, keep)?;
    Ok(())
}

fn prune_dir(base: &Path, dir: &Path, keep: &BTreeSet<PathBuf>) -> Result<bool> {
    let mut empty = true;
    for entry in fs::read_dir(dir)? {
        let entry = entry?;
        let path = entry.path();
        if dir == base && entry.file_name() == "target" {
            empty = false;
            continue;
        }
        if entry.file_type()?.is_dir() {
            if prune_dir(base, &path, keep)? {
                fs::remove_dir(&path)?;
            } else {
                empty = false;
            }
        } else if keep.contains(&path) {
            empty = false;
        } else {
            fs::remove_file(&path)?;
        }
    }
    Ok(empty)
}

pub(crate) fn emit(
    meta: &Meta,
    out: &Out,
    owners: &Owners,
    rel: &Release,
    base: &Path,
    keep: &mut BTreeSet<PathBuf>,
) -> Result<()> {
    let dir = base.join(&out.name);
    let bin_src = bin_source(meta, out)?;
    let results = emit_members(meta, out, &dir, bin_src.as_deref())?;
    let mut mods = Vec::new();
    let mut included = BTreeMap::new();
    for res in results {
        keep.extend(res.written);
        if let Some(entry) = res.entry {
            mods.push(entry);
        }
        for (src, dst) in res.included {
            included.entry(dst).or_insert(src);
        }
    }
    write_included(out, &included, keep)?;
    if out.kind == Kind::Lint {
        lint::write(meta, out, &dir, &mods, keep)?;
        lint::write_sources(meta, out, &dir, keep)?;
    } else if !mods.is_empty() {
        write_root(out, &mods, &dir.join("src/lib.rs"), keep)?;
    }
    if out.kind == Kind::Bin {
        pyproject(out, rel, &dir, keep)?;
    }
    readme(out, rel, &dir, keep)?;
    let doc = manifest(meta, out, owners, rel)?;
    let cargo = dir.join("Cargo.toml");
    sync_file(&cargo, toml::to_string(&doc)?.as_bytes())?;
    keep.insert(cargo);
    Ok(())
}

fn bin_source(meta: &Meta, out: &Out) -> Result<Option<PathBuf>> {
    if out.kind != Kind::Bin {
        return Ok(None);
    }
    let pkg = &meta.packages[out.members[0].pkg];
    let bin = pkg
        .targets
        .iter()
        .find(|t| t.kind.iter().any(|k| k == "bin"))
        .ok_or("no binary")?;
    Ok(Some(bin.src_path.clone()))
}

pub(crate) struct MemberOut {
    pub(crate) index: usize,
    pub(crate) entry: Option<Mod>,
    written: Vec<PathBuf>,
    included: Vec<(PathBuf, PathBuf)>,
}

/// Groups members by package and rewrites them across worker threads.
pub(crate) fn emit_members(
    meta: &Meta,
    out: &Out,
    dir: &Path,
    bin_src: Option<&Path>,
) -> Result<Vec<MemberOut>> {
    let mut by_pkg: BTreeMap<usize, Vec<usize>> = BTreeMap::new();
    for (i, m) in out.members.iter().enumerate() {
        by_pkg.entry(m.pkg).or_default().push(i);
    }
    let groups: Vec<Vec<usize>> = by_pkg.into_values().collect();
    if groups.len() <= 1 {
        let mut all = Vec::new();
        for group in &groups {
            all.extend(emit_group(meta, out, group, dir, bin_src)?);
        }
        all.sort_by_key(|mo| mo.index);
        return Ok(all);
    }
    let threads = usize::from(thread::available_parallelism()?).min(groups.len());
    let next = AtomicUsize::new(0);
    let mut all = Vec::with_capacity(out.members.len());
    thread::scope(|s| -> Result<()> {
        let mut handles = Vec::with_capacity(threads);
        for _ in 0..threads {
            handles.push(s.spawn(|| {
                let mut mine = Vec::new();
                loop {
                    let g = next.fetch_add(1, Ordering::Relaxed);
                    if g >= groups.len() {
                        break;
                    }
                    mine.extend(emit_group(meta, out, &groups[g], dir, bin_src)?);
                }
                Ok::<_, String>(mine)
            }));
        }
        for h in handles {
            let mine = h.join().map_err(|_| "worker panicked")??;
            all.extend(mine);
        }
        Ok(())
    })?;
    all.sort_by_key(|mo| mo.index);
    Ok(all)
}

fn emit_group(
    meta: &Meta,
    out: &Out,
    group: &[usize],
    dir: &Path,
    bin_src: Option<&Path>,
) -> std::result::Result<Vec<MemberOut>, String> {
    if out.kind != Kind::Lint {
        let mut res = Vec::with_capacity(group.len());
        for &i in group {
            res.push(emit_regular(meta, out, i, dir, bin_src)?);
        }
        return Ok(res);
    }
    emit_lint(meta, out, group, dir)
}

/// Whether `dir` is a workspace package root.
pub(crate) fn is_package(meta: &Meta, dir: &Path) -> bool {
    meta.packages.iter().any(|p| p.dir() == dir)
}

fn emit_regular(
    meta: &Meta,
    out: &Out,
    index: usize,
    dir: &Path,
    bin_src: Option<&Path>,
) -> std::result::Result<MemberOut, String> {
    let m = &out.members[index];
    let from = meta.packages[m.pkg].dir();
    let manifest_rel = slash(&m.to);
    let ctx = RewriteCtx {
        meta,
        out,
        pkg: m.pkg,
        from,
        dir,
        module: &m.module,
        manifest_rel: &manifest_rel,
        pkg_to: None,
    };
    let root_to = (!m.module.is_empty()).then(|| dir.join(&m.to).join(&m.root));
    let mut written = Vec::new();
    let included = RefCell::new(Vec::new());
    let extra_rs = RefCell::new(Vec::new());
    let mut exports = BTreeSet::new();
    let mut root_text = None;
    let mut todo = vec![from.to_path_buf()];
    while let Some(d) = todo.pop() {
        for e in fs::read_dir(&d).map_err(|e| e.to_string())? {
            let path = e.map_err(|e| e.to_string())?.path();
            let name = path
                .file_name()
                .and_then(|n| n.to_str())
                .unwrap_or_default();
            let top = d == from;
            if path.is_dir() {
                if !(top && SKIP.contains(&name)) && !is_package(meta, &path) {
                    todo.push(path);
                }
                continue;
            }
            if top && name == "Cargo.toml" {
                continue;
            }
            let to = if bin_src == Some(path.as_path()) {
                dir.join("src/main.rs")
            } else {
                let rel = path.strip_prefix(from).map_err(|e| e.to_string())?;
                dir.join(&m.to).join(rel)
            };
            if path.extension().is_some_and(|x| x == "rs") {
                let rew = ctx.rewrite_rs(&path, &to, &included, &extra_rs)?;
                if m.role == Role::Lib {
                    exports.extend(rew.exports);
                }
                if root_to.as_deref() == Some(to.as_path()) {
                    root_text = Some(rew.text);
                } else {
                    sync_file(&to, rew.text.as_bytes()).map_err(|e| e.to_string())?;
                    written.push(to);
                }
            } else {
                sync_copy(&path, &to).map_err(|e| e.to_string())?;
                written.push(to);
            }
        }
    }
    if let Some(rt) = &root_to {
        let mut text = root_text.ok_or_else(|| format!("missing root {}", rt.display()))?;
        if m.role == Role::Lib {
            append_exports(&mut text, &exports);
        }
        sync_file(rt, text.as_bytes()).map_err(|e| e.to_string())?;
        written.push(rt.clone());
    }
    let entry = member_mod(m, &m.to)?;
    Ok(MemberOut {
        index,
        entry,
        written,
        included: included.into_inner(),
    })
}

struct CachedRs {
    bytes: Vec<u8>,
    uses_crate: bool,
    submods: Vec<Submod>,
    extra_rs: Vec<PathBuf>,
}

/// Emits one package's lint targets, rewriting `src/` once.
fn emit_lint(
    meta: &Meta,
    out: &Out,
    group: &[usize],
    dir: &Path,
) -> std::result::Result<Vec<MemberOut>, String> {
    let pkg_idx = out.members[group[0]].pkg;
    let pkg = &meta.packages[pkg_idx];
    let from = pkg.dir();
    let pkg_to = &out.members[group[0]].to;
    let has_lib = group.iter().any(|&i| out.members[i].role == Role::Lib);
    let owner = group
        .iter()
        .copied()
        .find(|&i| lint::owns_src(&out.members[i], has_lib));
    let mut written = Vec::new();
    let included = RefCell::new(Vec::new());
    let extra_rs = RefCell::new(Vec::new());
    let mut seen_rs: BTreeMap<PathBuf, CachedRs> = BTreeMap::new();
    let mut results = Vec::with_capacity(group.len());

    // Pass 1: copy non-Rust files and rewrite `src/` once.
    let mut exports = BTreeSet::new();
    let mut owner_root = None;
    let owner_mod = owner.map(|i| format!("{}::{}", lint::LIBS, out.members[i].module));
    let manifest_rel = slash(pkg_to);
    let owner_ctx = owner_mod.as_deref().map(|module| RewriteCtx {
        meta,
        out,
        pkg: pkg_idx,
        from,
        dir,
        module,
        manifest_rel: &manifest_rel,
        pkg_to: None,
    });
    let owner_root_src = owner.map(|i| clean(&from.join(&out.members[i].root)));
    let mut todo = vec![(from.to_path_buf(), false)];
    while let Some((d, in_extra)) = todo.pop() {
        for e in fs::read_dir(&d).map_err(|e| e.to_string())? {
            let path = e.map_err(|e| e.to_string())?.path();
            let name = path
                .file_name()
                .and_then(|n| n.to_str())
                .unwrap_or_default();
            let top = d == from;
            if path.is_dir() {
                if top && (name == "target" || name == "benches") || is_package(meta, &path) {
                    continue;
                }
                let extra = in_extra || (top && (name == "tests" || name == "examples"));
                todo.push((path, extra));
                continue;
            }
            if top && name == "Cargo.toml" {
                continue;
            }
            let rel = path.strip_prefix(from).map_err(|e| e.to_string())?;
            let to = dir.join(pkg_to).join(rel);
            if path.extension().is_none_or(|x| x != "rs") {
                sync_copy(&path, &to).map_err(|e| e.to_string())?;
                written.push(to);
                continue;
            }
            if in_extra {
                continue;
            }
            let Some(ctx) = &owner_ctx else {
                continue;
            };
            let clean_path = clean(&path);
            let other_root = pkg.targets.iter().any(|t| {
                clean(&t.src_path) == clean_path && Some(&clean_path) != owner_root_src.as_ref()
            });
            if other_root {
                continue;
            }
            let rew = ctx.rewrite_rs(&path, &to, &included, &extra_rs)?;
            let file_extra: Vec<PathBuf> = extra_rs.borrow_mut().drain(..).collect();
            if owner.is_some_and(|i| out.members[i].role == Role::Lib) {
                exports.extend(rew.exports);
            }
            if owner_root_src.as_ref() == Some(&clean_path) {
                owner_root = Some((
                    clean_path,
                    to,
                    rew.text,
                    rew.uses_crate,
                    rew.submods,
                    file_extra,
                ));
            } else {
                let bytes = rew.text.into_bytes();
                sync_file(&to, &bytes).map_err(|e| e.to_string())?;
                written.push(to);
                seen_rs.insert(
                    clean_path,
                    CachedRs {
                        bytes,
                        uses_crate: rew.uses_crate,
                        submods: rew.submods,
                        extra_rs: file_extra,
                    },
                );
            }
        }
    }
    if let Some(i) = owner {
        let m = &out.members[i];
        let (clean_path, to, mut text, uses_crate, submods, file_extra) =
            owner_root.ok_or_else(|| format!("missing root {}", from.join(&m.root).display()))?;
        match m.role {
            Role::Lib => append_exports(&mut text, &exports),
            Role::Main => lint::append_root(&mut text),
            Role::Test => {}
        }
        let bytes = text.into_bytes();
        sync_file(&to, &bytes).map_err(|e| e.to_string())?;
        written.push(to);
        seen_rs.insert(
            clean_path,
            CachedRs {
                bytes,
                uses_crate,
                submods,
                extra_rs: file_extra,
            },
        );
        results.push(MemberOut {
            index: i,
            entry: member_mod(m, pkg_to)?,
            written: Vec::new(),
            included: Vec::new(),
        });
    }

    // Pass 2: rewrite each non-owner target's root and private submodules.
    let lint_pkg = LintPkg {
        meta,
        out,
        from,
        dir,
        pkg_to,
    };
    for &i in group {
        if Some(i) == owner {
            continue;
        }
        let m = &out.members[i];
        let target_to = lint_pkg.emit_target(m, &mut seen_rs, &mut written, &included)?;
        results.push(MemberOut {
            index: i,
            entry: member_mod(m, &target_to)?,
            written: Vec::new(),
            included: Vec::new(),
        });
    }
    if let Some(first) = results.first_mut() {
        first.written = written;
        first.included = included.into_inner();
    }
    Ok(results)
}

struct LintPkg<'a> {
    meta: &'a Meta,
    out: &'a Out,
    from: &'a Path,
    dir: &'a Path,
    pkg_to: &'a Path,
}

impl LintPkg<'_> {
    fn emit_target(
        &self,
        m: &Member,
        seen_rs: &mut BTreeMap<PathBuf, CachedRs>,
        written: &mut Vec<PathBuf>,
        included: &RefCell<Vec<(PathBuf, PathBuf)>>,
    ) -> std::result::Result<PathBuf, String> {
        let module = format!("{}::{}", lint::LIBS, m.module);
        let manifest_rel = slash(self.pkg_to);
        let ctx = RewriteCtx {
            meta: self.meta,
            out: self.out,
            pkg: m.pkg,
            from: self.from,
            dir: self.dir,
            module: &module,
            manifest_rel: &manifest_rel,
            pkg_to: None,
        };
        let root_src = clean(&self.from.join(&m.root));
        let mut visited = BTreeSet::from([root_src.clone()]);
        let mut todo = vec![(root_src.clone(), true)];
        let mut pending = Vec::new();
        let mut conflict = false;
        let local_inc = RefCell::new(Vec::new());
        let extra_rs = RefCell::new(Vec::new());

        while let Some((path, is_root)) = todo.pop() {
            if !is_root
                && let Some(cached) = seen_rs.get(&path)
                && !cached.uses_crate
            {
                queue_next(
                    &path,
                    false,
                    &cached.submods,
                    &cached.extra_rs,
                    self.from,
                    &mut visited,
                    &mut todo,
                );
                continue;
            }
            let rel = path
                .strip_prefix(self.from)
                .map_err(|e| e.to_string())?
                .to_path_buf();
            let to = self.dir.join(self.pkg_to).join(&rel);
            let mut rew = ctx.rewrite_rs(&path, &to, &local_inc, &extra_rs)?;
            let file_extra: Vec<PathBuf> = extra_rs.borrow_mut().drain(..).collect();
            if is_root && m.role == Role::Main {
                lint::append_root(&mut rew.text);
            }
            queue_next(
                &path,
                is_root,
                &rew.submods,
                &file_extra,
                self.from,
                &mut visited,
                &mut todo,
            );
            let bytes = rew.text.into_bytes();
            if seen_rs.get(&path).is_some_and(|c| c.bytes != bytes) {
                conflict = true;
                break;
            }
            pending.push((path, rel, bytes, rew.uses_crate, rew.submods, file_extra));
        }

        if !conflict {
            included.borrow_mut().extend(local_inc.into_inner());
            for (path, rel, bytes, uses_crate, submods, file_extra) in pending {
                if let Entry::Vacant(slot) = seen_rs.entry(path) {
                    let to = self.dir.join(self.pkg_to).join(&rel);
                    sync_file(&to, &bytes).map_err(|e| e.to_string())?;
                    written.push(to);
                    slot.insert(CachedRs {
                        bytes,
                        uses_crate,
                        submods,
                        extra_rs: file_extra,
                    });
                }
            }
            return Ok(self.pkg_to.to_path_buf());
        }

        // Fallback when a shared submodule rewrites `crate::` per target.
        let iso_to = PathBuf::from("src").join(lint::LIBS).join(&m.module);
        let iso_ctx = RewriteCtx {
            meta: self.meta,
            out: self.out,
            pkg: m.pkg,
            from: self.from,
            dir: self.dir,
            module: &module,
            manifest_rel: &manifest_rel,
            pkg_to: Some(self.pkg_to),
        };
        let mut iso_seen = BTreeSet::from([root_src.clone()]);
        let mut iso_todo = vec![(root_src, true)];
        let iso_extra = RefCell::new(Vec::new());
        while let Some((path, is_root)) = iso_todo.pop() {
            let rel = path.strip_prefix(self.from).map_err(|e| e.to_string())?;
            let to = self.dir.join(&iso_to).join(rel);
            let mut rew = iso_ctx.rewrite_rs(&path, &to, included, &iso_extra)?;
            let file_extra: Vec<PathBuf> = iso_extra.borrow_mut().drain(..).collect();
            if is_root && m.role == Role::Main {
                lint::append_root(&mut rew.text);
            }
            queue_next(
                &path,
                is_root,
                &rew.submods,
                &file_extra,
                self.from,
                &mut iso_seen,
                &mut iso_todo,
            );
            sync_file(&to, rew.text.as_bytes()).map_err(|e| e.to_string())?;
            written.push(to);
        }
        Ok(iso_to)
    }
}

fn queue_next(
    file: &Path,
    is_root: bool,
    submods: &[Submod],
    extra_rs: &[PathBuf],
    from: &Path,
    seen: &mut BTreeSet<PathBuf>,
    todo: &mut Vec<(PathBuf, bool)>,
) {
    for sub in submods {
        for child in resolve_mods(file, is_root, sub) {
            if child.starts_with(from) && seen.insert(child.clone()) {
                todo.push((child, false));
            }
        }
    }
    for inc in extra_rs {
        if inc.starts_with(from) && seen.insert(inc.clone()) {
            todo.push((inc.clone(), false));
        }
    }
}

fn member_mod(m: &Member, to: &Path) -> std::result::Result<Option<Mod>, String> {
    if m.module.is_empty() {
        return Ok(None);
    }
    let root = to.join(&m.root);
    let rel = root.strip_prefix("src").map_err(|e| e.to_string())?;
    Ok(Some(Mod {
        name: m.module.clone(),
        path: rel.to_path_buf(),
        pkg: m.pkg,
        role: m.role,
    }))
}

fn write_included(
    out: &Out,
    included: &BTreeMap<PathBuf, PathBuf>,
    keep: &mut BTreeSet<PathBuf>,
) -> Result<()> {
    for (dst, src) in included {
        if src.extension().is_some_and(|x| x == "rs") {
            let none = |_: &str| None;
            let moves = Moves {
                module: "",
                names: &out.names,
                dir: "",
                include: &none,
                test_feature: None,
            };
            let text = rewrite(&fs::read_to_string(src)?, &moves)
                .map_err(|e| format!("{}: {e}", src.display()))?;
            sync_file(dst, text.as_bytes())?;
        } else {
            sync_copy(src, dst)?;
        }
        keep.insert(dst.clone());
    }
    Ok(())
}

/// The crates.io page text: name, description and a project link.
fn readme(out: &Out, rel: &Release, dir: &Path, keep: &mut BTreeSet<PathBuf>) -> Result<()> {
    let repo = rel
        .repository
        .as_deref()
        .ok_or("the workspace Cargo.toml needs a repository")?;
    let text = format!(
        "# {}\n\n{}\n\nPart of the [Tessera]({repo}) project.\n",
        out.name, out.description
    );
    let path = dir.join(README);
    sync_file(&path, text.as_bytes())?;
    keep.insert(path);
    Ok(())
}

struct RewriteCtx<'a> {
    meta: &'a Meta,
    out: &'a Out,
    pkg: usize,
    from: &'a Path,
    dir: &'a Path,
    module: &'a str,
    manifest_rel: &'a str,
    /// Set when isolating a target from its package directory.
    pkg_to: Option<&'a Path>,
}

impl RewriteCtx<'_> {
    fn rewrite_rs(
        &self,
        path: &Path,
        to: &Path,
        included: &RefCell<Vec<(PathBuf, PathBuf)>>,
        extra_rs: &RefCell<Vec<PathBuf>>,
    ) -> std::result::Result<crate::rewrite::Rewritten, String> {
        let text = fs::read_to_string(path).map_err(|e| e.to_string())?;
        let include = |old: &str| self.moved(path, to, old, included, extra_rs);
        let test_feature = self
            .out
            .shards
            .as_ref()
            .and_then(|s| s.pkg_feature.get(&self.pkg))
            .map(String::as_str);
        let moves = Moves {
            module: self.module,
            names: &self.out.names,
            dir: self.manifest_rel,
            include: &include,
            test_feature,
        };
        let rew = rewrite_all(&text, &moves).map_err(|e| format!("{}: {e}", path.display()))?;
        if text.contains("tessera_automod::dir!")
            && let Some(parent) = path.parent()
            && let Ok(entries) = fs::read_dir(parent)
        {
            for entry in entries.flatten() {
                let p = entry.path();
                let Some(name) = p.file_name().and_then(|n| n.to_str()) else {
                    continue;
                };
                if name.starts_with('.') || name.starts_with('_') || p == path {
                    continue;
                }
                if p.is_file()
                    && name.ends_with(".rs")
                    && !matches!(name, "lib.rs" | "main.rs" | "mod.rs")
                {
                    extra_rs.borrow_mut().push(clean(&p));
                } else if p.is_dir() && p.join("mod.rs").is_file() {
                    extra_rs.borrow_mut().push(clean(&p.join("mod.rs")));
                }
            }
        }
        Ok(rew)
    }

    /// A new `include!` path for a file outside the crate.
    fn moved(
        &self,
        file: &Path,
        to: &Path,
        old: &str,
        included: &RefCell<Vec<(PathBuf, PathBuf)>>,
        extra_rs: &RefCell<Vec<PathBuf>>,
    ) -> Option<String> {
        let target = clean(&file.parent()?.join(old));
        let inside = |p: usize| target.starts_with(self.meta.packages[p].dir());
        if let Some(pkg_to) = self.pkg_to {
            if inside(self.pkg) {
                if target.extension().is_some_and(|x| x == "rs") {
                    extra_rs.borrow_mut().push(target);
                    return None;
                }
                let rel = target.strip_prefix(self.from).ok()?;
                return Some(relative(to.parent()?, &self.dir.join(pkg_to).join(rel)));
            }
        } else {
            // Lint members do not keep their workspace layout.
            let stays = match self.out.kind {
                Kind::Lint => inside(self.pkg),
                _ => self.out.members.iter().any(|o| inside(o.pkg)),
            };
            if stays {
                if self.out.kind == Kind::Lint && target.extension().is_some_and(|x| x == "rs") {
                    extra_rs.borrow_mut().push(target);
                }
                return None;
            }
        }
        let copy = self
            .dir
            .join("src/included")
            .join(target.strip_prefix(&self.meta.workspace_root).ok()?);
        included.borrow_mut().push((target, copy.clone()));
        Some(relative(to.parent()?, &copy))
    }
}

/// Resolves candidate file paths for an external `mod` declaration.
pub(crate) fn resolve_mods(file: &Path, is_root: bool, sub: &Submod) -> Vec<PathBuf> {
    let mut found = Vec::new();
    let Some(parent) = file.parent() else {
        return found;
    };
    let mod_rs = file.file_name().is_some_and(|n| n == "mod.rs");
    let mut base = if is_root || mod_rs {
        parent.to_path_buf()
    } else {
        let Some(stem) = file.file_stem() else {
            return found;
        };
        parent.join(stem)
    };
    for seg in &sub.inline {
        base.push(seg);
    }
    for rel in &sub.paths {
        let p = clean(&base.join(rel));
        if p.is_file() {
            found.push(p);
            continue;
        }
        if sub.inline.is_empty() {
            let p = clean(&parent.join(rel));
            if p.is_file() {
                found.push(p);
            }
        }
    }
    if !sub.uncond_path {
        let direct = base.join(format!("{}.rs", sub.name));
        if direct.is_file() {
            found.push(direct);
        }
        let nested = base.join(&sub.name).join("mod.rs");
        if nested.is_file() {
            found.push(nested);
        }
    }
    found
}

pub(crate) fn clean(path: &Path) -> PathBuf {
    let mut out = PathBuf::new();
    for c in path.components() {
        match c {
            Component::ParentDir => drop(out.pop()),
            Component::CurDir => {}
            c => out.push(c),
        }
    }
    out
}

/// `path` as generated text, with `/` on every OS.
pub(crate) fn slash(path: &Path) -> String {
    path.to_string_lossy().replace('\\', "/")
}

pub(crate) fn relative(from: &Path, to: &Path) -> String {
    let common = from
        .components()
        .zip(to.components())
        .take_while(|(a, b)| a == b)
        .count();
    let ups = from.components().count() - common;
    let rest: PathBuf = to.components().skip(common).collect();
    let mut out = PathBuf::new();
    for _ in 0..ups {
        out.push("..");
    }
    slash(&out.join(rest))
}

/// Exported macros stay reachable through their crate's module.
pub(crate) fn append_exports(text: &mut String, names: &BTreeSet<String>) {
    if names.is_empty() {
        return;
    }
    let idents = names.iter().map(|n| format_ident!("{n}"));
    let item = quote! {
        #[doc(hidden)]
        pub use crate::{#(#idents),*};
    };
    text.push('\n');
    text.push_str(&item.to_string());
    text.push('\n');
}

/// A member's module name, root under `src`, package and role.
#[derive(Clone)]
pub(crate) struct Mod {
    pub name: String,
    pub path: PathBuf,
    pub pkg: usize,
    pub role: Role,
}

/// One `pub mod` per member, with paths under `src/<under>`.
pub(crate) fn mod_items(mods: &[Mod], under: &str) -> Result<Vec<TokenStream>> {
    let mut items = Vec::new();
    for m in mods {
        let ident = format_ident!("{}", m.name);
        let path = slash(m.path.strip_prefix(under)?);
        let cfg = (m.role == Role::Test).then(|| quote! { #[cfg(test)] });
        items.push(quote! {
            #cfg
            #[doc(hidden)]
            #[path = #path]
            pub mod #ident;
        });
    }
    Ok(items)
}

fn write_root(out: &Out, mods: &[Mod], at: &Path, keep: &mut BTreeSet<PathBuf>) -> Result<()> {
    let doc = &out.description;
    let items = mod_items(mods, "")?;
    let crate_name = format_ident!("{}", out.name.replace('-', "_"));
    let glob = out.glob.as_ref().map(|g| {
        let g = format_ident!("{g}");
        quote! { #[doc(inline)] pub use #g::*; }
    });
    let root = quote! {
        #![doc = #doc]
        #![allow(clippy::module_inception)]
        extern crate self as #crate_name;
        #glob
        #(#items)*
    };
    let formatted = format_rust(&root.to_string())?;
    sync_file(at, &formatted)?;
    keep.insert(at.to_path_buf());
    Ok(())
}

/// Formats Rust source with `rustfmt` over standard IO.
fn format_rust(src: &str) -> Result<Vec<u8>> {
    let mut child = Command::new("rustfmt")
        .args(["--edition", "2024"])
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .spawn()?;
    if let Some(mut stdin) = child.stdin.take() {
        stdin.write_all(src.as_bytes())?;
    }
    let out = child.wait_with_output()?;
    if !out.status.success() {
        let err = String::from_utf8_lossy(&out.stderr);
        return Err(format!("rustfmt failed: {err}").into());
    }
    Ok(out.stdout)
}
