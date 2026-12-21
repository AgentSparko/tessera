use std::collections::{BTreeMap, BTreeSet};
use std::fs;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicUsize, Ordering};

use crate::emit::{
    append_exports, clean, emit_members, is_package, prune, relative, resolve_mods, slash,
    sync_file,
};
#[cfg(unix)]
use crate::emit::sync_copy;
use crate::lint;
use crate::meta::{Meta, Package, Target, load};
use crate::plan::{Kind, Member, Out, Role};
use crate::rewrite::{Moves, rewrite_all};

static NEXT_ID: AtomicUsize = AtomicUsize::new(0);

struct TempDir(PathBuf);

impl TempDir {
    fn new(tag: &str) -> Self {
        let n = NEXT_ID.fetch_add(1, Ordering::Relaxed);
        let exe = std::env::current_exe().unwrap();
        let target_dir = exe.ancestors().nth(3).unwrap();
        let dir = target_dir.join(format!("publish-test-{tag}-{}-{n}", std::process::id()));
        let _ = fs::remove_dir_all(&dir);
        fs::create_dir_all(&dir).unwrap();
        Self(dir)
    }
}

impl Drop for TempDir {
    fn drop(&mut self) {
        let _ = fs::remove_dir_all(&self.0);
    }
}

#[cfg(unix)]
#[test]
fn sync_rejects_symlinks() {
    let tmp = TempDir::new("symlink");
    let root = &tmp.0;
    let target = root.join("target");
    let link = root.join("link");
    fs::write(&target, b"original").unwrap();
    std::os::unix::fs::symlink(&target, &link).unwrap();
    assert!(sync_file(&link, b"changed").is_err());
    assert!(sync_copy(&target, &link).is_err());
    assert_eq!(fs::read(&target).unwrap(), b"original");
}

#[test]
fn sync_and_prune() {
    let tmp = TempDir::new("sync");
    let root = &tmp.0;
    let kept = root.join("src/lib.rs");
    sync_file(&kept, b"v1").unwrap();
    let writable = fs::metadata(&kept).unwrap().permissions();
    let mut readonly = writable.clone();
    readonly.set_readonly(true);
    fs::set_permissions(&kept, readonly).unwrap();
    // Same bytes return early without opening the file for write.
    sync_file(&kept, b"v1").unwrap();
    fs::set_permissions(&kept, writable).unwrap();
    sync_file(&kept, b"v2").unwrap();
    assert_eq!(fs::read(&kept).unwrap(), b"v2");

    let stale = root.join("stale/old.rs");
    sync_file(&stale, b"old").unwrap();
    let build = root.join("target/keep.bin");
    sync_file(&build, b"bin").unwrap();
    prune(root, &BTreeSet::from([kept.clone()])).unwrap();
    assert!(kept.is_file());
    assert!(!stale.exists());
    assert!(!root.join("stale").exists());
    assert!(build.is_file());
}

#[test]
fn lint_isolates_conflict() {
    let tmp = TempDir::new("iso");
    let pkg_dir = tmp.0.join("pkg");
    let out_dir = tmp.0.join("out");
    sync_file(
        &pkg_dir.join("src/lib.rs"),
        b"pub fn root() {}\nmod shared;\nmod plain;\n",
    )
    .unwrap();
    sync_file(
        &pkg_dir.join("src/shared.rs"),
        b"pub fn f() { crate::root(); }\n",
    )
    .unwrap();
    sync_file(
        &pkg_dir.join("src/plain.rs"),
        b"pub fn p() -> usize { 1 }\n",
    )
    .unwrap();
    sync_file(
        &pkg_dir.join("src/bin/tool.rs"),
        br#"macro_rules! wrap { ($($t:tt)*) => { $($t)* }; }
fn root() {}
fn main() {
    #[cfg_attr(unix, path = "../shared.rs")]
    mod s;
    wrap! { #[path = "../plain.rs"] mod p; }
    s::f();
    let _ = p::p();
}
"#,
    )
    .unwrap();

    let meta = Meta {
        workspace_root: tmp.0.clone(),
        packages: vec![Package {
            name: "demo".into(),
            version: "0.1.0".into(),
            description: None,
            edition: "2024".into(),
            license: None,
            manifest_path: pkg_dir.join("Cargo.toml"),
            dependencies: Vec::new(),
            targets: vec![
                Target {
                    name: "demo".into(),
                    kind: vec!["lib".into()],
                    src_path: pkg_dir.join("src/lib.rs"),
                },
                Target {
                    name: "tool".into(),
                    kind: vec!["bin".into()],
                    src_path: pkg_dir.join("src/bin/tool.rs"),
                },
            ],
            features: BTreeMap::new(),
        }],
    };
    let pkg_to = PathBuf::from("src").join(lint::LIBS).join("demo");
    let out = Out {
        name: lint::NAME.into(),
        kind: Kind::Lint,
        description: "test".into(),
        members: vec![
            Member {
                pkg: 0,
                to: pkg_to.clone(),
                module: "demo".into(),
                root: PathBuf::from("src/lib.rs"),
                role: Role::Lib,
            },
            Member {
                pkg: 0,
                to: pkg_to,
                module: "demo_bin_tool".into(),
                root: PathBuf::from("src/bin/tool.rs"),
                role: Role::Main,
            },
        ],
        names: BTreeMap::from([("demo".into(), "crate::merged::demo".into())]),
        glob: None,
        shards: None,
    };

    let res = emit_members(&meta, &out, &out_dir, None).unwrap();
    let lib_entry = res[0].entry.as_ref().unwrap();
    let bin_entry = res[1].entry.as_ref().unwrap();
    assert_eq!(lib_entry.path, Path::new("merged/demo/src/lib.rs"));
    assert_eq!(
        bin_entry.path,
        Path::new("merged/demo_bin_tool/src/bin/tool.rs")
    );
    let lib_shared = fs::read_to_string(out_dir.join("src/merged/demo/src/shared.rs")).unwrap();
    let bin_shared =
        fs::read_to_string(out_dir.join("src/merged/demo_bin_tool/src/shared.rs")).unwrap();
    assert!(lib_shared.contains("crate::merged::demo::root()"));
    assert!(bin_shared.contains("crate::merged::demo_bin_tool::root()"));
    assert!(
        out_dir
            .join("src/merged/demo_bin_tool/src/plain.rs")
            .is_file()
    );
}

#[test]
fn lint_matches_legacy() {
    let ws = clean(&Path::new(env!("CARGO_MANIFEST_DIR")).join("../.."));
    let meta = load(&ws).unwrap();
    let outs = lint::plan(&meta).unwrap();
    let out = outs.iter().find(|o| o.kind == Kind::Lint).unwrap();
    let plan = out.shards.as_ref().unwrap();
    assert!(plan.shards.len() > 1);
    let mut owned = BTreeSet::new();
    for sh in &plan.shards {
        for &p in &sh.owners {
            assert!(owned.insert(p), "duplicate owner pkg {p}");
            assert!(sh.pkgs.contains(&p));
        }
    }
    let want_pkgs: BTreeSet<usize> = out.members.iter().map(|m| m.pkg).collect();
    assert_eq!(owned, want_pkgs);

    let tmp = TempDir::new("legacy");
    let out_dir = tmp.0.join(&out.name);
    let results = emit_members(&meta, out, &out_dir, None).unwrap();

    for res in &results {
        let m = &out.members[res.index];
        let entry = res.entry.as_ref().unwrap();
        let emitted_root = out_dir.join("src").join(&entry.path);
        let member_dir = emitted_root
            .to_str()
            .unwrap()
            .strip_suffix(m.root.to_str().unwrap())
            .unwrap();
        let member_base = Path::new(member_dir);

        let legacy = legacy_rewrite(&meta, out, m, &out_dir);
        for (rel, want) in &legacy {
            let got = fs::read(member_base.join(rel))
                .unwrap_or_else(|e| panic!("missing {} for {}: {e}", rel.display(), m.module));
            assert_eq!(got, *want, "mismatch in {} for {}", rel.display(), m.module);
        }
    }
}

fn legacy_rewrite(meta: &Meta, out: &Out, m: &Member, dir: &Path) -> BTreeMap<PathBuf, Vec<u8>> {
    let from = meta.packages[m.pkg].dir();
    let module = format!("{}::{}", lint::LIBS, m.module);
    let manifest_rel = slash(&m.to);
    let mut exports = BTreeSet::new();
    let mut files = BTreeMap::new();
    let mut rewrite_one = |path: &Path| {
        let rel = path.strip_prefix(from).unwrap().to_path_buf();
        let to = dir.join(&m.to).join(&rel);
        let text = fs::read_to_string(path).unwrap();
        let include = |old: &str| {
            let target = clean(&path.parent()?.join(old));
            if target.starts_with(from) {
                return None;
            }
            let copy = dir
                .join("src/included")
                .join(target.strip_prefix(&meta.workspace_root).ok()?);
            Some(relative(to.parent()?, &copy))
        };
        let test_feature = out
            .shards
            .as_ref()
            .and_then(|s| s.pkg_feature.get(&m.pkg))
            .map(String::as_str);
        let moves = Moves {
            module: &module,
            names: &out.names,
            dir: &manifest_rel,
            include: &include,
            test_feature,
        };
        let mut rew = rewrite_all(&text, &moves).unwrap();
        if m.role == Role::Lib {
            exports.extend(rew.exports);
        }
        if rel == m.root && m.role == Role::Main {
            lint::append_root(&mut rew.text);
        }
        files.insert(rel, rew.text.into_bytes());
        rew.submods
    };

    if m.role == Role::Lib {
        let pkg = &meta.packages[m.pkg];
        let root_clean = clean(&from.join(&m.root));
        let skip = ["tests", "benches", "examples", "target"];
        let mut todo = vec![from.to_path_buf()];
        while let Some(d) = todo.pop() {
            for e in fs::read_dir(&d).unwrap() {
                let path = e.unwrap().path();
                let name = path
                    .file_name()
                    .and_then(|n| n.to_str())
                    .unwrap_or_default();
                if path.is_dir() {
                    if !(d == from && skip.contains(&name)) && !is_package(meta, &path) {
                        todo.push(path);
                    }
                    continue;
                }
                if path.extension().is_some_and(|x| x == "rs") {
                    let c = clean(&path);
                    let other_root = pkg
                        .targets
                        .iter()
                        .any(|t| clean(&t.src_path) == c && c != root_clean);
                    if !other_root {
                        rewrite_one(&path);
                    }
                }
            }
        }
        if !exports.is_empty() {
            let mut text = String::from_utf8(files.remove(&m.root).unwrap()).unwrap();
            append_exports(&mut text, &exports);
            files.insert(m.root.clone(), text.into_bytes());
        }
        return files;
    }

    let root_src = clean(&from.join(&m.root));
    let mut seen = BTreeSet::from([root_src.clone()]);
    let mut todo = vec![(root_src, true)];
    while let Some((src, is_root)) = todo.pop() {
        let submods = rewrite_one(&src);
        for sub in &submods {
            for child in resolve_mods(&src, is_root, sub) {
                if child.starts_with(from) && seen.insert(child.clone()) {
                    todo.push((child, false));
                }
            }
        }
    }
    files
}

#[test]
fn slashes_generated_paths() {
    assert_eq!(slash(Path::new(r"src\gpu\platform")), "src/gpu/platform");
    assert_eq!(slash(Path::new("src/ir")), "src/ir");
}
