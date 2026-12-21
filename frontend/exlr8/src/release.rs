//! An exlr8 release, read by HF tensor name.

use crate::experts;
use crate::format::RowTrellisSpan;
use crate::format::{self, codes, halves, matrix, packed_dense, packed_dense_axis0};
use crate::overlay::{self, Overlay, View};
use crate::pack::open_local;
use crate::shard::{
    self, Dense, Groups, Shard, check_local_dense_overrides, dense_layers, expert_layers,
    layer_prefix, merge_extras, offered, parse_dense_field, past, resolve_dense_in, scan_extras,
};
use std::collections::HashMap;
use std::path::{Path, PathBuf};
use std::sync::{Arc, Mutex};
use tessera_checkpoint::{EXLR8_VOCAB as VOCAB, EXLR8_WHOLE as WHOLE};
use tessera_checkpoint::{Error, File, Offer, RawSpan, Slice};
use tessera_engine::trellis::Codebook;
use tessera_engine::{F16, Reads, trellis};

/// How a release lays out its dense shards.
enum Layout {
    Dense(Dense),
    Groups(Groups),
}

/// An exlr8 release, read by HF tensor name.
pub struct Release {
    /// A directory, or a URL prefix ending in `/`.
    at: Where,
    pub(crate) files: Mutex<HashMap<String, Arc<File>>>,
    /// Cached slice inventory and scan notes across all shards.
    slices: Mutex<Option<(Vec<Slice>, Vec<String>)>>,
    /// Release layout: `dense/` single-group or multi-group.
    layout: Layout,
    /// Fallback trellis width for routed experts without a manifest.
    width: u32,
    /// Disk read mode for local shard files.
    reads: Reads,
    /// Optional overlay tensor overrides from a safetensors manifest.
    pub(crate) overlay: Option<Overlay>,
}

enum Where {
    Dir(PathBuf),
    Url(String),
}

/// Opens an exlr8 release, picking `name` or its sole manifest.
pub fn open_manifest(dir: &Path, name: Option<&str>) -> Result<Release, Error> {
    open_with(dir, name, tessera_frontend_settings::current_reads())
}

fn pick_manifest(
    name: Option<&str>,
    all: &[String],
    strict: bool,
) -> Result<Option<String>, Error> {
    match (name, all) {
        (Some(name), _) => Ok(Some(name.to_string())),
        (None, []) => Ok(None),
        (None, [one]) => Ok(Some(one.clone())),
        (None, many) if strict => Err(Error::Format(format!(
            "the release has manifests {}: pick one",
            many.join(", ")
        ))),
        (None, _) => Ok(None),
    }
}

/// Active `ple/<OPTION>/` subdirectories named by the selected manifest.
pub fn manifest_ple(dir: &Path, name: Option<&str>) -> Result<Vec<String>, Error> {
    let all = overlay::list_manifests(dir);
    let Some(picked) = pick_manifest(name, &all, crate::is_release(dir))? else {
        return Ok(Vec::new());
    };
    let opened = overlay::open_dir(dir, &picked, Reads::Cached)?;
    let (source, m, _) = overlay::decode_opened(opened)?;
    shard::parse_ple_field(&m["ple"]).map_err(|e| Error::DType(format!("{source}: {e}")))
}

/// As `open_manifest`, replacing the vocabulary shard when `vocab` is set.
pub fn open_manifest_vocab(
    dir: &Path,
    name: Option<&str>,
    vocab: Option<&Path>,
) -> Result<Release, Error> {
    open_with_vocab(dir, name, vocab, tessera_frontend_settings::current_reads())
}

/// As `open_with`, replacing the vocabulary shard when `vocab` is set.
pub(crate) fn open_with_vocab(
    dir: &Path,
    name: Option<&str>,
    vocab: Option<&Path>,
    reads: Reads,
) -> Result<Release, Error> {
    let rel = open_with(dir, name, reads)?;
    match vocab {
        Some(p) => rel.with_vocab_override(p),
        None => Ok(rel),
    }
}

/// As `open_manifest`, using `reads` for local shard reads.
pub fn open_with(dir: &Path, name: Option<&str>, reads: Reads) -> Result<Release, Error> {
    let release = Release::open_with(dir, reads)?;
    let all = release.manifests();
    match pick_manifest(name, &all, true)? {
        Some(picked) => release.manifest(&picked),
        None => Ok(release),
    }
}

impl Release {
    pub fn open(dir: &Path) -> Result<Self, Error> {
        Self::open_with(dir, tessera_frontend_settings::current_reads())
    }

    /// Opens `dir` using `reads` for local shard reads.
    pub fn open_with(dir: &Path, reads: Reads) -> Result<Self, Error> {
        Self::new(Where::Dir(dir.to_path_buf()), reads)
    }

    /// Streams `owner/name` on Hugging Face at `revision`.
    pub fn remote(repo: &str, revision: &str) -> Result<Self, Error> {
        let url = tessera_frontend_settings::resolve(repo, revision, "");
        Self::from_url(url)
    }

    /// Streams an exlr8 release from an HTTP base URL.
    pub fn from_url(base: impl Into<String>) -> Result<Self, Error> {
        let mut url = base.into();
        if !url.ends_with('/') {
            url.push('/');
        }
        Self::new(Where::Url(url), Reads::Cached)
    }

    fn new(at: Where, reads: Reads) -> Result<Self, Error> {
        let mut release = Self {
            at,
            files: Mutex::new(HashMap::new()),
            slices: Mutex::new(None),
            layout: Layout::Groups(Groups::fallback()),
            width: 3,
            reads,
            overlay: None,
        };
        release.layout = release.detect_layout(&[])?;
        Ok(release)
    }

    /// The names of a release with one whole-tensor file.
    fn read_whole(&self) -> Result<Dense, Error> {
        let index = experts::index_file(0);
        let named = self.with(&index, |f| Ok(f.meta("tensor_prefix").map(String::from)))?;
        let found = self.with(WHOLE, |f| Ok(layer_prefix(f)))?;
        Ok(Dense {
            prefix: named.or(found).unwrap_or_else(|| "model.layers.".into()),
            single: Some(WHOLE.into()),
            extras: vec![WHOLE.into()],
            plain: true,
            ..Dense::default()
        })
    }

    /// Release layout, or fallback groups without a vocabulary shard.
    fn detect_layout(&self, overrides: &[String]) -> Result<Layout, Error> {
        let vocab = self.resolve_dense(overrides, VOCAB);
        for (v, subdir) in [(vocab.as_str(), "dense/"), ("exlr8-vocab", "")] {
            let named = |e| Error::Format(format!("layout from {v}.safetensors: {e}"));
            let has_vocab = self.found(v)?;
            let groups = || self.with(v, |f| Groups::read(f, subdir)).map_err(named);
            if has_vocab && let Some(mut g) = groups()? {
                g.overrides = overrides.to_vec();
                if let Where::Dir(dir) = &self.at {
                    g.scan_dir(dir);
                }
                return Ok(Layout::Groups(g));
            }
            if subdir == "dense/"
                && (has_vocab
                    || (overrides.is_empty() && self.found(WHOLE)?)
                    || self.has_dense(overrides))
            {
                return Ok(Layout::Dense(self.read_dense(overrides).map_err(named)?));
            }
        }
        Ok(Layout::Groups(Groups::fallback()))
    }

    /// Whether any local `dense/exlr8-dense-NNN.safetensors` exists.
    fn has_dense(&self, overrides: &[String]) -> bool {
        match &self.at {
            Where::Dir(dir) => !dense_layers(dir, overrides).is_empty(),
            Where::Url(_) => false,
        }
    }

    /// Resolves a `dense/` shard stem through `overrides` (later wins).
    fn resolve_dense(&self, overrides: &[String], base: &str) -> String {
        resolve_dense_in(overrides, base, |f| self.exists(f))
    }

    fn dense_layer(&self, d: &Dense, layer: usize) -> String {
        self.resolve_dense(&d.overrides, &format!("dense/exlr8-dense-{layer:03}"))
    }

    /// Active dense override subdirectories from the loaded manifest.
    pub(crate) fn dense_overrides(&self) -> &[String] {
        match &self.layout {
            Layout::Dense(d) => &d.overrides,
            Layout::Groups(g) => &g.overrides,
        }
    }

    fn dense(&self) -> Option<&Dense> {
        match &self.layout {
            Layout::Dense(d) => Some(d),
            Layout::Groups(_) => None,
        }
    }

    fn expert_prefix(&self) -> Option<&str> {
        match &self.layout {
            Layout::Dense(d) => Some(d.prefix.as_str()),
            Layout::Groups(g) => g.text_prefix(),
        }
    }
    fn experts_widths(&self) -> &experts::Widths {
        match &self.layout {
            Layout::Dense(d) => &d.experts,
            Layout::Groups(g) => &g.experts,
        }
    }

    /// The `dense/` layout's names, if the release has that layout.
    fn read_dense(&self, overrides: &[String]) -> Result<Dense, Error> {
        let vocab_file = self.resolve_dense(overrides, VOCAB);
        if !self.found(&vocab_file)? && overrides.is_empty() && self.found(WHOLE)? {
            return self.read_whole();
        }
        let single_file = self.resolve_dense(overrides, "dense/exlr8-dense");
        let single = self
            .with(&single_file, |f| Ok(layer_prefix(f)))
            .ok()
            .map(|p| (single_file, p));
        let first_idx = match &self.at {
            Where::Dir(dir) => dense_layers(dir, overrides).into_iter().next().unwrap_or(0),
            Where::Url(_) => 0,
        };
        let first_file =
            self.resolve_dense(overrides, &format!("dense/exlr8-dense-{first_idx:03}"));
        let first = self
            .with(&first_file, |f| {
                let p = layer_prefix(f);
                let l0 = format!("{}{first_idx}.", p.as_deref().unwrap_or("model.layers."));
                Ok((p, f.slices().iter().any(|s| s.name.starts_with(&l0))))
            })
            .ok();
        let extras = match &self.at {
            Where::Dir(dir) => scan_extras(dir, "dense/", overrides),
            Where::Url(_) => Vec::new(),
        };
        if self.has(&vocab_file) {
            self.with(&vocab_file, |f| {
                Dense::from_files(f, &vocab_file, single, first, extras, overrides.to_vec())
            })
        } else if single.is_some() || first.is_some() || !extras.is_empty() {
            Ok(Dense::without_vocab(
                single,
                first,
                extras,
                overrides.to_vec(),
            ))
        } else {
            Err(Error::Missing(vocab_file))
        }
    }

    /// The manifests a local release holds, by name.
    pub fn manifests(&self) -> Vec<String> {
        match &self.at {
            Where::Dir(dir) => overlay::list_manifests(dir),
            Where::Url(_) => Vec::new(),
        }
    }

    /// Matrices and experts at the widths manifest `name` picks.
    pub fn manifest(mut self, name: &str) -> Result<Self, Error> {
        let opened = match &self.at {
            Where::Dir(dir) => overlay::open_dir(dir, name, self.reads)?,
            Where::Url(base) => overlay::open_url(base, name)?,
        };
        let (source, m, safe) = overlay::decode_opened(opened)?;
        let local = matches!(self.at, Where::Dir(_));
        let (overrides, _) =
            parse_dense_field(&m["dense"]).map_err(|e| Error::DType(format!("{source}: {e}")))?;
        if let Where::Dir(dir) = &self.at {
            check_local_dense_overrides(dir, &overrides, &source)?;
        }
        let had_overrides = !self.dense_overrides().is_empty();
        if !overrides.is_empty() || had_overrides {
            self.layout = self.detect_layout(&overrides)?;
        }
        let meta_for_check = match &mut self.layout {
            Layout::Dense(dense) => {
                overlay::apply_meta(&m, &source, dense)?;
                None
            }
            Layout::Groups(groups) => {
                let mut meta = Dense::empty(groups.text_prefix().unwrap_or("model.layers."));
                overlay::apply_meta(&m, &source, &mut meta)?;
                groups.widths = meta.widths.clone();
                groups.experts = meta.experts;
                meta.experts = experts::Widths::default();
                Some(meta)
            }
        };
        self.overlay = None;
        if let Some(file) = safe {
            if let Layout::Groups(g) = &self.layout {
                g.check_overrides(file.names(), &source)?;
            }
            let built = {
                let meta = meta_for_check
                    .as_ref()
                    .or_else(|| self.dense())
                    .expect("meta");
                Overlay::build(file, &source, meta, local, |b| {
                    self.resolve_dense(&overrides, b)
                })?
            };
            match &mut self.layout {
                Layout::Dense(d) => merge_extras(&mut d.extras, &built.extras),
                Layout::Groups(g) => merge_extras(&mut g.extras, &built.extras),
            }
            let names: Vec<&str> = built.targets.iter().map(|(s, _)| s.as_str()).collect();
            self.open_names(&names);
            let dense = meta_for_check
                .as_ref()
                .or_else(|| self.dense())
                .expect("meta");
            for (shard, kind) in built.targets {
                self.with(&shard, |base| {
                    built.overlay.check_shard(&shard, base, kind, dense)
                })?;
            }
            self.overlay = Some(built.overlay);
        }
        *self.slices.lock().expect("exlr8 slices") = None;
        Ok(self)
    }

    fn vocab_stem(&self) -> String {
        match &self.layout {
            Layout::Dense(d) => self.resolve_dense(&d.overrides, VOCAB),
            Layout::Groups(g) => g.vocab_file(|f| self.exists(f)),
        }
    }

    /// Replaces the vocabulary shard, composing sign-flip overlays or refusing conflicts.
    pub fn with_vocab_override(mut self, path: &Path) -> Result<Self, Error> {
        let stem = self.vocab_stem();
        let replacement = Arc::new(File::open_with(path, self.reads)?);
        if self.overlay.is_some() {
            let base = self.open_shard(&stem)?;
            let headers = overlay::is_headers(path)
                || matches!(&self.at, Where::Dir(d) if overlay::is_headers(d));
            if let Some(ov) = &mut self.overlay {
                ov.compose_vocab(&stem, &base, &replacement, path, headers)?;
            }
        }
        let mut files = self.files.lock().expect("exlr8 files");
        files.insert(stem, replacement);
        drop(files);
        *self.slices.lock().expect("exlr8 slices") = None;
        Ok(self)
    }

    /// Fallback trellis width for routed experts without a manifest.
    pub fn width(mut self, k: u32) -> Self {
        self.width = k;
        *self.slices.lock().expect("exlr8 slices") = None;
        self
    }

    /// Quarter-bit trellis width (`4*k`) for one layer's expert projection.
    fn expert_width(&self, layer: usize, shared: bool, proj: experts::Proj) -> u32 {
        let fallback = self.width * 4;
        self.experts_widths().get(layer, shared, proj, fallback)
    }

    /// Each routed expert's quarter-bit width, where a projection mixes them.
    fn expert_mix(&self, layer: usize, proj: experts::Proj) -> Option<&[u32]> {
        self.experts_widths().mixed(layer, proj)
    }

    /// Projections present in `layer`'s expert index.
    fn expert_projs(&self, layer: usize) -> &'static [experts::Proj] {
        let index = experts::index_file(layer);
        match self.with(&index, |f| Ok(experts::has_gate(f))) {
            Ok(false) => &experts::Proj::NO_GATE,
            _ => &experts::Proj::ALL,
        }
    }

    fn probe_widths(&self, layer: usize) -> (u32, u32) {
        let p = self.expert_projs(layer)[0];
        (
            self.expert_width(layer, false, p),
            self.expert_width(layer, true, p),
        )
    }

    /// Trellis forms for one routed layer's projections.
    fn expert_forms(&self, layer: usize) -> Result<experts::Forms, String> {
        let index = experts::index_file(layer);
        let projs = self.expert_projs(layer);
        let in_manifest = self.experts_widths().check_layer(layer, projs)?;
        let want_shared = in_manifest
            || self
                .with(&index, |f| Ok(experts::has_shared(f)))
                .unwrap_or(false);
        let (mut routed, mut shared) = ([None; 3], [None; 3]);
        for &p in projs {
            let kr = self.expert_width(layer, false, p);
            let ks = self.expert_width(layer, true, p);
            let book = |k4: u32, is_shared: bool| -> Result<Codebook, String> {
                let file = experts::codes_file(layer, k4);
                if !self.exists(&file) {
                    return Err(format!(
                        "layer {layer}: {index}.safetensors has no {file}.safetensors"
                    ));
                }
                let book = self
                    .with(&file, |f| experts::codebook(f, is_shared, p))
                    .map_err(|e| format!("layer {layer}: {file}.safetensors: {e}"))?;
                let tag = experts::width_tag(k4);
                let ok = match is_shared {
                    true => trellis::turned_for_quarter(k4, book).is_some(),
                    false => trellis::form_for_quarter(k4, book).is_some(),
                };
                ok.then_some(book).ok_or_else(|| {
                    format!("layer {layer}: {file}.safetensors lacks {tag} {book:?}")
                })
            };
            let rbook = book(kr, false)?;
            routed[p as usize] = Some(match self.expert_mix(layer, p) {
                // Every width's file must use one codebook.
                Some(each) => {
                    for k4 in experts::distinct(each) {
                        if !k4.is_multiple_of(4) {
                            let tag = experts::width_tag(k4);
                            return Err(format!(
                                "layer {layer}: mixed {} {tag} unsupported",
                                p.name()
                            ));
                        }
                        if book(k4, false)? != rbook {
                            return Err(format!("layer {layer}: mixed {} codebooks", p.name()));
                        }
                    }
                    trellis::mixed_for(rbook)
                        .ok_or_else(|| format!("layer {layer}: mixed {rbook:?} unsupported"))?
                }
                None => trellis::form_for_quarter(kr, rbook).ok_or_else(|| {
                    let tag = experts::width_tag(kr);
                    format!("layer {layer}: {tag} {rbook:?} unsupported")
                })?,
            });
            if want_shared {
                shared[p as usize] = trellis::turned_for_quarter(ks, book(ks, true)?);
                self.with(&index, |f| Ok(experts::check_shared_side(f, layer, ks, p)))
                    .map_err(|e| format!("layer {layer}: {index}.safetensors: {e}"))??;
            }
        }
        Ok(experts::Forms {
            routed,
            shared: want_shared.then_some(shared),
        })
    }

    /// Verifies unmodified base expert checksums when overlay targets them.
    fn check_expert(
        &self,
        layer: usize,
        shared: bool,
        proj: experts::Proj,
        width: u32,
        mix: Option<&[u32]>,
    ) -> Result<(), Error> {
        let Some(overlay) = &self.overlay else {
            return Ok(());
        };
        let widths = match mix {
            Some(each) => experts::distinct(each),
            None => vec![width],
        };
        let index = experts::index_file(layer);
        for k in widths {
            let spec = experts::Spec {
                layer,
                shared,
                k,
                proj,
            };
            if !overlay.needs_expert(spec) {
                continue;
            }
            let codes = experts::codes_file(layer, k);
            self.with(&index, |idx| {
                self.with(&codes, |c| overlay.check_expert(spec, mix, idx, c))
            })?;
        }
        Ok(())
    }

    /// Packed expert codes or routed scales, optionally sliced along axes.
    fn expert_codes(&self, layer: usize, local: &str, cut: experts::Cut) -> Result<Vec<u8>, Error> {
        let (shared, proj) = experts::target(local).ok_or_else(|| Error::Missing(local.into()))?;
        let width = self.expert_width(layer, shared, proj);
        let (probe_k, shared_k) = self.probe_widths(layer);
        let sizes = self.with(&experts::index_file(layer), |f| {
            experts::sizes(f, probe_k, shared_k).ok_or_else(|| Error::Missing(local.into()))
        })?;
        let mix = self.expert_mix(layer, proj).filter(|_| !shared);
        self.check_expert(layer, shared, proj, width, mix)?;
        if crate::pack::is_routed_scale(local) {
            return self.view(&experts::index_file(layer), |f| {
                crate::pack::routed_scale(f, local, sizes, width, mix, cut)
            });
        }
        if let Some(each) = mix {
            let mut set = experts::Mixed::new(local, sizes, each, cut)?;
            for k in experts::distinct(each) {
                self.with(&experts::codes_file(layer, k), |f| set.fill(f, k))?;
            }
            return Ok(set.bytes);
        }
        let file = experts::codes_file(layer, width);
        let cut = if shared { experts::Cut::default() } else { cut };
        let read = |f: &File| experts::packed(f, local, sizes, width, cut);
        let mut bytes = self.with(&file, read)?;
        // The shared expert is a rotated file: its rotations follow.
        if let Some(stem) = local.strip_suffix(".weight").filter(|_| shared) {
            let index = experts::index_file(layer);
            for end in ["suh", "svh"] {
                let name = format!("{stem}.{end}");
                let v = self.view(&index, |f| experts::floats(f, &name, width))?;
                bytes.extend(v.iter().flat_map(|x| F16::from(*x).0.to_le_bytes()));
            }
        }
        Ok(bytes)
    }

    /// Whether `file` holds tensor or matrix `local`.
    fn has_tensor(&self, file: &str, local: &str) -> bool {
        let stem = match local.rsplit_once('.') {
            Some((m, part)) if ["weight", "codes", "suh", "svh"].contains(&part) => m,
            _ => local,
        };
        let record = format!("{stem}.record");
        self.with(file, |f| {
            Ok(f.shape(local).is_some() || f.shape(&record).is_some())
        })
        .unwrap_or(false)
    }

    /// The file holding `name`, and the name inside it.
    fn place(&self, name: &str) -> (String, String) {
        match &self.layout {
            Layout::Dense(d) => self.dense_place(d, name),
            Layout::Groups(g) => g.place(
                name,
                |f| self.exists(f),
                |file, local| self.has_tensor(file, local),
            ),
        }
    }

    fn open_shard(&self, file: &str) -> Result<File, Error> {
        let name = format!("{file}.safetensors");
        match &self.at {
            Where::Dir(dir) => File::open_with(&dir.join(name), self.reads),
            Where::Url(base) => {
                let url = format!("{base}{name}");
                File::remote_opt(&url)?.ok_or_else(|| {
                    let why = format!("{url}: status 404");
                    Error::Io(std::io::Error::new(std::io::ErrorKind::NotFound, why))
                })
            }
        }
    }

    fn with<T>(
        &self,
        file: &str,
        read: impl FnOnce(&File) -> Result<T, Error>,
    ) -> Result<T, Error> {
        let found = self.files.lock().expect("exlr8 files").get(file).cloned();
        let f = match found {
            Some(f) => f,
            None => {
                let fresh = Arc::new(self.open_shard(file)?);
                let mut files = self.files.lock().expect("exlr8 files");
                files.entry(file.into()).or_insert(fresh).clone()
            }
        };
        read(&f)
    }

    fn view<T>(
        &self,
        file: &str,
        read: impl FnOnce(View<'_>) -> Result<T, Error>,
    ) -> Result<T, Error> {
        self.with(file, |f| read(View::with(f, self.overlay.as_ref(), file)))
    }

    /// Whether release file `file` exists. Other errors pass through.
    fn found(&self, file: &str) -> Result<bool, Error> {
        match self.with(file, |_| Ok(())) {
            Ok(()) => Ok(true),
            Err(Error::Io(e)) if e.kind() == std::io::ErrorKind::NotFound => Ok(false),
            Err(e) => Err(Error::Format(format!("{file}.safetensors: {e}"))),
        }
    }

    /// Whether release file `file` opens.
    fn has(&self, file: &str) -> bool {
        self.with(file, |_| Ok(())).is_ok()
    }

    fn try_view<T>(
        &self,
        name: &str,
        read: impl FnOnce(View<'_>, &str) -> Result<Option<T>, Error>,
    ) -> Result<Option<T>, Error> {
        let (file, local) = self.place(name);
        if !self.found(&file)? {
            return Ok(None);
        }
        self.view(&file, |f| read(f, &local))
    }

    /// Byte offset, dtype and shape for a plain tensor.
    pub fn raw_location(&self, name: &str) -> Result<Option<RawSpan>, Error> {
        if let Some(span) = self.try_view(name, format::raw_span)? {
            return Ok(Some(span));
        }
        if self.row_trellis(name)?.is_some() {
            return Ok(None);
        }
        match &self.at {
            Where::Dir(dir) => crate::pack::native_raw_span(dir, name, self.reads),
            Where::Url(_) => Ok(None),
        }
    }

    /// Byte offset, codebook, width, and scales for row trellis.
    pub fn row_trellis(&self, name: &str) -> Result<Option<RowTrellisSpan>, Error> {
        self.try_view(name, format::row_trellis)
    }

    /// Packed bytes of `name`, or `range` rows `(first, count)`.
    pub fn packed(&self, name: &str, range: Option<(usize, usize)>) -> Result<Vec<u8>, Error> {
        if let Some((layer, local)) = self.expert(name) {
            let cut = experts::Cut {
                experts: range,
                inner: None,
            };
            return self.expert_codes(layer, local, cut);
        }
        let (file, local) = self.place(name);
        self.view(&file, |f| packed_dense(f, &local, range))
    }

    /// Tensor `name` as f32. `M.codes`, `M.suh`, `M.svh`: unrotated parts.
    pub fn read(&self, name: &str) -> Result<Vec<f32>, Error> {
        if let Some((layer, local)) = self.expert(name) {
            let target = experts::target(local);
            let k = target
                .map(|(shared, proj)| self.expert_width(layer, shared, proj))
                .unwrap_or(self.width * 4);
            let mix = target.and_then(|(shared, proj)| match shared {
                true => None,
                false => self.expert_mix(layer, proj),
            });
            if let Some((shared, proj)) = target {
                self.check_expert(layer, shared, proj, k, mix)?;
            }
            return self.view(&experts::index_file(layer), |f| match mix {
                Some(each) => experts::mixed_floats(f, local, each),
                None => experts::floats(f, local, k),
            });
        }
        let (file, local) = self.place(name);
        self.view(&file, |f| {
            let (matrix_name, part) = match local.rsplit_once('.') {
                Some((m, part)) if ["weight", "codes", "suh", "svh"].contains(&part) => (m, part),
                _ => (local.as_str(), "weight"),
            };
            if f.shape(&format!("{matrix_name}.record")).is_none() {
                return f.floats(&local);
            }
            f.verify_matrix(matrix_name)?;
            match part {
                "codes" => codes(f, matrix_name),
                "suh" | "svh" => halves(f, &format!("{matrix_name}.{part}")),
                _ => matrix(f, matrix_name),
            }
        })
    }
}

impl Release {
    /// Routed expert. Uncoded shared experts stay in `dense/`.
    fn expert<'a>(&self, name: &'a str) -> Option<(usize, &'a str)> {
        let (layer, local) = experts::split(name, self.expert_prefix()?)?;
        let coded = !local.starts_with("shared_experts.")
            || self
                .with(&experts::index_file(layer), |f| Ok(experts::has_shared(f)))
                .unwrap_or(false);
        coded.then_some((layer, local))
    }

    /// The `dense/` file holding `name`, and its stored name.
    fn dense_place(&self, d: &Dense, name: &str) -> (String, String) {
        if d.single.is_none()
            && let Some(rest) = name.strip_prefix(&d.prefix)
            && let Some((layer, local)) = rest.split_once('.')
            && let Ok(layer) = layer.parse::<usize>()
        {
            let file = self.dense_layer(d, layer);
            let picked = d.stored(layer, local);
            let plain = d.layer_key(layer, local);
            if picked != plain && !self.has_tensor(&file, &picked) && self.has_tensor(&file, &plain)
            {
                return (file, plain);
            }
            return (file, picked);
        }
        let vocab = self.resolve_dense(&d.overrides, VOCAB);
        if let Some((stem, end)) = d.vocab.iter().find_map(|(s, h)| Some((s, past(name, h)?))) {
            return (vocab, format!("{stem}{end}"));
        }
        if let Some(extra) = d.extras.iter().find(|e| self.has_tensor(e, name)) {
            return (extra.clone(), name.into());
        }
        let local = name.strip_prefix(&d.vocab_prefix).unwrap_or(name);
        (vocab, local.into())
    }

    /// Whether shard `file` exists without parsing its header.
    fn exists(&self, file: &str) -> bool {
        match &self.at {
            Where::Dir(dir) => dir.join(format!("{file}.safetensors")).is_file(),
            Where::Url(_) => self.has(file),
        }
    }

    /// Opens unopened local shards in parallel.
    fn open_names(&self, names: &[&str]) {
        let Where::Dir(dir) = &self.at else {
            return;
        };
        let missing: Vec<&str> = {
            let files = self.files.lock().expect("exlr8 files");
            names
                .iter()
                .copied()
                .filter(|f| !files.contains_key(*f))
                .collect()
        };
        if missing.len() <= 1 {
            return;
        }
        let opened = open_local(dir, &missing, self.reads);
        let mut files = self.files.lock().expect("exlr8 files");
        for (name, f) in opened {
            files.entry(name).or_insert(f);
        }
    }

    fn open_shards(&self, shards: &[Shard]) {
        let names: Vec<&str> = shards.iter().map(|s| s.file.as_str()).collect();
        self.open_names(&names);
    }

    /// Every shard, and how its names become HF names.
    pub(crate) fn shards(&self) -> Vec<Shard> {
        let dir = match &self.at {
            Where::Dir(dir) => Some(dir.as_path()),
            Where::Url(_) => None,
        };
        match &self.layout {
            Layout::Groups(g) => g.shards(|file| self.exists(file)),
            Layout::Dense(d) => d.shards(dir, |file| self.exists(file)),
        }
    }

    /// Scans shards once, returning offered slices and gap notes.
    fn scan(&self) -> (Vec<Slice>, Vec<String>) {
        if let Some(cached) = self.slices.lock().expect("exlr8 slices").as_ref() {
            return cached.clone();
        }
        let shards = self.shards();
        self.open_shards(&shards);
        let mut out = Vec::new();
        let mut notes = Vec::new();
        for shard in shards {
            match self.with(&shard.file, |f| offered(f, &shard)) {
                Ok(slices) => out.extend(slices),
                Err(e) => notes.push(format!("{}.safetensors: {e}", shard.file)),
            }
        }
        let Some(prefix) = self.expert_prefix().map(str::to_string) else {
            let pair = (out, notes);
            *self.slices.lock().expect("exlr8 slices") = Some(pair.clone());
            return pair;
        };
        // Routed layers keep their experts apart.
        let listed = self.experts_widths().layers();
        let mut layers = listed.clone();
        for s in &out {
            if let Some(n) = s
                .name
                .strip_prefix(&prefix)
                .and_then(|r| r.split('.').next())
                .and_then(|d| d.parse::<usize>().ok())
            {
                layers.push(n);
            }
        }
        if let Where::Dir(dir) = &self.at {
            layers.extend(expert_layers(dir));
        }
        for layer in 0.. {
            let has_idx = self.has(&experts::index_file(layer));
            let has_dense = match &self.layout {
                Layout::Dense(d) => d.single.is_none() && self.has(&self.dense_layer(d, layer)),
                Layout::Groups(g) => g.has_text(layer, |f| self.has(f)),
            };
            if !has_idx && !has_dense {
                break;
            }
            if has_idx {
                layers.push(layer);
            }
        }
        layers.sort_unstable();
        layers.dedup();
        for layer in layers {
            let index = experts::index_file(layer);
            if !self.has(&index) {
                if listed.contains(&layer) {
                    notes.push(format!("layer {layer}: missing {index}.safetensors"));
                }
                continue;
            }
            let forms = match self.expert_forms(layer) {
                Ok(forms) => forms,
                Err(why) => {
                    notes.push(why);
                    continue;
                }
            };
            let (probe_k, shared_k) = self.probe_widths(layer);
            let found = self
                .with(&index, |f| {
                    Ok(experts::offered(
                        f, &prefix, layer, probe_k, shared_k, forms,
                    ))
                })
                .unwrap_or_default();
            if found.is_empty() {
                let tag = experts::width_tag(probe_k);
                notes.push(format!(
                    "layer {layer}: {index}.safetensors lacks {tag} metadata"
                ));
            }
            out.extend(found);
        }
        let pair = (out, notes);
        *self.slices.lock().expect("exlr8 slices") = Some(pair.clone());
        pair
    }
}

impl Offer for Release {
    fn mixed_widths(&self, name: &str) -> Option<Vec<u32>> {
        let (layer, local) = self.expert(name)?;
        let (shared, proj) = experts::target(local)?;
        (!shared && local.ends_with(".weight")).then(|| {
            self.expert_mix(layer, proj)
                .map(|w| w.iter().map(|k4| k4 / 4).collect())
        })?
    }

    fn slices(&self) -> Vec<Slice> {
        self.scan().0
    }

    fn floats(&self, name: &str) -> Result<Vec<f32>, Error> {
        self.read(name)
    }
    fn float_rows(&self, name: &str, rows: (usize, usize)) -> Result<Vec<f32>, Error> {
        let no = || Err(Error::DType(format!("{name} cannot be read in float rows")));
        if self.expert(name).is_some() {
            return no();
        }
        let (file, local) = self.place(name);
        self.view(&file, |f| match f.shape(&local) {
            Some(_) => f.float_rows(&local, rows),
            None => no(),
        })
    }
    fn packed(&self, name: &str) -> Result<Vec<u8>, Error> {
        Release::packed(self, name, None)
    }
    fn i64s(&self, name: &str) -> Result<Vec<i64>, Error> {
        let (file, local) = self.place(name);
        self.view(&file, |f| f.i64s(&local))
    }
    fn packed_rows(&self, name: &str, rows: (usize, usize)) -> Result<Vec<u8>, Error> {
        Release::packed(self, name, Some(rows))
    }
    /// Routed experts are cut. Other matrices are read whole.
    fn packed_share(&self, name: &str, rows: (usize, usize)) -> Result<Vec<u8>, Error> {
        let routed = self
            .expert(name)
            .is_some_and(|(_, l)| l.starts_with("experts."));
        Release::packed(self, name, routed.then_some(rows))
    }
    /// Slices routed experts, or dense matrices along axis 0.
    fn packed_axis(&self, name: &str, axis: u32, range: (usize, usize)) -> Result<Vec<u8>, Error> {
        let Some((layer, local)) = self.expert(name) else {
            if axis == 0 {
                let (file, local) = self.place(name);
                return self.view(&file, |f| packed_dense_axis0(f, &local, range));
            }
            return Release::packed(self, name, None);
        };
        let cut = match (local.starts_with("experts."), axis) {
            (false, _) => experts::Cut::default(),
            (true, 0) => experts::Cut {
                experts: Some(range),
                inner: None,
            },
            (true, _) => experts::Cut {
                experts: None,
                inner: Some((axis, range.0, range.1)),
            },
        };
        self.expert_codes(layer, local, cut)
    }
    /// Routed experts cut along both expert and inner axes.
    fn packed_axes(
        &self,
        name: &str,
        axis0: (usize, usize),
        inner: (u32, usize, usize),
    ) -> Result<Vec<u8>, Error> {
        let Some((layer, local)) = self.expert(name) else {
            return Release::packed(self, name, None);
        };
        let cut = local.starts_with("experts.").then_some(experts::Cut {
            experts: Some(axis0),
            inner: Some(inner),
        });
        self.expert_codes(layer, local, cut.unwrap_or_default())
    }
    fn raw_span(&self, name: &str) -> Result<Option<RawSpan>, Error> {
        self.raw_location(name)
    }
    fn origin(&self) -> Option<String> {
        Some(match &self.at {
            Where::Dir(dir) => dir.display().to_string(),
            Where::Url(url) => url.clone(),
        })
    }
    fn notes(&self) -> Vec<String> {
        self.scan().1
    }

    fn max_readers(&self) -> usize {
        let cap = (self.files.lock().expect("exlr8 files").values())
            .map(|f| f.max_readers())
            .min();
        cap.unwrap_or_else(|| match &self.at {
            Where::Dir(dir) => tessera_pagecache::dir_max_readers(dir),
            Where::Url(_) => 1,
        })
    }
}
