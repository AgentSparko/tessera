//! Device headers for recipe kernels, and the import scanner.

tessera_automod::dir!("src", skip = ["flatten"]);
/// The matmul epilogue mode word that `epilogue.h` reads.
pub mod epilogue {
    pub use crate::layout::{
        EPI_ADD, EPI_BIAS, EPI_BIAS_ADD, EPI_BIAS_BF16, EPI_BIAS_SILU, EPI_CODE_MASK,
        EPI_COL_SCALE, EPI_GELU, EPI_GELU_TANH, EPI_MUL, EPI_RELU2, EPI_ROT_OUT, EPI_ROW_SCALE_ADD,
        EPI_SIGMOID, EPI_SIGMOID_MUL, EPI_SILU, EPI_SILU_MUL, EPI_SLOT_SHIFT, EPI_TANH,
        EPI_TANH_MUL,
    };

    /// The epilogue code in the low bits of `mode`.
    pub fn code(mode: u32) -> u32 {
        mode & EPI_CODE_MASK
    }

    /// Whether the operand holds one value per output.
    pub fn per_out(mode: u32) -> bool {
        matches!(
            code(mode),
            EPI_ADD
                | EPI_SILU_MUL
                | EPI_MUL
                | EPI_BIAS_ADD
                | EPI_SIGMOID_MUL
                | EPI_TANH_MUL
                | EPI_ROW_SCALE_ADD
        )
    }

    /// Whether the operand holds one value per column.
    pub fn per_col(mode: u32) -> bool {
        matches!(
            code(mode),
            EPI_BIAS | EPI_GELU_TANH | EPI_GELU | EPI_BIAS_SILU
        )
    }

    pub fn has_other(mode: u32) -> bool {
        per_out(mode) || per_col(mode)
    }

    pub fn has_bias2(mode: u32) -> bool {
        matches!(code(mode), EPI_BIAS_ADD | EPI_ROW_SCALE_ADD)
    }

    pub fn per_row_bias2(mode: u32) -> bool {
        code(mode) == EPI_ROW_SCALE_ADD
    }

    pub fn bias_bf16(mode: u32) -> bool {
        (mode & EPI_BIAS_BF16) != 0
    }

    pub fn rot_out(mode: u32) -> bool {
        (mode & EPI_ROT_OUT) != 0
    }

    /// Whether ROCm reads a per-column operand as bf16.
    pub fn rocm_o_bf16(mode: u32) -> bool {
        per_col(mode) && bias_bf16(mode)
    }
}
mod flatten;

use std::collections::BTreeMap;
use std::path::Path;
use std::sync::Mutex;
use tessera_lower::module::{MODULES, Module};

pub use flatten::{Error, Problem};
pub use flatten::{Flat, Options, flatten};
pub use tessera_gpukit::backend::Backend;
pub use tessera_gpukit::launch;
pub use trellis_form::io;
pub use trellis_form::{Dense, MatmulSite, launch_args, match_matmul, match_matmul_with};

pub(crate) use layout::EDITION;

/// Non-CUDA backends skipped by CUDA-only rules.
pub const CUDA_LACKS: &[tessera_lower::Backend] = Backend::Cuda.others();

/// Non-ROCm backends skipped by ROCm-only rules.
pub const ROCM_LACKS: &[tessera_lower::Backend] = Backend::Rocm.others();
#[doc(hidden)]
pub use tessera_lower as __lower;

#[doc(hidden)]
#[macro_export]
macro_rules! device_rule {
    ($lacks:path, $name:literal, $propose:path, why = $why:path) => {
        $crate::__lower::rule!($name, $propose, why = $why, lacks = $lacks);
    };
    ($lacks:path, $name:literal, $propose:path) => {
        $crate::__lower::rule!($name, $propose, lacks = $lacks);
    };
    ($lacks:path, $name:literal, check = $check:path) => {
        const _: () = {
            use $crate::__lower::{Draft, T, Tree};
            fn propose(tree: &Tree, at: T) -> Option<Vec<Draft>> {
                $check(tree, at)?.ok()
            }
            fn why(tree: &Tree, at: T) -> Option<String> {
                $check(tree, at)?.err()
            }
            $crate::device_rule!($lacks, $name, propose, why = why);
        };
    };
}

/// Registers a CUDA rule, from a `check` or a proposer.
#[macro_export]
macro_rules! cuda_rule {
    ($($tt:tt)*) => {
        $crate::device_rule!($crate::CUDA_LACKS, $($tt)*);
    };
}

/// Registers a ROCm rule, from a `check` or a proposer.
#[macro_export]
macro_rules! rocm_rule {
    ($($tt:tt)*) => {
        $crate::device_rule!($crate::ROCM_LACKS, $($tt)*);
    };
}

pub use tessera_lower::f32_only;

/// The kernel define that selects signed-byte weight codes.
pub fn mx8_code(form: &dyn tessera_lower::form::Load) -> Option<(&'static str, usize)> {
    (form.name() == "mxint8").then_some(("W_I8", 1))
}

/// Whether a plain float form is BF16.
pub fn form_bf16(form: &dyn tessera_lower::form::Load) -> Option<bool> {
    match form.name() {
        "f32" => Some(false),
        "bf16" => Some(true),
        _ => None,
    }
}

/// CUDA SM version of `chip`, such as 121 for `sm_121a`.
pub fn sm_arch(chip: &str) -> Option<u32> {
    let s = chip.strip_prefix("sm_")?;
    let digits = s.trim_end_matches(|c: char| !c.is_ascii_digit());
    digits.parse().ok()
}

/// Returns `bit` when `cond` is true, or zero.
pub fn flag(cond: bool, bit: u32) -> u32 {
    if cond { bit } else { 0 }
}

/// Whether `flags` sets `bit`, the BF16 flag of one tensor.
pub fn flag_bf16(flags: u8, bit: u8) -> bool {
    (flags & (1 << bit)) != 0
}

/// Packs BF16 tensor flags into a single bitmask byte.
pub fn bf16_mask(flags: &[bool]) -> u8 {
    flags
        .iter()
        .enumerate()
        .fold(0u8, |m, (i, &b)| m | (u8::from(b) << i))
}

/// Prepends `#define <name> <val>` to a fixed CUDA source.
pub fn with_cuda_define(
    src: tessera_lower::Source,
    name: &str,
    val: usize,
) -> tessera_lower::Source {
    let tessera_lower::Source::Fixed { text, entry } = src else {
        unreachable!()
    };
    let s = val.to_string();
    let prefix = tessera_lower::define_prefix([(name, s.as_str())]).expect("valid define");
    tessera_lower::Source::only(
        Backend::Cuda,
        tessera_lower::prefixed(&prefix, text[Backend::Cuda]),
        entry,
    )
}

/// Bytes of `elems` values, BF16 when `flags` sets `bit`.
pub fn flag_bytes(flags: u8, bit: u8, elems: usize) -> f64 {
    (if flag_bf16(flags, bit) { 2 } else { 4 } * elems) as f64
}

/// Appends optional BF16 input, output, and epilogue `#define` flags.
pub fn io_defs<'a>(
    base: impl IntoIterator<Item = (&'a str, usize)>,
    x_bf16: bool,
    y_bf16: bool,
    o_bf16: bool,
) -> Vec<(&'a str, usize)> {
    let mut defs: Vec<_> = base.into_iter().collect();
    if x_bf16 {
        defs.push(("X_BF16", 1));
    }
    if y_bf16 {
        defs.push(("Y_BF16", 1));
    }
    if o_bf16 {
        defs.push(("O_BF16", 1));
    }
    defs
}

/// Flattens one built-in kernel source into a static string.
pub fn flatten_for(backend: Backend, name: &str, kernel: &str) -> &'static str {
    flatten_local(backend, name, kernel, &[])
}

/// Flattens a built-in kernel. `local` maps included names to text.
pub fn flatten_local(
    backend: Backend,
    name: &str,
    kernel: &str,
    local: &[(&str, &str)],
) -> &'static str {
    let load = |path: &str| local.iter().find(|f| f.0 == path).map(|f| f.1.to_string());
    let flat = flatten(name, kernel, &load, &Options::plain(backend));
    Box::leak(
        flat.unwrap_or_else(|e| panic!("flatten {name}: {e}"))
            .text
            .into_boxed_str(),
    )
}

/// Flattened text of a registered kernel file.
pub fn module_text(m: &'static Module) -> &'static str {
    type Flat = BTreeMap<(&'static str, &'static str), &'static str>;
    static FLAT: Mutex<Flat> = Mutex::new(BTreeMap::new());
    let backend = gpu_backend(m);
    let mut flat = FLAT.lock().unwrap();
    flat.entry((m.krate, m.file)).or_insert_with(|| {
        let texts = MODULES.iter().filter(|x| x.krate == m.krate);
        let heads = tessera_lower::module::HEADERS
            .iter()
            .filter(|x| x.krate == m.krate);
        let local: Vec<_> = texts
            .map(|x| (x.file, x.raw))
            .chain(heads.map(|x| (x.file, x.raw)))
            .collect();
        // The flattener takes `.kernel` names for both backends.
        let name = Path::new(m.file).with_extension("kernel");
        flatten_local(backend, &name.to_string_lossy(), m.raw, &local)
    })
}

fn gpu_backend(m: &Module) -> Backend {
    match m.backend() {
        Some(tessera_lower::Backend::Cuda) => Backend::Cuda,
        Some(tessera_lower::Backend::Rocm) => Backend::Rocm,
        _ => panic!("{} is not a CUDA or ROCm crate", m.krate),
    }
}

/// Defines `$src()`, flattened once. CUDA can add `$with(entry, defs)`.
#[macro_export]
macro_rules! device_module {
    (@local) => {
        &[]
    };
    (@local $local:expr) => {
        $local
    };
    ($(#[$meta:meta])* $vis:vis $src:ident = $backend:ident($name:literal, $text:expr $(, $local:expr)?)) => {
        $(#[$meta])*
        $vis fn $src() -> &'static str {
            static TEXT: std::sync::OnceLock<&'static str> = std::sync::OnceLock::new();
            TEXT.get_or_init(|| {
                let local = $crate::device_module!(@local $($local)?);
                $crate::flatten_local($crate::Backend::$backend, $name, $text, local)
            })
        }
    };
    ($vis:vis $src:ident, $with_vis:vis $with:ident = Cuda($($args:tt)*)) => {
        $crate::device_module!($vis $src = Cuda($($args)*));

        $with_vis fn $with<'a>(
            entry: &'static str,
            defs: impl IntoIterator<Item = (&'a str, usize)>,
        ) -> $crate::__lower::Source {
            $crate::cuda_source_with($src(), entry, defs)
        }
    };
}

/// Declares a kernel file's base values, module and rule.
#[macro_export]
macro_rules! kernel_file {
    (
        kernel = $kernel:literal,
        file = $file:literal,
        rule = $rule:literal,
        check = $check:ident,
        concrete {
            $($name:ident : $define:ident = $value:expr $(, knob $lo:literal..=$hi:literal)?;)*
        }
        $(optional {
            $($oname:ident : $odefine:ident = $ovalue:expr, knob $olo:literal..=$ohi:literal, unset;)*
        })?
        $(entries {
            $($entry:tt)*
        })?
    ) => {
        mod base {
            use $crate::__lower::{Draft, T, Tree};

            $crate::__lower::kernel_base! {
                kernel $kernel;
                abstract {}
                concrete {
                    $($name: $define = $value $(, knob $lo..=$hi)?;)*
                    $($($oname: $odefine = $ovalue, knob $olo..=$ohi, unset;)*)?
                    $($($entry)*)?
                }
            }

            const fn required(_: &Port) -> &'static [&'static str] {
                &[$(stringify!($name)),*]
            }

            pub fn check(
                tree: &Tree,
                at: T,
                port: &'static Port,
            ) -> Option<Result<Vec<Draft>, String>> {
                super::$check(tree, at, port)
            }
        }

        $crate::__lower::kernel_module! {
            file = $file,
            base = base,
            rule = $rule,
        }
    };
}

/// Needs of a compiled 32-lane CUDA or ROCm kernel.
pub fn needs(backend: Backend, group_bytes: usize, group_threads: usize) -> tessera_lower::Needs {
    let lacks = if backend == Backend::Rocm {
        ROCM_LACKS
    } else {
        CUDA_LACKS
    };
    tessera_lower::Needs {
        lanes: 32,
        group_bytes,
        group_threads,
        compiler: true,
        lacks,
        ..tessera_lower::Needs::default()
    }
}

/// Prefixes CUDA text with `#define` overrides when non-empty.
pub fn cuda_prefixed<'a>(
    base: &'static str,
    defs: impl IntoIterator<Item = (&'a str, usize)>,
) -> &'static str {
    let items: Vec<(String, String)> = defs
        .into_iter()
        .map(|(k, v)| (k.to_string(), v.to_string()))
        .collect();
    if items.is_empty() {
        return base;
    }
    let prefix = tessera_lower::define_prefix(items.iter().map(|(k, v)| (k.as_str(), v.as_str())))
        .expect("valid cuda define");
    tessera_lower::prefixed(&prefix, base)
}

/// Static CUDA source with optional `#define NAME VAL` overrides.
pub fn cuda_source_with<'a>(
    base: &'static str,
    entry: &'static str,
    defs: impl IntoIterator<Item = (&'a str, usize)>,
) -> tessera_lower::Source {
    tessera_lower::Source::cuda(cuda_prefixed(base, defs), entry)
}

/// A name a kernel may import after `<tessera/1/`.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord)]
pub enum Import {
    /// Types and device primitives only.
    Core,
    Grid,
    AllReduce,
    AllGather,
    AllToAll,
    SendRecv,
    Kept,
    State,
    Llm,
    Image,
    Epilogue,
    /// Element loads, conversions and warp MMA.
    Mma,
    /// Async copy, bias loads, epilogue apply and swizzle.
    Matmul,
    Trellis,
    Whole,
}

impl Import {
    const ALL: [Import; 15] = [
        Import::Core,
        Import::Grid,
        Import::AllReduce,
        Import::AllGather,
        Import::AllToAll,
        Import::SendRecv,
        Import::Kept,
        Import::State,
        Import::Llm,
        Import::Image,
        Import::Epilogue,
        Import::Mma,
        Import::Matmul,
        Import::Trellis,
        Import::Whole,
    ];

    pub fn name(self) -> &'static str {
        match self {
            Import::Core => "core",
            Import::Grid => "grid",
            Import::AllReduce => "all_reduce",
            Import::AllGather => "all_gather",
            Import::AllToAll => "all_to_all",
            Import::SendRecv => "send_recv",
            Import::Kept => "kept",
            Import::State => "state",
            Import::Llm => "llm",
            Import::Image => "image",
            Import::Epilogue => "epilogue",
            Import::Mma => "mma",
            Import::Matmul => "matmul",
            Import::Trellis => "trellis",
            Import::Whole => "whole",
        }
    }

    pub fn parse(name: &str) -> Option<Import> {
        Import::ALL.into_iter().find(|i| i.name() == name)
    }

    /// Whether it needs collectives, and so a persistent grid.
    pub fn collective(self) -> bool {
        matches!(
            self,
            Import::AllReduce | Import::AllGather | Import::AllToAll | Import::SendRecv
        )
    }

    /// Whether it needs a grid barrier. Metal has none.
    pub fn persistent(self) -> bool {
        matches!(self, Import::Grid | Import::Whole) || self.collective()
    }
}

/// One header: the name `#line` gives it, and its text.
#[derive(Debug)]
pub(crate) struct Header {
    pub name: &'static str,
    pub text: fn() -> &'static str,
    /// The macro the flattener defines before it.
    cap: Option<&'static str>,
    /// Whether the kernel's imports and backend need it.
    needed: fn(&[Import], Backend) -> bool,
    /// This header's declarations in `abi.h`.
    pub abi: fn() -> Vec<abi::Decl>,
}

macro_rules! header {
    ($file:literal, $cap:expr, $needed:expr) => {
        header!($file, $cap, $needed, Vec::new)
    };
    ($file:literal, $cap:expr, $needed:expr, $abi:expr) => {
        Header {
            name: concat!("tessera/1/", $file),
            text: || include_str!(concat!("../include/tessera/", $file)),
            cap: $cap,
            needed: $needed,
            abi: $abi,
        }
    };
}

fn has(imports: &[Import], want: Import) -> bool {
    imports.contains(&want)
}

fn device(_: &[Import], backend: Backend) -> bool {
    backend != Backend::Metal
}

fn trellis(imports: &[Import], backend: Backend) -> bool {
    has(imports, Import::Trellis) && backend != Backend::Metal
}

/// Every header, in the order a flattened kernel holds them.
pub(crate) static HEADERS: [Header; 20] = [
    header!("types.h", None, |_, _| true),
    Header {
        name: "tessera/1/abi.h",
        text: abi::text,
        cap: None,
        needed: |_, _| true,
        abi: Vec::new,
    },
    header!("core.h", None, |_, _| true, layout::core),
    header!("backend.h", None, device),
    header!("status.h", None, device),
    header!(
        "grid.h",
        Some("TESSERA_CAP_GRID"),
        |i, _| { i.iter().any(|i| i.persistent()) },
        layout::grid
    ),
    header!(
        "collectives.h",
        Some("TESSERA_CAP_COLLECTIVES"),
        |i, _| { i.iter().any(|i| i.collective()) },
        layout::collectives
    ),
    header!(
        "kept.h",
        Some("TESSERA_CAP_KEPT"),
        |i, _| has(i, Import::Kept),
        layout::kept
    ),
    header!(
        "state.h",
        Some("TESSERA_CAP_STATE"),
        |i, _| has(i, Import::State),
        layout::state
    ),
    header!(
        "llm.h",
        Some("TESSERA_CAP_LLM"),
        |i, _| has(i, Import::Llm),
        layout::llm
    ),
    header!(
        "image.h",
        Some("TESSERA_CAP_IMAGE"),
        |i, _| has(i, Import::Image),
        layout::image
    ),
    header!(
        "epilogue.h",
        Some("TESSERA_CAP_EPILOGUE"),
        |i, b| { (has(i, Import::Epilogue) || has(i, Import::Matmul)) && b != Backend::Metal },
        layout::epilogue
    ),
    header!("mma.h", Some("TESSERA_CAP_MMA"), |i, b| {
        (has(i, Import::Mma) || has(i, Import::Trellis) || has(i, Import::Matmul))
            && b != Backend::Metal
    }),
    header!("matmul.h", Some("TESSERA_CAP_MATMUL"), |i, b| {
        has(i, Import::Matmul) && b != Backend::Metal
    }),
    header!("trellis.h", Some("TESSERA_CAP_TRELLIS"), trellis),
    header!("trellis_elem.h", None, trellis),
    header!("trellis/a8_ops.h", None, trellis),
    header!("trellis/q7x.h", None, trellis),
    header!("trellis/fitq.h", None, trellis),
    header!("whole.h", Some("TESSERA_CAP_WHOLE"), |i, b| {
        has(i, Import::Whole) && b != Backend::Metal
    }),
];
