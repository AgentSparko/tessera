//! GPU backends, and the facts each layer reads per backend.

/// A GPU that runs kernels.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, serde::Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum Backend {
    Metal,
    Cuda,
    Rocm,
    Intel,
}

impl std::fmt::Display for Backend {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(self.name())
    }
}

/// One value per backend, indexed by it.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct ByBackend<T>(pub [T; Backend::ALL.len()]);

impl<T> ByBackend<T> {
    pub fn from_fn(mut f: impl FnMut(Backend) -> T) -> Self {
        Self(std::array::from_fn(|i| f(Backend::ALL[i])))
    }

    /// `value` for `backend`, the default for the others.
    pub fn only(backend: Backend, value: T) -> Self
    where
        T: Default,
    {
        let mut all = Self::from_fn(|_| T::default());
        all.0[backend as usize] = value;
        all
    }
}

impl<T> std::ops::Index<Backend> for ByBackend<T> {
    type Output = T;

    fn index(&self, backend: Backend) -> &T {
        &self.0[backend as usize]
    }
}

struct Facts {
    /// The spelling platform ids and calibration files use.
    name: &'static str,
    /// Kernel files with this extension build for it alone.
    extension: &'static str,
    /// The macro its kernel text sees.
    define: &'static str,
    /// Grids that stay up across launches.
    persistent: bool,
    /// Host memory the device reads in place.
    pins: bool,
}

const FACTS: ByBackend<Facts> = ByBackend([
    Facts {
        name: "metal",
        extension: "metal",
        define: "TESSERA_METAL",
        persistent: false,
        pins: true,
    },
    Facts {
        name: "cuda",
        extension: "cu",
        define: "TESSERA_CUDA",
        persistent: true,
        pins: true,
    },
    Facts {
        name: "rocm",
        extension: "hip",
        define: "TESSERA_HIP",
        persistent: true,
        pins: true,
    },
    Facts {
        name: "intel",
        extension: "cl",
        define: "TESSERA_INTEL",
        persistent: false,
        pins: false,
    },
]);

/// Kernel files shared by Metal, CUDA and ROCm.
const SHARED: &str = "kernel";

impl Backend {
    /// In the order `ByBackend` holds them.
    pub const ALL: &'static [Backend] =
        &[Backend::Metal, Backend::Cuda, Backend::Rocm, Backend::Intel];

    pub const fn others(self) -> &'static [Self] {
        match self {
            Self::Metal => &[Self::Cuda, Self::Rocm, Self::Intel],
            Self::Cuda => &[Self::Metal, Self::Rocm, Self::Intel],
            Self::Rocm => &[Self::Metal, Self::Cuda, Self::Intel],
            Self::Intel => &[Self::Metal, Self::Cuda, Self::Rocm],
        }
    }

    pub const fn name(self) -> &'static str {
        FACTS.0[self as usize].name
    }

    /// The backend whose `name()` is `name`.
    pub fn named(name: &str) -> Option<Backend> {
        Self::ALL.iter().copied().find(|b| b.name() == name)
    }

    pub fn extension(self) -> &'static str {
        FACTS[self].extension
    }

    pub const fn define(self) -> &'static str {
        FACTS.0[self as usize].define
    }

    pub fn persistent(self) -> bool {
        FACTS[self].persistent
    }

    pub fn pins(self) -> bool {
        FACTS[self].pins
    }

    /// The backends a kernel file's extension allows.
    pub fn of(path: &str) -> &'static [Backend] {
        let Some((_, extension)) = path.rsplit_once('.') else {
            return &[];
        };
        if extension == SHARED {
            return &Self::ALL[..Backend::Intel as usize];
        }
        match Self::ALL.iter().position(|b| b.extension() == extension) {
            Some(i) => &Self::ALL[i..=i],
            None => &[],
        }
    }
}

/// How weight files are read.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum Reads {
    /// Through the file cache.
    #[default]
    Cached,
    /// Past the file cache, where the file system can.
    Direct,
    /// Memory-mapped, prefaulted and evicted per window.
    Mmap,
}
