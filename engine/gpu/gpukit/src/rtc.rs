//! Runtime compilers for CUDA-dialect source, loaded with dlopen.

use crate::Error;
use crate::dl::once;
use crate::rtc_search::Search;
use std::ffi::{CString, c_char, c_int, c_void};
use std::sync::{Mutex, OnceLock};
use tessera_dl::Library;

type Program = *mut c_void;
type Create = unsafe extern "C" fn(
    *mut Program,
    *const c_char,
    *const c_char,
    c_int,
    *const *const c_char,
    *const *const c_char,
) -> c_int;
type Compile = unsafe extern "C" fn(Program, c_int, *const *const c_char) -> c_int;
type Size = unsafe extern "C" fn(Program, *mut usize) -> c_int;
type Read = unsafe extern "C" fn(Program, *mut c_char) -> c_int;
type Destroy = unsafe extern "C" fn(*mut Program) -> c_int;
type Version = unsafe extern "C" fn(*mut c_int, *mut c_int) -> c_int;

const SUCCESS: c_int = 0;

/// One runtime compiler: NVRTC or hiprtc.
pub(crate) struct Rtc {
    /// The compiler's name in messages.
    pub(crate) name: &'static str,
    /// The prefix on each symbol.
    pub(crate) prefix: &'static str,
    /// The name its symbols use for compiled code.
    pub(crate) code: &'static str,
    /// Library names, tried bare and then in each toolkit folder.
    pub(crate) libraries: &'static [&'static str],
    pub(crate) search: Search,
    /// The install hint when every library fails to load.
    pub(crate) install: &'static str,
    pub(crate) error: fn(String) -> Error,
    /// Lets one compile run at a time in this process.
    pub(crate) serial: Option<&'static Mutex<()>>,
    pub(crate) lib: OnceLock<Result<Fns, String>>,
}

/// Resolved entry points. The dlopen handle stays open.
pub(crate) struct Fns {
    create: Create,
    compile: Compile,
    code_size: Size,
    code: Read,
    #[cfg(feature = "cuda")]
    cubin_size: Option<Size>,
    #[cfg(feature = "cuda")]
    cubin: Option<Read>,
    log_size: Size,
    log: Read,
    destroy: Destroy,
    version: Option<Version>,
}

impl Rtc {
    fn sym<F: Copy>(&self, lib: &Library, name: &str) -> Result<F, String> {
        let name = format!("{}{name}", self.prefix);
        unsafe { lib.function::<F>(&name) }.map_err(|e| format!("{}: {e}", self.name))
    }

    fn open(&self) -> Result<Fns, String> {
        let names: Vec<String> = self.libraries.iter().map(|n| n.to_string()).collect();
        let lib = match Library::open_first(&names) {
            Ok(lib) => lib,
            Err(_) => self.open_toolkit()?,
        };
        Ok(Fns {
            create: self.sym(&lib, "CreateProgram")?,
            compile: self.sym(&lib, "CompileProgram")?,
            code_size: self.sym(&lib, &format!("Get{}Size", self.code))?,
            code: self.sym(&lib, &format!("Get{}", self.code))?,
            #[cfg(feature = "cuda")]
            cubin_size: self.sym(&lib, "GetCUBINSize").ok(),
            #[cfg(feature = "cuda")]
            cubin: self.sym(&lib, "GetCUBIN").ok(),
            log_size: self.sym(&lib, "GetProgramLogSize")?,
            log: self.sym(&lib, "GetProgramLog")?,
            destroy: self.sym(&lib, "DestroyProgram")?,
            version: self.sym(&lib, "Version").ok(),
        })
    }

    /// Loads builtins first, so the compiler finds them by soname.
    fn open_toolkit(&self) -> Result<Library, String> {
        let (roots, pairs) = self.search.find();
        let mut cause = None;
        for pair in pairs {
            let opened = Library::open_global(&pair.builtins)
                .and_then(|_| Library::open_global(&pair.library));
            match opened {
                Ok(lib) => return Ok(lib),
                Err(e) => cause = Some(e),
            }
        }
        Err(self
            .search
            .failure(self.libraries, &roots, cause.as_deref()))
    }

    fn library(&'static self) -> Result<&'static Fns, Error> {
        once(
            &self.lib,
            || self.open(),
            |msg| {
                let (name, install) = (self.name, self.install);
                (self.error)(format!("no {name} ({msg}); {install}"))
            },
        )
    }

    fn fail(&self, call: &str, code: c_int) -> Error {
        (self.error)(format!("{}{call} failed ({code})", self.prefix))
    }

    /// Reports `(major, minor)` from the runtime compiler library.
    pub fn version(&'static self) -> Option<(i32, i32)> {
        let fns = self.library().ok()?;
        let version = fns.version?;
        let (mut major, mut minor) = (0, 0);
        let code = unsafe { version(&mut major, &mut minor) };
        (code == SUCCESS).then_some((major, minor))
    }

    /// Stable compiler version tag for cache keys.
    pub fn version_tag(&'static self) -> String {
        match self.version() {
            Some((major, minor)) => format!("{major}.{minor}"),
            None => "unknown".into(),
        }
    }

    /// Whether this runtime compiler can emit native CUBIN images directly.
    #[cfg(feature = "cuda")]
    pub fn has_cubin(&'static self) -> bool {
        self.library()
            .ok()
            .is_some_and(|lib| lib.cubin_size.is_some() && lib.cubin.is_some())
    }

    /// Compiles `source` named `name` with `options` to code.
    pub fn compile(
        &'static self,
        name: &str,
        source: &str,
        options: &[&str],
    ) -> Result<Vec<u8>, Error> {
        let lib = self.library()?;
        self.compile_with(
            lib,
            name,
            source,
            options,
            self.code,
            lib.code_size,
            lib.code,
        )
    }

    /// Compiles `source` named `name` with `options` directly to a CUBIN.
    #[cfg(feature = "cuda")]
    pub fn compile_cubin(
        &'static self,
        name: &str,
        source: &str,
        options: &[&str],
    ) -> Result<Vec<u8>, Error> {
        let lib = self.library()?;
        let (Some(size), Some(read)) = (lib.cubin_size, lib.cubin) else {
            return Err((self.error)(format!(
                "{} does not support CUBIN output",
                self.name
            )));
        };
        self.compile_with(lib, name, source, options, "CUBIN", size, read)
    }

    #[allow(clippy::too_many_arguments)]
    fn compile_with(
        &self,
        lib: &Fns,
        name: &str,
        source: &str,
        options: &[&str],
        kind: &str,
        get_size: Size,
        get_code: Read,
    ) -> Result<Vec<u8>, Error> {
        let c_src = CString::new(source)
            .map_err(|e| (self.error)(format!("kernel source has a NUL: {e}")))?;
        let unit = if name.is_empty() { "kernel.cu" } else { name };
        let c_name =
            CString::new(unit).map_err(|e| (self.error)(format!("kernel name has a NUL: {e}")))?;
        let mut program: Program = std::ptr::null_mut();
        let code = unsafe {
            (lib.create)(
                &mut program,
                c_src.as_ptr(),
                c_name.as_ptr(),
                0,
                std::ptr::null(),
                std::ptr::null(),
            )
        };
        if code != SUCCESS {
            return Err(self.fail("CreateProgram", code));
        }
        let result = self.build(lib, program, options, kind, get_size, get_code);
        unsafe {
            (lib.destroy)(&mut program);
        }
        result
    }

    fn build(
        &self,
        lib: &Fns,
        program: Program,
        options: &[&str],
        kind: &str,
        get_size: Size,
        get_code: Read,
    ) -> Result<Vec<u8>, Error> {
        let mut c_opts = Vec::with_capacity(options.len());
        for opt in options {
            let c_opt = CString::new(*opt)
                .map_err(|e| (self.error)(format!("compiler option has a NUL: {e}")))?;
            c_opts.push(c_opt);
        }
        let opts: Vec<*const c_char> = c_opts.iter().map(|o| o.as_ptr()).collect();
        let code = {
            let _one = self
                .serial
                .map(|m| m.lock().unwrap_or_else(|e| e.into_inner()));
            unsafe { (lib.compile)(program, opts.len() as c_int, opts.as_ptr()) }
        };
        if code != SUCCESS {
            let log = program_log(lib, program);
            let prefix = self.prefix;
            return Err((self.error)(format!(
                "{prefix}CompileProgram failed ({code}): {log}"
            )));
        }
        let mut size = 0usize;
        let code = unsafe { get_size(program, &mut size) };
        if code != SUCCESS {
            return Err(self.fail(&format!("Get{kind}Size"), code));
        }
        let mut image = vec![0u8; size];
        let code = unsafe { get_code(program, image.as_mut_ptr().cast()) };
        if code != SUCCESS {
            return Err(self.fail(&format!("Get{kind}"), code));
        }
        Ok(image)
    }
}

fn program_log(lib: &Fns, program: Program) -> String {
    let mut size = 0usize;
    if unsafe { (lib.log_size)(program, &mut size) } != SUCCESS || size == 0 {
        return "(no log)".to_string();
    }
    let mut buf = vec![0u8; size];
    if unsafe { (lib.log)(program, buf.as_mut_ptr().cast()) } != SUCCESS {
        return "(no log)".to_string();
    }
    String::from_utf8_lossy(&buf).trim().to_string()
}
