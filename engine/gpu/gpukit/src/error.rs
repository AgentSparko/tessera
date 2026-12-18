/// Errors from device setup, shader compilation, and dispatch.
#[derive(Debug, thiserror::Error)]
pub enum Error {
    /// Device, queue, buffer, or encoder creation failed.
    #[error("gpu error: {0}")]
    Gpu(&'static str),
    /// Shader or pipeline compilation failure, with the compiler message.
    #[cfg(target_os = "macos")]
    #[error("shader compile failed: {0}")]
    Compile(String),
    /// CUDA driver, module, or launch failure, with the driver message.
    #[error("cuda: {0}")]
    Cuda(String),
    /// HIP runtime, module, or launch failure, with the runtime message.
    #[cfg(feature = "rocm")]
    #[error("rocm: {0}")]
    Rocm(String),
    /// A Level Zero or ocloc error.
    #[cfg(feature = "intel")]
    #[error("intel: {0}")]
    Intel(String),
    /// A Metal device, buffer or dispatch failure.
    #[cfg(target_os = "macos")]
    #[error("metal: {0}")]
    Metal(String),
}

/// True when `msg` matches a known allocator OOM message.
pub fn is_oom_message(msg: &str) -> bool {
    msg.contains("OUT_OF_MEMORY")
        || msg.contains("OutOfMemory")
        || msg.contains("out of memory")
        || msg.contains("buffer allocation")
        // Level Zero names and gpukit Display hex codes.
        || msg.contains("OUT_OF_DEVICE_MEMORY")
        || msg.contains("OUT_OF_HOST_MEMORY")
        || msg.contains("0x70000002")
        || msg.contains("0x70000003")
}

impl Error {
    /// True when this error is a device allocation OOM.
    pub fn is_oom(&self) -> bool {
        match self {
            Self::Gpu(msg) => is_oom_message(msg),
            _ => is_oom_message(&self.to_string()),
        }
    }
}
