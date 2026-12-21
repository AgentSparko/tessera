//! Runs kernel bodies on the host, each group in lockstep.

tessera_automod::dir!(
    "src",
    skip = [
        "neon",
        "norm_rope_neon",
        "norm_rope_x86",
        "simd",
        "trellis_neon",
        "trellis_x86"
    ]
);
mod intrinsic {
    include!("../../codegen/src/intrinsic.rs");
}
#[cfg(target_arch = "aarch64")]
mod neon;
#[cfg(target_arch = "aarch64")]
mod norm_rope_neon;
#[cfg(target_arch = "x86_64")]
mod norm_rope_x86;
mod simd;
#[cfg(target_arch = "aarch64")]
mod trellis_neon;
#[cfg(target_arch = "x86_64")]
mod trellis_x86;
