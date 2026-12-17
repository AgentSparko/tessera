//! Runs kernel bodies on the host, each group in lockstep.

pub mod attend;
pub mod attend_tiled;
#[cfg(test)]
mod attend_tiled_test;
pub mod conv;
pub mod elemwise;
#[cfg(test)]
mod elemwise_test;
pub mod exec;
pub mod gated_act;
#[cfg(test)]
mod gated_act_test;
pub mod hadamard;
mod intrinsic {
    include!("../../codegen/src/intrinsic.rs");
}
pub mod lockstep;
#[cfg(target_arch = "aarch64")]
mod neon;
pub mod norm_rope;
#[cfg(target_arch = "aarch64")]
mod norm_rope_neon;
#[cfg(target_arch = "x86_64")]
mod norm_rope_x86;
pub mod ops;
mod simd;
pub mod trellis_a8;
#[cfg(target_arch = "aarch64")]
mod trellis_neon;
#[cfg(target_arch = "x86_64")]
mod trellis_x86;

#[cfg(test)]
mod exec_test;
#[cfg(test)]
mod lockstep_test;
#[cfg(test)]
mod norm_rope_test;
#[cfg(test)]
mod simd_test;
