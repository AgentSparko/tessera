//! Image generation: FLUX, Qwen-Image and sprite painters.

pub mod features;
pub mod flow;
pub mod klein;
pub mod paint;
pub mod pictures;
pub mod qwen_image;
mod stages;

#[cfg(test)]
mod features_test;
#[cfg(test)]
mod flow_test;
#[cfg(test)]
mod klein_test;
#[cfg(test)]
mod pictures_test;
