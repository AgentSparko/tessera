//! Text to tokens: Hugging Face vocabularies and spaCy's rules.

pub mod hf;
#[cfg(test)]
mod hf_test;
mod prefix_cache;
#[cfg(test)]
mod prefix_cache_test;
pub mod spacy;
mod tekken;
#[cfg(test)]
mod tekken_test;
mod tiktoken;
#[cfg(test)]
mod tiktoken_test;

pub type Error = Box<dyn std::error::Error + Send + Sync>;
