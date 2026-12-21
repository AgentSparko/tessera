//! Text to tokens: Hugging Face vocabularies and spaCy's rules.

pub mod hf;
tessera_automod::dir!("src", private, skip = ["hf", "spacy"]);
pub mod spacy;

pub type Error = Box<dyn std::error::Error + Send + Sync>;
