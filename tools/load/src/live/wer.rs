use serde::Serialize;

#[derive(Debug, Clone, Serialize)]
pub struct Wer {
    pub rate: f64,
    pub errors: usize,
    pub reference_words: usize,
}

/// Lower-case words. Apostrophes stay, other punctuation splits.
pub fn words(text: &str) -> Vec<String> {
    let lower = text.to_lowercase();
    let mut out = Vec::new();
    for w in lower.split(|c: char| !(c.is_alphanumeric() || c == '\'')) {
        let w = w.trim_matches('\'');
        if !w.is_empty() {
            out.push(w.to_string());
        }
    }
    out
}

/// Word error rate: substitutions, deletions and insertions per reference word.
pub fn wer(reference: &[String], hypothesis: &[String]) -> Wer {
    let mut row: Vec<usize> = (0..=hypothesis.len()).collect();
    for (i, r) in reference.iter().enumerate() {
        let mut diag = row[0];
        row[0] = i + 1;
        for (j, h) in hypothesis.iter().enumerate() {
            let cost = diag + usize::from(r != h);
            diag = row[j + 1];
            row[j + 1] = cost.min(row[j] + 1).min(diag + 1);
        }
    }
    let errors = row[hypothesis.len()];
    Wer {
        rate: errors as f64 / reference.len() as f64,
        errors,
        reference_words: reference.len(),
    }
}
