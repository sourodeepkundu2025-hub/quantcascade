//! Deterministic Unicode-safe tokenizer, Porter-lite stemmer, IDF statistics,
//! and local subword+lexical+context token encoder (`model_backend: "deterministic_local"`).

use std::collections::{HashMap, HashSet};

use serde::{Deserialize, Serialize};

use crate::types::{QueryTokens, TokenMatrix};

/// Deterministic SplitMix64 PRNG for repeatable hashing and feature projections.
#[inline]
pub fn splitmix64(mut x: u64) -> u64 {
    x = x.wrapping_add(0x9e37_79b9_7f4a_7c15);
    let mut z = x;
    z = (z ^ (z >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
    z = (z ^ (z >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
    z ^ (z >> 31)
}

/// Deterministic FNV-1a 64-bit string hash (independent of `RandomState`).
#[inline]
pub fn fnv1a_64(bytes: &[u8]) -> u64 {
    let mut h: u64 = 0xcbf2_9ce4_8422_2325;
    for &b in bytes {
        h ^= u64::from(b);
        h = h.wrapping_mul(0x0000_0100_0000_01b3);
    }
    h
}

/// Lightweight deterministic stopword set (English search stopwords).
pub fn is_stopword(tok: &str) -> bool {
    matches!(
        tok,
        "a" | "an"
            | "the"
            | "and"
            | "or"
            | "of"
            | "to"
            | "in"
            | "on"
            | "at"
            | "for"
            | "by"
            | "with"
            | "from"
            | "as"
            | "is"
            | "are"
            | "was"
            | "were"
            | "be"
            | "been"
            | "being"
            | "that"
            | "this"
            | "these"
            | "those"
            | "it"
            | "its"
            | "into"
            | "than"
            | "then"
            | "so"
            | "if"
            | "such"
            | "their"
            | "there"
            | "which"
            | "who"
            | "whom"
            | "what"
            | "when"
            | "where"
            | "how"
            | "can"
            | "may"
            | "will"
            | "would"
            | "could"
            | "should"
            | "has"
            | "have"
            | "had"
            | "do"
            | "does"
            | "did"
            | "but"
            | "about"
            | "also"
    )
}

/// Deterministic Porter-lite suffix stemmer keeping scientific/numeric tokens intact.
pub fn stem_token(tok: &str) -> String {
    if tok.len() <= 3 || tok.chars().any(|c| c.is_ascii_digit()) {
        return tok.to_string();
    }
    let bytes = tok.as_bytes();
    if tok.ends_with("ational") && tok.len() > 9 {
        return format!("{}ate", &tok[..tok.len() - 5]);
    }
    if tok.ends_with("ization") && tok.len() > 9 {
        return format!("{}ize", &tok[..tok.len() - 5]);
    }
    if tok.ends_with("iveness") && tok.len() > 9 {
        return tok[..tok.len() - 4].to_string();
    }
    if tok.ends_with("fulness") && tok.len() > 9 {
        return tok[..tok.len() - 4].to_string();
    }
    if tok.ends_with("ments") && tok.len() > 7 {
        return tok[..tok.len() - 5].to_string();
    }
    if tok.ends_with("ment") && tok.len() > 6 {
        return tok[..tok.len() - 4].to_string();
    }
    if tok.ends_with("tion") && tok.len() > 6 {
        return tok[..tok.len() - 3].to_string();
    }
    if tok.ends_with("ing") && tok.len() > 5 {
        return tok[..tok.len() - 3].to_string();
    }
    if tok.ends_with("ies") && tok.len() > 4 {
        return format!("{}y", &tok[..tok.len() - 3]);
    }
    if tok.ends_with("ied") && tok.len() > 4 {
        return format!("{}y", &tok[..tok.len() - 3]);
    }
    if tok.ends_with("ed") && tok.len() > 4 {
        return tok[..tok.len() - 2].to_string();
    }
    if tok.ends_with("ly") && tok.len() > 4 {
        return tok[..tok.len() - 2].to_string();
    }
    if tok.ends_with("es") && tok.len() > 4 {
        return tok[..tok.len() - 2].to_string();
    }
    if tok.ends_with('s') && tok.len() > 3 && bytes[bytes.len() - 2] != b's' {
        return tok[..tok.len() - 1].to_string();
    }
    tok.to_string()
}

/// Tokenize text deterministically into lowercase alphanumeric/hyphenated stems.
/// Preserves negation words ("no", "not", "never", "without") since they carry critical semantics.
pub fn tokenize(text: &str) -> Vec<String> {
    let mut out = Vec::new();
    let mut current = String::new();
    for ch in text.chars() {
        if ch.is_alphanumeric() {
            for lc in ch.to_lowercase() {
                current.push(lc);
            }
        } else if ch == '-' && !current.is_empty() {
            // Preserve internal hyphenated scientific IDs like "il-6" or "covid-19"
            current.push('-');
        } else if !current.is_empty() {
            let trimmed = current.trim_matches('-');
            if !trimmed.is_empty() && !is_stopword(trimmed) {
                out.push(stem_token(trimmed));
            }
            current.clear();
        }
    }
    if !current.is_empty() {
        let trimmed = current.trim_matches('-');
        if !trimmed.is_empty() && !is_stopword(trimmed) {
            out.push(stem_token(trimmed));
        }
    }
    out
}

/// Corpus inverse document frequency (IDF) vocabulary built deterministically.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct CorpusIdf {
    pub num_docs: usize,
    pub df: HashMap<String, usize>,
}

impl CorpusIdf {
    pub fn build<'a>(docs: impl IntoIterator<Item = &'a str>) -> Self {
        let mut num_docs = 0usize;
        let mut df: HashMap<String, usize> = HashMap::new();
        for text in docs {
            num_docs += 1;
            let uniq: HashSet<String> = tokenize(text).into_iter().collect();
            for term in uniq {
                *df.entry(term).or_insert(0) += 1;
            }
        }
        Self { num_docs, df }
    }

    /// Standard BM25+ non-negative IDF: `ln(1 + (N - df + 0.5) / (df + 0.5))`.
    #[inline]
    pub fn idf(&self, term: &str) -> f32 {
        let n = self.num_docs.max(1) as f64;
        let d = self.df.get(term).copied().unwrap_or(0) as f64;
        let val = ((n - d + 0.5) / (d + 0.5) + 1.0).ln();
        val.max(0.1) as f32
    }
}

/// Deterministic local token encoder converting text into ColBERT-compatible
/// token matrices (`L x D`, L2-normalized rows).
///
/// Combines exact lexical token projection (0.55), character 3-gram & 4-gram
/// subword projections (0.35), and local +/-1 token window smoothing (0.10)
/// so both exact hits, biomedical/morphological variants, and phrase context
/// are captured cleanly without external model weights.
#[derive(Debug, Clone)]
pub struct LocalTokenEncoder {
    pub dim: usize,
    pub seed: u64,
}

impl LocalTokenEncoder {
    pub fn new(dim: usize, seed: u64) -> Self {
        Self { dim, seed }
    }

    /// Project an arbitrary byte key into a deterministic dense unit vector.
    fn add_hashed_projection(&self, key: &[u8], weight: f32, dst: &mut [f32]) {
        let base = fnv1a_64(key) ^ self.seed;
        // Fill dense Gaussian-like Rademacher/trinary projection using SplitMix64.
        // Using 16 bits per 8 dims keeps cost tiny and distribution isotropic.
        let mut state = base;
        let scale = weight / (self.dim as f32).sqrt();
        for chunk in dst.chunks_mut(8) {
            state = splitmix64(state);
            let mut bits = state;
            for slot in chunk.iter_mut() {
                // 8-bit signed centered value in [-127, 127] / 73.9 for ~unit variance
                let byte = (bits & 0xFF) as u8;
                let centered = (byte as f32 - 127.5) * (1.0 / 73.9);
                *slot += centered * scale;
                bits >>= 8;
            }
        }
    }

    /// Encode a single token (lexical + char 3-gram & 4-gram subwords) into `dst`.
    fn encode_single_token(&self, token: &str, dst: &mut [f32]) {
        dst.fill(0.0);
        // 1. Exact lexical token projection
        let mut lex_key = Vec::with_capacity(token.len() + 2);
        lex_key.extend_from_slice(b"W:");
        lex_key.extend_from_slice(token.as_bytes());
        self.add_hashed_projection(&lex_key, 0.58, dst);

        // 2. Character 3-grams and 4-grams (with boundary markers)
        let padded = format!("<{token}>");
        let bytes = padded.as_bytes();
        let mut n_sub = 0usize;
        for n in [3usize, 4usize] {
            if bytes.len() >= n {
                n_sub += bytes.len() - n + 1;
            }
        }
        if n_sub > 0 {
            let sub_w = 0.42 / (n_sub as f32).sqrt();
            for n in [3usize, 4usize] {
                if bytes.len() >= n {
                    for win in bytes.windows(n) {
                        let mut key = Vec::with_capacity(n + 2);
                        key.extend_from_slice(b"C:");
                        key.extend_from_slice(win);
                        self.add_hashed_projection(&key, sub_w, dst);
                    }
                }
            }
        }
        l2_normalize(dst);
    }

    /// Encode text into a `TokenMatrix` (up to `max_tokens` tokens) with local window context.
    /// Select up to `max_tokens` tokens using salience-aware pruning:
    /// preserves leading tokens (`max_tokens / 2`) plus the highest-IDF remaining tail tokens
    /// restored to their original positional order. Shared identically by [`Self::encode_text`]
    /// and [`Self::encode_query`] so per-token embeddings and IDF weights are strictly 1-to-1 aligned.
    pub fn select_salience_tokens(
        text: &str,
        max_tokens: usize,
        idf: Option<&CorpusIdf>,
    ) -> Vec<String> {
        let mut toks = tokenize(text);
        if toks.is_empty() {
            toks.push("_empty_".to_string());
        }
        if toks.len() > max_tokens {
            if let Some(idf_tbl) = idf {
                let keep_prefix = (max_tokens / 2).min(toks.len());
                let rem_budget = max_tokens - keep_prefix;
                let mut tail_scored: Vec<(usize, f32)> = toks[keep_prefix..]
                    .iter()
                    .enumerate()
                    .map(|(i, t)| (keep_prefix + i, idf_tbl.idf(t)))
                    .collect();
                tail_scored.sort_by(|a, b| b.1.total_cmp(&a.1).then_with(|| a.0.cmp(&b.0)));
                let mut chosen: Vec<usize> = (0..keep_prefix)
                    .chain(tail_scored.into_iter().take(rem_budget).map(|(idx, _)| idx))
                    .collect();
                chosen.sort_unstable();
                toks = chosen.into_iter().map(|i| toks[i].clone()).collect();
            } else {
                toks.truncate(max_tokens);
            }
        }
        toks
    }

    fn encode_selected_tokens(&self, toks: &[String]) -> TokenMatrix {
        let n = toks.len();
        let mut raw = vec![0.0f32; n * self.dim];
        for (i, tok) in toks.iter().enumerate() {
            let start = i * self.dim;
            self.encode_single_token(tok, &mut raw[start..start + self.dim]);
        }

        // Local +/-1 contextual window smoothing (captures phrase order & modifier bindings!)
        let mut contextual = vec![0.0f32; n * self.dim];
        for i in 0..n {
            let dst = &mut contextual[i * self.dim..(i + 1) * self.dim];
            let cur = &raw[i * self.dim..(i + 1) * self.dim];
            for d in 0..self.dim {
                dst[d] = 0.86 * cur[d];
            }
            if i > 0 {
                let prev = &raw[(i - 1) * self.dim..i * self.dim];
                for d in 0..self.dim {
                    dst[d] += 0.07 * prev[d];
                }
            }
            if i + 1 < n {
                let next = &raw[(i + 1) * self.dim..(i + 2) * self.dim];
                for d in 0..self.dim {
                    dst[d] += 0.07 * next[d];
                }
            }
            l2_normalize(dst);
        }

        TokenMatrix::new(n, self.dim, contextual)
    }

    pub fn encode_text(
        &self,
        text: &str,
        max_tokens: usize,
        idf: Option<&CorpusIdf>,
    ) -> TokenMatrix {
        let toks = Self::select_salience_tokens(text, max_tokens, idf);
        self.encode_selected_tokens(&toks)
    }

    /// Encode a query along with normalized per-token IDF weights (`sum == 1.0`),
    /// strictly aligned 1-to-1 with [`Self::select_salience_tokens`].
    pub fn encode_query(
        &self,
        query_id: impl Into<String>,
        text: &str,
        max_tokens: usize,
        idf: Option<&CorpusIdf>,
    ) -> QueryTokens {
        let toks = Self::select_salience_tokens(text, max_tokens, idf);
        let tokens = self.encode_selected_tokens(&toks);
        let mut weights: Vec<f32> = toks
            .iter()
            .map(|t| idf.map_or(1.0, |tbl| tbl.idf(t)))
            .collect();
        let sum: f32 = weights.iter().sum();
        if sum > 0.0 {
            for w in &mut weights {
                *w /= sum;
            }
        } else {
            let inv = 1.0 / (weights.len().max(1) as f32);
            weights.fill(inv);
        }
        QueryTokens {
            query_id: query_id.into(),
            tokens,
            idf_weights: weights,
        }
    }
}

#[inline]
pub fn l2_normalize(v: &mut [f32]) {
    let norm_sq: f32 = v.iter().map(|&x| x * x).sum();
    if norm_sq > 1e-12 {
        let inv = norm_sq.sqrt().recip();
        for x in v.iter_mut() {
            *x *= inv;
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn encode_query_aligns_idf_weights_with_salience_pruned_tail_tokens() {
        // Corpus where common0..common11 appear in all 200 docs (low IDF) and rare0..rare2 appear in 1 doc (high IDF)
        let mut docs = Vec::new();
        for i in 0..200 {
            let mut s = String::from(
                "common0 common1 common2 common3 common4 common5 common6 common7 common8 common9 common10 common11",
            );
            if i == 0 {
                s.push_str(" rarealpha rarebeta raregamma");
            }
            docs.push(s);
        }
        let idf = CorpusIdf::build(docs.iter().map(String::as_str));
        let enc = LocalTokenEncoder::new(32, 42);

        // 15 non-stopword tokens (> max_tokens=12): prefix [0..6] + highest-IDF tail must keep rarealpha/beta/gamma at slots [9..12]
        let qtext = "common0 common1 common2 common3 common4 common5 common6 common7 common8 common9 common10 common11 rarealpha rarebeta raregamma";
        let selected = LocalTokenEncoder::select_salience_tokens(qtext, 12, Some(&idf));
        assert_eq!(selected.len(), 12);
        assert_eq!(&selected[9..12], &["rarealpha", "rarebeta", "raregamma"]);

        let q = enc.encode_query("q_long", qtext, 12, Some(&idf));
        assert_eq!(q.tokens.num_tokens, 12);
        assert_eq!(q.idf_weights.len(), 12);
        // The 3 retained rare tail tokens at slots 9..12 must have strictly higher IDF weights than common tokens 0..9!
        for i in 9..12 {
            for j in 0..9 {
                assert!(
                    q.idf_weights[i] > q.idf_weights[j] * 3.0,
                    "expected rare tail slot {i} ({}) >> common slot {j} ({})",
                    q.idf_weights[i],
                    q.idf_weights[j]
                );
            }
        }
    }
}
