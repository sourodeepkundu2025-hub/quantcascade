//! Standard Information Retrieval and distillation correlation metrics:
//! `nDCG@k`, `MRR@k`, `Recall@k`, `Pearson r`, and tie-aware `Spearman rho`.

use std::collections::HashMap;

/// Exact standard BEIR/TREC graded `nDCG@k`: `DCG@k / IDCG@k` with gain `2^rel - 1`.
pub fn ndcg_at_k(ranked_doc_ids: &[String], qrels: &HashMap<String, f32>, k: usize) -> f64 {
    if k == 0 || qrels.is_empty() {
        return 0.0;
    }
    let mut ideal_rels: Vec<f64> = qrels
        .values()
        .copied()
        .filter(|&r| r > 0.0)
        .map(f64::from)
        .collect();
    if ideal_rels.is_empty() {
        return 0.0;
    }
    ideal_rels.sort_by(|a, b| b.total_cmp(a));

    let idcg: f64 = ideal_rels
        .iter()
        .take(k)
        .enumerate()
        .map(|(idx, &rel)| (2.0f64.powf(rel) - 1.0) / ((idx + 2) as f64).log2())
        .sum();
    if idcg <= 0.0 {
        return 0.0;
    }

    let dcg: f64 = ranked_doc_ids
        .iter()
        .take(k)
        .enumerate()
        .map(|(idx, doc_id)| {
            let rel = f64::from(qrels.get(doc_id).copied().unwrap_or(0.0).max(0.0));
            if rel > 0.0 {
                (2.0f64.powf(rel) - 1.0) / ((idx + 2) as f64).log2()
            } else {
                0.0
            }
        })
        .sum();

    (dcg / idcg).clamp(0.0, 1.0)
}

/// Reciprocal rank of the first relevant document (`rel > 0`) within top-`k`.
pub fn mrr_at_k(ranked_doc_ids: &[String], qrels: &HashMap<String, f32>, k: usize) -> f64 {
    for (idx, doc_id) in ranked_doc_ids.iter().take(k).enumerate() {
        if qrels.get(doc_id).copied().unwrap_or(0.0) > 0.0 {
            return 1.0 / ((idx + 1) as f64);
        }
    }
    0.0
}

/// Fraction of all relevant documents retrieved within top-`k`.
pub fn recall_at_k(ranked_doc_ids: &[String], qrels: &HashMap<String, f32>, k: usize) -> f64 {
    let total_rel = qrels.values().filter(|&&r| r > 0.0).count();
    if total_rel == 0 {
        return 0.0;
    }
    let hits = ranked_doc_ids
        .iter()
        .take(k)
        .filter(|doc_id| qrels.get(*doc_id).copied().unwrap_or(0.0) > 0.0)
        .count();
    (hits as f64) / (total_rel as f64)
}

/// Exact Pearson linear correlation coefficient between `x` and `y`.
pub fn pearson_corr(x: &[f64], y: &[f64]) -> f64 {
    let n = x.len().min(y.len());
    if n < 2 {
        return 0.0;
    }
    let mean_x = x[..n].iter().sum::<f64>() / (n as f64);
    let mean_y = y[..n].iter().sum::<f64>() / (n as f64);
    let mut num = 0.0f64;
    let mut vx = 0.0f64;
    let mut vy = 0.0f64;
    for i in 0..n {
        let dx = x[i] - mean_x;
        let dy = y[i] - mean_y;
        num += dx * dy;
        vx += dx * dx;
        vy += dy * dy;
    }
    let denom = (vx * vy).sqrt();
    if denom <= 1e-15 {
        0.0
    } else {
        (num / denom).clamp(-1.0, 1.0)
    }
}

/// Tie-aware Spearman rank correlation coefficient between `x` and `y`.
pub fn spearman_corr(x: &[f64], y: &[f64]) -> f64 {
    let n = x.len().min(y.len());
    if n < 2 {
        return 0.0;
    }
    let rx = average_ranks(&x[..n]);
    let ry = average_ranks(&y[..n]);
    pearson_corr(&rx, &ry)
}

fn average_ranks(vals: &[f64]) -> Vec<f64> {
    let n = vals.len();
    let mut order: Vec<usize> = (0..n).collect();
    order.sort_by(|&a, &b| vals[a].total_cmp(&vals[b]).then_with(|| a.cmp(&b)));
    let mut ranks = vec![0.0f64; n];
    let mut i = 0usize;
    while i < n {
        let mut j = i + 1;
        while j < n && (vals[order[j]] - vals[order[i]]).abs() <= 1e-12 {
            j += 1;
        }
        let avg_rank = 0.5 * ((i + 1 + j) as f64);
        for &idx in &order[i..j] {
            ranks[idx] = avg_rank;
        }
        i = j;
    }
    ranks
}
