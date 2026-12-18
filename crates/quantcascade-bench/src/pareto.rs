//! 3D Strict Pareto Frontier extraction (`nDCG@10 ↑`, `p95_ms ↓`, `memory_MiB ↓`),
//! exact 3D normalized Hypervolume via Z-sweep Klee's Measure, and SVG + ASCII chart generation.

use std::fmt::Write as _;

use serde::{Deserialize, Serialize};

use crate::stats::BootstrapResult;

/// One evaluated reranker configuration on the 3D quality-latency-memory landscape.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ParetoPoint {
    pub id: String,
    pub label: String,
    pub loss: String,
    pub precision: String,
    pub cascade_profile: String,
    pub ndcg_at_10: f64,
    pub mrr_at_10: f64,
    pub recall_at_10: f64,
    pub p50_ms: f64,
    pub p50_iqr_ms: f64,
    pub p95_ms: f64,
    pub p95_iqr_ms: f64,
    pub p99_ms: f64,
    pub p99_iqr_ms: f64,
    pub qps: f64,
    /// Active resident model + quantized token bank footprint in MiB.
    pub memory_mib: f64,
    pub model_memory_mib: f64,
    pub bank_memory_mib: f64,
    pub avg_stage2_docs: f64,
    pub query_early_exit_rate: f64,
    pub is_pareto_optimal: bool,
    /// Optional percentage of Reference/Neural Teacher nDCG@10 recovered (`100 * ndcg / teacher_ndcg`).
    #[serde(default)]
    pub teacher_recovery_pct: Option<f64>,
    pub checkpoint_logical_hash: String,
    pub bootstrap_vs_b0: Option<BootstrapResult>,
    /// Paired bootstrap against the exact same-loss FP32 exhaustive parent (`B = 10,000`).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub bootstrap_vs_fp32: Option<BootstrapResult>,
}

/// Output of the hardware-aware Pareto cascade auto-selector (`H3-v2`).
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct CascadeSelectionResult {
    pub selected_id: String,
    pub selected_precision: String,
    pub selected_profile: String,
    pub meets_constraints: bool,
    pub qualified_count: usize,
    pub retention_ratio: f64,
    pub p95_speedup_x: f64,
    pub p99_ratio: f64,
    pub reason: String,
}

/// Hardware-aware Pareto cascade auto-selector (`H3-v2`).
///
/// Inspects measured latency (`p95_ms`, `p99_ms`), memory (`memory_mib`), and quality
/// retention (`ndcg_at_10 / full_s2.ndcg_at_10`) across all cascaded configurations matching
/// `full_s2.loss` (excluding `exhaustive_s2`), and selects the **lowest measured `p95_ms`**
/// configuration that satisfies both `retention >= min_retention` and `p99_ratio <= max_p99_ratio`
/// (breaking ties by lowest `memory_mib`, then highest `ndcg_at_10`).
///
/// On CPUs lacking native INT4 VNNI (e.g. Zen 2), this automatically picks fast quantized
/// INT8+SmoothQuant cascades; on hardware where INT4 kernels beat INT8 in latency, it
/// automatically switches to INT4 without hardcoding precision.
pub fn select_hardware_aware_cascade(
    points: &[ParetoPoint],
    full_s2: &ParetoPoint,
    min_retention: f64,
    max_p99_ratio: f64,
) -> Option<CascadeSelectionResult> {
    let cascaded: Vec<&ParetoPoint> = points
        .iter()
        .filter(|p| p.loss == full_s2.loss && p.cascade_profile != "exhaustive_s2")
        .collect();
    if cascaded.is_empty() {
        return None;
    }

    let full_ndcg = full_s2.ndcg_at_10.max(1e-9);
    let full_p95 = full_s2.p95_ms.max(1e-9);
    let full_p99 = full_s2.p99_ms.max(1e-9);

    let qualified: Vec<&ParetoPoint> = cascaded
        .iter()
        .copied()
        .filter(|p| {
            let ret = p.ndcg_at_10 / full_ndcg;
            let p99_r = p.p99_ms / full_p99;
            ret >= min_retention && p99_r <= max_p99_ratio
        })
        .collect();

    if !qualified.is_empty() {
        let min_p95 = qualified
            .iter()
            .map(|p| p.p95_ms)
            .fold(f64::INFINITY, f64::min);
        // Memory-aware 5% latency tie-band: among qualifying configs statistically tied with
        // the fastest measured validation p95 (within 5% or 0.01ms), prefer lowest resident RAM!
        let tie_cap = min_p95 * 1.05 + 0.01;
        let mut near_fastest: Vec<&ParetoPoint> = qualified
            .iter()
            .copied()
            .filter(|p| p.p95_ms <= tie_cap)
            .collect();
        near_fastest.sort_by(|a, b| {
            a.memory_mib
                .total_cmp(&b.memory_mib)
                .then_with(|| a.p95_ms.total_cmp(&b.p95_ms))
                .then_with(|| b.ndcg_at_10.total_cmp(&a.ndcg_at_10))
                .then_with(|| a.id.cmp(&b.id))
        });
        let best = near_fastest[0];
        let ret = best.ndcg_at_10 / full_ndcg;
        let speedup = full_p95 / best.p95_ms.max(1e-9);
        let p99_r = best.p99_ms / full_p99;
        return Some(CascadeSelectionResult {
            selected_id: best.id.clone(),
            selected_precision: best.precision.clone(),
            selected_profile: best.cascade_profile.clone(),
            meets_constraints: true,
            qualified_count: qualified.len(),
            retention_ratio: ret,
            p95_speedup_x: speedup,
            p99_ratio: p99_r,
            reason: format!(
                "lowest RAM ({:.2}MiB) within 5% p95 tie-band of min {:.2}ms (selected {:.2}ms, {:.2}x speedup) among {} configs meeting ret>={:.1}% & p99<={:.2}x",
                best.memory_mib,
                min_p95,
                best.p95_ms,
                speedup,
                qualified.len(),
                min_retention * 100.0,
                max_p99_ratio
            ),
        });
    }

    // Honest fallback: no cascade met both constraints; pick highest retention (then lowest p95)
    let mut fallback = cascaded;
    fallback.sort_by(|a, b| {
        b.ndcg_at_10
            .total_cmp(&a.ndcg_at_10)
            .then_with(|| a.p95_ms.total_cmp(&b.p95_ms))
            .then_with(|| a.id.cmp(&b.id))
    });
    let best = fallback[0];
    let ret = best.ndcg_at_10 / full_ndcg;
    let speedup = full_p95 / best.p95_ms.max(1e-9);
    let p99_r = best.p99_ms / full_p99;
    Some(CascadeSelectionResult {
        selected_id: best.id.clone(),
        selected_precision: best.precision.clone(),
        selected_profile: best.cascade_profile.clone(),
        meets_constraints: false,
        qualified_count: 0,
        retention_ratio: ret,
        p95_speedup_x: speedup,
        p99_ratio: p99_r,
        reason: format!(
            "no cascade met ret>={:.1}% & p99<={:.2}x; honest fallback to highest-retention cascade ({:.2}% ret, {:.2}x speedup)",
            min_retention * 100.0,
            max_p99_ratio,
            ret * 100.0,
            speedup
        ),
    })
}

/// Shared reference normalization box for apples-to-apples 3D Hypervolume comparisons.
#[derive(Debug, Clone, Copy, Serialize, Deserialize)]
pub struct HypervolumeRefBox {
    /// Minimum quality reference (usually `0.0`).
    pub min_ndcg: f64,
    /// Maximum quality anchor (usually `1.0`).
    pub max_ndcg: f64,
    /// Worst-case latency ceiling (`1.15 * max p95_ms`).
    pub ref_p95_ms: f64,
    /// Worst-case memory ceiling (`1.15 * max memory_mib`).
    pub ref_memory_mib: f64,
}

impl HypervolumeRefBox {
    pub fn from_points(points: &[ParetoPoint]) -> Self {
        Self::from_points_with_slack(points, 1.15)
    }

    /// Construct a shared 3D reference box using multiplier `slack` (`>= 1.0`, e.g., `1.05`, `1.15`, `1.25`).
    pub fn from_points_with_slack(points: &[ParetoPoint], slack: f64) -> Self {
        let s = slack.max(1.0);
        let max_p95 = points
            .iter()
            .map(|p| p.p95_ms)
            .fold(1.0f64, f64::max)
            .max(1e-3);
        let max_mem = points
            .iter()
            .map(|p| p.memory_mib)
            .fold(0.1f64, f64::max)
            .max(1e-3);
        Self {
            min_ndcg: 0.0,
            max_ndcg: 1.0,
            ref_p95_ms: max_p95 * s,
            ref_memory_mib: max_mem * s,
        }
    }

    /// Map a point into the 3D maximization unit cube `[0, 1]^3`.
    #[inline]
    pub fn normalize(&self, p: &ParetoPoint) -> (f64, f64, f64) {
        let x = ((p.ndcg_at_10 - self.min_ndcg) / (self.max_ndcg - self.min_ndcg).max(1e-9))
            .clamp(0.0, 1.0);
        let y = ((self.ref_p95_ms - p.p95_ms) / self.ref_p95_ms.max(1e-9)).clamp(0.0, 1.0);
        let z =
            ((self.ref_memory_mib - p.memory_mib) / self.ref_memory_mib.max(1e-9)).clamp(0.0, 1.0);
        (x, y, z)
    }
}

/// Return `true` iff `a` strictly Pareto-dominates `b` over `(nDCG@10 ↑, p95_ms ↓, memory_MiB ↓)`.
#[inline]
pub fn dominates(a: &ParetoPoint, b: &ParetoPoint) -> bool {
    let eps = 1e-12;
    let ge_q = a.ndcg_at_10 + eps >= b.ndcg_at_10;
    let le_t = a.p95_ms <= b.p95_ms + eps;
    let le_m = a.memory_mib <= b.memory_mib + eps;
    let strictly_better = (a.ndcg_at_10 > b.ndcg_at_10 + eps)
        || (a.p95_ms + eps < b.p95_ms)
        || (a.memory_mib + eps < b.memory_mib);
    ge_q && le_t && le_m && strictly_better
}

/// Mark `is_pareto_optimal` on every point in `points` and return indices of the exact 3D frontier.
pub fn extract_pareto_frontier(points: &mut [ParetoPoint]) -> Vec<usize> {
    let n = points.len();
    let mut frontier = Vec::new();
    for i in 0..n {
        let mut dominated = false;
        for j in 0..n {
            if i != j && dominates(&points[j], &points[i]) {
                dominated = true;
                break;
            }
        }
        points[i].is_pareto_optimal = !dominated;
        if !dominated {
            frontier.push(i);
        }
    }
    frontier.sort_by(|&a, &b| {
        points[b]
            .ndcg_at_10
            .total_cmp(&points[a].ndcg_at_10)
            .then_with(|| points[a].p95_ms.total_cmp(&points[b].p95_ms))
    });
    frontier
}

/// Exact 3D normalized Hypervolume in `[0, 1]` via Z-sweep Klee's Measure over `[0, 1]^3`.
///
/// Exact to floating-point machine precision with zero Monte Carlo sampling noise.
pub fn compute_hypervolume_3d(points: &[ParetoPoint], ref_box: &HypervolumeRefBox) -> f64 {
    let mut coords: Vec<(f64, f64, f64)> = points
        .iter()
        .map(|p| ref_box.normalize(p))
        .filter(|&(x, y, z)| x > 0.0 && y > 0.0 && z > 0.0)
        .collect();
    if coords.is_empty() {
        return 0.0;
    }

    // Sort by descending z
    coords.sort_by(|a, b| {
        b.2.total_cmp(&a.2)
            .then_with(|| b.0.total_cmp(&a.0))
            .then_with(|| b.1.total_cmp(&a.1))
    });

    // Maintain 2D non-dominated skyline in (x, y) as we sweep z downward
    let mut active_2d: Vec<(f64, f64)> = Vec::new();
    let mut hv = 0.0f64;

    for i in 0..coords.len() {
        let (x, y, z) = coords[i];
        let z_next = if i + 1 < coords.len() {
            coords[i + 1].2
        } else {
            0.0
        };
        insert_2d_skyline(&mut active_2d, (x, y));
        let dz = z - z_next;
        if dz > 0.0 {
            hv += dz * area_2d_skyline(&active_2d);
        }
    }
    hv
}

fn insert_2d_skyline(skyline: &mut Vec<(f64, f64)>, pt: (f64, f64)) {
    // If dominated by an existing 2D skyline point, skip
    for &(sx, sy) in skyline.iter() {
        if sx >= pt.0 && sy >= pt.1 {
            return;
        }
    }
    // Remove any existing points dominated by pt
    skyline.retain(|&(sx, sy)| !(pt.0 >= sx && pt.1 >= sy));
    skyline.push(pt);
    skyline.sort_by(|a, b| a.0.total_cmp(&b.0));
}

fn area_2d_skyline(skyline: &[(f64, f64)]) -> f64 {
    // skyline is sorted ascending by x (and strictly descending by y)
    let mut area = 0.0f64;
    let mut prev_x = 0.0f64;
    for &(x, y) in skyline {
        let dx = x - prev_x;
        if dx > 0.0 {
            area += dx * y;
            prev_x = x;
        }
    }
    area
}

/// Export all sweep points as a clean CSV string.
pub fn to_csv(points: &[ParetoPoint]) -> String {
    let mut out = String::from(
        "id,label,loss,precision,cascade_profile,ndcg_at_10,mrr_at_10,recall_at_10,p50_ms,p50_iqr_ms,p95_ms,p95_iqr_ms,p99_ms,p99_iqr_ms,qps,memory_mib,model_memory_mib,bank_memory_mib,avg_stage2_docs,query_early_exit_rate,is_pareto_optimal,teacher_recovery_pct,checkpoint_logical_hash\n",
    );
    for p in points {
        let rec_str = p
            .teacher_recovery_pct
            .map_or_else(String::new, |v| format!("{v:.2}"));
        let _ = writeln!(
            out,
            "{},{},{},{},{},{:.6},{:.6},{:.6},{:.4},{:.4},{:.4},{:.4},{:.4},{:.4},{:.2},{:.4},{:.4},{:.4},{:.2},{:.4},{},{},{}",
            p.id,
            p.label,
            p.loss,
            p.precision,
            p.cascade_profile,
            p.ndcg_at_10,
            p.mrr_at_10,
            p.recall_at_10,
            p.p50_ms,
            p.p50_iqr_ms,
            p.p95_ms,
            p.p95_iqr_ms,
            p.p99_ms,
            p.p99_iqr_ms,
            p.qps,
            p.memory_mib,
            p.model_memory_mib,
            p.bank_memory_mib,
            p.avg_stage2_docs,
            p.query_early_exit_rate,
            p.is_pareto_optimal,
            rec_str,
            p.checkpoint_logical_hash,
        );
    }
    out
}

/// Render a crisp ASCII quality-vs-latency scatter plot (`*` = 3D Pareto-optimal, `o` = dominated, `B` = B0).
pub fn render_pareto_ascii(points: &[ParetoPoint]) -> String {
    if points.is_empty() {
        return "(no points)".to_string();
    }
    let width = 62usize;
    let height = 16usize;
    let mut grid = vec![vec![' '; width]; height];

    let min_x = points
        .iter()
        .map(|p| p.p95_ms)
        .fold(f64::INFINITY, f64::min);
    let max_x = points
        .iter()
        .map(|p| p.p95_ms)
        .fold(f64::NEG_INFINITY, f64::max)
        .max(min_x + 1e-3);
    let min_y = points
        .iter()
        .map(|p| p.ndcg_at_10)
        .fold(f64::INFINITY, f64::min);
    let max_y = points
        .iter()
        .map(|p| p.ndcg_at_10)
        .fold(f64::NEG_INFINITY, f64::max)
        .max(min_y + 1e-3);

    for p in points {
        let nx = ((p.p95_ms - min_x) / (max_x - min_x)).clamp(0.0, 1.0);
        let ny = ((p.ndcg_at_10 - min_y) / (max_y - min_y)).clamp(0.0, 1.0);
        let col = (nx * ((width - 1) as f64)).round() as usize;
        let row = ((1.0 - ny) * ((height - 1) as f64)).round() as usize;
        let ch = if p.id == "B0_bce_fp32_exhaustive" {
            'B'
        } else if p.is_pareto_optimal {
            '*'
        } else if grid[row][col] == ' ' {
            'o'
        } else {
            grid[row][col]
        };
        grid[row][col] = ch;
    }

    let mut out = String::new();
    let _ = writeln!(
        out,
        "nDCG@10 (Y) vs p95 Latency ms (X)  [* = 3D Pareto-optimal, o = dominated, B = Baseline B0]"
    );
    for (r, row) in grid.iter().enumerate() {
        let y_val = max_y - (r as f64 / ((height - 1) as f64)) * (max_y - min_y);
        let label = if r == 0 || r == height / 2 || r == height - 1 {
            format!("{y_val:>6.3} |")
        } else {
            "       |".to_string()
        };
        let line: String = row.iter().collect();
        let _ = writeln!(out, "{label}{line}");
    }
    let _ = writeln!(out, "       +{}", "-".repeat(width));
    let _ = writeln!(
        out,
        "        {:<20.2}ms{:^22}{:>18.2}ms",
        min_x, "p95 Latency (lower is better)", max_x
    );
    out
}

/// Generate a standalone publication-grade SVG chart visualizing the 3D Pareto frontier
/// (`nDCG@10` on Y, `p95_ms` on X, circle radius = `memory_MiB`, color = precision).
pub fn render_pareto_svg(points: &[ParetoPoint], title: &str, hv_3d: f64) -> String {
    let w = 900.0f64;
    let h = 540.0f64;
    let pad_l = 82.0;
    let pad_r = 215.0;
    let pad_t = 66.0;
    let pad_b = 68.0;
    let plot_w = w - pad_l - pad_r;
    let plot_h = h - pad_t - pad_b;

    let min_x = 0.0f64;
    let max_x = points
        .iter()
        .map(|p| p.p95_ms)
        .fold(1.0f64, f64::max)
        .max(0.5)
        * 1.08;
    let raw_min_y = points.iter().map(|p| p.ndcg_at_10).fold(1.0f64, f64::min);
    let raw_max_y = points.iter().map(|p| p.ndcg_at_10).fold(0.0f64, f64::max);
    let min_y = (raw_min_y - 0.03).max(0.0);
    let max_y = (raw_max_y + 0.03).min(1.0).max(min_y + 0.05);
    let max_mem = points.iter().map(|p| p.memory_mib).fold(0.1f64, f64::max);

    let map_x = |v: f64| pad_l + ((v - min_x) / (max_x - min_x)).clamp(0.0, 1.0) * plot_w;
    let map_y = |v: f64| pad_t + (1.0 - ((v - min_y) / (max_y - min_y)).clamp(0.0, 1.0)) * plot_h;
    let map_r = |m: f64| 5.0 + 11.0 * (m / max_mem).clamp(0.0, 1.0).sqrt();

    let mut svg = String::new();
    let _ = writeln!(
        svg,
        "<svg xmlns=\"http://www.w3.org/2000/svg\" viewBox=\"0 0 {w} {h}\" width=\"{w}\" height=\"{h}\" style=\"background:#ffffff;font-family:-apple-system,Segoe UI,Roboto,sans-serif;\">"
    );
    let _ = writeln!(
        svg,
        "  <rect x=\"0\" y=\"0\" width=\"{w}\" height=\"{h}\" fill=\"#f8fafc\"/>"
    );
    let _ = writeln!(
        svg,
        "  <rect x=\"{pad_l}\" y=\"{pad_t}\" width=\"{plot_w}\" height=\"{plot_h}\" fill=\"#ffffff\" stroke=\"#cbd5e1\" stroke-width=\"1.2\"/>"
    );
    let _ = writeln!(
        svg,
        "  <text x=\"{pad_l}\" y=\"30\" font-size=\"18\" font-weight=\"700\" fill=\"#0f172a\">{}</text>",
        escape_xml(title)
    );
    let _ = writeln!(
        svg,
        "  <text x=\"{pad_l}\" y=\"50\" font-size=\"12\" fill=\"#475569\">3D Pareto Frontier (nDCG@10 ↑, p95 Latency ↓, Resident Memory MiB ↓) · Exact 3D Hypervolume = {hv_3d:.4}</text>"
    );

    // Gridlines & ticks
    for tick in 0..=5 {
        let frac = tick as f64 / 5.0;
        let gx = pad_l + frac * plot_w;
        let x_val = min_x + frac * (max_x - min_x);
        let _ = writeln!(
            svg,
            "  <line x1=\"{gx:.1}\" y1=\"{pad_t}\" x2=\"{gx:.1}\" y2=\"{:.1}\" stroke=\"#e2e8f0\" stroke-dasharray=\"3,3\"/>",
            pad_t + plot_h
        );
        let _ = writeln!(
            svg,
            "  <text x=\"{gx:.1}\" y=\"{:.1}\" font-size=\"11\" fill=\"#475569\" text-anchor=\"middle\">{x_val:.2}</text>",
            pad_t + plot_h + 20.0
        );

        let gy = pad_t + (1.0 - frac) * plot_h;
        let y_val = min_y + frac * (max_y - min_y);
        let _ = writeln!(
            svg,
            "  <line x1=\"{pad_l}\" y1=\"{gy:.1}\" x2=\"{:.1}\" y2=\"{gy:.1}\" stroke=\"#e2e8f0\" stroke-dasharray=\"3,3\"/>",
            pad_l + plot_w
        );
        let _ = writeln!(
            svg,
            "  <text x=\"{:.1}\" y=\"{:.1}\" font-size=\"11\" fill=\"#475569\" text-anchor=\"end\">{y_val:.3}</text>",
            pad_l - 10.0,
            gy + 4.0
        );
    }

    // Axis labels
    let _ = writeln!(
        svg,
        "  <text x=\"{:.1}\" y=\"{:.1}\" font-size=\"13\" font-weight=\"600\" fill=\"#0f172a\" text-anchor=\"middle\">p95 Rerank Latency (ms) — lower is better</text>",
        pad_l + plot_w / 2.0,
        h - 18.0
    );
    let _ = writeln!(
        svg,
        "  <text x=\"24\" y=\"{:.1}\" font-size=\"13\" font-weight=\"600\" fill=\"#0f172a\" text-anchor=\"middle\" transform=\"rotate(-90 24 {:.1})\">nDCG@10 — higher is better</text>",
        pad_t + plot_h / 2.0,
        pad_t + plot_h / 2.0
    );

    // 2D quality-vs-latency upper envelope polyline connecting Pareto-optimal points
    let mut frontier_pts: Vec<&ParetoPoint> =
        points.iter().filter(|p| p.is_pareto_optimal).collect();
    frontier_pts.sort_by(|a, b| a.p95_ms.total_cmp(&b.p95_ms));
    let mut envelope: Vec<&ParetoPoint> = Vec::new();
    let mut best_q = f64::NEG_INFINITY;
    for p in &frontier_pts {
        if p.ndcg_at_10 > best_q {
            envelope.push(p);
            best_q = p.ndcg_at_10;
        }
    }
    if envelope.len() >= 2 {
        let mut poly = String::new();
        for p in &envelope {
            let _ = write!(poly, "{:.1},{:.1} ", map_x(p.p95_ms), map_y(p.ndcg_at_10));
        }
        let _ = writeln!(
            svg,
            "  <polyline points=\"{}\" fill=\"none\" stroke=\"#0f766e\" stroke-width=\"2.2\" stroke-dasharray=\"6,4\" opacity=\"0.85\"/>",
            poly.trim()
        );
    }

    // Plot points (dominated first, Pareto-optimal on top)
    for pass in [false, true] {
        for p in points.iter().filter(|pt| pt.is_pareto_optimal == pass) {
            let cx = map_x(p.p95_ms);
            let cy = map_y(p.ndcg_at_10);
            let r = map_r(p.memory_mib);
            let fill = precision_color(&p.precision);
            let (stroke, sw, opacity) = if p.is_pareto_optimal {
                ("#0f172a", 2.0, 0.92)
            } else {
                ("#64748b", 0.9, 0.42)
            };
            let _ = writeln!(
                svg,
                "  <circle cx=\"{cx:.1}\" cy=\"{cy:.1}\" r=\"{r:.1}\" fill=\"{fill}\" fill-opacity=\"{opacity}\" stroke=\"{stroke}\" stroke-width=\"{sw}\"><title>{}: nDCG@10={:.4}, p95={:.2}ms, mem={:.2}MiB</title></circle>",
                escape_xml(&p.label),
                p.ndcg_at_10,
                p.p95_ms,
                p.memory_mib
            );
            if p.id == "B0_bce_fp32_exhaustive" {
                let _ = writeln!(
                    svg,
                    "  <text x=\"{:.1}\" y=\"{:.1}\" font-size=\"11\" font-weight=\"700\" fill=\"#b91c1c\">B0 (FP32 BCE)</text>",
                    (cx - 86.0).max(pad_l + 6.0),
                    (cy + 18.0).min(pad_t + plot_h - 6.0)
                );
            }
        }
    }

    // Label up to 4 key 2D-envelope Pareto points cleanly
    for (idx, p) in envelope.iter().enumerate() {
        if idx == 0 || idx + 1 == envelope.len() || idx == envelope.len() / 2 {
            let cx = map_x(p.p95_ms);
            let cy = map_y(p.ndcg_at_10);
            let _ = writeln!(
                svg,
                "  <text x=\"{:.1}\" y=\"{:.1}\" font-size=\"10\" font-weight=\"600\" fill=\"#0f172a\">{}</text>",
                (cx + 8.0).min(pad_l + plot_w - 135.0),
                (cy - 9.0).max(pad_t + 14.0),
                escape_xml(&p.label)
            );
        }
    }

    // Legend panel on right
    let lx = pad_l + plot_w + 18.0;
    let _ = writeln!(
        svg,
        "  <rect x=\"{lx:.1}\" y=\"{pad_t}\" width=\"182\" height=\"246\" rx=\"6\" fill=\"#ffffff\" stroke=\"#cbd5e1\"/>"
    );
    let _ = writeln!(
        svg,
        "  <text x=\"{:.1}\" y=\"{:.1}\" font-size=\"12\" font-weight=\"700\" fill=\"#0f172a\">Precision Color</text>",
        lx + 12.0,
        pad_t + 22.0
    );
    let legend_items = [
        ("fp32", "FP32 (1.0x)"),
        ("fp16_sim", "FP16-sim (~2.0x)"),
        ("int8", "INT8 Per-Channel (~3.9x)"),
        ("int8_sq", "INT8 + SmoothQuant"),
        ("int4_g128", "INT4 Group-128 (~7.5x)"),
        ("int4_g64", "INT4 Group-64 (~7.1x)"),
        ("int4_g32", "INT4 Group-32 (~6.4x)"),
    ];
    for (i, (key, desc)) in legend_items.iter().enumerate() {
        let ly = pad_t + 44.0 + (i as f64) * 23.0;
        let _ = writeln!(
            svg,
            "  <circle cx=\"{:.1}\" cy=\"{:.1}\" r=\"5.5\" fill=\"{}\" stroke=\"#0f172a\" stroke-width=\"1\"/>",
            lx + 20.0,
            ly - 4.0,
            precision_color(key)
        );
        let _ = writeln!(
            svg,
            "  <text x=\"{:.1}\" y=\"{ly:.1}\" font-size=\"11\" fill=\"#334155\">{desc}</text>",
            lx + 33.0
        );
    }
    let _ = writeln!(
        svg,
        "  <text x=\"{:.1}\" y=\"{:.1}\" font-size=\"10.5\" fill=\"#475569\">Bubble area ~ Memory (MiB)</text>",
        lx + 12.0,
        pad_t + 216.0
    );
    let _ = writeln!(
        svg,
        "  <text x=\"{:.1}\" y=\"{:.1}\" font-size=\"10.5\" fill=\"#0f172a\">Dark border = 3D Pareto</text>",
        lx + 12.0,
        pad_t + 234.0
    );

    svg.push_str("</svg>\n");
    svg
}

fn precision_color(prec: &str) -> &'static str {
    match prec {
        "fp32" => "#dc2626",
        "fp16_sim" => "#ea580c",
        "int8" => "#2563eb",
        "int8_sq" => "#0284c7",
        "int4_g128" => "#7c3aed",
        "int4_g64" => "#059669",
        "int4_g32" => "#0d9488",
        _ => "#64748b",
    }
}

fn escape_xml(s: &str) -> String {
    s.replace('&', "&amp;")
        .replace('<', "&lt;")
        .replace('>', "&gt;")
        .replace('"', "&quot;")
}
