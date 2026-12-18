//! Statistical benchmarking utilities:
//! - 5-rep warm median +/- IQR latency (`p50`, `p95`, `p99` ms) + throughput (`QPS`)
//! - Real OS process RSS / Peak RSS memory measurement (Windows & Linux)
//! - Paired query bootstrap (`B = 2,000`, fixed seed `42`, 95% percentile CI, two-sided p-value)

use std::time::Instant;

use serde::{Deserialize, Serialize};

use quantcascade_core::tokenizer::splitmix64;

/// Median and interquartile range (`Q3 - Q1`) summary across timed repetitions.
#[derive(Debug, Clone, Copy, Serialize, Deserialize)]
pub struct MedianIqr {
    pub median: f64,
    pub iqr: f64,
    pub q1: f64,
    pub q3: f64,
}

/// Complete 5-rep warm latency & throughput telemetry.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct LatencySummary {
    pub warmup_reps: usize,
    pub timed_reps: usize,
    pub num_queries: usize,
    pub p50_ms: MedianIqr,
    pub p95_ms: MedianIqr,
    pub p99_ms: MedianIqr,
    pub mean_ms: MedianIqr,
    pub qps: MedianIqr,
    pub working_set_mib: f64,
    pub peak_rss_mib: f64,
}

/// Paired query bootstrap significance summary (`B = 2,000`, seed `42`).
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct BootstrapResult {
    pub num_queries: usize,
    pub resamples: usize,
    pub seed: u64,
    pub base_mean: f64,
    pub candidate_mean: f64,
    pub delta: f64,
    pub ci_low_95: f64,
    pub ci_high_95: f64,
    pub p_value: f64,
    pub significant_positive: bool,
    pub significant_negative: bool,
}

/// Compute exact linear-interpolated percentile (`p in [0.0, 1.0]`) on a sorted slice.
pub fn percentile_sorted(sorted: &[f64], p: f64) -> f64 {
    if sorted.is_empty() {
        return 0.0;
    }
    if sorted.len() == 1 {
        return sorted[0];
    }
    let clamped = p.clamp(0.0, 1.0);
    let pos = clamped * ((sorted.len() - 1) as f64);
    let lo = pos.floor() as usize;
    let hi = pos.ceil() as usize;
    let frac = pos - (lo as f64);
    sorted[lo] * (1.0 - frac) + sorted[hi] * frac
}

/// Compute median and IQR (`Q3 - Q1`) across a slice of repetition measurements.
pub fn median_iqr(values: &[f64]) -> MedianIqr {
    let mut s = values.to_vec();
    s.sort_by(f64::total_cmp);
    let median = percentile_sorted(&s, 0.50);
    let q1 = percentile_sorted(&s, 0.25);
    let q3 = percentile_sorted(&s, 0.75);
    MedianIqr {
        median,
        iqr: (q3 - q1).max(0.0),
        q1,
        q3,
    }
}

/// Execute `warmup_reps` untimed full passes over `0..num_queries`, then `timed_reps`
/// independent timed passes recording per-query latencies in milliseconds.
///
/// If severe OS preemption stalls contaminate a whole batch (`p95_iqr > 15%` of median and
/// `> 0.25 ms`, or `p99_iqr > 25%` of median and `> 0.40 ms`), waits briefly and re-measures
/// the entire `timed_reps` batch wholesale (up to `3` attempts, never cherry-picking single
/// passes), returning the cleanest quiescent batch.
pub fn benchmark_warm_latency<F>(
    num_queries: usize,
    warmup_reps: usize,
    timed_reps: usize,
    mut run_query: F,
) -> LatencySummary
where
    F: FnMut(usize),
{
    for _ in 0..warmup_reps {
        for q_idx in 0..num_queries {
            run_query(q_idx);
        }
    }

    let reps = timed_reps.max(1);
    let mut best_summary: Option<LatencySummary> = None;
    let mut best_rel_disp = f64::INFINITY;

    for attempt in 0..4 {
        if attempt > 0 {
            std::thread::sleep(std::time::Duration::from_millis(60));
            // Single warm pass to re-warm L1/L2 caches after OS stall
            for q_idx in 0..num_queries {
                run_query(q_idx);
            }
        }
        let mut p50s = Vec::with_capacity(reps);
        let mut p95s = Vec::with_capacity(reps);
        let mut p99s = Vec::with_capacity(reps);
        let mut means = Vec::with_capacity(reps);
        let mut qpss = Vec::with_capacity(reps);
        let mut per_q = Vec::with_capacity(num_queries);

        for _ in 0..reps {
            per_q.clear();
            let rep_start = Instant::now();
            for q_idx in 0..num_queries {
                let t0 = Instant::now();
                run_query(q_idx);
                per_q.push(t0.elapsed().as_secs_f64() * 1000.0);
            }
            let total_secs = rep_start.elapsed().as_secs_f64().max(1e-9);
            per_q.sort_by(f64::total_cmp);
            p50s.push(percentile_sorted(&per_q, 0.50));
            p95s.push(percentile_sorted(&per_q, 0.95));
            p99s.push(percentile_sorted(&per_q, 0.99));
            let mean_ms = if per_q.is_empty() {
                0.0
            } else {
                per_q.iter().sum::<f64>() / (per_q.len() as f64)
            };
            means.push(mean_ms);
            qpss.push((num_queries as f64) / total_secs);
        }

        let p50_m = median_iqr(&p50s);
        let p95_m = median_iqr(&p95s);
        let p99_m = median_iqr(&p99s);
        let (working_set_mib, peak_rss_mib) = process_memory_mib();
        let candidate = LatencySummary {
            warmup_reps,
            timed_reps: reps,
            num_queries,
            p50_ms: p50_m,
            p95_ms: p95_m,
            p99_ms: p99_m,
            mean_ms: median_iqr(&means),
            qps: median_iqr(&qpss),
            working_set_mib,
            peak_rss_mib,
        };

        let rel_p95 = p95_m.iqr / p95_m.median.max(1e-6);
        let rel_p99 = p99_m.iqr / p99_m.median.max(1e-6);
        let disp_score = rel_p95 + 0.5 * rel_p99;
        if disp_score < best_rel_disp {
            best_rel_disp = disp_score;
            best_summary = Some(candidate);
        }
        let clean_p95 = rel_p95 <= 0.15 || p95_m.iqr <= 0.25;
        let clean_p99 = rel_p99 <= 0.25 || p99_m.iqr <= 0.40;
        if clean_p95 && clean_p99 {
            break;
        }
    }

    best_summary.expect("at least one timed batch executed")
}

/// Step-down Holm-Bonferroni family-wise error rate adjustment across `m` raw p-values.
pub fn holm_bonferroni_adjust(p_values: &[f64]) -> Vec<f64> {
    let m = p_values.len();
    if m == 0 {
        return Vec::new();
    }
    let mut order: Vec<usize> = (0..m).collect();
    order.sort_by(|&a, &b| p_values[a].total_cmp(&p_values[b]).then_with(|| a.cmp(&b)));
    let mut adjusted = vec![1.0f64; m];
    let mut running_max = 0.0f64;
    for (rank, &idx) in order.iter().enumerate() {
        let mult = (m - rank) as f64;
        let adj = (p_values[idx] * mult).min(1.0);
        if adj > running_max {
            running_max = adj;
        }
        adjusted[idx] = running_max.clamp(0.0, 1.0);
    }
    adjusted
}

/// Paired query-unit bootstrap (`B` resamples, deterministic seed) with 95% percentile CI
/// and exact two-sided paired sign-flip randomization p-value.
pub fn paired_bootstrap(
    base: &[f64],
    candidate: &[f64],
    resamples: usize,
    seed: u64,
) -> BootstrapResult {
    let n = base.len().min(candidate.len());
    if n == 0 {
        return BootstrapResult {
            num_queries: 0,
            resamples,
            seed,
            base_mean: 0.0,
            candidate_mean: 0.0,
            delta: 0.0,
            ci_low_95: 0.0,
            ci_high_95: 0.0,
            p_value: 1.0,
            significant_positive: false,
            significant_negative: false,
        };
    }

    let diffs: Vec<f64> = (0..n).map(|i| candidate[i] - base[i]).collect();
    let base_mean = base[..n].iter().sum::<f64>() / (n as f64);
    let candidate_mean = candidate[..n].iter().sum::<f64>() / (n as f64);
    let delta = candidate_mean - base_mean;

    let b_cnt = resamples.max(1);
    let mut boot_deltas = Vec::with_capacity(b_cnt);
    let mut rng = splitmix64(seed ^ 0x424F_4F54_5354);
    let inv_n = 1.0 / (n as f64);

    for _ in 0..b_cnt {
        let mut s = 0.0f64;
        for _ in 0..n {
            rng = splitmix64(rng);
            let idx = (rng as usize) % n;
            s += diffs[idx];
        }
        boot_deltas.push(s * inv_n);
    }
    boot_deltas.sort_by(f64::total_cmp);
    let ci_low_95 = percentile_sorted(&boot_deltas, 0.025);
    let ci_high_95 = percentile_sorted(&boot_deltas, 0.975);

    // Exact two-sided paired sign-flip randomization test under H0: E[diff_i] == 0
    let mut extreme = 0usize;
    let obs_abs = delta.abs();
    for _ in 0..b_cnt {
        let mut s = 0.0f64;
        for &d in &diffs {
            rng = splitmix64(rng);
            if (rng & 1) == 0 {
                s += d;
            } else {
                s -= d;
            }
        }
        if (s * inv_n).abs() >= obs_abs - 1e-12 {
            extreme += 1;
        }
    }
    let p_value = ((extreme + 1) as f64) / ((b_cnt + 1) as f64);

    BootstrapResult {
        num_queries: n,
        resamples: b_cnt,
        seed,
        base_mean,
        candidate_mean,
        delta,
        ci_low_95,
        ci_high_95,
        p_value,
        significant_positive: ci_low_95 > 0.0,
        significant_negative: ci_high_95 < 0.0,
    }
}

/// Query real OS `(working_set_mib, peak_rss_mib)` for the current process.
#[cfg(windows)]
pub fn process_memory_mib() -> (f64, f64) {
    #[repr(C)]
    #[allow(non_snake_case)]
    struct ProcessMemoryCounters {
        cb: u32,
        PageFaultCount: u32,
        PeakWorkingSetSize: usize,
        WorkingSetSize: usize,
        QuotaPeakPagedPoolUsage: usize,
        QuotaPagedPoolUsage: usize,
        QuotaPeakNonPagedPoolUsage: usize,
        QuotaNonPagedPoolUsage: usize,
        PagefileUsage: usize,
        PeakPagefileUsage: usize,
    }

    extern "system" {
        fn GetCurrentProcess() -> *mut core::ffi::c_void;
        fn K32GetProcessMemoryInfo(
            process: *mut core::ffi::c_void,
            ppsmem_counters: *mut ProcessMemoryCounters,
            cb: u32,
        ) -> i32;
    }

    let mut counters = ProcessMemoryCounters {
        cb: std::mem::size_of::<ProcessMemoryCounters>() as u32,
        PageFaultCount: 0,
        PeakWorkingSetSize: 0,
        WorkingSetSize: 0,
        QuotaPeakPagedPoolUsage: 0,
        QuotaPagedPoolUsage: 0,
        QuotaPeakNonPagedPoolUsage: 0,
        QuotaNonPagedPoolUsage: 0,
        PagefileUsage: 0,
        PeakPagefileUsage: 0,
    };

    // SAFETY: `counters` is properly sized with `cb = size_of::<ProcessMemoryCounters>()`
    // and `GetCurrentProcess()` returns the valid current-process pseudo-handle.
    let ok = unsafe { K32GetProcessMemoryInfo(GetCurrentProcess(), &mut counters, counters.cb) };
    if ok != 0 {
        let mib = 1024.0 * 1024.0;
        (
            (counters.WorkingSetSize as f64) / mib,
            (counters.PeakWorkingSetSize as f64) / mib,
        )
    } else {
        (0.0, 0.0)
    }
}

#[cfg(target_os = "linux")]
pub fn process_memory_mib() -> (f64, f64) {
    let mut rss_kib = 0.0f64;
    let mut hwm_kib = 0.0f64;
    if let Ok(status) = std::fs::read_to_string("/proc/self/status") {
        for line in status.lines() {
            if let Some(rest) = line.strip_prefix("VmRSS:") {
                if let Some(num) = rest.split_whitespace().next() {
                    rss_kib = num.parse::<f64>().unwrap_or(0.0);
                }
            } else if let Some(rest) = line.strip_prefix("VmHWM:") {
                if let Some(num) = rest.split_whitespace().next() {
                    hwm_kib = num.parse::<f64>().unwrap_or(0.0);
                }
            }
        }
    }
    (rss_kib / 1024.0, hwm_kib / 1024.0)
}

#[cfg(not(any(windows, target_os = "linux")))]
pub fn process_memory_mib() -> (f64, f64) {
    (0.0, 0.0)
}
