//! Prometheus metrics collector for `memory-gateway`.

use std::sync::atomic::{AtomicU64, Ordering};

/// Lock-free operational and security refusal metrics exported on `:8443/metrics`.
#[derive(Debug, Default)]
pub struct GatewayMetrics {
    ops_list_banks: AtomicU64,
    ops_list_entries: AtomicU64,
    ops_recall: AtomicU64,
    ops_remember: AtomicU64,
    ops_upsert_supersede: AtomicU64,
    ops_forget: AtomicU64,
    ops_link: AtomicU64,
    refusals_list_banks: AtomicU64,
    refusals_list_entries: AtomicU64,
    refusals_recall: AtomicU64,
    refusals_remember: AtomicU64,
    refusals_upsert_supersede: AtomicU64,
    refusals_forget: AtomicU64,
    refusals_link: AtomicU64,
    refusals_auth: AtomicU64,
    recall_hits: AtomicU64,
    recall_misses: AtomicU64,
    recall_bytes_total: AtomicU64,
    embed_duration_micros_sum: AtomicU64,
    embed_duration_count: AtomicU64,
}

impl GatewayMetrics {
    /// Increment operation counter for `op`.
    pub fn record_op(&self, op: &str) {
        match op {
            "list-banks" => {
                self.ops_list_banks.fetch_add(1, Ordering::Relaxed);
            }
            "list-entries" => {
                self.ops_list_entries.fetch_add(1, Ordering::Relaxed);
            }
            "recall" => {
                self.ops_recall.fetch_add(1, Ordering::Relaxed);
            }
            "remember" => {
                self.ops_remember.fetch_add(1, Ordering::Relaxed);
            }
            "upsert-supersede" => {
                self.ops_upsert_supersede.fetch_add(1, Ordering::Relaxed);
            }
            "forget" => {
                self.ops_forget.fetch_add(1, Ordering::Relaxed);
            }
            "link" => {
                self.ops_link.fetch_add(1, Ordering::Relaxed);
            }
            _ => {}
        }
    }

    /// Increment refusal counter for `op`.
    pub fn record_refusal(&self, op: &str) {
        match op {
            "list-banks" => {
                self.refusals_list_banks.fetch_add(1, Ordering::Relaxed);
            }
            "list-entries" => {
                self.refusals_list_entries.fetch_add(1, Ordering::Relaxed);
            }
            "recall" => {
                self.refusals_recall.fetch_add(1, Ordering::Relaxed);
            }
            "remember" => {
                self.refusals_remember.fetch_add(1, Ordering::Relaxed);
            }
            "upsert-supersede" => {
                self.refusals_upsert_supersede
                    .fetch_add(1, Ordering::Relaxed);
            }
            "forget" => {
                self.refusals_forget.fetch_add(1, Ordering::Relaxed);
            }
            "link" => {
                self.refusals_link.fetch_add(1, Ordering::Relaxed);
            }
            _ => {
                self.refusals_auth.fetch_add(1, Ordering::Relaxed);
            }
        }
    }

    /// Record recall hit/miss and recalled payload bytes.
    pub fn record_recall_outcome(&self, found: bool, bytes: usize) {
        if found {
            self.recall_hits.fetch_add(1, Ordering::Relaxed);
        } else {
            self.recall_misses.fetch_add(1, Ordering::Relaxed);
        }
        self.recall_bytes_total
            .fetch_add(bytes as u64, Ordering::Relaxed);
    }

    /// Record one embedding call duration in microseconds.
    pub fn record_embed_micros(&self, micros: u64) {
        self.embed_duration_micros_sum
            .fetch_add(micros, Ordering::Relaxed);
        self.embed_duration_count.fetch_add(1, Ordering::Relaxed);
    }

    /// Render Prometheus text exposition (`version=0.0.4`).
    #[must_use]
    pub fn render_prometheus(&self) -> String {
        let hits = self.recall_hits.load(Ordering::Relaxed);
        let misses = self.recall_misses.load(Ordering::Relaxed);
        let total_recalls = hits + misses;
        let hit_ratio = if total_recalls == 0 {
            0.0
        } else {
            (hits as f64) / (total_recalls as f64)
        };
        let embed_secs =
            (self.embed_duration_micros_sum.load(Ordering::Relaxed) as f64) / 1_000_000.0;
        let embed_count = self.embed_duration_count.load(Ordering::Relaxed);

        format!(
            concat!(
                "# HELP memory_ops_total Total Memory Seam v2 operations processed.\n",
                "# TYPE memory_ops_total counter\n",
                "memory_ops_total{{op=\"list-banks\"}} {op_lb}\n",
                "memory_ops_total{{op=\"list-entries\"}} {op_le}\n",
                "memory_ops_total{{op=\"recall\"}} {op_rc}\n",
                "memory_ops_total{{op=\"remember\"}} {op_rm}\n",
                "memory_ops_total{{op=\"upsert-supersede\"}} {op_us}\n",
                "memory_ops_total{{op=\"forget\"}} {op_fg}\n",
                "memory_ops_total{{op=\"link\"}} {op_lk}\n",
                "# HELP memory_refusals_total Total refused Memory Seam v2 operations.\n",
                "# TYPE memory_refusals_total counter\n",
                "memory_refusals_total{{op=\"list-banks\"}} {rf_lb}\n",
                "memory_refusals_total{{op=\"list-entries\"}} {rf_le}\n",
                "memory_refusals_total{{op=\"recall\"}} {rf_rc}\n",
                "memory_refusals_total{{op=\"remember\"}} {rf_rm}\n",
                "memory_refusals_total{{op=\"upsert-supersede\"}} {rf_us}\n",
                "memory_refusals_total{{op=\"forget\"}} {rf_fg}\n",
                "memory_refusals_total{{op=\"link\"}} {rf_lk}\n",
                "memory_refusals_total{{op=\"auth\"}} {rf_au}\n",
                "# HELP memory_recall_hit_ratio Ratio of recall operations returning at least one entry.\n",
                "# TYPE memory_recall_hit_ratio gauge\n",
                "memory_recall_hit_ratio {hit_ratio:.6}\n",
                "# HELP memory_recall_bytes Cumulative UTF-8 bytes returned by recall operations.\n",
                "# TYPE memory_recall_bytes counter\n",
                "memory_recall_bytes {recall_bytes}\n",
                "# HELP memory_embed_duration_seconds_sum Cumulative seconds spent calling memory-embed.\n",
                "# TYPE memory_embed_duration_seconds_sum counter\n",
                "memory_embed_duration_seconds_sum {embed_secs:.6}\n",
                "# HELP memory_embed_duration_seconds_count Count of memory-embed RPCs.\n",
                "# TYPE memory_embed_duration_seconds_count counter\n",
                "memory_embed_duration_seconds_count {embed_count}\n",
            ),
            op_lb = self.ops_list_banks.load(Ordering::Relaxed),
            op_le = self.ops_list_entries.load(Ordering::Relaxed),
            op_rc = self.ops_recall.load(Ordering::Relaxed),
            op_rm = self.ops_remember.load(Ordering::Relaxed),
            op_us = self.ops_upsert_supersede.load(Ordering::Relaxed),
            op_fg = self.ops_forget.load(Ordering::Relaxed),
            op_lk = self.ops_link.load(Ordering::Relaxed),
            rf_lb = self.refusals_list_banks.load(Ordering::Relaxed),
            rf_le = self.refusals_list_entries.load(Ordering::Relaxed),
            rf_rc = self.refusals_recall.load(Ordering::Relaxed),
            rf_rm = self.refusals_remember.load(Ordering::Relaxed),
            rf_us = self.refusals_upsert_supersede.load(Ordering::Relaxed),
            rf_fg = self.refusals_forget.load(Ordering::Relaxed),
            rf_lk = self.refusals_link.load(Ordering::Relaxed),
            rf_au = self.refusals_auth.load(Ordering::Relaxed),
            hit_ratio = hit_ratio,
            recall_bytes = self.recall_bytes_total.load(Ordering::Relaxed),
            embed_secs = embed_secs,
            embed_count = embed_count,
        )
    }
}
