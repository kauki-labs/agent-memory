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
    jwt_verified_total: AtomicU64,
    jwt_rejected_invalid_format: AtomicU64,
    jwt_rejected_invalid_alg: AtomicU64,
    jwt_rejected_invalid_signature: AtomicU64,
    jwt_rejected_unknown_kid: AtomicU64,
    jwt_rejected_invalid_claims: AtomicU64,
    jwt_rejected_expired: AtomicU64,
    jwt_rejected_revoked: AtomicU64,
    jwt_rejected_not_configured: AtomicU64,
    revocation_cache_age_seconds: AtomicU64,
    revocation_cache_stale_total: AtomicU64,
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

    /// Record a successfully verified OpenBao JWT.
    pub fn record_jwt_verified(&self) {
        self.jwt_verified_total.fetch_add(1, Ordering::Relaxed);
    }

    /// Record a rejected OpenBao JWT categorized by failure reason.
    pub fn record_jwt_rejected(&self, reason: &str) {
        match reason {
            "invalid_format" => {
                self.jwt_rejected_invalid_format
                    .fetch_add(1, Ordering::Relaxed);
            }
            "invalid_alg" => {
                self.jwt_rejected_invalid_alg
                    .fetch_add(1, Ordering::Relaxed);
            }
            "invalid_signature" => {
                self.jwt_rejected_invalid_signature
                    .fetch_add(1, Ordering::Relaxed);
            }
            "unknown_kid" => {
                self.jwt_rejected_unknown_kid
                    .fetch_add(1, Ordering::Relaxed);
            }
            "invalid_claims" => {
                self.jwt_rejected_invalid_claims
                    .fetch_add(1, Ordering::Relaxed);
            }
            "expired" => {
                self.jwt_rejected_expired.fetch_add(1, Ordering::Relaxed);
            }
            "revoked" => {
                self.jwt_rejected_revoked.fetch_add(1, Ordering::Relaxed);
            }
            "not_configured" => {
                self.jwt_rejected_not_configured
                    .fetch_add(1, Ordering::Relaxed);
            }
            _ => {
                self.jwt_rejected_invalid_format
                    .fetch_add(1, Ordering::Relaxed);
            }
        }
    }

    /// Record a fail-closed request due to a stale revocation cache.
    pub fn record_revocation_cache_stale(&self) {
        self.revocation_cache_stale_total
            .fetch_add(1, Ordering::Relaxed);
    }

    /// Set the gauge for seconds elapsed since the last successful revocation sync.
    pub fn set_revocation_cache_age_seconds(&self, age_secs: f64) {
        self.revocation_cache_age_seconds
            .store(age_secs.to_bits(), Ordering::Relaxed);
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
        let cache_age = f64::from_bits(self.revocation_cache_age_seconds.load(Ordering::Relaxed));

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
                "# HELP memory_jwt_verified_total Total OpenBao Ed25519 JWT tokens successfully verified.\n",
                "# TYPE memory_jwt_verified_total counter\n",
                "memory_jwt_verified_total {jwt_verified}\n",
                "# HELP memory_jwt_rejected_total Total OpenBao Ed25519 JWT tokens rejected by reason.\n",
                "# TYPE memory_jwt_rejected_total counter\n",
                "memory_jwt_rejected_total{{reason=\"invalid_format\"}} {jwt_rej_fmt}\n",
                "memory_jwt_rejected_total{{reason=\"invalid_alg\"}} {jwt_rej_alg}\n",
                "memory_jwt_rejected_total{{reason=\"invalid_signature\"}} {jwt_rej_sig}\n",
                "memory_jwt_rejected_total{{reason=\"unknown_kid\"}} {jwt_rej_kid}\n",
                "memory_jwt_rejected_total{{reason=\"invalid_claims\"}} {jwt_rej_claims}\n",
                "memory_jwt_rejected_total{{reason=\"expired\"}} {jwt_rej_exp}\n",
                "memory_jwt_rejected_total{{reason=\"revoked\"}} {jwt_rej_rev}\n",
                "memory_jwt_rejected_total{{reason=\"not_configured\"}} {jwt_rej_not_cfg}\n",
                "# HELP memory_revocation_cache_age_seconds Seconds elapsed since the last successful OpenBao revocation sync.\n",
                "# TYPE memory_revocation_cache_age_seconds gauge\n",
                "memory_revocation_cache_age_seconds {cache_age:.6}\n",
                "# HELP memory_revocation_cache_stale_total Count of requests failing closed due to stale OpenBao revocation cache.\n",
                "# TYPE memory_revocation_cache_stale_total counter\n",
                "memory_revocation_cache_stale_total {cache_stale}\n",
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
            jwt_verified = self.jwt_verified_total.load(Ordering::Relaxed),
            jwt_rej_fmt = self.jwt_rejected_invalid_format.load(Ordering::Relaxed),
            jwt_rej_alg = self.jwt_rejected_invalid_alg.load(Ordering::Relaxed),
            jwt_rej_sig = self.jwt_rejected_invalid_signature.load(Ordering::Relaxed),
            jwt_rej_kid = self.jwt_rejected_unknown_kid.load(Ordering::Relaxed),
            jwt_rej_claims = self.jwt_rejected_invalid_claims.load(Ordering::Relaxed),
            jwt_rej_exp = self.jwt_rejected_expired.load(Ordering::Relaxed),
            jwt_rej_rev = self.jwt_rejected_revoked.load(Ordering::Relaxed),
            jwt_rej_not_cfg = self.jwt_rejected_not_configured.load(Ordering::Relaxed),
            cache_age = cache_age,
            cache_stale = self.revocation_cache_stale_total.load(Ordering::Relaxed),
        )
    }
}
