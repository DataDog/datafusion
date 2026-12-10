// Licensed to the Apache Software Foundation (ASF) under one
// or more contributor license agreements.  See the NOTICE file
// distributed with this work for additional information
// regarding copyright ownership.  The ASF licenses this file
// to you under the Apache License, Version 2.0 (the
// "License"); you may not use this file except in compliance
// with the License.  You may obtain a copy of the License at
//
//   http://www.apache.org/licenses/LICENSE-2.0
//
// Unless required by applicable law or agreed to in writing,
// software distributed under the License is distributed on an
// "AS IS" BASIS, WITHOUT WARRANTIES OR CONDITIONS OF ANY
// KIND, either express or implied.  See the License for the
// specific language governing permissions and limitations
// under the License.

//! Runtime adaptive build-side selection for partitioned [`super::HashJoinExec`].
//!
//! Coordinates all partitions of a partitioned hash join through a bounded
//! sampling phase before committing to either building the planned left side
//! (`KeepLeft`) or swapping build and probe roles in-stream (`SwapRight`).
//!
//! Sampling limits are asymmetric by design. The planned build (left) side is
//! capped by the configured byte threshold plus internal batch and row guards
//! (never the per-row hash-entry estimate). After retaining the batch that
//! crosses the byte threshold, the winner *unblocks* the dynamic filter
//! (releasing probe consumers waiting for the initial filter) and starts
//! sampling the planned probe (right) side, whose
//! swap eligibility uses a tighter budget that also charges an internal
//! per-row hash-table entry estimate (see [`MAX_ADAPTIVE_PROBE_BYTES`] and
//! [`ADAPTIVE_PROBE_HASH_ENTRY_BYTES`]). These guards reject low-benefit
//! swaps, such as marginal near ties and large narrow-key probe sides whose
//! memory savings are negligible.
//!
//! When only an internal batch- or row-count guard trips while the planned
//! build side's retained bytes stay within the byte threshold, the coordinator
//! keeps the planned build side immediately (`KeepLeft(LeftGuardReached)`) and
//! never polls the probe side: a count guard is not evidence that the probe
//! side is smaller, and left EOF was never observed. The dynamic filter stays
//! attached and live on that path: neither unblocked nor discharged, it
//! completes with the real build-side bounds once the planned build finishes.
//!
//! Dynamic-filter finalization is deferred to the terminal decision:
//! - If the probe side crosses its budget (`RightCrossed`), the coordinator
//!   keeps the planned build side, the accumulator stays live, and the real
//!   dynamic filter (the normal build-side predicate) is published once the
//!   left build completes, which may prune the remaining probe work.
//! - If every right partition reaches EOF within the budget, one partition
//!   discharges the filter to `lit(true)` (and `mark_complete()`s it)
//!   *before* committing `SwapRight`: every partition detaches from the
//!   accumulator on `SwapRight`, so settling all slots first is what
//!   guarantees the filter completes (as `lit(true)`, since the right side
//!   becomes the build) and `wait_complete()` subscribers are released.
//!
//! # Filter-lifecycle vocabulary
//!
//! - *unblock*: release `wait_unblocked()` waiters; the filter stays live.
//! - *discharge*: settle all accumulator slots, publish `lit(true)`, and
//!   complete the filter (the pre-`SwapRight` release).
//! - *finalize*: the accumulator publishes the real (build-side) filter.
//! - *`filter_released`*: discharge has started.
//!
//! Retention of sampled batches is independent of the sampling decision:
//! whether a batch counts toward a decision only depends on the coordinator
//! phase and budget, while every retained batch goes through the same
//! reserved-or-single-batch-spilled path (see [`SideBuf`]). A batch that crosses
//! the probe budget, or that returns from an in-flight poll after its side's
//! sampling phase ended, is excluded from decision totals and sampled-byte
//! metrics but is still retained for exact replay. Ordinary in-phase
//! sampled-prefix admission is strictly reserved: such batches count toward
//! decision totals before their retention is attempted, so spilling them
//! (which never commits their buffer addresses) would let repeated zero-copy
//! slices of one allocation inflate decision bytes; only a crossing batch or
//! a late post-phase-change batch may spill.

use std::collections::VecDeque;
use std::pin::Pin;
use std::sync::Arc;
use std::sync::Weak;
use std::task::{Context, Poll};
use std::time::Duration;

use arrow::datatypes::SchemaRef;
use arrow::record_batch::RecordBatch;
use datafusion_common::config::ConfigOptions;
use datafusion_common::instant::Instant;
use datafusion_common::utils::memory::RecordBatchMemoryCounter;
use datafusion_common::{
    DataFusionError, JoinSide, Result, exec_datafusion_err, internal_datafusion_err,
};
use datafusion_common_runtime::SpawnedTask;
use datafusion_execution::memory_pool::MemoryReservation;
use datafusion_execution::spill_file::SpillFile;
use datafusion_physical_expr::PhysicalExprRef;
use futures::future::BoxFuture;
use futures::{Stream, StreamExt, ready};
use parking_lot::Mutex;
use tokio::sync::watch;

use crate::joins::hash_join::shared_bounds::SharedBuildAccumulator;
use crate::metrics::{
    Count, ExecutionPlanMetricsSet, MetricBuilder, MetricCategory, MetricValue, Time,
};
use crate::spill::SpillManager;
use crate::stream::EmptyRecordBatchStream;
use crate::{RecordBatchStream, SendableRecordBatchStream};

/// Internal upper bound on the effective sampled bytes of a planned probe
/// (right) side that may still swap in as the build side, regardless of how
/// large the configured build-side sampling threshold is. Swap eligibility is
/// capped tighter than build-side sampling so low-benefit swaps, such as
/// marginal near ties, are rejected.
const MAX_ADAPTIVE_PROBE_BYTES: usize = 32 * 1024 * 1024;

/// Internal estimate of hash-table state charged per sampled probe (right)
/// row when deciding swap eligibility, mirroring the 16-byte `(hash, row
/// index)` slot stored by the join hash map. Explicitly `16` instead of
/// `size_of::<(u64, u32)>()`, which is only 12 bytes on some 32-bit targets.
/// Only the planned probe side is charged this estimate; the planned build
/// side is judged on retained buffer bytes alone so it keeps dynamic-filter
/// pushdown whenever it finishes within all sampling limits.
const ADAPTIVE_PROBE_HASH_ENTRY_BYTES: usize = 16;

/// Coordinator lifecycle phase shared across all partitions of a build generation.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(super) enum Phase {
    /// Sampling the planned left (build) side up to the join-wide threshold.
    SampleLeft,
    /// The left byte-threshold winner is reserving or spilling its batch.
    /// Peers park so probe sampling cannot take memory from the planned build.
    RetainingLeft,
    /// Planned left exceeded the threshold (the dynamic filter was unblocked,
    /// not finalized); sampling the planned right (probe) side.
    SampleRight,
    /// Every right partition hit EOF within its budget; one partition is
    /// discharging the dynamic-filter accumulator (publishing `lit(true)` +
    /// `mark_complete()`) before committing `SwapRight`. Peers park instead
    /// of polling until the discharge completes and a terminal decision is
    /// published.
    ///
    /// Declared after `SampleRight` to mirror its lifecycle position: the
    /// phase can only be entered from `SampleRight`, never before it.
    ReleasingFilter,
    /// Terminal build-side decision has been reached.
    Decided(Decision),
}

/// Terminal build-side decision for a build generation.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(super) enum Decision {
    /// Keep the planned left side as the build side.
    KeepLeft(Reason),
    /// Swap roles in-stream so the planned right side becomes the build side.
    SwapRight,
}

/// Reason why the coordinator kept the planned left side.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(super) enum Reason {
    LeftSmall,
    /// Only the internal left batch- or row-count guard tripped while the
    /// left retained bytes stayed within the configured byte threshold. Left
    /// EOF was never observed, so this is not evidence that the planned probe
    /// side is smaller; the planned build side and its live dynamic filter are
    /// kept without sampling the probe side.
    LeftGuardReached,
    RightCrossed,
    RightError,
    Abandoned,
    Duplicate,
}

/// Why admitting one more planned build (left) batch would cross its sampling
/// limits, if any. Byte overflow takes precedence over the internal batch- and
/// row-count guards so a genuinely large build side still samples the probe
/// side and may swap; a count-only crossing is not evidence that the probe
/// side is smaller.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum LeftOverflow {
    /// Retained sampled buffer bytes exceeded the configured byte threshold.
    Bytes,
    /// Only the internal batch- or row-count guard tripped while retained
    /// bytes stayed within the byte threshold.
    CountGuard,
}

/// Result of claiming a partition slot on [`AdaptiveBuildCoordinator`].
pub(super) enum Claim {
    /// Partition owns an exclusive adaptive sampling ticket for this generation.
    Adaptive(Ticket),
    /// Partition should execute the stock path using this generation's accumulator.
    Stock,
    /// Partition should execute the stock path without attaching to the
    /// accumulator: either the generation has already discharged and
    /// finalized its dynamic filter (the `SwapRight` release window or
    /// later), or this is a duplicate `execute(p)` call whose slot is owned
    /// by the original stream.
    StockDetached,
}

/// Join-wide decision-reason counters (incremented at most once per generation).
struct DecisionReasonMetrics {
    swap_right: Count,
    left_small: Count,
    left_guard_reached: Count,
    right_crossed: Count,
    right_error: Count,
    abandoned: Count,
    duplicate: Count,
}

impl DecisionReasonMetrics {
    fn new(metrics: &ExecutionPlanMetricsSet) -> Self {
        let c = |name| MetricBuilder::new(metrics).global_counter(name);
        Self {
            swap_right: c("adaptive_decision_reason_swap_right"),
            left_small: c("adaptive_decision_reason_left_small"),
            left_guard_reached: c("adaptive_decision_reason_left_guard_reached"),
            right_crossed: c("adaptive_decision_reason_right_crossed"),
            right_error: c("adaptive_decision_reason_right_error"),
            abandoned: c("adaptive_decision_reason_abandoned"),
            duplicate: c("adaptive_decision_reason_duplicate"),
        }
    }

    fn record(&self, decision: Decision) {
        match decision {
            Decision::SwapRight => self.swap_right.add(1),
            Decision::KeepLeft(Reason::LeftSmall) => self.left_small.add(1),
            Decision::KeepLeft(Reason::LeftGuardReached) => {
                self.left_guard_reached.add(1)
            }
            Decision::KeepLeft(Reason::RightCrossed) => self.right_crossed.add(1),
            Decision::KeepLeft(Reason::RightError) => self.right_error.add(1),
            Decision::KeepLeft(Reason::Abandoned) => self.abandoned.add(1),
            Decision::KeepLeft(Reason::Duplicate) => self.duplicate.add(1),
        }
    }
}

/// Per-partition metrics for adaptive build-side selection.
pub(super) struct AdaptiveMetrics {
    pub(super) build_swapped: Count,
    pub(super) right_sampled: Count,
    pub(super) sampled_left_bytes: Count,
    pub(super) sampled_right_bytes: Count,
    /// Per-partition elapsed time spent inside `poll_adaptive_sample`
    /// (excluding parked time between polls; not OS thread CPU time).
    pub(super) sample_poll_time: Time,
}

impl AdaptiveMetrics {
    pub(super) fn new(partition: usize, metrics: &ExecutionPlanMetricsSet) -> Self {
        Self {
            build_swapped: MetricBuilder::new(metrics)
                .counter("adaptive_build_swapped", partition),
            right_sampled: MetricBuilder::new(metrics)
                .counter("adaptive_right_sampled", partition),
            sampled_left_bytes: MetricBuilder::new(metrics)
                .with_category(MetricCategory::Bytes)
                .counter("adaptive_sampled_left_bytes", partition),
            sampled_right_bytes: MetricBuilder::new(metrics)
                .with_category(MetricCategory::Bytes)
                .counter("adaptive_sampled_right_bytes", partition),
            sample_poll_time: MetricBuilder::new(metrics)
                .subset_time("adaptive_sample_poll_time", partition),
        }
    }
}

#[derive(Debug, Default)]
struct Side {
    bytes: usize,
    rows: usize,
    batches: usize,
    done: usize,
}

impl Side {
    fn add(&mut self, bytes: usize, rows: usize) {
        self.bytes = self.bytes.saturating_add(bytes);
        self.rows = self.rows.saturating_add(rows);
        self.batches = self.batches.saturating_add(1);
    }
}

struct Inner {
    phase: Phase,
    /// Monotonic flag set to `true` by the single partition that observes the
    /// final right EOF within `SampleRight` and owns calling
    /// `SharedBuildAccumulator::cancel_all_partitions_and_wait()` before
    /// committing `SwapRight`. Never set after `phase` reaches
    /// `Phase::Decided`.
    ///
    /// Stays `false` while the probe side is sampled (the dynamic filter and
    /// accumulator remain live so a terminal `KeepLeft` decision can still
    /// publish the real filter once the planned build completes); probe
    /// consumers that blocked before yielding were released via `unblock()`
    /// when `SampleRight` began.
    filter_released: bool,
    /// Wall-clock timestamp recorded on the first `claim()` for this generation.
    first_claim_at: Option<Instant>,
    l: Side,
    r: Side,
    claimed: Vec<bool>,
}

/// Coordinates runtime adaptive build-side selection across all partitions
/// belonging to one build generation.
pub(super) struct AdaptiveBuildCoordinator {
    p: usize,
    /// Cap on retained sampled buffer bytes for the planned build (left) side,
    /// taken from `hash_join_adaptive_build_side_threshold_bytes`.
    left_cap: usize,
    /// Tighter cap on effective sampled bytes (retained buffer bytes plus the
    /// per-row hash-entry estimate) for the planned probe (right) side to be
    /// allowed to swap in as the build side.
    probe_cap: usize,
    /// Per-row hash-table state estimate charged to sampled probe (right)
    /// batches only.
    probe_hash_entry_bytes: usize,
    max_batches: usize,
    max_rows: usize,
    accumulator: Weak<SharedBuildAccumulator>,
    inner: Mutex<Inner>,
    tx: watch::Sender<Phase>,
    reason_metrics: DecisionReasonMetrics,
    decision_wall_time: Time,
    #[cfg(test)]
    before_filter_release_hook: Mutex<Option<Arc<dyn Fn() + Send + Sync>>>,
    #[cfg(test)]
    before_watch_build_hook: Mutex<Option<Box<dyn FnOnce() + Send>>>,
}

impl AdaptiveBuildCoordinator {
    pub(super) fn new(
        p: usize,
        cap: usize,
        batch_size: usize,
        accumulator: &Arc<SharedBuildAccumulator>,
        metrics: &ExecutionPlanMetricsSet,
    ) -> Arc<Self> {
        Self::from_caps(
            p,
            cap,
            cap.min(MAX_ADAPTIVE_PROBE_BYTES),
            ADAPTIVE_PROBE_HASH_ENTRY_BYTES,
            batch_size,
            accumulator,
            metrics,
        )
    }

    /// Constructs a coordinator with explicit per-side sampling caps. Unit
    /// tests use this to exercise asymmetric probe budgets with small
    /// fixtures instead of the multi-MiB production defaults.
    #[cfg(test)]
    pub(super) fn new_with_caps(
        p: usize,
        left_cap: usize,
        probe_cap: usize,
        probe_hash_entry_bytes: usize,
        batch_size: usize,
        accumulator: &Arc<SharedBuildAccumulator>,
        metrics: &ExecutionPlanMetricsSet,
    ) -> Arc<Self> {
        Self::from_caps(
            p,
            left_cap,
            probe_cap,
            probe_hash_entry_bytes,
            batch_size,
            accumulator,
            metrics,
        )
    }

    fn from_caps(
        p: usize,
        left_cap: usize,
        probe_cap: usize,
        probe_hash_entry_bytes: usize,
        batch_size: usize,
        accumulator: &Arc<SharedBuildAccumulator>,
        metrics: &ExecutionPlanMetricsSet,
    ) -> Arc<Self> {
        let max_batches = 64usize.saturating_mul(p);
        let max_rows = max_batches.saturating_mul(batch_size.max(1));
        let (tx, _rx) = watch::channel(Phase::SampleLeft);
        let decision_wall_time = Time::new();
        MetricBuilder::new(metrics)
            .with_category(MetricCategory::Timing)
            .build(MetricValue::Time {
                name: "adaptive_decision_wall_time".into(),
                time: decision_wall_time.clone(),
            });
        Arc::new(Self {
            p,
            left_cap,
            probe_cap,
            probe_hash_entry_bytes,
            max_batches,
            max_rows,
            accumulator: Arc::downgrade(accumulator),
            inner: Mutex::new(Inner {
                phase: Phase::SampleLeft,
                filter_released: false,
                first_claim_at: None,
                l: Side::default(),
                r: Side::default(),
                claimed: vec![false; p],
            }),
            tx,
            reason_metrics: DecisionReasonMetrics::new(metrics),
            decision_wall_time,
            #[cfg(test)]
            before_filter_release_hook: Mutex::new(None),
            #[cfg(test)]
            before_watch_build_hook: Mutex::new(None),
        })
    }

    #[cfg(test)]
    pub(super) fn set_before_filter_release_hook(
        &self,
        hook: Option<Arc<dyn Fn() + Send + Sync>>,
    ) {
        *self.before_filter_release_hook.lock() = hook;
    }

    #[cfg(all(test, not(feature = "force_hash_collisions")))]
    pub(super) fn set_before_watch_build_hook(
        &self,
        hook: Option<Box<dyn FnOnce() + Send>>,
    ) {
        *self.before_watch_build_hook.lock() = hook;
    }

    #[cfg(test)]
    pub(super) fn run_before_watch_build_hook(&self) {
        let hook = self.before_watch_build_hook.lock().take();
        if let Some(hook) = hook {
            hook();
        }
    }

    #[cfg(all(test, not(feature = "force_hash_collisions")))]
    pub(super) fn accumulator_completed_partitions_for_test(&self) -> usize {
        let acc = self
            .accumulator
            .upgrade()
            .expect("accumulator should still be alive");
        crate::joins::hash_join::shared_bounds::completed_partitions_for_test(&acc)
    }

    /// Returns whether the sampled planned build (left) side crossed its
    /// sampling limits, and why. Byte overflow takes precedence over the
    /// internal batch- and row-count guards so a genuinely large build side
    /// still samples the probe side and may swap; a count-only crossing is
    /// not evidence that the probe side is smaller. The left side is never
    /// charged the per-row hash-entry estimate; it keeps the planned build
    /// side and its dynamic-filter pushdown whenever it finishes within all
    /// sampling limits.
    fn left_overflow(&self, left: &Side) -> Option<LeftOverflow> {
        if left.bytes > self.left_cap {
            Some(LeftOverflow::Bytes)
        } else if left.batches > self.max_batches || left.rows > self.max_rows {
            Some(LeftOverflow::CountGuard)
        } else {
            None
        }
    }

    /// Returns whether the sampled planned probe (right) side crossed its
    /// tighter swap-eligibility budget. Effective probe bytes add the internal
    /// per-row hash-table state estimate to retained buffer bytes so
    /// narrow-key probe sides that would still build sizeable hash tables do
    /// not swap in for little memory savings.
    fn right_over(&self, right: &Side) -> bool {
        let effective_bytes = right
            .bytes
            .saturating_add(right.rows.saturating_mul(self.probe_hash_entry_bytes));
        effective_bytes > self.probe_cap
            || right.batches > self.max_batches
            || right.rows > self.max_rows
    }

    fn transition_to_decided_locked(
        &self,
        inner: &mut Inner,
        decision: Decision,
    ) -> Decision {
        if let Phase::Decided(existing) = inner.phase {
            return existing;
        }
        inner.phase = Phase::Decided(decision);
        self.reason_metrics.record(decision);
        if let Some(started_at) = inner.first_claim_at {
            // Saturate to `usize::MAX` nanoseconds so 32-bit targets saturate
            // instead of wrapping inside `Time::add_duration`.
            let nanos = started_at.elapsed().as_nanos().min(usize::MAX as u128);
            let dur = Duration::from_nanos(u64::try_from(nanos).unwrap_or(u64::MAX));
            self.decision_wall_time.add_duration(dur);
        }
        self.tx.send_replace(inner.phase);
        decision
    }

    /// Returns whether dynamic-filter discharge has started or completed for
    /// this generation (`SampleRight` -> `ReleasingFilter` -> `SwapRight`).
    ///
    /// While `false`, partitions stay attached to the accumulator so a
    /// terminal `KeepLeft` decision publishes the real dynamic filter once
    /// the planned build completes. Once `true`, the filter has been (or is
    /// being) discharged to `lit(true)` and completed; partitions detach.
    pub(super) fn is_filter_released(&self) -> bool {
        self.inner.lock().filter_released
    }

    /// Synchronously claims an exclusive adaptive ticket for `partition`.
    /// Must be called before opening child streams.
    ///
    /// A duplicate `execute(p)` call — the partition's slot is already
    /// claimed by the original stream, or the partition index is out of
    /// range — must never own that partition's accumulator slot
    /// (`BuildReportHandle`): only the original stream reports or
    /// cancels the slot, so dropping a duplicate can never `cancel_pending()`
    /// the original's slot and prematurely settle it. Duplicates therefore
    /// take the detached stock path (`Claim::StockDetached`) even while the
    /// filter is still live.
    pub(super) fn claim(self: &Arc<Self>, partition: usize) -> Claim {
        let mut inner = self.inner.lock();
        inner.first_claim_at.get_or_insert_with(Instant::now);
        // A duplicate claim (slot already claimed, or no such slot) never
        // owns the accumulator slot for this partition.
        let mut duplicate = false;
        if !matches!(inner.phase, Phase::Decided(_)) {
            match inner.claimed.get_mut(partition) {
                Some(slot) if !*slot => {
                    *slot = true;
                    return Claim::Adaptive(Ticket {
                        coordinator: Arc::clone(self),
                    });
                }
                _ => {
                    duplicate = true;
                    self.transition_to_decided_locked(
                        &mut inner,
                        Decision::KeepLeft(Reason::Duplicate),
                    );
                }
            }
        } else if inner.claimed.get(partition).copied().unwrap_or(false) {
            // The phase already reached a terminal decision, but this
            // partition's slot was claimed by the original stream:
            // this late `execute(p)` is a duplicate of it.
            duplicate = true;
        }

        if inner.filter_released || duplicate {
            Claim::StockDetached
        } else if let Some(slot) = inner.claimed.get_mut(partition) {
            *slot = true;
            Claim::Stock
        } else {
            Claim::StockDetached
        }
    }

    /// Returns the last published phase from the watch channel.
    pub(super) fn phase(&self) -> Phase {
        *self.tx.borrow()
    }

    /// Subscribes to phase updates published by this coordinator.
    pub(super) fn subscribe(&self) -> watch::Receiver<Phase> {
        self.tx.subscribe()
    }

    fn record_batch_locked(
        &self,
        inner: &mut Inner,
        side: JoinSide,
        bytes: usize,
        rows: usize,
    ) -> Result<PendingAdmission> {
        let admission = match (inner.phase, side) {
            (Phase::SampleLeft, JoinSide::Left) => {
                inner.l.add(bytes, rows);
                debug_assert!(!inner.filter_released);
                match self.left_overflow(&inner.l) {
                    Some(LeftOverflow::Bytes) => {
                        inner.phase = Phase::RetainingLeft;
                        self.tx.send_replace(inner.phase);
                        PendingAdmission::LeftCrossing(bytes)
                    }
                    Some(LeftOverflow::CountGuard) => {
                        // A count-only guard crossing is not evidence that the
                        // probe side is smaller: keep the planned build side
                        // and its live dynamic filter immediately, without
                        // polling the probe side, unblocking, or discharging
                        // the filter — it stays attached and completes with the
                        // real build-side bounds once the planned build finishes.
                        self.transition_to_decided_locked(
                            inner,
                            Decision::KeepLeft(Reason::LeftGuardReached),
                        );
                        PendingAdmission::Sampled(bytes)
                    }
                    None => PendingAdmission::Sampled(bytes),
                }
            }
            (Phase::SampleRight, JoinSide::Right) => {
                let prospective = Side {
                    bytes: inner.r.bytes.saturating_add(bytes),
                    rows: inner.r.rows.saturating_add(rows),
                    batches: inner.r.batches.saturating_add(1),
                    done: inner.r.done,
                };
                if self.right_over(&prospective) {
                    // Commit the fallback before attempting to store this batch.
                    self.transition_to_decided_locked(
                        inner,
                        Decision::KeepLeft(Reason::RightCrossed),
                    );
                    PendingAdmission::Uncounted
                } else {
                    inner.r = prospective;
                    PendingAdmission::Sampled(bytes)
                }
            }
            (Phase::Decided(Decision::SwapRight), JoinSide::Right) => {
                // SwapRight requires right EOF from every partition, including
                // the ticket that still holds this in-flight right poll.
                return Err(internal_datafusion_err!(
                    "late right batch observed after SwapRight decision"
                ));
            }
            _ => PendingAdmission::Uncounted,
        };
        Ok(admission)
    }

    /// Settles every accumulator slot, publishes the permissive `lit(true)`,
    /// and completes the still-live dynamic filter: all `P` slots canceled,
    /// finalization and `mark_complete()` included.
    fn discharge_accumulator(&self) {
        #[cfg(test)]
        {
            let hook = self.before_filter_release_hook.lock().clone();
            if let Some(hook) = hook {
                hook();
            }
        }
        if let Some(acc) = self.accumulator.upgrade() {
            acc.cancel_all_partitions_and_wait();
        }
    }

    /// Only a successfully retained left crossing can start probe sampling.
    /// If another ticket abandoned sampling during retention, preserve that
    /// decision and let the planned build complete the still-blocked filter.
    fn finish_admission(&self, admission: PendingAdmission) -> Option<usize> {
        match admission {
            PendingAdmission::LeftCrossing(bytes) => {
                let mut inner = self.inner.lock();
                if inner.phase == Phase::RetainingLeft {
                    inner.phase = Phase::SampleRight;
                    self.tx.send_replace(inner.phase);
                    drop(inner);
                    if let Some(acc) = self.accumulator.upgrade() {
                        acc.unblock_filter();
                    }
                }
                Some(bytes)
            }
            PendingAdmission::Sampled(bytes) => Some(bytes),
            PendingAdmission::Uncounted => None,
        }
    }

    /// Deferred-finalization discharge on the final right EOF: settle every
    /// accumulator slot, publish the permissive `lit(true)`, and complete the
    /// still-live dynamic filter *before* committing `SwapRight`.
    ///
    /// Liveness, not strictness, is why this ordering is required: every
    /// partition detaches from the accumulator on `SwapRight`, so unless all
    /// slots are settled first nobody would ever settle the remaining ones,
    /// the filter could never complete, and `wait_complete()` subscribers
    /// would hang. (`lit(true)` is the only publishable predicate because the
    /// planned right side becomes the build, so no predicate can be derived
    /// from it.)
    ///
    /// The caller must have already set `filter_released = true` and published
    /// `ReleasingFilter` under the lock (parking peers) before calling this;
    /// this method must run with the coordinator lock released because
    /// `cancel_all_partitions_and_wait()` blocks until finalization completes.
    /// After the discharge, re-lock and commit `SwapRight` only if no terminal
    /// decision (`Abandoned`/`Duplicate`/…) was reached concurrently during
    /// the release window.
    fn discharge_filter_then_decide_swap_right(&self) {
        self.discharge_accumulator();
        let mut inner = self.inner.lock();
        if inner.phase == Phase::ReleasingFilter {
            self.transition_to_decided_locked(&mut inner, Decision::SwapRight);
        }
    }

    /// Admits a batch returned by an in-flight child poll.
    ///
    /// The sampling decision and memory accounting are deliberately separate:
    /// whether a batch counts toward the decision depends only on the
    /// coordinator phase and budget, while every retained batch goes through
    /// the same reserved-or-single-batch-spilled path.
    ///
    /// While the coordinator is still in `side`'s sampling phase, this records
    /// the batch on the coordinator and counts it in the sampled-byte
    /// metrics. Two kinds of batches are retained without counting toward the
    /// sampling decision or the metrics:
    ///
    /// * For the planned probe (right) side in `SampleRight`, the prospective
    ///   join-wide totals (this batch's incremental unique backing buffer
    ///   bytes, its row charge, and the batch count) are evaluated under the
    ///   coordinator lock BEFORE any reservation attempt, so a batch that
    ///   crosses the probe budget publishes `KeepLeft(RightCrossed)` first and
    ///   a failing reservation can never preempt that fallback decision.
    /// * A batch returning from an in-flight poll after the coordinator left
    ///   this side's sampling phase (for example, another partition already
    ///   transitioned it). Its final role may be unknown, so it is excluded
    ///   from decision totals and metrics but still retained for exact-order
    ///   replay.
    ///
    /// Retention happens outside the coordinator lock: a batch that fits the
    /// side's reservation is appended charged (committing its buffer addresses
    /// to the side's `RecordBatchMemoryCounter` only after the reservation
    /// succeeds); otherwise only that trailing batch is written to a spill
    /// file and just the file handle is retained, dropping the `RecordBatch`
    /// so its backing allocation is released immediately. Ordinary in-phase
    /// sampled-prefix batches (in-budget left samples and under-budget right
    /// samples) count toward decision totals before storage, so they are
    /// strictly reserved: spilling them would let repeated zero-copy slices of
    /// one allocation inflate decision bytes without committing addresses,
    /// so a batch that does not fit fails with the original reservation
    /// error. Only a crossing batch (the left byte-threshold winner or a
    /// right probe-budget crosser, whose decision or phase transition is
    /// already published under the lock) or a late post-phase-change batch
    /// (excluded from decision totals) may spill; its write runs on the
    /// blocking pool through [`Ticket::poll_admission`] so it never blocks
    /// the async worker polling the join.
    ///
    /// When the planned left side first exceeds the byte threshold in
    /// `SampleLeft`, peers park in `RetainingLeft` until the winner secures
    /// its batch. Publishing `SampleRight` any earlier lets a probe batch
    /// reserve first and starve the planned build on `KeepLeft`. An error or
    /// drop abandons sampling through normal stream cleanup instead; neither
    /// crossing nor abandonment discharges the filter.
    pub(super) fn admit_batch(
        &self,
        side: JoinSide,
        buf: &mut SideBuf,
        batch: RecordBatch,
    ) -> Result<Admission> {
        if side == JoinSide::None {
            return Ok(Admission::Done(None));
        }
        let rows = batch.num_rows();
        // Prospective incremental unique backing bytes, evaluated without
        // mutating the side's counter so a failed or spilled batch never
        // leaks buffer addresses into it (later batches sharing those
        // buffers must never under-charge).
        let bytes = buf.counter.peek_batch(&batch);

        // Decide under the coordinator lock, before any reservation attempt,
        // so a failing reservation can never preempt the sampling decision.
        let admission =
            self.record_batch_locked(&mut self.inner.lock(), side, bytes, rows)?;
        let mode = match admission {
            PendingAdmission::Sampled(_) => RetainMode::ReservedOnly,
            PendingAdmission::LeftCrossing(_) | PendingAdmission::Uncounted => {
                RetainMode::ReservedOrSpilled
            }
        };
        match buf.begin_retain(batch, bytes, mode, admission)? {
            RetainOutcome::Retained => {
                Ok(Admission::Done(self.finish_admission(admission)))
            }
            RetainOutcome::Spilling => Ok(Admission::Spilling {}),
        }
    }

    /// Drives an in-flight single-batch spill write for `buf` to completion,
    /// outside the coordinator lock. On success the spill file handle is
    /// retained in exact per-partition arrival order and `Some(bytes)` counts
    /// the batch toward its side's sampled-byte metrics; on failure the error
    /// is propagated for the caller to fail the stream.
    pub(super) fn poll_admission(
        &self,
        buf: &mut SideBuf,
        cx: &mut Context<'_>,
    ) -> Poll<Result<Option<usize>>> {
        let Some(admission) = buf.pending_admission() else {
            return Poll::Ready(Ok(None));
        };
        ready!(buf.poll_pending_spill(cx))?;
        Poll::Ready(Ok(self.finish_admission(admission)))
    }

    /// Records a sampled batch directly (used by coordinator unit tests).
    #[cfg(test)]
    pub(super) fn on_batch(&self, side: JoinSide, bytes: usize, rows: usize) {
        let admission = self
            .record_batch_locked(&mut self.inner.lock(), side, bytes, rows)
            .unwrap();
        self.finish_admission(admission);
    }

    /// Records EOF for one partition on `side`.
    ///
    /// When the final partition hits `Right` EOF in `SampleRight`, the
    /// dynamic filter is still live (deferred finalization), so this partition
    /// parks peers in `ReleasingFilter`, discharges and completes the filter
    /// (`lit(true)`) outside the lock, and only then commits `SwapRight` —
    /// unless a terminal decision (`Abandoned`/`Duplicate`/…) was reached
    /// concurrently during the release window. The discharge must complete
    /// before the commit because every partition detaches from the
    /// accumulator on `SwapRight`; settling all slots first is what guarantees
    /// the filter completes and `wait_complete()` subscribers wake.
    pub(super) fn on_eof(&self, side: JoinSide) {
        let mut inner = self.inner.lock();
        match side {
            JoinSide::Left => {
                inner.l.done += 1;
                if inner.phase == Phase::SampleLeft {
                    // `filter_released` is only set in the `SampleRight` ->
                    // `ReleasingFilter` transition, and the phase never
                    // returns to `SampleLeft`, so it is always false here.
                    debug_assert!(!inner.filter_released);
                    if inner.l.done == self.p {
                        self.transition_to_decided_locked(
                            &mut inner,
                            Decision::KeepLeft(Reason::LeftSmall),
                        );
                    }
                }
            }
            JoinSide::Right => {
                inner.r.done += 1;
                if inner.phase == Phase::SampleRight && inner.r.done == self.p {
                    debug_assert!(
                        !inner.filter_released,
                        "filter_released must stay false while SampleRight is live"
                    );
                    // The dynamic filter is still live: the final-EOF
                    // partition owns its discharge. Park peers in
                    // `ReleasingFilter` while the accumulator finalizes —
                    // every partition detaches from the accumulator on
                    // `SwapRight`, so settling all slots first is what
                    // guarantees the filter completes (as `lit(true)`) and
                    // `wait_complete()` subscribers wake — then run the
                    // discharge with the lock released (it blocks until
                    // finalization completes).
                    inner.filter_released = true;
                    inner.phase = Phase::ReleasingFilter;
                    self.tx.send_replace(Phase::ReleasingFilter);
                    drop(inner);
                    self.discharge_filter_then_decide_swap_right();
                }
            }
            JoinSide::None => {}
        }
    }

    /// Transitions to `Decided(KeepLeft(reason))` if not already decided,
    /// returning the terminal decision. Idempotent.
    pub(super) fn abandon(&self, reason: Reason) -> Decision {
        let mut inner = self.inner.lock();
        self.transition_to_decided_locked(&mut inner, Decision::KeepLeft(reason))
    }
}

/// Result of starting the admission of one child batch.
#[derive(Debug)]
pub(super) enum Admission {
    /// Admission finished: `Some(bytes)` counts the batch toward its side's
    /// sampled-byte metrics.
    Done(Option<usize>),
    /// The trailing batch did not fit its side's reservation, so its
    /// single-batch spill write is running on the blocking pool. Drive it to
    /// completion with [`Ticket::poll_admission`] before admitting any
    /// further batch (per-partition retained batches must keep exact arrival
    /// order).
    Spilling {},
}

/// Exclusive per-partition RAII ticket into an [`AdaptiveBuildCoordinator`].
///
/// Dropping a ticket before a terminal decision abandons adaptive sampling
/// so sibling partitions never strand.
pub(super) struct Ticket {
    coordinator: Arc<AdaptiveBuildCoordinator>,
}

impl Ticket {
    pub(super) fn phase(&self) -> Phase {
        self.coordinator.phase()
    }

    pub(super) fn subscribe(&self) -> watch::Receiver<Phase> {
        self.coordinator.subscribe()
    }

    pub(super) fn is_filter_released(&self) -> bool {
        self.coordinator.is_filter_released()
    }

    pub(super) fn admit_batch(
        &self,
        side: JoinSide,
        buf: &mut SideBuf,
        batch: RecordBatch,
    ) -> Result<Admission> {
        self.coordinator.admit_batch(side, buf, batch)
    }

    /// Drives an in-flight single-batch spill write for `buf` to completion
    /// (see [`AdaptiveBuildCoordinator::poll_admission`]).
    pub(super) fn poll_admission(
        &self,
        buf: &mut SideBuf,
        cx: &mut Context<'_>,
    ) -> Poll<Result<Option<usize>>> {
        self.coordinator.poll_admission(buf, cx)
    }

    #[cfg(test)]
    pub(super) fn on_batch(&self, side: JoinSide, bytes: usize, rows: usize) {
        self.coordinator.on_batch(side, bytes, rows);
    }

    pub(super) fn on_eof(&self, side: JoinSide) {
        self.coordinator.on_eof(side);
    }

    pub(super) fn abandon(&self, reason: Reason) -> Decision {
        self.coordinator.abandon(reason)
    }

    #[cfg(test)]
    pub(super) fn run_before_watch_build_hook(&self) {
        self.coordinator.run_before_watch_build_hook();
    }
}

impl Drop for Ticket {
    fn drop(&mut self) {
        // Also wakes peers parked in RetainingLeft if the winner's spill
        // was canceled. Surviving builds still own their filter reports.
        self.coordinator.abandon(Reason::Abandoned);
    }
}

/// Pre-sampled batches, deduplicating memory counter, and already-grown
/// reservation handed into `collect_left_input`.
pub(super) struct BuildPrefix {
    pub(super) batches: Vec<RecordBatch>,
    pub(super) counter: RecordBatchMemoryCounter,
    pub(super) reservation: MemoryReservation,
}

impl BuildPrefix {
    pub(super) fn empty(reservation: MemoryReservation) -> Self {
        Self {
            batches: Vec::new(),
            counter: RecordBatchMemoryCounter::new(),
            reservation,
        }
    }
}

/// One retained sampled batch, in arrival order: either still held in
/// memory with its unique backing bytes charged to the side's
/// [`MemoryReservation`], or written to a single-batch spill file so only the
/// file handle is retained.
pub(super) enum RetainedBatch {
    /// Held in memory. Its unique backing buffer addresses are committed to
    /// the side's `RecordBatchMemoryCounter` and charged to `res`.
    Reserved(RecordBatch),
    /// Written to its own spill file; the `RecordBatch` and its backing
    /// allocation were dropped immediately after the write. Replay decodes
    /// it on demand after the reserved prefix.
    Spilled(Arc<dyn SpillFile>),
}

/// Message used when spilling a single retained sampled batch to disk.
const RETAINED_BATCH_SPILL_REQUEST: &str = "HashJoinExec adaptive sampling spill";

/// Whether a trailing batch that does not fit its side's reservation may be
/// written to a single-batch spill file, or must fail with the original
/// reservation error.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(super) enum RetainMode {
    /// Reserved-or-error: ordinary in-phase sampled-prefix admission. The
    /// batch's prospective bytes are already committed to decision totals, so
    /// it must never spill: a spilled batch's buffer addresses are never
    /// committed to the counter, which would let a later zero-copy slice of
    /// the same allocation re-charge decision bytes.
    ReservedOnly,
    /// Reserved-or-spilled: a crossing batch (the left byte-threshold winner
    /// or a right probe-budget crosser, whose sampling decision was already
    /// published) or a batch returned from an in-flight poll after its
    /// side's sampling phase ended (excluded from decision totals). Spilling
    /// these can never inflate the sampling decision.
    ReservedOrSpilled,
}

/// What to publish once a sampled batch is retained (including after a spill).
#[derive(Debug, Clone, Copy)]
pub(super) enum PendingAdmission {
    /// Count incremental sampled bytes; these batches must be reserved.
    Sampled(usize),
    /// Count sampled bytes and enter `SampleRight` unless already decided.
    LeftCrossing(usize),
    /// A crossing probe batch or a late batch: replay only.
    Uncounted,
}

/// In-flight single-batch spill write for a trailing retained batch.
struct PendingSpill {
    /// Admission metadata for the spilled trailing batch.
    admission: PendingAdmission,
    /// The not-yet-started spill payload, shared with the blocking closure
    /// (which claims it only when a blocking worker actually starts the
    /// write) so the stream keeps owning the batch: dropping the
    /// [`PendingSpill`] reclaims it immediately instead of leaving it
    /// captured by an aborted write task still sitting in the blocking
    /// queue behind busy blocking workers.
    queued: Arc<Mutex<Option<RecordBatch>>>,
    /// Blocking write task. Dropping it aborts a not-yet-started write, while
    /// a finished (or already-running) write's spill file is cleaned up
    /// through its RAII handle once the task result is dropped by the runtime.
    task: SpawnedTask<Result<Option<Arc<dyn SpillFile>>>>,
}

impl Drop for PendingSpill {
    fn drop(&mut self) {
        // Cancelled while the write had not started (or had not claimed the
        // payload yet): reclaim the queued batch immediately so its backing
        // allocation is freed even while the aborted write task still sits in
        // Tokio's blocking queue behind busy blocking workers. A write that
        // already claimed the batch keeps it until it finishes, and its file
        // result is released through the task's RAII cleanup.
        drop(self.queued.lock().take());
    }
}

/// Outcome of starting the retention of one admitted batch.
#[derive(Debug, PartialEq, Eq)]
pub(super) enum RetainOutcome {
    /// Retention finished: appended charged. A spilled batch always resolves
    /// through [`RetainOutcome::Spilling`] instead.
    Retained,
    /// The single-batch spill write is in flight; drive it with
    /// [`SideBuf::poll_pending_spill`].
    Spilling,
}

/// Per-side sample buffer holding retained batches and their reserved memory.
pub(super) struct SideBuf {
    /// Retained batches in arrival order: charged in-memory batches plus
    /// single-batch spill files for batches that did not fit the reservation
    /// (crossing batches and batches returned from in-flight polls after
    /// their side's sampling phase ended).
    pub(super) retained: VecDeque<RetainedBatch>,
    pub(super) counter: RecordBatchMemoryCounter,
    pub(super) res: MemoryReservation,
    /// Spill manager used to retain a batch that does not fit `res` and to
    /// replay spilled batches on demand.
    pub(super) spill: SpillManager,
    /// In-flight single-batch spill write for the trailing batch, if any: it
    /// must complete (or fail) before any further batch is admitted so
    /// retained batches keep exact arrival order.
    pending_spill: Option<PendingSpill>,
    pub(super) eof: bool,
    pub(super) err: Option<DataFusionError>,
}

impl SideBuf {
    pub(super) fn new(res: MemoryReservation, spill: SpillManager) -> Self {
        Self {
            retained: VecDeque::new(),
            counter: RecordBatchMemoryCounter::new(),
            res,
            spill,
            pending_spill: None,
            eof: false,
            err: None,
        }
    }

    /// Begins retaining `batch`: appends it charged to the reservation when
    /// its incremental unique backing bytes (peeked by the caller as `bytes`)
    /// fit, or writes only this batch to a spill file and retains just the
    /// file handle otherwise (only when `mode` allows spilling).
    ///
    /// Buffer addresses are committed to `counter` only after the reservation
    /// succeeds — and unconditionally, outside any `debug_assert_eq!`, so
    /// release builds commit them too — so later zero-copy slices of the same
    /// allocation dedup to zero instead of being charged in full again. A
    /// failed or spilled batch never leaks addresses into the counter:
    /// later batches sharing its backing buffers must never silently
    /// under-charge.
    ///
    /// When spilling is allowed but does not fit `res`, the write runs on the
    /// blocking pool (see [`RetainOutcome::Spilling`]) so it never blocks the
    /// async worker polling the join; when the disk manager is disabled (or
    /// the write fails), a clean resource/I-O error naming the spill attempt
    /// is returned rather than parking the batch off the books.
    pub(super) fn begin_retain(
        &mut self,
        batch: RecordBatch,
        bytes: usize,
        mode: RetainMode,
        admission: PendingAdmission,
    ) -> Result<RetainOutcome> {
        debug_assert!(
            self.pending_spill.is_none(),
            "the previous admission's spill write must be driven to completion before admitting another batch"
        );
        match self.res.try_grow(bytes) {
            Ok(()) => {
                // Commit the batch's buffer addresses to the counter only
                // after the reservation succeeded (so a failed or spilled
                // batch never leaks them), and unconditionally: in release
                // builds too, so later zero-copy slices of the same
                // allocation dedup to zero instead of double-charging.
                let committed = self.counter.count_batch(&batch);
                debug_assert_eq!(committed, bytes);
                self.retained.push_back(RetainedBatch::Reserved(batch));
                Ok(RetainOutcome::Retained)
            }
            Err(err) => match mode {
                // Ordinary in-phase sampled-prefix admission: without a
                // spill there is no honest way to retain this batch, so
                // surface the original pool error instead of parking it
                // off the books (spilling it would let later slices of the
                // same allocation inflate decision bytes).
                RetainMode::ReservedOnly => Err(err),
                // Only this trailing batch goes to disk, outside any
                // coordinator lock; the `RecordBatch` is dropped once the
                // write finishes so its backing allocation is released
                // immediately, and just the spill file handle is retained
                // for on-demand replay after the reserved prefix.
                RetainMode::ReservedOrSpilled => self.start_spill_write(batch, admission),
            },
        }
    }

    /// Offloads the single-batch spill write of a trailing crossing or late
    /// batch to the blocking pool so it never blocks the async worker polling
    /// the join, retaining only the pollable task. The not-yet-started
    /// payload stays owned by the stream: the blocking closure claims it only
    /// when a blocking worker actually starts the write (never holding the
    /// shared lock during I/O), and dropping the [`PendingSpill`] reclaims
    /// it immediately even while the aborted write task still sits in the
    /// blocking queue.
    ///
    /// Outside a Tokio runtime (manually-driven streams) no spill file is
    /// written at all: replaying a local spill file opens it through
    /// `tokio::fs::File::open`, which requires a Tokio runtime, so writing a
    /// file here that could never be read back would strand the stream.
    /// A clean error is returned instead.
    fn start_spill_write(
        &mut self,
        batch: RecordBatch,
        admission: PendingAdmission,
    ) -> Result<RetainOutcome> {
        let spill = self.spill.clone();
        let queued = Arc::new(Mutex::new(Some(batch)));
        let queued_for_task = Arc::clone(&queued);
        let write = move || {
            // Claim the payload when the write actually starts: `None` means
            // the stream was dropped first, so there is nothing to write.
            let Some(batch) = queued_for_task.lock().take() else {
                return Ok(None);
            };
            let file = spill
                .spill_record_batch_and_finish(
                    std::slice::from_ref(&batch),
                    RETAINED_BATCH_SPILL_REQUEST,
                )?
                .ok_or_else(|| {
                    internal_datafusion_err!(
                        "spill manager returned no file for a retained sampled batch"
                    )
                })?;
            // The write finished: the batch (and its backing allocation) is
            // dropped with this closure's frame, leaving just the file
            // handle.
            drop(batch);
            Ok(Some(file))
        };
        if tokio::runtime::Handle::try_current().is_ok() {
            self.pending_spill = Some(PendingSpill {
                admission,
                queued,
                task: SpawnedTask::spawn_blocking(write),
            });
            Ok(RetainOutcome::Spilling)
        } else {
            Err(exec_datafusion_err!(
                "cannot spill a retained sampled batch ({RETAINED_BATCH_SPILL_REQUEST}) \
                 outside a Tokio runtime: replaying the spill file would require one"
            ))
        }
    }

    /// Returns the admission metadata of the in-flight spill write, if any.
    pub(super) fn pending_admission(&self) -> Option<PendingAdmission> {
        self.pending_spill.as_ref().map(|p| p.admission)
    }

    /// Drives the in-flight single-batch spill write to completion. On
    /// success the spill file handle is appended to `retained` in exact
    /// arrival order; on failure nothing is appended and the error is
    /// propagated for the caller to fail the stream. The admission metadata
    /// stays readable through [`Self::pending_admission`] until this returns
    /// `Ready`.
    pub(super) fn poll_pending_spill(
        &mut self,
        cx: &mut Context<'_>,
    ) -> Poll<Result<()>> {
        let Some(pending) = self.pending_spill.as_mut() else {
            return Poll::Ready(Ok(()));
        };
        let joined = match Pin::new(&mut pending.task).poll(cx) {
            Poll::Pending => return Poll::Pending,
            Poll::Ready(joined) => joined,
        };
        // Clear the completed pending admission unconditionally: putting
        // the `take` inside a `debug_assert!` alone would skip it (and leave
        // the completed write task queued) with debug assertions disabled.
        let resolved = self.pending_spill.take();
        debug_assert!(
            resolved.is_some(),
            "the polled pending admission must still be present"
        );
        match joined {
            Ok(Ok(Some(file))) => {
                self.retained.push_back(RetainedBatch::Spilled(file));
                Poll::Ready(Ok(()))
            }
            // The payload was reclaimed by a dropped `PendingSpill` before
            // the write started, so nothing was written. Unreachable through
            // this poll (a live `PendingSpill` keeps the payload queued until
            // the running write claims it), so fail loudly rather than
            // silently losing the batch.
            Ok(Ok(None)) => Poll::Ready(Err(internal_datafusion_err!(
                "spill write for a retained sampled batch was cancelled before it started"
            ))),
            Ok(Err(err)) => Poll::Ready(Err(err)),
            Err(join_err) => {
                if join_err.is_panic() {
                    std::panic::resume_unwind(join_err.into_panic());
                }
                Poll::Ready(Err(internal_datafusion_err!(
                    "spill write for a retained sampled batch was cancelled"
                )))
            }
        }
    }

    /// One-shot test convenience: begins retention of `batch` and, when the
    /// trailing batch is spilled through the blocking pool, awaits the
    /// write to completion.
    #[cfg(test)]
    pub(super) async fn retain_batch(
        &mut self,
        batch: RecordBatch,
        bytes: usize,
        mode: RetainMode,
    ) -> Result<usize> {
        let admission = PendingAdmission::Uncounted;
        if self.begin_retain(batch, bytes, mode, admission)? == RetainOutcome::Spilling {
            let buf = self;
            futures::future::poll_fn(|cx| buf.poll_pending_spill(cx)).await?;
        }
        Ok(bytes)
    }

    /// Returns whether any batches are buffered.
    pub(super) fn has_buffered(&self) -> bool {
        !self.retained.is_empty()
    }

    /// Splits this buffer into a reserved [`BuildPrefix`] and a remainder.
    ///
    /// The leading run of in-memory batches transfers into the charged
    /// `BuildPrefix` together with `counter` and `reservation` (never charged
    /// twice). Anything from the first spilled batch onward replays ahead of
    /// `tail` in exact arrival order so `collect_left_input` reserves freshly
    /// decoded spilled batches normally (or fails cleanly): spilling cannot
    /// make a genuinely oversized build fit. Already-charged trailing
    /// batches dedup to zero incremental bytes through the transferred
    /// counter, so they are not double-charged.
    pub(super) fn into_prefix_and_tail(
        self,
        tail: SendableRecordBatchStream,
    ) -> (BuildPrefix, SendableRecordBatchStream) {
        debug_assert!(
            self.pending_spill.is_none(),
            "an in-flight admission must be resolved before applying a sampling decision"
        );
        let Self {
            mut retained,
            counter,
            res,
            spill,
            ..
        } = self;
        // The leading run of charged in-memory batches (ending at the first
        // spilled batch) transfers into the prefix; the rest is the trailing
        // replay run in exact arrival order.
        let mut prefix_batches = Vec::new();
        while let Some(entry) = retained.pop_front() {
            match entry {
                RetainedBatch::Reserved(batch) => prefix_batches.push(batch),
                RetainedBatch::Spilled(_) => {
                    retained.push_front(entry);
                    break;
                }
            }
        }
        let prefix = BuildPrefix {
            batches: prefix_batches,
            counter,
            reservation: res,
        };
        let tail = if retained.is_empty() {
            tail
        } else {
            Box::pin(TrailingBuildStream::new(retained, spill, tail))
        };
        (prefix, tail)
    }

    /// Consumes this buffer into the replay state used by [`ReplayStream`].
    fn into_replay(self) -> (RetainedReplay, MemoryReservation, Option<DataFusionError>) {
        debug_assert!(
            self.pending_spill.is_none(),
            "an in-flight admission must be resolved before replaying a sampled prefix"
        );
        let Self {
            retained,
            spill,
            res,
            err,
            ..
        } = self;
        (
            RetainedReplay {
                retained,
                spill,
                active_decode: None,
            },
            res,
            err,
        )
    }
}

/// Ordered retained-batch replay state shared by [`ReplayStream`] (probe-side
/// prefix replay with its reservation) and [`TrailingBuildStream`] (build-side
/// trailing replay ahead of a live tail): charged in-memory batches are
/// yielded directly while single-batch spill files are decoded on demand, in
/// exact arrival order.
struct RetainedReplay {
    retained: VecDeque<RetainedBatch>,
    spill: SpillManager,
    /// Decode stream for the spill file currently being replayed, if any.
    active_decode: Option<SendableRecordBatchStream>,
}

impl RetainedReplay {
    fn new(retained: VecDeque<RetainedBatch>, spill: SpillManager) -> Self {
        Self {
            retained,
            spill,
            active_decode: None,
        }
    }

    /// Returns whether any charged in-memory batches remain queued.
    fn has_reserved(&self) -> bool {
        self.retained
            .iter()
            .any(|b| matches!(b, RetainedBatch::Reserved(_)))
    }

    /// Polls the next retained batch in exact arrival order: the active spill
    /// decode stream first, then the queue (charged batches yielded directly,
    /// spilled batches decoded on demand). Returns `Ready(None)` once every
    /// retained batch has been yielded.
    fn poll_next_retained(
        &mut self,
        cx: &mut Context<'_>,
    ) -> Poll<Option<Result<RecordBatch>>> {
        loop {
            if let Some(decode) = self.active_decode.as_mut() {
                match ready!(decode.poll_next_unpin(cx)) {
                    Some(item) => return Poll::Ready(Some(item)),
                    None => self.active_decode = None,
                }
            }
            match self.retained.pop_front() {
                Some(RetainedBatch::Reserved(batch)) => {
                    return Poll::Ready(Some(Ok(batch)));
                }
                Some(RetainedBatch::Spilled(file)) => {
                    match self.spill.read_spill_as_stream_unbuffered(file, None) {
                        Ok(decode) => self.active_decode = Some(decode),
                        Err(err) => return Poll::Ready(Some(Err(err))),
                    }
                }
                None => return Poll::Ready(None),
            }
        }
    }

    /// Makes the replay terminal after a failure: drops the active decoder
    /// (releasing its spill-file handle) and every still-queued retained
    /// batch (releasing any remaining spill-file handles) so a caller that
    /// keeps the errored stream alive holds no spill files.
    fn fail(&mut self) {
        self.active_decode = None;
        self.retained.clear();
    }
}

/// Replays trailing retained batches (charged in memory or spilled to disk)
/// ahead of `tail` so `collect_left_input` counts and reserves them into the
/// build side like ordinary build input.
struct TrailingBuildStream {
    replay: RetainedReplay,
    tail: SendableRecordBatchStream,
}

impl TrailingBuildStream {
    fn new(
        trailing: VecDeque<RetainedBatch>,
        spill: SpillManager,
        tail: SendableRecordBatchStream,
    ) -> Self {
        Self {
            replay: RetainedReplay::new(trailing, spill),
            tail,
        }
    }
}

impl RecordBatchStream for TrailingBuildStream {
    fn schema(&self) -> SchemaRef {
        self.tail.schema()
    }
}

impl Stream for TrailingBuildStream {
    type Item = Result<RecordBatch>;

    fn poll_next(
        mut self: Pin<&mut Self>,
        cx: &mut Context<'_>,
    ) -> Poll<Option<Self::Item>> {
        match self.replay.poll_next_retained(cx) {
            // A spill-read failure is terminal for the replay: drop the
            // failed decoder and every still-queued retained batch so a
            // caller that keeps the errored stream alive holds no spill
            // files, and surface the error to `collect_left_input`.
            Poll::Ready(Some(Err(err))) => {
                self.replay.fail();
                Poll::Ready(Some(Err(err)))
            }
            Poll::Ready(Some(item)) => Poll::Ready(Some(item)),
            Poll::Pending => Poll::Pending,
            Poll::Ready(None) => self.tail.poll_next_unpin(cx),
        }
    }
}

/// Arguments needed to start `collect_left_input` once sampling decides.
pub(super) struct DeferredBuildArgs {
    pub(super) config: Arc<ConfigOptions>,
    pub(super) array_map_created_count: Count,
}

/// Stream-local state held while in `HashJoinStreamState::AdaptiveSample`.
pub(super) struct AdaptiveState {
    pub(super) h: Ticket,
    pub(super) rx: watch::Receiver<Phase>,
    pub(super) left: SendableRecordBatchStream,
    pub(super) lb: SideBuf,
    pub(super) rb: SideBuf,
    pub(super) wait: Option<(Phase, BoxFuture<'static, ()>)>,
    pub(super) on_left: Vec<PhysicalExprRef>,
    pub(super) build_args: DeferredBuildArgs,
    pub(super) entered_sample_right: bool,
    pub(super) metrics: AdaptiveMetrics,
}

/// Replays a sampled [`SideBuf`] prefix (reserved batches, spilled trailing
/// batches, and an optional stashed error) before streaming the remaining
/// tail.
///
/// Holds the entire prefix [`MemoryReservation`] until the last charged batch
/// is yielded (or the stream is dropped) so shared backing buffers across
/// sliced batches are never undercharged mid-drain; spilled trailing batches
/// retain only file handles, so they are decoded on demand after the reserved
/// prefix, before any stashed error or the live tail.
pub(super) struct ReplayStream {
    queue: RetainedReplay,
    /// Prefix reservation held until the last charged batch is yielded (or
    /// the stream is dropped).
    res: MemoryReservation,
    /// Stashed error from the sampled child, replayed after the prefix.
    err: Option<DataFusionError>,
    tail: SendableRecordBatchStream,
}

impl ReplayStream {
    pub(super) fn new(prefix: SideBuf, tail: SendableRecordBatchStream) -> Self {
        let (queue, res, err) = prefix.into_replay();
        Self {
            queue,
            res,
            err,
            tail,
        }
    }

    /// Frees the prefix reservation once no retained batch still pins
    /// charged backing buffers (spilled trailing batches retain only file
    /// handles), so shared backing buffers across sliced batches are never
    /// under-charged mid-drain.
    fn free_reservation_if_drained(&mut self) {
        if self.res.size() > 0 && !self.queue.has_reserved() {
            self.res.free();
        }
    }
}

impl RecordBatchStream for ReplayStream {
    fn schema(&self) -> SchemaRef {
        self.tail.schema()
    }
}

impl Stream for ReplayStream {
    type Item = Result<RecordBatch>;

    fn poll_next(
        mut self: Pin<&mut Self>,
        cx: &mut Context<'_>,
    ) -> Poll<Option<Self::Item>> {
        match self.queue.poll_next_retained(cx) {
            Poll::Ready(Some(Ok(batch))) => {
                // Keep the prefix reservation alive until no retained batch
                // still pins charged backing buffers.
                self.free_reservation_if_drained();
                return Poll::Ready(Some(Ok(batch)));
            }
            Poll::Ready(Some(Err(err))) => {
                // A spill-read failure is terminal for the replay: drop the
                // failed decoder (releasing its file handle), every
                // still-queued retained batch, and the tail, and free the
                // prefix reservation immediately instead of keeping them
                // alive until the caller drops the errored stream.
                self.queue.fail();
                self.res.free();
                let schema = self.tail.schema();
                self.tail = Box::pin(EmptyRecordBatchStream::new(schema));
                return Poll::Ready(Some(Err(err)));
            }
            Poll::Pending => return Poll::Pending,
            Poll::Ready(None) => {}
        }

        if let Some(err) = self.err.take() {
            // The queue is fully drained here, so nothing still pins charged
            // backing buffers; free the whole prefix reservation.
            self.res.free();
            let schema = self.tail.schema();
            self.tail = Box::pin(EmptyRecordBatchStream::new(schema));
            return Poll::Ready(Some(Err(err)));
        }

        self.free_reservation_if_drained();
        self.tail.poll_next_unpin(cx)
    }
}

/// Bounded synchronization gate for concurrency tests.
#[cfg(test)]
#[derive(Debug)]
pub(super) struct TestGate {
    open: Mutex<bool>,
    cvar: parking_lot::Condvar,
}

#[cfg(test)]
impl TestGate {
    pub(super) fn new() -> Arc<Self> {
        Arc::new(Self {
            open: Mutex::new(false),
            cvar: parking_lot::Condvar::new(),
        })
    }

    pub(super) fn open(&self) {
        let mut open = self.open.lock();
        *open = true;
        self.cvar.notify_all();
    }

    pub(super) fn wait_timeout(&self, timeout: Duration) -> bool {
        let deadline = Instant::now() + timeout;
        let mut open = self.open.lock();
        while !*open {
            let remaining = deadline.saturating_duration_since(Instant::now());
            if remaining.is_zero() || self.cvar.wait_for(&mut open, remaining).timed_out()
            {
                return *open;
            }
        }
        true
    }
}

/// Unconditionally opens a [`TestGate`] on drop so assertion panics never leave
/// worker threads wedged.
#[cfg(test)]
pub(super) struct GateReleaseGuard(pub(super) Arc<TestGate>);

#[cfg(test)]
impl Drop for GateReleaseGuard {
    fn drop(&mut self) {
        self.0.open();
    }
}

/// Installs a pre-release pause hook on `coord` that opens the returned
/// `entered` gate on entry and blocks until the returned [`GateReleaseGuard`]
/// is dropped (bounded by `timeout`).
#[cfg(test)]
pub(super) fn install_filter_release_pause(
    coord: &AdaptiveBuildCoordinator,
    timeout: Duration,
) -> (Arc<TestGate>, GateReleaseGuard) {
    let entered = TestGate::new();
    let release = TestGate::new();
    let entered_hook = Arc::clone(&entered);
    let release_hook = Arc::clone(&release);
    coord.set_before_filter_release_hook(Some(Arc::new(move || {
        entered_hook.open();
        assert!(
            release_hook.wait_timeout(timeout),
            "filter release hook timed out waiting to be released"
        );
    })));
    (entered, GateReleaseGuard(release))
}

#[cfg(test)]
mod tests {
    use super::*;

    use crate::joins::hash_join::shared_bounds::{
        completed_partitions_for_test, make_partitioned_accumulator_for_test,
    };

    const GATE_TIMEOUT: Duration = Duration::from_secs(5);

    fn make_coordinator(
        p: usize,
        cap: usize,
        batch_size: usize,
    ) -> (
        Arc<SharedBuildAccumulator>,
        Arc<AdaptiveBuildCoordinator>,
        ExecutionPlanMetricsSet,
    ) {
        let acc = Arc::new(make_partitioned_accumulator_for_test(p));
        let metrics = ExecutionPlanMetricsSet::new();
        let coord = AdaptiveBuildCoordinator::new(p, cap, batch_size, &acc, &metrics);
        (acc, coord, metrics)
    }

    fn ticket(coord: &Arc<AdaptiveBuildCoordinator>, partition: usize) -> Ticket {
        let Claim::Adaptive(t) = coord.claim(partition) else {
            panic!("expected adaptive ticket for partition {partition}");
        };
        t
    }

    fn metric_sum(metrics: &ExecutionPlanMetricsSet, name: &str) -> usize {
        metrics
            .clone_inner()
            .sum_by_name(name)
            .map(|v| v.as_usize())
            .unwrap_or(0)
    }

    #[test]
    fn coordinator_eof_then_cross_and_cross_then_eof() {
        let (acc, coord, metrics) = make_coordinator(2, 100, 10);
        let t0 = ticket(&coord, 0);
        let t1 = ticket(&coord, 1);
        t0.on_batch(JoinSide::Left, 40, 2);
        t0.on_eof(JoinSide::Left);
        assert_eq!(coord.phase(), Phase::SampleLeft);
        assert!(!coord.is_filter_released());
        assert!(!acc.is_filter_complete_for_test());

        // Crossing the left cap unblocks the dynamic filter (deferred
        // finalization) without discharging or completing it: a later
        // KeepLeft decision still publishes the real filter.
        t1.on_batch(JoinSide::Left, 70, 2);
        assert_eq!(coord.phase(), Phase::SampleRight);
        assert!(!coord.is_filter_released());
        assert!(acc.is_filter_unblocked_or_complete_for_test());
        assert!(!acc.is_filter_complete_for_test());
        assert_eq!(completed_partitions_for_test(&acc), 0);

        t0.on_batch(JoinSide::Right, 60, 2);
        assert_eq!(coord.phase(), Phase::SampleRight);
        t1.on_batch(JoinSide::Right, 50, 2);
        assert_eq!(
            coord.phase(),
            Phase::Decided(Decision::KeepLeft(Reason::RightCrossed))
        );
        // RightCrossed keeps the filter live: the real filter is published
        // once the planned build completes (by the accumulator, not here).
        assert!(!coord.is_filter_released());
        assert!(!acc.is_filter_complete_for_test());
        assert_eq!(completed_partitions_for_test(&acc), 0);
        assert_eq!(
            metric_sum(&metrics, "adaptive_decision_reason_right_crossed"),
            1
        );
        assert!(metric_sum(&metrics, "adaptive_decision_wall_time") > 0);

        // Left EOFs after entering SampleRight do not alter the sampling phase.
        let (acc2, coord2, metrics2) = make_coordinator(2, 100, 10);
        let a0 = ticket(&coord2, 0);
        let a1 = ticket(&coord2, 1);
        a0.on_batch(JoinSide::Left, 150, 3);
        assert_eq!(coord2.phase(), Phase::SampleRight);
        assert!(acc2.is_filter_unblocked_or_complete_for_test());
        assert!(!acc2.is_filter_complete_for_test());
        a0.on_eof(JoinSide::Left);
        a1.on_eof(JoinSide::Left);
        assert_eq!(coord2.phase(), Phase::SampleRight);

        // SwapRight requires EOF from every partition before any right-side
        // sampling limit is crossed. Effective probe bytes include the per-row
        // hash-entry estimate: 68 sampled bytes + 2 rows * 16 B = 100 == cap,
        // exercising the exact equality boundary with a nonzero row charge.
        a0.on_batch(JoinSide::Right, 20, 1);
        a0.on_eof(JoinSide::Right);
        assert_eq!(coord2.phase(), Phase::SampleRight);
        a1.on_batch(JoinSide::Right, 48, 1);
        assert!(!coord2.is_filter_released());
        a1.on_eof(JoinSide::Right);
        // The final right EOF discharges all accumulator slots and completes
        // the filter with `lit(true)` *before* committing `SwapRight`.
        assert_eq!(coord2.phase(), Phase::Decided(Decision::SwapRight));
        assert!(coord2.is_filter_released());
        assert!(acc2.is_filter_complete_for_test());
        assert_eq!(completed_partitions_for_test(&acc2), 2);
        assert_eq!(
            metric_sum(&metrics2, "adaptive_decision_reason_swap_right"),
            1
        );
        assert!(metric_sum(&metrics2, "adaptive_decision_wall_time") > 0);
    }

    #[test]
    fn coordinator_last_eof_within_cap_keeps_left() {
        let (acc, coord, metrics) = make_coordinator(2, 100, 10);
        let t0 = ticket(&coord, 0);
        let t1 = ticket(&coord, 1);
        t0.on_batch(JoinSide::Left, 50, 2);
        t0.on_eof(JoinSide::Left);
        assert_eq!(coord.phase(), Phase::SampleLeft);
        t1.on_batch(JoinSide::Left, 50, 2);
        t1.on_eof(JoinSide::Left);
        assert_eq!(
            coord.phase(),
            Phase::Decided(Decision::KeepLeft(Reason::LeftSmall))
        );
        assert!(!coord.is_filter_released());
        assert!(!acc.is_filter_complete_for_test());
        assert_eq!(
            metric_sum(&metrics, "adaptive_decision_reason_left_small"),
            1
        );
        assert!(metric_sum(&metrics, "adaptive_decision_wall_time") > 0);
    }

    #[test]
    fn coordinator_batch_and_row_count_caps_trip_on_zero_byte_batches() {
        // Batch count cap (count-only guard): 64 * P = 64 for P = 1. A count-only
        // crossing keeps the planned build side immediately and never releases
        // the dynamic filter or samples the probe side.
        let (acc, coord, metrics) = make_coordinator(1, 10_000, 100);
        let t0 = ticket(&coord, 0);
        for _ in 0..64 {
            t0.on_batch(JoinSide::Left, 0, 0);
            assert_eq!(coord.phase(), Phase::SampleLeft);
        }
        t0.on_batch(JoinSide::Left, 0, 0);
        assert_eq!(
            coord.phase(),
            Phase::Decided(Decision::KeepLeft(Reason::LeftGuardReached))
        );
        assert!(!coord.is_filter_released());
        assert!(!acc.is_filter_complete_for_test());
        assert_eq!(
            metric_sum(&metrics, "adaptive_decision_reason_left_guard_reached"),
            1
        );

        // Exceeding the right-side batch cap still prevents SwapRight: right's
        // byte/row/batch guards are unchanged.
        let (_acc2, coord2, _metrics2) = make_coordinator(1, 10_000, 100);
        let r0 = ticket(&coord2, 0);
        r0.on_batch(JoinSide::Left, 20_000, 1);
        assert_eq!(coord2.phase(), Phase::SampleRight);
        for _ in 0..64 {
            r0.on_batch(JoinSide::Right, 0, 0);
            assert_eq!(coord2.phase(), Phase::SampleRight);
        }
        r0.on_batch(JoinSide::Right, 0, 0);
        assert_eq!(
            coord2.phase(),
            Phase::Decided(Decision::KeepLeft(Reason::RightCrossed))
        );

        // Row count cap (count-only guard): 64 * P * batch_size = 64 * 1 * 2 = 128.
        let (_acc3, coord3, _metrics3) = make_coordinator(1, 10_000, 2);
        let s0 = ticket(&coord3, 0);
        s0.on_batch(JoinSide::Left, 0, 128);
        assert_eq!(coord3.phase(), Phase::SampleLeft);
        s0.on_batch(JoinSide::Left, 0, 1);
        assert_eq!(
            coord3.phase(),
            Phase::Decided(Decision::KeepLeft(Reason::LeftGuardReached))
        );
        assert!(!coord3.is_filter_released());

        // Byte overflow takes precedence when the byte threshold and a count
        // guard trip on the same left batch: a genuinely large build side still
        // samples the probe side and may swap.
        let (acc4, coord4, _metrics4) = make_coordinator(1, 100, 2);
        let b0 = ticket(&coord4, 0);
        // 200 sampled bytes > 100-byte threshold AND 5_000 rows > 128-row cap.
        b0.on_batch(JoinSide::Left, 200, 5_000);
        assert_eq!(coord4.phase(), Phase::SampleRight);
        // Deferred finalization: the byte crossing unblocks (does not
        // discharge) the still-live dynamic filter.
        assert!(!coord4.is_filter_released());
        assert!(acc4.is_filter_unblocked_or_complete_for_test());
        assert!(!acc4.is_filter_complete_for_test());
        b0.on_batch(JoinSide::Right, 0, 1);
        b0.on_eof(JoinSide::Right);
        // The final right EOF discharges the filter before committing SwapRight.
        assert_eq!(coord4.phase(), Phase::Decided(Decision::SwapRight));
        assert!(coord4.is_filter_released());
        assert!(acc4.is_filter_complete_for_test());
    }

    #[test]
    fn coordinator_abandon_in_every_phase_and_reason_recorded_once() {
        let (_acc, coord, metrics) = make_coordinator(2, 100, 10);
        let t0 = ticket(&coord, 0);
        t0.abandon(Reason::Abandoned);
        t0.abandon(Reason::RightError);
        assert_eq!(
            coord.phase(),
            Phase::Decided(Decision::KeepLeft(Reason::Abandoned))
        );
        assert!(!coord.is_filter_released());
        assert_eq!(
            metric_sum(&metrics, "adaptive_decision_reason_abandoned"),
            1
        );
        assert_eq!(
            metric_sum(&metrics, "adaptive_decision_reason_right_error"),
            0
        );

        let (_acc2, coord2, metrics2) = make_coordinator(2, 100, 10);
        let a0 = ticket(&coord2, 0);
        a0.on_batch(JoinSide::Left, 200, 1);
        assert_eq!(coord2.phase(), Phase::SampleRight);
        // Deferred finalization: the filter is unblocked, not discharged.
        assert!(!coord2.is_filter_released());
        a0.abandon(Reason::RightError);
        a0.abandon(Reason::Abandoned);
        assert_eq!(
            coord2.phase(),
            Phase::Decided(Decision::KeepLeft(Reason::RightError))
        );
        assert_eq!(
            metric_sum(&metrics2, "adaptive_decision_reason_right_error"),
            1
        );
        assert_eq!(
            metric_sum(&metrics2, "adaptive_decision_reason_abandoned"),
            0
        );
    }

    #[test]
    fn coordinator_claims_duplicate_oob_drop_and_post_release() {
        // A duplicate claim while the original ticket is still alive (here:
        // during `SampleLeft`) decides the generation `KeepLeft(Duplicate)`
        // and returns `StockDetached`: only the original adaptive stream owns
        // the partition's accumulator slot, so dropping the duplicate can
        // never cancel the original's slot.
        let (_acc, coord, metrics) = make_coordinator(2, 100, 10);
        let _t0 = ticket(&coord, 0);
        assert!(matches!(coord.claim(0), Claim::StockDetached));
        assert_eq!(
            coord.phase(),
            Phase::Decided(Decision::KeepLeft(Reason::Duplicate))
        );
        assert_eq!(
            metric_sum(&metrics, "adaptive_decision_reason_duplicate"),
            1
        );

        // An out-of-range partition has no accumulator slot to own, so its
        // claim is detached as well.
        let (_acc_oob, coord_oob, _) = make_coordinator(2, 100, 10);
        assert!(matches!(coord_oob.claim(2), Claim::StockDetached));
        assert_eq!(
            coord_oob.phase(),
            Phase::Decided(Decision::KeepLeft(Reason::Duplicate))
        );

        // A FIRST-TIME late claim for a slot that was never claimed still
        // attaches: the generation needs that partition's report (or cancel)
        // to settle its slot and finalize.
        let (_acc_drop, coord_drop, metrics_drop) = make_coordinator(2, 100, 10);
        {
            let _t0 = ticket(&coord_drop, 0);
        }
        assert_eq!(
            coord_drop.phase(),
            Phase::Decided(Decision::KeepLeft(Reason::Abandoned))
        );
        assert_eq!(
            metric_sum(&metrics_drop, "adaptive_decision_reason_abandoned"),
            1
        );
        assert!(matches!(coord_drop.claim(1), Claim::Stock));

        // Late claim after SwapRight receives StockDetached: the final-EOF
        // discharge settled every accumulator slot and completed the filter.
        let (_acc_swap, coord_swap, _) = make_coordinator(1, 100, 10);
        let t0 = ticket(&coord_swap, 0);
        t0.on_batch(JoinSide::Left, 200, 1);
        t0.on_eof(JoinSide::Right);
        assert_eq!(coord_swap.phase(), Phase::Decided(Decision::SwapRight));
        assert!(matches!(coord_swap.claim(0), Claim::StockDetached));

        // Late claims after RightCrossed whose slots are still claimed by
        // live tickets are duplicates: detached even though the filter is
        // still live (the generation finalizes the real dynamic filter once
        // the planned build completes). A first-time claim for an unclaimed
        // slot would still receive `Stock`.
        let (_acc_rc, coord_rc, _) = make_coordinator(2, 100, 10);
        let r0 = ticket(&coord_rc, 0);
        let _r1 = ticket(&coord_rc, 1);
        r0.on_batch(JoinSide::Left, 200, 1);
        assert_eq!(coord_rc.phase(), Phase::SampleRight);
        r0.on_batch(JoinSide::Right, 200, 1);
        assert_eq!(
            coord_rc.phase(),
            Phase::Decided(Decision::KeepLeft(Reason::RightCrossed))
        );
        assert!(matches!(coord_rc.claim(0), Claim::StockDetached));
        assert!(matches!(coord_rc.claim(1), Claim::StockDetached));

        // Duplicate claim during SampleRight (filter still live) also
        // receives StockDetached — only the original adaptive stream owns
        // slot 0 — while partition 1's FIRST-TIME claim still attaches so the
        // generation can finalize the real dynamic filter after
        // KeepLeft(Duplicate).
        let (_acc_dup_rel, coord_dup_rel, _) = make_coordinator(2, 100, 10);
        let d0 = ticket(&coord_dup_rel, 0);
        d0.on_batch(JoinSide::Left, 200, 1);
        assert_eq!(coord_dup_rel.phase(), Phase::SampleRight);
        assert!(!coord_dup_rel.is_filter_released());
        assert!(matches!(coord_dup_rel.claim(0), Claim::StockDetached));
        assert_eq!(
            coord_dup_rel.phase(),
            Phase::Decided(Decision::KeepLeft(Reason::Duplicate))
        );
        assert!(matches!(coord_dup_rel.claim(1), Claim::Stock));

        // Late claim after an abandon during SampleRight (filter never
        // discharged) receives Stock as well.
        let (_acc_ab_rel, coord_ab_rel, _) = make_coordinator(2, 100, 10);
        let a0 = ticket(&coord_ab_rel, 0);
        a0.on_batch(JoinSide::Left, 200, 1);
        drop(a0);
        assert_eq!(
            coord_ab_rel.phase(),
            Phase::Decided(Decision::KeepLeft(Reason::Abandoned))
        );
        assert!(matches!(coord_ab_rel.claim(1), Claim::Stock));
    }

    fn spawn_bounded<F>(
        f: F,
    ) -> (std::thread::JoinHandle<()>, std::sync::mpsc::Receiver<()>)
    where
        F: FnOnce() + Send + 'static,
    {
        let (done_tx, done_rx) = std::sync::mpsc::channel();
        let handle = std::thread::spawn(move || {
            f();
            let _ = done_tx.send(());
        });
        (handle, done_rx)
    }

    fn join_bounded(
        handle: std::thread::JoinHandle<()>,
        done_rx: &std::sync::mpsc::Receiver<()>,
        label: &str,
    ) {
        match done_rx.recv_timeout(GATE_TIMEOUT) {
            Ok(()) => handle.join().unwrap(),
            Err(std::sync::mpsc::RecvTimeoutError::Disconnected) => {
                // Worker exited without sending (e.g. panicked); join to surface the panic.
                handle.join().unwrap();
                panic!("{label} exited without sending completion acknowledgement");
            }
            Err(std::sync::mpsc::RecvTimeoutError::Timeout) => {
                panic!("{label} did not complete within {GATE_TIMEOUT:?}");
            }
        }
    }

    #[test]
    fn coordinator_final_right_eof_discharges_all_slots_before_committing_swap_right() {
        let (acc, coord, _) = make_coordinator(3, 100, 10);
        let t0 = ticket(&coord, 0);
        let t1 = ticket(&coord, 1);
        let t2 = ticket(&coord, 2);

        // Left overflow unblocks (does not finalize) the dynamic filter.
        t0.on_batch(JoinSide::Left, 200, 1);
        assert_eq!(coord.phase(), Phase::SampleRight);
        assert!(!coord.is_filter_released());
        assert!(acc.is_filter_unblocked_or_complete_for_test());
        assert!(!acc.is_filter_complete_for_test());
        assert_eq!(completed_partitions_for_test(&acc), 0);

        // Two of three right EOFs keep the coordinator in SampleRight.
        t0.on_eof(JoinSide::Right);
        t1.on_eof(JoinSide::Right);
        assert_eq!(coord.phase(), Phase::SampleRight);

        let (entered, release_guard) = install_filter_release_pause(&coord, GATE_TIMEOUT);

        let (t2_tx, t2_rx) = std::sync::mpsc::channel();
        let (releaser, releaser_done) = spawn_bounded(move || {
            // Final right EOF: this partition owns discharging the filter
            // before committing SwapRight.
            t2.on_eof(JoinSide::Right);
            t2_tx.send(t2).unwrap();
        });

        // Releaser has entered ReleasingFilter under lock, paused before discharge.
        assert!(
            entered.wait_timeout(GATE_TIMEOUT),
            "releaser did not reach pre-release hook within timeout"
        );
        // Peers observe ReleasingFilter (not SwapRight) until all slots are
        // discharged and the filter completed.
        assert_eq!(t1.phase(), Phase::ReleasingFilter);
        assert!(t1.is_filter_released());
        assert_eq!(completed_partitions_for_test(&acc), 0);
        assert!(!acc.is_filter_complete_for_test());

        // Concurrent peer left batches and Left EOFs during the discharge must
        // neither trigger a second discharge nor decide LeftSmall.
        t1.on_batch(JoinSide::Left, 200, 1);
        t1.on_eof(JoinSide::Left);
        assert_eq!(t1.phase(), Phase::ReleasingFilter);
        assert_eq!(completed_partitions_for_test(&acc), 0);

        drop(release_guard);
        join_bounded(releaser, &releaser_done, "filter releaser");
        let _t2 = t2_rx.recv().unwrap();

        assert_eq!(t1.phase(), Phase::Decided(Decision::SwapRight));
        assert!(coord.is_filter_released());
        assert_eq!(completed_partitions_for_test(&acc), 3);
        assert!(acc.is_filter_complete_for_test());

        // Late claims after SwapRight are detached from the discharged accumulator.
        assert!(matches!(coord.claim(0), Claim::StockDetached));
    }

    #[test]
    fn coordinator_abandon_during_filter_release_not_overwritten_by_swap_right() {
        let (acc, coord, metrics) = make_coordinator(2, 100, 10);
        let t0 = ticket(&coord, 0);
        let t1 = ticket(&coord, 1);

        // Left overflow enters SampleRight; t1 hits right EOF first so t0's
        // right EOF is the final one that owns the discharge.
        t0.on_batch(JoinSide::Left, 200, 1);
        assert_eq!(coord.phase(), Phase::SampleRight);
        t1.on_eof(JoinSide::Right);

        let (entered, release_guard) = install_filter_release_pause(&coord, GATE_TIMEOUT);

        let (releaser, releaser_done) = spawn_bounded(move || {
            t0.on_eof(JoinSide::Right);
        });

        assert!(
            entered.wait_timeout(GATE_TIMEOUT),
            "releaser did not reach pre-release hook within timeout"
        );
        assert_eq!(t1.phase(), Phase::ReleasingFilter);
        assert!(t1.is_filter_released());

        // Peer abandons while the releaser is paused before cancel_all_partitions_and_wait.
        assert_eq!(
            t1.abandon(Reason::Abandoned),
            Decision::KeepLeft(Reason::Abandoned)
        );
        assert_eq!(
            coord.phase(),
            Phase::Decided(Decision::KeepLeft(Reason::Abandoned))
        );
        // filter_released is already true, so late/duplicate claims detach.
        assert!(matches!(coord.claim(0), Claim::StockDetached));

        drop(release_guard);
        join_bounded(releaser, &releaser_done, "filter releaser");

        // Releaser must NOT overwrite Decided(KeepLeft(Abandoned)) with SwapRight.
        assert_eq!(
            coord.phase(),
            Phase::Decided(Decision::KeepLeft(Reason::Abandoned))
        );
        assert!(acc.is_filter_complete_for_test());
        assert_eq!(completed_partitions_for_test(&acc), 2);
        assert_eq!(
            metric_sum(&metrics, "adaptive_decision_reason_abandoned"),
            1
        );

        // Duplicate claim during the ReleasingFilter pause transitions to
        // Duplicate and returns StockDetached; the pending SwapRight commit
        // must not overwrite it either.
        let (acc_dup, coord_dup, metrics_dup) = make_coordinator(2, 100, 10);
        let d0 = ticket(&coord_dup, 0);
        let d1 = ticket(&coord_dup, 1);
        d0.on_batch(JoinSide::Left, 200, 1);
        d1.on_eof(JoinSide::Right);
        let (entered_dup, release_dup) =
            install_filter_release_pause(&coord_dup, GATE_TIMEOUT);
        let (releaser_dup, releaser_dup_done) = spawn_bounded(move || {
            d0.on_eof(JoinSide::Right);
        });
        assert!(
            entered_dup.wait_timeout(GATE_TIMEOUT),
            "releaser did not reach pre-release hook within timeout"
        );
        assert_eq!(coord_dup.phase(), Phase::ReleasingFilter);
        assert!(matches!(coord_dup.claim(0), Claim::StockDetached));
        assert_eq!(
            coord_dup.phase(),
            Phase::Decided(Decision::KeepLeft(Reason::Duplicate))
        );
        drop(release_dup);
        join_bounded(releaser_dup, &releaser_dup_done, "filter releaser dup");
        assert_eq!(
            coord_dup.phase(),
            Phase::Decided(Decision::KeepLeft(Reason::Duplicate))
        );
        assert!(acc_dup.is_filter_complete_for_test());
        assert_eq!(
            metric_sum(&metrics_dup, "adaptive_decision_reason_duplicate"),
            1
        );
    }

    #[test]
    fn coordinator_swap_right_releaser_waits_for_competing_finalizer() {
        let (acc, coord, _) = make_coordinator(2, 100, 10);
        let t0 = ticket(&coord, 0);
        let t1 = ticket(&coord, 1);

        let peer_in_finish = TestGate::new();
        let release_peer = TestGate::new();
        let peer_in_finish_hook = Arc::clone(&peer_in_finish);
        let release_peer_hook = Arc::clone(&release_peer);
        acc.set_before_finish_hook(Some(Arc::new(move || {
            peer_in_finish_hook.open();
            assert!(
                release_peer_hook.wait_timeout(GATE_TIMEOUT),
                "competing finalizer hook timed out waiting to be released"
            );
        })));

        let releaser_waiting_on_finalizing = TestGate::new();
        let releaser_waiting_hook = Arc::clone(&releaser_waiting_on_finalizing);
        acc.set_before_wait_finalizing_hook(Some(Arc::new(move || {
            releaser_waiting_hook.open();
        })));

        // Left overflow enters SampleRight; slot 0 is canceled directly
        // (simulating a partition whose stream dropped during SampleRight)
        // so the peer canceling slot 1 claims `Finalizing` and pauses before
        // `mark_complete()`.
        t0.on_batch(JoinSide::Left, 200, 1);
        acc.report_canceled_partition(0);
        t0.on_eof(JoinSide::Right);

        let acc_peer = Arc::clone(&acc);
        let (peer, peer_done) = spawn_bounded(move || {
            acc_peer.report_canceled_partition(1);
        });

        let release_guard = GateReleaseGuard(Arc::clone(&release_peer));
        assert!(
            peer_in_finish.wait_timeout(GATE_TIMEOUT),
            "competing finalizer did not reach before_finish_hook within timeout"
        );
        assert!(!acc.is_filter_complete_for_test());

        let (t1_tx, t1_rx) = std::sync::mpsc::channel();
        let (releaser, releaser_done) = spawn_bounded(move || {
            // Final right EOF: discharge runs with the coordinator lock
            // released, so it parks while the competing finalizer finishes.
            t1.on_eof(JoinSide::Right);
            t1_tx.send(t1).unwrap();
        });

        assert!(
            releaser_waiting_on_finalizing.wait_timeout(GATE_TIMEOUT),
            "filter releaser did not encounter Finalizing inside cancel_all_partitions_and_wait within timeout"
        );
        assert_eq!(coord.phase(), Phase::ReleasingFilter);
        assert!(!acc.is_filter_complete_for_test());
        assert!(matches!(
            releaser_done.try_recv(),
            Err(std::sync::mpsc::TryRecvError::Empty)
        ));

        drop(release_guard);
        join_bounded(peer, &peer_done, "competing finalizer");
        join_bounded(releaser, &releaser_done, "filter releaser");
        drop(t1_rx.recv().unwrap());

        assert!(acc.is_filter_complete_for_test());
        assert_eq!(coord.phase(), Phase::Decided(Decision::SwapRight));
    }

    #[test]
    fn coordinator_late_stock_duplicate_detaches_to_preserve_single_slot_owner() {
        let (acc, coord, _metrics) = make_coordinator(2, 100, 16);
        let Claim::Adaptive(t0) = coord.claim(0) else {
            panic!("p0 must receive Adaptive claim");
        };
        // Partition 0 crosses left and then right before partition 1 starts,
        // committing `KeepLeft(RightCrossed)` while the filter stays live.
        t0.on_batch(JoinSide::Left, 200, 1);
        t0.on_batch(JoinSide::Right, 200, 1);
        assert_eq!(
            coord.phase(),
            Phase::Decided(Decision::KeepLeft(Reason::RightCrossed))
        );
        assert!(!acc.is_filter_complete_for_test());

        // Partition 1's first post-decision claim owns slot 1 (`Claim::Stock`).
        assert!(matches!(coord.claim(1), Claim::Stock));
        // A duplicate `execute(1)` MUST detach so dropping it cannot cancel
        // slot 1 out from under partition 1's original stream.
        assert!(matches!(coord.claim(1), Claim::StockDetached));
        // Out-of-bounds partition also detaches cleanly.
        assert!(matches!(coord.claim(2), Claim::StockDetached));
    }
}
