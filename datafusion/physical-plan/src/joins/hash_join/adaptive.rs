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
//! (never the per-row hash-entry estimate); finishing within all of these
//! limits keeps the planned build side and preserves its dynamic-filter
//! pushdown. Crossing any limit discharges the dynamic filter to `true`
//! before the planned probe (right) side is sampled, whose swap eligibility
//! uses a tighter budget that also charges an internal per-row hash-table
//! entry estimate (see [`MAX_ADAPTIVE_PROBE_BYTES`] and
//! [`ADAPTIVE_PROBE_HASH_ENTRY_BYTES`]). These guards reject low-benefit
//! swaps, such as marginal near ties and large narrow-key probe sides whose
//! memory savings are negligible.

use std::collections::VecDeque;
use std::pin::Pin;
use std::sync::{Arc, Weak};
use std::task::{Context, Poll};
use std::time::Duration;

use arrow::datatypes::SchemaRef;
use arrow::record_batch::RecordBatch;
use datafusion_common::config::ConfigOptions;
use datafusion_common::instant::Instant;
use datafusion_common::utils::memory::RecordBatchMemoryCounter;
use datafusion_common::{DataFusionError, JoinSide, Result};
use datafusion_execution::memory_pool::MemoryReservation;
use datafusion_physical_expr::PhysicalExprRef;
use futures::future::BoxFuture;
use futures::{Stream, StreamExt};
use parking_lot::Mutex;
use tokio::sync::watch;

use crate::joins::hash_join::shared_bounds::SharedBuildAccumulator;
use crate::metrics::{
    Count, ExecutionPlanMetricsSet, MetricBuilder, MetricCategory, MetricValue, Time,
};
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
    /// Planned left exceeded the threshold; one partition is discharging the
    /// dynamic-filter accumulator before transitioning to `SampleRight`.
    /// Peers park instead of polling or buffering additional left batches.
    ReleasingFilter,
    /// Planned left exceeded the threshold; sampling the planned right (probe) side.
    SampleRight,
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
    RightCrossed,
    RightError,
    Abandoned,
    Duplicate,
}

/// Result of claiming a partition slot on [`AdaptiveBuildCoordinator`].
pub(super) enum Claim {
    /// Partition owns an exclusive adaptive sampling ticket for this generation.
    Adaptive(Ticket),
    /// Partition should execute the stock path using this generation's accumulator.
    Stock,
    /// Partition should execute the stock path without attaching to the accumulator
    /// because the generation has already released and finalized its dynamic filter.
    StockDetached,
}

/// Join-wide decision-reason counters (incremented at most once per generation).
struct DecisionReasonMetrics {
    swap_right: Count,
    left_small: Count,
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
    /// Monotonic flag set to `true` by the single partition that triggers the
    /// transition from `SampleLeft` to `SampleRight` and owns calling
    /// `SharedBuildAccumulator::cancel_all_partitions_and_wait()`. Never set
    /// after `phase` reaches `Phase::Decided`.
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
    /// sampling limits. The left side is never charged the per-row hash-entry
    /// estimate; it keeps the planned build side and its dynamic-filter
    /// pushdown whenever it finishes within all sampling limits.
    fn left_over(&self, left: &Side) -> bool {
        left.bytes > self.left_cap
            || left.batches > self.max_batches
            || left.rows > self.max_rows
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

    /// Returns whether dynamic-filter release (`SampleLeft` -> `ReleasingFilter`
    /// -> `SampleRight`) has started or completed for this generation.
    pub(super) fn is_filter_released(&self) -> bool {
        self.inner.lock().filter_released
    }

    /// Synchronously claims an exclusive adaptive ticket for `partition`.
    /// Must be called before opening child streams.
    pub(super) fn claim(self: &Arc<Self>, partition: usize) -> Claim {
        let mut inner = self.inner.lock();
        inner.first_claim_at.get_or_insert_with(Instant::now);
        if matches!(
            inner.phase,
            Phase::SampleLeft | Phase::ReleasingFilter | Phase::SampleRight
        ) {
            match inner.claimed.get_mut(partition) {
                Some(slot) if !*slot => {
                    *slot = true;
                    return Claim::Adaptive(Ticket {
                        coordinator: Arc::clone(self),
                    });
                }
                _ => {
                    self.transition_to_decided_locked(
                        &mut inner,
                        Decision::KeepLeft(Reason::Duplicate),
                    );
                }
            }
        }

        if inner.filter_released {
            Claim::StockDetached
        } else {
            Claim::Stock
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
    ) -> bool {
        match side {
            JoinSide::Left => {
                inner.l.add(bytes, rows);
                if inner.phase == Phase::SampleLeft
                    && !inner.filter_released
                    && self.left_over(&inner.l)
                {
                    inner.filter_released = true;
                    inner.phase = Phase::ReleasingFilter;
                    self.tx.send_replace(Phase::ReleasingFilter);
                    true
                } else {
                    false
                }
            }
            JoinSide::Right => {
                inner.r.add(bytes, rows);
                if inner.phase == Phase::SampleRight && self.right_over(&inner.r) {
                    self.transition_to_decided_locked(
                        inner,
                        Decision::KeepLeft(Reason::RightCrossed),
                    );
                }
                false
            }
            JoinSide::None => false,
        }
    }

    fn release_filter_and_enter_sample_right(&self) {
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
        let mut inner = self.inner.lock();
        if inner.phase == Phase::ReleasingFilter {
            inner.phase = Phase::SampleRight;
            self.tx.send_replace(Phase::SampleRight);
        }
    }

    /// Admits a batch returned by an in-flight child poll, serialized with
    /// coordinator phase transitions under `self.inner`.
    ///
    /// While the coordinator is still in `side`'s sampling phase, this reserves
    /// memory in `buf`, records the batch on the coordinator, and returns
    /// `Ok(Some(bytes))`. If another partition already transitioned the
    /// coordinator out of `side`'s sampling phase (for example, `SampleLeft` ->
    /// `ReleasingFilter`) before the poll returned, the batch is stashed
    /// unreserved in `buf` for exact-order replay without touching `buf.res`
    /// and this returns `Ok(None)`.
    ///
    /// When the planned left side first exceeds the sampling limit in
    /// `SampleLeft`, the winning partition transitions the coordinator to
    /// `ReleasingFilter` under the lock (parking peers so they stop polling
    /// and buffering `Left`), discharges all `P` accumulator slots and waits
    /// for actual filter completion (`lit(true)`) outside the lock, and only
    /// then publishes `SampleRight` to peers (unless a terminal decision was
    /// reached concurrently during the release window).
    pub(super) fn admit_batch(
        &self,
        side: JoinSide,
        buf: &mut SideBuf,
        batch: RecordBatch,
    ) -> Result<Option<usize>> {
        let expected_phase = match side {
            JoinSide::Left => Phase::SampleLeft,
            JoinSide::Right => Phase::SampleRight,
            JoinSide::None => return Ok(None),
        };
        let rows = batch.num_rows();
        let (bytes, should_release_filter) = {
            let mut inner = self.inner.lock();
            if inner.phase != expected_phase {
                buf.push_unreserved(batch);
                return Ok(None);
            }
            let bytes = buf.push_batch(batch)?;
            let should_release_filter =
                self.record_batch_locked(&mut inner, side, bytes, rows);
            (bytes, should_release_filter)
        };

        if should_release_filter {
            self.release_filter_and_enter_sample_right();
        }

        Ok(Some(bytes))
    }

    /// Records a sampled batch directly (used by coordinator unit tests).
    #[cfg(test)]
    pub(super) fn on_batch(&self, side: JoinSide, bytes: usize, rows: usize) {
        let should_release_filter = {
            let mut inner = self.inner.lock();
            self.record_batch_locked(&mut inner, side, bytes, rows)
        };

        if should_release_filter {
            self.release_filter_and_enter_sample_right();
        }
    }

    /// Records EOF for one partition on `side`.
    ///
    /// When the final partition hits `Right` EOF in `SampleRight`, the dynamic
    /// filter has already been discharged upon entering `SampleRight`, so this
    /// publishes `Decided(SwapRight)` directly.
    pub(super) fn on_eof(&self, side: JoinSide) {
        let mut inner = self.inner.lock();
        match side {
            JoinSide::Left => {
                inner.l.done += 1;
                if inner.phase == Phase::SampleLeft
                    && !inner.filter_released
                    && inner.l.done == self.p
                {
                    self.transition_to_decided_locked(
                        &mut inner,
                        Decision::KeepLeft(Reason::LeftSmall),
                    );
                }
            }
            JoinSide::Right => {
                inner.r.done += 1;
                if inner.phase == Phase::SampleRight && inner.r.done == self.p {
                    debug_assert!(inner.filter_released);
                    self.transition_to_decided_locked(&mut inner, Decision::SwapRight);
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
    ) -> Result<Option<usize>> {
        self.coordinator.admit_batch(side, buf, batch)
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

/// Per-side sample buffer holding sampled batches and their reserved memory.
pub(super) struct SideBuf {
    pub(super) batches: VecDeque<RecordBatch>,
    /// Trailing batch(es) returned by an in-flight child poll after the
    /// coordinator already moved past this side's sampling phase. Preserved in
    /// exact order without growing `self.res`.
    pub(super) unreserved: VecDeque<RecordBatch>,
    pub(super) counter: RecordBatchMemoryCounter,
    pub(super) res: MemoryReservation,
    pub(super) eof: bool,
    pub(super) err: Option<DataFusionError>,
}

impl SideBuf {
    pub(super) fn new(res: MemoryReservation) -> Self {
        Self {
            batches: VecDeque::new(),
            unreserved: VecDeque::new(),
            counter: RecordBatchMemoryCounter::new(),
            res,
            eof: false,
            err: None,
        }
    }

    /// Counts incremental memory for `batch`, grows the reservation, and buffers
    /// the batch. Returns the incremental byte count on success.
    pub(super) fn push_batch(&mut self, batch: RecordBatch) -> Result<usize> {
        let bytes = self.counter.count_batch(&batch);
        self.res.try_grow(bytes)?;
        self.batches.push_back(batch);
        Ok(bytes)
    }

    /// Preserves `batch` for exact-order replay after `self.batches` without
    /// counting it in `self.counter` or growing `self.res`.
    pub(super) fn push_unreserved(&mut self, batch: RecordBatch) {
        self.unreserved.push_back(batch);
    }

    /// Returns whether any sampled or unreserved batches are buffered.
    pub(super) fn has_buffered(&self) -> bool {
        !self.batches.is_empty() || !self.unreserved.is_empty()
    }

    /// Splits this buffer into a reserved [`BuildPrefix`] and a build stream
    /// that replays any unreserved trailing batches ahead of `tail` so
    /// `collect_left_input` counts and reserves them normally.
    pub(super) fn into_prefix_and_tail(
        self,
        tail: SendableRecordBatchStream,
    ) -> (BuildPrefix, SendableRecordBatchStream) {
        let Self {
            batches,
            unreserved,
            counter,
            res,
            ..
        } = self;
        let prefix = BuildPrefix {
            batches: Vec::from(batches),
            counter,
            reservation: res,
        };
        let tail = if unreserved.is_empty() {
            tail
        } else {
            Box::pin(UnreservedPrefixStream { unreserved, tail })
        };
        (prefix, tail)
    }
}

/// Replays unreserved trailing batches ahead of `tail` before `collect_left_input`
/// reserves their memory into the build side.
struct UnreservedPrefixStream {
    unreserved: VecDeque<RecordBatch>,
    tail: SendableRecordBatchStream,
}

impl RecordBatchStream for UnreservedPrefixStream {
    fn schema(&self) -> SchemaRef {
        self.tail.schema()
    }
}

impl Stream for UnreservedPrefixStream {
    type Item = Result<RecordBatch>;

    fn poll_next(
        mut self: Pin<&mut Self>,
        cx: &mut Context<'_>,
    ) -> Poll<Option<Self::Item>> {
        if let Some(batch) = self.unreserved.pop_front() {
            return Poll::Ready(Some(Ok(batch)));
        }
        self.tail.poll_next_unpin(cx)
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

/// Replays a sampled [`SideBuf`] prefix (and optional stashed error) before
/// streaming the remaining tail.
///
/// Holds the entire prefix [`MemoryReservation`] until the final prefix batch
/// is yielded (or the stream is dropped) so shared backing buffers across sliced
/// batches are never undercharged mid-drain.
pub(super) struct ReplayStream {
    prefix: SideBuf,
    tail: SendableRecordBatchStream,
}

impl ReplayStream {
    pub(super) fn new(prefix: SideBuf, tail: SendableRecordBatchStream) -> Self {
        Self { prefix, tail }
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
        if let Some(batch) = self.prefix.batches.pop_front() {
            if self.prefix.batches.is_empty() && self.prefix.unreserved.is_empty() {
                self.prefix.res.free();
            }
            return Poll::Ready(Some(Ok(batch)));
        }

        if let Some(batch) = self.prefix.unreserved.pop_front() {
            if self.prefix.unreserved.is_empty() {
                self.prefix.res.free();
            }
            return Poll::Ready(Some(Ok(batch)));
        }

        if let Some(err) = self.prefix.err.take() {
            self.prefix.res.free();
            let schema = self.tail.schema();
            self.tail = Box::pin(EmptyRecordBatchStream::new(schema));
            return Poll::Ready(Some(Err(err)));
        }

        self.tail.poll_next_unpin(cx)
    }
}

/// Bounded synchronization gate for concurrency tests.
#[cfg(test)]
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

        t1.on_batch(JoinSide::Left, 70, 2);
        assert_eq!(coord.phase(), Phase::SampleRight);
        assert!(coord.is_filter_released());
        assert!(acc.is_filter_complete_for_test());
        assert_eq!(completed_partitions_for_test(&acc), 2);

        t0.on_batch(JoinSide::Right, 60, 2);
        assert_eq!(coord.phase(), Phase::SampleRight);
        t1.on_batch(JoinSide::Right, 50, 2);
        assert_eq!(
            coord.phase(),
            Phase::Decided(Decision::KeepLeft(Reason::RightCrossed))
        );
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
        assert!(acc2.is_filter_complete_for_test());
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
        a1.on_eof(JoinSide::Right);
        assert_eq!(coord2.phase(), Phase::Decided(Decision::SwapRight));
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
        // Batch count cap: 64 * P = 64 for P = 1
        let (_acc, coord, _metrics) = make_coordinator(1, 10_000, 100);
        let t0 = ticket(&coord, 0);
        for _ in 0..64 {
            t0.on_batch(JoinSide::Left, 0, 0);
            assert_eq!(coord.phase(), Phase::SampleLeft);
        }
        t0.on_batch(JoinSide::Left, 0, 0);
        assert_eq!(coord.phase(), Phase::SampleRight);

        // Exceeding the right-side batch cap prevents SwapRight.
        for _ in 0..64 {
            t0.on_batch(JoinSide::Right, 0, 0);
            assert_eq!(coord.phase(), Phase::SampleRight);
        }
        t0.on_batch(JoinSide::Right, 0, 0);
        assert_eq!(
            coord.phase(),
            Phase::Decided(Decision::KeepLeft(Reason::RightCrossed))
        );

        // Row count cap: 64 * P * batch_size = 64 * 1 * 2 = 128
        let (_acc2, coord2, _metrics2) = make_coordinator(1, 10_000, 2);
        let r0 = ticket(&coord2, 0);
        r0.on_batch(JoinSide::Left, 0, 128);
        assert_eq!(coord2.phase(), Phase::SampleLeft);
        r0.on_batch(JoinSide::Left, 0, 1);
        assert_eq!(coord2.phase(), Phase::SampleRight);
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
        assert!(coord2.is_filter_released());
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
        let (_acc, coord, metrics) = make_coordinator(2, 100, 10);
        let _t0 = ticket(&coord, 0);
        assert!(matches!(coord.claim(0), Claim::Stock));
        assert_eq!(
            coord.phase(),
            Phase::Decided(Decision::KeepLeft(Reason::Duplicate))
        );
        assert_eq!(
            metric_sum(&metrics, "adaptive_decision_reason_duplicate"),
            1
        );

        let (_acc_oob, coord_oob, _) = make_coordinator(2, 100, 10);
        assert!(matches!(coord_oob.claim(2), Claim::Stock));
        assert_eq!(
            coord_oob.phase(),
            Phase::Decided(Decision::KeepLeft(Reason::Duplicate))
        );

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
        // Late claim after pre-release abandon still attaches to the accumulator.
        assert!(matches!(coord_drop.claim(1), Claim::Stock));

        // Late claim after SwapRight receives StockDetached.
        let (_acc_swap, coord_swap, _) = make_coordinator(1, 100, 10);
        let t0 = ticket(&coord_swap, 0);
        t0.on_batch(JoinSide::Left, 200, 1);
        t0.on_eof(JoinSide::Right);
        assert_eq!(coord_swap.phase(), Phase::Decided(Decision::SwapRight));
        assert!(matches!(coord_swap.claim(0), Claim::StockDetached));

        // Late claim after RightCrossed (KeepLeft post-filter-release) receives StockDetached.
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

        // Duplicate claim during SampleRight (after filter release) receives StockDetached.
        let (_acc_dup_rel, coord_dup_rel, _) = make_coordinator(2, 100, 10);
        let d0 = ticket(&coord_dup_rel, 0);
        d0.on_batch(JoinSide::Left, 200, 1);
        assert_eq!(coord_dup_rel.phase(), Phase::SampleRight);
        assert!(matches!(coord_dup_rel.claim(0), Claim::StockDetached));
        assert_eq!(
            coord_dup_rel.phase(),
            Phase::Decided(Decision::KeepLeft(Reason::Duplicate))
        );
        assert!(matches!(coord_dup_rel.claim(1), Claim::StockDetached));

        // Late claim after post-release abandon receives StockDetached.
        let (_acc_ab_rel, coord_ab_rel, _) = make_coordinator(2, 100, 10);
        let a0 = ticket(&coord_ab_rel, 0);
        a0.on_batch(JoinSide::Left, 200, 1);
        drop(a0);
        assert_eq!(
            coord_ab_rel.phase(),
            Phase::Decided(Decision::KeepLeft(Reason::Abandoned))
        );
        assert!(matches!(coord_ab_rel.claim(1), Claim::StockDetached));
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
    fn coordinator_sample_right_releaser_discharges_all_slots_before_publish() {
        let (acc, coord, _) = make_coordinator(3, 100, 10);
        let t0 = ticket(&coord, 0);
        let t1 = ticket(&coord, 1);

        let (entered, release_guard) = install_filter_release_pause(&coord, GATE_TIMEOUT);

        let (t0_tx, t0_rx) = std::sync::mpsc::channel();
        let (releaser, releaser_done) = spawn_bounded(move || {
            t0.on_batch(JoinSide::Left, 200, 1);
            t0_tx.send(t0).unwrap();
        });

        // Releaser has entered ReleasingFilter under lock, paused before discharge.
        assert!(
            entered.wait_timeout(GATE_TIMEOUT),
            "releaser did not reach pre-release hook within timeout"
        );
        // Peers observe ReleasingFilter (not SampleRight) until all slots are discharged.
        assert_eq!(t1.phase(), Phase::ReleasingFilter);
        assert!(t1.is_filter_released());
        assert_eq!(completed_partitions_for_test(&acc), 0);
        assert!(!acc.is_filter_complete_for_test());

        // An unclaimed valid partition arriving during ReleasingFilter receives an
        // Adaptive ticket (which starts detached in exec.rs because filter_released is true).
        let t2 = ticket(&coord, 2);
        assert!(t2.is_filter_released());
        assert_eq!(t2.phase(), Phase::ReleasingFilter);

        // Concurrent peer batches and Left EOFs during release must neither
        // trigger a second discharge nor decide LeftSmall.
        t1.on_batch(JoinSide::Left, 200, 1);
        t1.on_eof(JoinSide::Left);
        t2.on_eof(JoinSide::Left);
        assert_eq!(t1.phase(), Phase::ReleasingFilter);
        assert_eq!(completed_partitions_for_test(&acc), 0);

        drop(release_guard);
        join_bounded(releaser, &releaser_done, "filter releaser");
        let t0 = t0_rx.recv().unwrap();

        assert_eq!(t1.phase(), Phase::SampleRight);
        assert_eq!(completed_partitions_for_test(&acc), 3);
        assert!(acc.is_filter_complete_for_test());

        // SwapRight publishes directly without a second discharge.
        t0.on_eof(JoinSide::Right);
        t1.on_eof(JoinSide::Right);
        t2.on_eof(JoinSide::Right);
        assert_eq!(t1.phase(), Phase::Decided(Decision::SwapRight));
    }

    #[test]
    fn coordinator_early_abandon_during_filter_release_not_overwritten_by_sample_right() {
        let (acc, coord, metrics) = make_coordinator(2, 100, 10);
        let t0 = ticket(&coord, 0);
        let t1 = ticket(&coord, 1);

        let (entered, release_guard) = install_filter_release_pause(&coord, GATE_TIMEOUT);

        let (releaser, releaser_done) = spawn_bounded(move || {
            t0.on_batch(JoinSide::Left, 200, 1);
        });

        assert!(
            entered.wait_timeout(GATE_TIMEOUT),
            "releaser did not reach pre-release hook within timeout"
        );
        assert_eq!(t1.phase(), Phase::ReleasingFilter);
        assert!(t1.is_filter_released());

        // Peer abandons while releaser is paused before cancel_all_partitions_and_wait.
        assert_eq!(
            t1.abandon(Reason::Abandoned),
            Decision::KeepLeft(Reason::Abandoned)
        );
        assert_eq!(
            coord.phase(),
            Phase::Decided(Decision::KeepLeft(Reason::Abandoned))
        );
        assert!(matches!(coord.claim(0), Claim::StockDetached));

        drop(release_guard);
        join_bounded(releaser, &releaser_done, "filter releaser");

        // Releaser must NOT overwrite Decided(KeepLeft(Abandoned)) with SampleRight.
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

        // Duplicate claim during ReleasingFilter transitions to Duplicate and returns StockDetached.
        let (acc_dup, coord_dup, metrics_dup) = make_coordinator(2, 100, 10);
        let d0 = ticket(&coord_dup, 0);
        let (entered_dup, release_dup) =
            install_filter_release_pause(&coord_dup, GATE_TIMEOUT);
        let (releaser_dup, releaser_dup_done) = spawn_bounded(move || {
            d0.on_batch(JoinSide::Left, 200, 1);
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
    fn coordinator_filter_release_waits_for_competing_finalizer_before_publish() {
        let (acc, coord, _) = make_coordinator(2, 100, 10);
        let t0 = ticket(&coord, 0);
        let _t1 = ticket(&coord, 1);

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

        // Cancel slot 0 first so the peer canceling slot 1 claims `Finalizing`
        // and pauses before `mark_complete()`.
        acc.report_canceled_partition(0);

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

        let (t0_tx, t0_rx) = std::sync::mpsc::channel();
        let (releaser, releaser_done) = spawn_bounded(move || {
            t0.on_batch(JoinSide::Left, 200, 1);
            t0_tx.send(t0).unwrap();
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
        let _t0 = t0_rx.recv().unwrap();

        assert!(acc.is_filter_complete_for_test());
        assert_eq!(coord.phase(), Phase::SampleRight);
    }
}
