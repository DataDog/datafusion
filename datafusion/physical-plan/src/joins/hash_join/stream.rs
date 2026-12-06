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

//! Stream implementation for Hash Join
//!
//! This module implements [`HashJoinStream`], the streaming engine for
//! [`super::HashJoinExec`]. See comments in [`HashJoinStream`] for more details.

use std::sync::Arc;
use std::sync::atomic::Ordering;
use std::task::Poll;

use crate::coalesce::{LimitedBatchCoalescer, PushBatchStatus};
use crate::joins::Map;
use crate::joins::MapOffset;
use crate::joins::PartitionMode;
use crate::joins::hash_join::adaptive::{
    AdaptiveState, Admission, Decision, Phase, Reason, ReplayStream,
};
use crate::joins::hash_join::exec::{JoinLeftData, collect_left_input};
use crate::joins::hash_join::shared_bounds::{
    PartitionBounds, PartitionBuildData, SharedBuildAccumulator,
};
use crate::joins::utils::{
    OnceFut, equal_rows_arr, get_final_indices_from_shared_bitmap, matchable_join_keys,
};
use crate::stream::EmptyRecordBatchStream;
use crate::{
    RecordBatchStream, SendableRecordBatchStream, handle_state,
    hash_utils::create_hashes,
    joins::utils::{
        BuildProbeJoinMetrics, ColumnIndex, JoinFilter, JoinHashMapType,
        StatefulStreamResult, adjust_indices_by_join_type, apply_join_filter_to_indices,
        build_batch_empty_build_side, build_batch_from_indices,
        need_produce_result_in_final,
    },
};

use arrow::array::{Array, ArrayRef, UInt32Array, UInt64Array};
use arrow::buffer::NullBuffer;
use arrow::datatypes::{Schema, SchemaRef};
use arrow::record_batch::RecordBatch;
use datafusion_common::{
    DataFusionError, JoinSide, JoinType, NullEquality, Result, internal_datafusion_err,
    internal_err,
};
use datafusion_physical_expr::PhysicalExprRef;

use datafusion_common::hash_utils::RandomState;
use datafusion_physical_expr_common::utils::evaluate_expressions_to_arrays;
use futures::{Stream, StreamExt, ready};

/// Represents build-side of hash join.
pub(super) enum BuildSide {
    /// Build side deferred until adaptive sampling decides which input to build
    Deferred,
    /// Indicates that build-side not collected yet
    Initial(BuildSideInitialState),
    /// Indicates that build-side data has been collected
    Ready(BuildSideReadyState),
}

/// Container for BuildSide::Initial related data
pub(super) struct BuildSideInitialState {
    /// Future for building hash table from build-side input
    pub(super) left_fut: OnceFut<JoinLeftData>,
}

/// Container for BuildSide::Ready related data
pub(super) struct BuildSideReadyState {
    /// Collected build-side data
    left_data: Arc<JoinLeftData>,
}

impl BuildSide {
    /// Tries to extract BuildSideInitialState from BuildSide enum.
    /// Returns an error if state is not Initial.
    fn try_as_initial_mut(&mut self) -> Result<&mut BuildSideInitialState> {
        match self {
            BuildSide::Initial(state) => Ok(state),
            _ => internal_err!("Expected build side in initial state"),
        }
    }

    /// Tries to extract BuildSideReadyState from BuildSide enum.
    /// Returns an error if state is not Ready.
    fn try_as_ready(&self) -> Result<&BuildSideReadyState> {
        match self {
            BuildSide::Ready(state) => Ok(state),
            _ => internal_err!("Expected build side in ready state"),
        }
    }

    /// Tries to extract BuildSideReadyState from BuildSide enum.
    /// Returns an error if state is not Ready.
    fn try_as_ready_mut(&mut self) -> Result<&mut BuildSideReadyState> {
        match self {
            BuildSide::Ready(state) => Ok(state),
            _ => internal_err!("Expected build side in ready state"),
        }
    }
}

/// Represents state of HashJoinStream
///
/// Expected state transitions performed by HashJoinStream are:
///
/// ```text
///
///       WaitBuildSide
///             │
///             ▼
///  ┌─► FetchProbeBatch ───► ExhaustedProbeSide ───► Completed
///  │          │
///  │          ▼
///  └─ ProcessProbeBatch
/// ```
#[derive(Debug, Clone)]
pub(super) enum HashJoinStreamState {
    /// Sampling inputs to choose the build side adaptively before building
    AdaptiveSample,
    /// Initial state for HashJoinStream indicating that build-side data not collected yet
    WaitBuildSide,
    /// Waiting for bounds to be reported by all partitions
    WaitPartitionBoundsReport,
    /// Indicates that build-side has been collected, and stream is ready for fetching probe-side
    FetchProbeBatch,
    /// Indicates that non-empty batch has been fetched from probe-side, and is ready to be processed
    ProcessProbeBatch(ProcessProbeBatchState),
    /// Indicates that probe-side has been fully processed
    ExhaustedProbeSide,
    /// Indicates that HashJoinStream execution is completed
    Completed,
}

impl HashJoinStreamState {
    /// Tries to extract ProcessProbeBatchState from HashJoinStreamState enum.
    /// Returns an error if state is not ProcessProbeBatchState.
    fn try_as_process_probe_batch_mut(&mut self) -> Result<&mut ProcessProbeBatchState> {
        match self {
            HashJoinStreamState::ProcessProbeBatch(state) => Ok(state),
            _ => internal_err!("Expected hash join stream in ProcessProbeBatch state"),
        }
    }
}

/// Container for HashJoinStreamState::ProcessProbeBatch related data
#[derive(Debug, Clone)]
pub(super) struct ProcessProbeBatchState {
    /// Current probe-side batch
    batch: RecordBatch,
    /// Probe-side on expressions values
    values: Vec<ArrayRef>,
    /// Combined validity of the probe-side key columns, set when NULL keys
    /// exist and cannot match (`NullEquality::NullEqualsNothing`); NULL rows
    /// are skipped during JoinHashMap lookups
    valid_keys: Option<NullBuffer>,
    /// Starting offset for JoinHashMap lookups
    offset: MapOffset,
    /// Max joined probe-side index from current batch
    joined_probe_idx: Option<usize>,
}

impl ProcessProbeBatchState {
    fn advance(&mut self, offset: MapOffset, joined_probe_idx: Option<usize>) {
        self.offset = offset;
        if joined_probe_idx.is_some() {
            self.joined_probe_idx = joined_probe_idx;
        }
    }
}

/// Lifecycle of this partition's build-data report to the shared coordinator.
///
/// `Scheduled` means the reporting `OnceFut` has been constructed but is lazy:
/// the coordinator has not necessarily observed the report. Only `Delivered`
/// guarantees the coordinator saw it, so `Drop` must still cancel a `Scheduled`
/// partition — otherwise sibling partitions can wait forever for a report that
/// never runs.
#[derive(Debug, PartialEq, Eq)]
enum BuildReportState {
    NotReported,
    Scheduled,
    Delivered,
    Canceled,
    Finalized,
}

/// Owns the stream-side lifecycle for one partition's build-data report.
pub(super) struct BuildReportHandle {
    partition: usize,
    mode: PartitionMode,
    build_accumulator: Option<Arc<SharedBuildAccumulator>>,
    waiter: Option<OnceFut<()>>,
    state: BuildReportState,
}

impl BuildReportHandle {
    pub(super) fn new(
        partition: usize,
        mode: PartitionMode,
        build_accumulator: Option<Arc<SharedBuildAccumulator>>,
    ) -> Self {
        Self {
            partition,
            mode,
            build_accumulator,
            waiter: None,
            state: BuildReportState::NotReported,
        }
    }

    fn has_accumulator(&self) -> bool {
        self.build_accumulator.is_some()
    }

    fn schedule(&mut self, build_data: PartitionBuildData) {
        let Some(build_accumulator) = &self.build_accumulator else {
            // Defensive no-op terminal state; current callers avoid scheduling
            // unless an accumulator is present.
            self.finalize();
            return;
        };

        debug_assert!(matches!(self.state, BuildReportState::NotReported));
        let acc = Arc::clone(build_accumulator);
        self.waiter = Some(OnceFut::new(async move {
            acc.report_build_data(build_data).await
        }));
        self.state = BuildReportState::Scheduled;
    }

    /// Submits this partition's build data synchronously WITHOUT parking the
    /// stream on the generation-wide completion barrier.
    ///
    /// Used when a right-side error observed during `SampleRight` is stashed
    /// in the probe replay and this partition's own local build proves the
    /// replay runs: the report still settles (and may finalize) this
    /// partition's accumulator slot, but the stream proceeds straight to
    /// probe replay so the caller observes the error — and can cancel the
    /// still-pending siblings — instead of parking behind their left builds
    /// at [`HashJoinStreamState::WaitPartitionBoundsReport`].
    fn deliver_non_blocking(&mut self, build_data: PartitionBuildData) -> Result<()> {
        let Some(build_accumulator) = &self.build_accumulator else {
            self.finalize();
            return Ok(());
        };

        debug_assert!(matches!(self.state, BuildReportState::NotReported));
        let acc = Arc::clone(build_accumulator);
        acc.report_build_data_non_blocking(build_data)?;
        self.state = BuildReportState::Delivered;
        Ok(())
    }

    fn poll_delivery(&mut self, cx: &mut std::task::Context<'_>) -> Poll<Result<()>> {
        if let Some(ref mut fut) = self.waiter {
            ready!(fut.get_shared(cx))?;
            if !matches!(self.state, BuildReportState::Delivered) {
                debug_assert!(matches!(self.state, BuildReportState::Scheduled));
                self.state = BuildReportState::Delivered;
            }
        }
        Poll::Ready(Ok(()))
    }

    pub(super) fn cancel_pending(&mut self) {
        if matches!(
            self.state,
            BuildReportState::Delivered
                | BuildReportState::Canceled
                | BuildReportState::Finalized
        ) {
            return;
        }

        if self.mode == PartitionMode::Partitioned
            && let Some(build_accumulator) = &self.build_accumulator
        {
            build_accumulator.report_canceled_partition(self.partition);
            self.state = BuildReportState::Canceled;
        } else {
            self.finalize();
        }
    }

    fn finalize(&mut self) {
        self.state = BuildReportState::Finalized;
    }

    /// Detaches the accumulator without canceling this partition's slot.
    ///
    /// Used once adaptive sampling has discharged the dynamic filter
    /// (publishing `lit(true)` + `mark_complete()` before committing
    /// `SwapRight`, or any terminal decision reached after that discharge
    /// began), because the partition that triggered the discharge owns
    /// settling and finalizing all accumulator slots.
    pub(super) fn detach_without_cancel(&mut self) {
        self.finalize();
        self.build_accumulator = None;
    }

    #[cfg(test)]
    fn state(&self) -> &BuildReportState {
        &self.state
    }
}

impl Drop for BuildReportHandle {
    fn drop(&mut self) {
        self.cancel_pending();
    }
}

/// [`Stream`] for [`super::HashJoinExec`] that does the actual join.
///
/// This stream:
///
/// - Collecting the build side (left input) into a hash map
/// - Iterating over the probe side (right input) in streaming fashion
/// - Looking up matches against the hash table and applying join filters
/// - Producing joined [`RecordBatch`]es incrementally
/// - Emitting unmatched rows for outer/semi/anti joins in the final stage
pub(super) struct HashJoinStream {
    /// Partition identifier for debugging and determinism
    partition: usize,
    /// Input schema
    schema: Arc<Schema>,
    /// equijoin columns from the right (probe side)
    on_right: Vec<PhysicalExprRef>,
    /// optional join filter
    filter: Option<JoinFilter>,
    /// type of the join (left, right, semi, etc)
    join_type: JoinType,
    /// right (probe) input
    right: SendableRecordBatchStream,
    /// Random state used for hashing initialization
    random_state: RandomState,
    /// Metrics
    join_metrics: BuildProbeJoinMetrics,
    /// Information of index and left / right placement of columns
    column_indices: Vec<ColumnIndex>,
    /// Defines the null equality for the join.
    null_equality: NullEquality,
    /// State of the stream
    state: HashJoinStreamState,
    /// Build side
    build_side: BuildSide,
    /// Maximum output batch size
    batch_size: usize,
    /// Scratch space for computing hashes
    hashes_buffer: Vec<u64>,
    /// Scratch space for probe indices during hash lookup
    probe_indices_buffer: Vec<u32>,
    /// Scratch space for build indices during hash lookup
    build_indices_buffer: Vec<u64>,
    /// Specifies whether the right side has an ordering to potentially preserve
    right_side_ordered: bool,
    /// Owns this partition's build-data report lifecycle.
    build_report: BuildReportHandle,
    /// Partitioning mode to use
    mode: PartitionMode,
    /// Output buffer for coalescing small batches into larger ones with optional fetch limit.
    /// Uses `LimitedBatchCoalescer` to efficiently combine batches and absorb limit with 'fetch'
    output_buffer: LimitedBatchCoalescer,
    /// Whether this is a null-aware anti join
    null_aware: bool,
    /// Stream-local state for adaptive build-side sampling (present only while in `AdaptiveSample`)
    adaptive: Option<Box<AdaptiveState>>,
    /// Whether a right-side error observed during adaptive `SampleRight`
    /// sampling is stashed inside the probe `ReplayStream` (`rb.err`), so it
    /// surfaces after the replayed prefix during `FetchProbeBatch`.
    probe_replay_error_stashed: bool,
}

impl RecordBatchStream for HashJoinStream {
    fn schema(&self) -> SchemaRef {
        Arc::clone(&self.schema)
    }
}

impl Drop for HashJoinStream {
    fn drop(&mut self) {
        if self.abandon_adaptive() {
            // The partition that entered `ReleasingFilter` before committing
            // `SwapRight` owns discharging and finalizing all accumulator
            // slots; detach without competing.
            self.build_report.detach_without_cancel();
        }
    }
}

/// Executes lookups by hash against JoinHashMap and resolves potential
/// hash collisions.
/// Returns build/probe indices satisfying the equality condition, along with
/// (optional) starting point for next iteration.
///
/// # Example
///
/// For `LEFT.b1 = RIGHT.b2`:
/// LEFT (build) Table:
/// ```text
///  a1  b1  c1
///  1   1   10
///  3   3   30
///  5   5   50
///  7   7   70
///  9   8   90
///  11  8   110
///  13   10  130
/// ```
///
/// RIGHT (probe) Table:
/// ```text
///  a2   b2  c2
///  2    2   20
///  4    4   40
///  6    6   60
///  8    8   80
/// 10   10  100
/// 12   10  120
/// ```
///
/// The result is
/// ```text
/// "+----+----+-----+----+----+-----+",
/// "| a1 | b1 | c1  | a2 | b2 | c2  |",
/// "+----+----+-----+----+----+-----+",
/// "| 9  | 8  | 90  | 8  | 8  | 80  |",
/// "| 11 | 8  | 110 | 8  | 8  | 80  |",
/// "| 13 | 10 | 130 | 10 | 10 | 100 |",
/// "| 13 | 10 | 130 | 12 | 10 | 120 |",
/// "+----+----+-----+----+----+-----+"
/// ```
///
/// And the result of build and probe indices are:
/// ```text
/// Build indices: 4, 5, 6, 6
/// Probe indices: 3, 3, 4, 5
/// ```
#[expect(clippy::too_many_arguments)]
pub(super) fn lookup_join_hashmap(
    build_hashmap: &dyn JoinHashMapType,
    build_side_values: &[ArrayRef],
    probe_side_values: &[ArrayRef],
    null_equality: NullEquality,
    hashes_buffer: &[u64],
    valid_keys: Option<&NullBuffer>,
    limit: usize,
    offset: MapOffset,
    probe_indices_buffer: &mut Vec<u32>,
    build_indices_buffer: &mut Vec<u64>,
) -> Result<(UInt64Array, UInt32Array, Option<MapOffset>)> {
    let next_offset = build_hashmap.get_matched_indices_with_limit_offset(
        hashes_buffer,
        valid_keys,
        limit,
        offset,
        probe_indices_buffer,
        build_indices_buffer,
    );

    let build_indices_unfiltered: UInt64Array =
        std::mem::take(build_indices_buffer).into();
    let probe_indices_unfiltered: UInt32Array =
        std::mem::take(probe_indices_buffer).into();

    // TODO: optimize equal_rows_arr to avoid allocation of intermediate arrays
    // https://github.com/apache/datafusion/issues/12131
    let (build_indices, probe_indices) = equal_rows_arr(
        &build_indices_unfiltered,
        &probe_indices_unfiltered,
        build_side_values,
        probe_side_values,
        null_equality,
    )?;

    // Reclaim buffers
    *build_indices_buffer = build_indices_unfiltered.into_parts().1.into();
    *probe_indices_buffer = probe_indices_unfiltered.into_parts().1.into();

    Ok((build_indices, probe_indices, next_offset))
}

/// Counts the number of distinct elements in the input array.
///
/// The input array must be sorted (e.g., `[0, 1, 1, 2, 2, ...]`) and contain no null values.
#[inline]
fn count_distinct_sorted_indices(indices: &UInt32Array) -> usize {
    if indices.is_empty() {
        return 0;
    }

    debug_assert!(indices.null_count() == 0);

    let values_buf = indices.values();
    let values = values_buf.as_ref();
    let mut iter = values.iter();
    let Some(&first) = iter.next() else {
        return 0;
    };

    let mut count = 1usize;
    let mut last = first;
    for &value in iter {
        if value != last {
            last = value;
            count += 1;
        }
    }
    count
}

/// Maximum consecutive ready batches processed in `poll_adaptive_sample` before
/// yielding cooperatively back to the executor.
const MAX_ADAPTIVE_READY_BATCHES_PER_POLL: usize = 32;

impl HashJoinStream {
    #[expect(clippy::too_many_arguments)]
    pub(super) fn new(
        partition: usize,
        schema: Arc<Schema>,
        on_right: Vec<PhysicalExprRef>,
        filter: Option<JoinFilter>,
        join_type: JoinType,
        right: SendableRecordBatchStream,
        random_state: RandomState,
        join_metrics: BuildProbeJoinMetrics,
        column_indices: Vec<ColumnIndex>,
        null_equality: NullEquality,
        state: HashJoinStreamState,
        build_side: BuildSide,
        batch_size: usize,
        max_coalesce_batch_bytes: Option<usize>,
        hashes_buffer: Vec<u64>,
        right_side_ordered: bool,
        build_report: BuildReportHandle,
        mode: PartitionMode,
        null_aware: bool,
        fetch: Option<usize>,
        adaptive: Option<Box<AdaptiveState>>,
    ) -> Self {
        // Create output buffer with coalescing and optional fetch limit.
        let output_buffer =
            LimitedBatchCoalescer::new(Arc::clone(&schema), batch_size, fetch)
                .with_max_batch_bytes(max_coalesce_batch_bytes);

        Self {
            partition,
            schema,
            on_right,
            filter,
            join_type,
            right,
            random_state,
            join_metrics,
            column_indices,
            null_equality,
            state,
            build_side,
            batch_size,
            hashes_buffer,
            probe_indices_buffer: Vec::with_capacity(batch_size),
            build_indices_buffer: Vec::with_capacity(batch_size),
            right_side_ordered,
            build_report,
            mode,
            output_buffer,
            null_aware,
            adaptive,
            probe_replay_error_stashed: false,
        }
    }

    /// Replaces `self.right` with a typed empty stream, immediately releasing
    /// any buffered replay reservations or child stream resources.
    fn release_right_stream(&mut self) {
        let right_schema = self.right.schema();
        self.right = Box::pin(EmptyRecordBatchStream::new(right_schema));
    }

    /// Updates `self.state`, immediately releasing `self.right` whenever the
    /// stream enters [`HashJoinStreamState::Completed`].
    fn set_state(&mut self, state: HashJoinStreamState) {
        if matches!(state, HashJoinStreamState::Completed) {
            self.release_right_stream();
        }
        self.state = state;
    }

    /// Abandons any active adaptive sampling state and returns whether the
    /// dynamic filter had already been discharged (before committing
    /// `SwapRight`) for this generation.
    fn abandon_adaptive(&mut self) -> bool {
        self.adaptive.take().is_some_and(|adaptive| {
            let _ = adaptive.h.abandon(Reason::Abandoned);
            adaptive.h.is_filter_released()
        })
    }

    /// Terminal error cleanup for sampling, build, and bounds-wait failures.
    ///
    /// Releases adaptive state, pending build-report slots, and `self.right`
    /// immediately so sibling partitions never strand even if the caller retains
    /// this errored stream without dropping it.
    fn fail_terminal(
        &mut self,
        err: DataFusionError,
    ) -> Poll<Option<Result<RecordBatch>>> {
        if self.abandon_adaptive() {
            self.build_report.detach_without_cancel();
        } else {
            self.build_report.cancel_pending();
        }
        self.set_state(HashJoinStreamState::Completed);
        Poll::Ready(Some(Err(err)))
    }

    /// Polls inputs during the adaptive build-side sampling phase until the
    /// coordinator reaches a terminal [`Decision`].
    fn poll_adaptive_sample(
        &mut self,
        cx: &mut std::task::Context<'_>,
    ) -> Poll<Result<StatefulStreamResult<Option<RecordBatch>>>> {
        let sample_poll_time = self
            .adaptive
            .as_ref()
            .ok_or_else(|| {
                internal_datafusion_err!("Expected adaptive state in AdaptiveSample")
            })?
            .metrics
            .sample_poll_time
            .clone();
        let _timer = sample_poll_time.timer();

        let mut ready_batches = 0usize;

        loop {
            let adaptive = self.adaptive.as_deref_mut().ok_or_else(|| {
                internal_datafusion_err!("Expected adaptive state in AdaptiveSample")
            })?;

            // Drive any in-flight single-batch spill write to completion
            // before polling children, applying a decision, or parking on the
            // phase watch. In particular, the left crossing winner must
            // finish its write to advance RetainingLeft to SampleRight.
            for (side_buf, sampled_bytes_metric) in [
                (&mut adaptive.lb, &adaptive.metrics.sampled_left_bytes),
                (&mut adaptive.rb, &adaptive.metrics.sampled_right_bytes),
            ] {
                if side_buf.pending_admission().is_none() {
                    continue;
                }
                let sampled = ready!(adaptive.h.poll_admission(side_buf, cx))?;
                if let Some(bytes) = sampled {
                    sampled_bytes_metric.add(bytes);
                    ready_batches += 1;
                    if ready_batches >= MAX_ADAPTIVE_READY_BATCHES_PER_POLL {
                        cx.waker().wake_by_ref();
                        return Poll::Pending;
                    }
                }
                continue;
            }

            let phase = adaptive.h.phase();

            if let Phase::Decided(decision) = phase {
                self.apply_adaptive_decision(decision)?;
                return Poll::Ready(Ok(StatefulStreamResult::Continue));
            }

            match phase {
                Phase::SampleLeft if !adaptive.lb.eof => {
                    match adaptive.left.poll_next_unpin(cx) {
                        Poll::Ready(Some(Ok(batch))) => {
                            match adaptive.h.admit_batch(
                                JoinSide::Left,
                                &mut adaptive.lb,
                                batch,
                            )? {
                                Admission::Done(sampled) => {
                                    if let Some(bytes) = sampled {
                                        adaptive.metrics.sampled_left_bytes.add(bytes);
                                        ready_batches += 1;
                                        if ready_batches
                                            >= MAX_ADAPTIVE_READY_BATCHES_PER_POLL
                                        {
                                            cx.waker().wake_by_ref();
                                            return Poll::Pending;
                                        }
                                    }
                                }
                                // The trailing batch's spill write is in
                                // flight: the loop top drives it to
                                // completion before any further child poll.
                                Admission::Spilling { .. } => {}
                            }
                            continue;
                        }
                        Poll::Ready(Some(Err(err))) => return Poll::Ready(Err(err)),
                        Poll::Ready(None) => {
                            let left_schema = adaptive.left.schema();
                            adaptive.left =
                                Box::pin(EmptyRecordBatchStream::new(left_schema));
                            adaptive.lb.eof = true;
                            adaptive.h.on_eof(JoinSide::Left);
                            continue;
                        }
                        Poll::Pending => {}
                    }
                }
                Phase::SampleRight if !adaptive.rb.eof => {
                    if !adaptive.entered_sample_right {
                        adaptive.entered_sample_right = true;
                        adaptive.metrics.right_sampled.add(1);
                    }
                    match self.right.poll_next_unpin(cx) {
                        Poll::Ready(Some(Ok(batch))) => {
                            match adaptive.h.admit_batch(
                                JoinSide::Right,
                                &mut adaptive.rb,
                                batch,
                            )? {
                                Admission::Done(sampled) => {
                                    if let Some(bytes) = sampled {
                                        adaptive.metrics.sampled_right_bytes.add(bytes);
                                        ready_batches += 1;
                                        if ready_batches
                                            >= MAX_ADAPTIVE_READY_BATCHES_PER_POLL
                                        {
                                            cx.waker().wake_by_ref();
                                            return Poll::Pending;
                                        }
                                    }
                                }
                                Admission::Spilling { .. } => {}
                            }
                            continue;
                        }
                        Poll::Ready(Some(Err(err))) => {
                            adaptive.rb.err = Some(err);
                            let right_schema = self.right.schema();
                            self.right =
                                Box::pin(EmptyRecordBatchStream::new(right_schema));
                            adaptive.rb.eof = true;
                            adaptive.h.abandon(Reason::RightError);
                            continue;
                        }
                        Poll::Ready(None) => {
                            let right_schema = self.right.schema();
                            self.right =
                                Box::pin(EmptyRecordBatchStream::new(right_schema));
                            adaptive.rb.eof = true;
                            adaptive.h.on_eof(JoinSide::Right);
                            continue;
                        }
                        Poll::Pending => {}
                    }
                }
                Phase::SampleLeft
                | Phase::RetainingLeft
                | Phase::SampleRight
                | Phase::ReleasingFilter => {}
                Phase::Decided(_) => unreachable!("handled above"),
            }

            // `seen` is the loop-top nonterminal phase. Do not re-read `h.phase()` to build
            // the watch predicate; if the phase has already moved, re-enter the
            // loop immediately.
            let seen = phase;
            if adaptive.h.phase() != seen {
                adaptive.wait = None;
                continue;
            }

            let need_new_wait = match &adaptive.wait {
                Some((tagged, _)) => *tagged != seen,
                None => true,
            };
            if need_new_wait {
                #[cfg(test)]
                adaptive.h.run_before_watch_build_hook();

                let mut rx = adaptive.rx.clone();
                adaptive.wait = Some((
                    seen,
                    Box::pin(async move {
                        let _ = rx.wait_for(|ph| *ph != seen).await;
                    }),
                ));
            }

            if let Some((_, fut)) = adaptive.wait.as_mut()
                && fut.as_mut().poll(cx).is_ready()
            {
                adaptive.wait = None;
                continue;
            }

            return Poll::Pending;
        }
    }

    /// Commits the adaptive sampling decision and transitions to `WaitBuildSide`.
    fn apply_adaptive_decision(&mut self, decision: Decision) -> Result<()> {
        let adaptive = self
            .adaptive
            .take()
            .ok_or_else(|| internal_datafusion_err!("Missing adaptive state"))?;
        let filter_released = adaptive.h.is_filter_released();
        let AdaptiveState {
            left,
            lb,
            rb,
            on_left,
            build_args,
            metrics,
            ..
        } = *adaptive;

        match decision {
            Decision::KeepLeft(_) => {
                if filter_released {
                    self.build_report.detach_without_cancel();
                }
                // A right-side error observed during `SampleRight` rides the
                // probe replay: it must surface after the replayed prefix so
                // the build report below knows to skip the generation-wide
                // bounds barrier (see `transition_after_build_collected`).
                self.probe_replay_error_stashed = rb.err.is_some();
                let (prefix, left_stream) = lb.into_prefix_and_tail(left);
                let left_fut = OnceFut::new(collect_left_input(
                    self.random_state.clone(),
                    prefix,
                    left_stream,
                    on_left,
                    self.join_metrics.clone(),
                    need_produce_result_in_final(self.join_type),
                    1,
                    self.build_report.has_accumulator(),
                    build_args.config,
                    self.null_equality,
                    build_args.array_map_created_count,
                ));
                self.build_side = BuildSide::Initial(BuildSideInitialState { left_fut });

                if rb.has_buffered() || rb.eof {
                    let empty_right =
                        Box::pin(EmptyRecordBatchStream::new(self.right.schema()));
                    let right_tail = std::mem::replace(&mut self.right, empty_right);
                    self.right = Box::pin(ReplayStream::new(rb, right_tail));
                }
            }
            Decision::SwapRight => {
                metrics.build_swapped.add(1);
                self.build_report.detach_without_cancel();

                let swapped_join_type = self.join_type.swap();
                let empty_right_tail: SendableRecordBatchStream =
                    Box::pin(EmptyRecordBatchStream::new(self.right.schema()));

                let on_build = std::mem::replace(&mut self.on_right, on_left);

                let (prefix, right_build_tail) =
                    rb.into_prefix_and_tail(empty_right_tail);
                let left_fut = OnceFut::new(collect_left_input(
                    self.random_state.clone(),
                    prefix,
                    right_build_tail,
                    on_build,
                    self.join_metrics.clone(),
                    need_produce_result_in_final(swapped_join_type),
                    1,
                    false,
                    build_args.config,
                    self.null_equality,
                    build_args.array_map_created_count,
                ));
                self.build_side = BuildSide::Initial(BuildSideInitialState { left_fut });

                self.right = Box::pin(ReplayStream::new(lb, left));

                self.filter = self.filter.as_ref().map(JoinFilter::swap);
                self.join_type = swapped_join_type;
                for col_idx in &mut self.column_indices {
                    col_idx.side = col_idx.side.negate();
                }
                self.right_side_ordered = false;
            }
        }

        self.state = HashJoinStreamState::WaitBuildSide;
        Ok(())
    }

    /// Returns the next state after the build side has been fully collected
    /// and any required build-side coordination has completed.
    fn state_after_build_ready(
        join_type: JoinType,
        left_data: &JoinLeftData,
    ) -> HashJoinStreamState {
        let build_empty = !left_data.has_build_rows();
        // The map can be empty even when the build side has rows: under
        // `NullEqualsNothing`, build rows with a NULL join key are omitted. For
        // join types whose every output row requires a build match, that still
        // guarantees an empty result, so we can skip scanning the probe side.
        let map_empty = !left_data.has_matchable_build_rows();

        if (build_empty && join_type.empty_build_side_produces_empty_result())
            || (map_empty && join_type.empty_map_produces_empty_result())
        {
            HashJoinStreamState::Completed
        } else {
            HashJoinStreamState::FetchProbeBatch
        }
    }

    /// Transitions state after build-side data has been collected, automatically
    /// reporting build data to the accumulator when one is present.
    ///
    /// If a `build_accumulator` is configured, this method constructs the
    /// appropriate [`PartitionBuildData`], schedules the reporting future, and
    /// returns [`HashJoinStreamState::WaitPartitionBoundsReport`]. Otherwise it
    /// delegates to [`Self::state_after_build_ready`].
    ///
    /// A partition whose sampled right side errored (the error is stashed in
    /// its probe `ReplayStream`) reports *non-blocking* when its own local
    /// build proves the probe replay runs (nonempty build, or a join type
    /// that still probes on an empty build): it skips the generation-wide
    /// bounds barrier so the stashed error surfaces immediately instead of
    /// parking behind unrelated still-pending sibling left builds. The
    /// report still settles this partition's slot, the replayed prefix still
    /// precedes the error, and the empty-inner shortcut (`Completed`)
    /// still discards the error when the join cannot produce rows from an
    /// empty build.
    fn transition_after_build_collected(
        &mut self,
        left_data: &Arc<JoinLeftData>,
    ) -> Result<HashJoinStreamState> {
        if !self.build_report.has_accumulator() {
            return Ok(Self::state_after_build_ready(
                self.join_type,
                left_data.as_ref(),
            ));
        }

        let replay_state =
            Self::state_after_build_ready(self.join_type, left_data.as_ref());

        let pushdown = left_data.membership().clone();
        let bounds = left_data
            .bounds
            .clone()
            .unwrap_or_else(|| PartitionBounds::new(vec![]));
        // Arrow tracks null counts per array, so this costs no data scan.
        let keys_have_null = left_data
            .values()
            .iter()
            .any(|array| array.null_count() > 0);

        let build_data = match self.mode {
            PartitionMode::Partitioned => PartitionBuildData::Partitioned {
                partition_id: self.partition,
                pushdown,
                bounds,
                keys_have_null,
            },
            PartitionMode::CollectLeft => PartitionBuildData::CollectLeft {
                pushdown,
                bounds,
                keys_have_null,
            },
            PartitionMode::Auto => unreachable!(
                "PartitionMode::Auto should not be present at execution time. This is a bug in DataFusion, please report it!"
            ),
        };

        if self.probe_replay_error_stashed
            && matches!(replay_state, HashJoinStreamState::FetchProbeBatch)
        {
            // The local build proves the replayed probe batches (and the
            // stashed error after them) are observable: report without
            // parking behind still-pending sibling left builds.
            self.build_report.deliver_non_blocking(build_data)?;
            return Ok(HashJoinStreamState::FetchProbeBatch);
        }

        self.build_report.schedule(build_data);
        Ok(HashJoinStreamState::WaitPartitionBoundsReport)
    }

    /// Separate implementation function that unpins the [`HashJoinStream`] so
    /// that partial borrows work correctly
    fn poll_next_impl(
        &mut self,
        cx: &mut std::task::Context<'_>,
    ) -> Poll<Option<Result<RecordBatch>>> {
        loop {
            // First, check if we have any completed batches ready to emit
            if let Some(batch) = self.output_buffer.next_completed_batch() {
                return self
                    .join_metrics
                    .baseline
                    .record_poll(Poll::Ready(Some(Ok(batch))));
            }

            // Check if the coalescer has finished (limit reached and flushed)
            if self.output_buffer.is_finished() {
                return Poll::Ready(None);
            }

            return match self.state {
                HashJoinStreamState::AdaptiveSample => {
                    match ready!(self.poll_adaptive_sample(cx)) {
                        Ok(state) => handle_state!(Ok(state)),
                        Err(err) => return self.fail_terminal(err),
                    }
                }
                HashJoinStreamState::WaitBuildSide => {
                    match ready!(self.collect_build_side(cx)) {
                        Ok(state) => handle_state!(Ok(state)),
                        Err(err) => return self.fail_terminal(err),
                    }
                }
                HashJoinStreamState::WaitPartitionBoundsReport => {
                    match ready!(self.wait_for_partition_bounds_report(cx)) {
                        Ok(state) => handle_state!(Ok(state)),
                        Err(err) => return self.fail_terminal(err),
                    }
                }
                HashJoinStreamState::FetchProbeBatch => {
                    handle_state!(ready!(self.fetch_probe_batch(cx)))
                }
                HashJoinStreamState::ProcessProbeBatch(_) => {
                    handle_state!(self.process_probe_batch())
                }
                HashJoinStreamState::ExhaustedProbeSide => {
                    handle_state!(self.process_unmatched_build_batch())
                }
                HashJoinStreamState::Completed if !self.output_buffer.is_empty() => {
                    // Flush any remaining buffered data
                    self.output_buffer.finish()?;
                    // Continue loop to emit the flushed batch
                    continue;
                }
                HashJoinStreamState::Completed => Poll::Ready(None),
            };
        }
    }

    /// Optional step to wait until build-side information (hash maps or bounds) has been reported by all partitions.
    /// This state is only entered if a build accumulator is present.
    ///
    /// ## Why wait?
    ///
    /// The dynamic filter is only built once all partitions have reported their information (hash maps or bounds).
    /// If we do not wait here, the probe-side scan may start before the filter is ready.
    /// This can lead to the probe-side scan missing the opportunity to apply the filter
    /// and skip reading unnecessary data.
    fn wait_for_partition_bounds_report(
        &mut self,
        cx: &mut std::task::Context<'_>,
    ) -> Poll<Result<StatefulStreamResult<Option<RecordBatch>>>> {
        ready!(self.build_report.poll_delivery(cx))?;
        let next_state = {
            let build_side = self.build_side.try_as_ready()?;
            Self::state_after_build_ready(self.join_type, build_side.left_data.as_ref())
        };
        self.set_state(next_state);
        Poll::Ready(Ok(StatefulStreamResult::Continue))
    }

    /// Collects build-side data by polling `OnceFut` future from initialized build-side
    ///
    /// Updates build-side to `Ready`, and state to `FetchProbeSide`
    fn collect_build_side(
        &mut self,
        cx: &mut std::task::Context<'_>,
    ) -> Poll<Result<StatefulStreamResult<Option<RecordBatch>>>> {
        let build_timer = self.join_metrics.build_time.timer();
        // build hash table from left (build) side, if not yet done
        let left_data = ready!(
            self.build_side
                .try_as_initial_mut()?
                .left_fut
                .get_shared(cx)
        )?;
        build_timer.done();

        // Note: For null-aware anti join, we need to check the probe side (right) for NULLs,
        // not the build side (left). The probe-side NULL check happens during process_probe_batch.
        // The probe_side_has_null flag will be set there if any probe batch contains NULL.

        let next_state = self.transition_after_build_collected(&left_data)?;

        self.build_side = BuildSide::Ready(BuildSideReadyState { left_data });
        self.set_state(next_state);
        Poll::Ready(Ok(StatefulStreamResult::Continue))
    }

    /// Fetches next batch from probe-side
    ///
    /// If non-empty batch has been fetched, updates state to `ProcessProbeBatchState`,
    /// otherwise updates state to `ExhaustedProbeSide`
    fn fetch_probe_batch(
        &mut self,
        cx: &mut std::task::Context<'_>,
    ) -> Poll<Result<StatefulStreamResult<Option<RecordBatch>>>> {
        match ready!(self.right.poll_next_unpin(cx)) {
            None => {
                // Release the probe-side input pipeline's resources. The schema
                // is preserved so callers that still query `self.right.schema()`
                // (e.g. for unmatched-build emission) keep working.
                let right_schema = self.right.schema();
                self.right = Box::pin(EmptyRecordBatchStream::new(right_schema));
                self.state = HashJoinStreamState::ExhaustedProbeSide;
            }
            Some(Ok(batch)) => {
                // Precalculate hash values for fetched batch
                let keys_values = evaluate_expressions_to_arrays(&self.on_right, &batch)?;

                let valid_keys = if let Map::HashMap(_) =
                    self.build_side.try_as_ready()?.left_data.map()
                {
                    self.hashes_buffer.clear();
                    self.hashes_buffer.resize(batch.num_rows(), 0);
                    create_hashes(
                        &keys_values,
                        &self.random_state,
                        &mut self.hashes_buffer,
                    )?;
                    matchable_join_keys(&keys_values, self.null_equality)
                } else {
                    None
                };

                self.join_metrics.input_batches.add(1);
                self.join_metrics.input_rows.add(batch.num_rows());

                self.state =
                    HashJoinStreamState::ProcessProbeBatch(ProcessProbeBatchState {
                        batch,
                        values: keys_values,
                        valid_keys,
                        offset: (0, None),
                        joined_probe_idx: None,
                    });
            }
            Some(Err(err)) => return Poll::Ready(Err(err)),
        };

        Poll::Ready(Ok(StatefulStreamResult::Continue))
    }

    /// Joins current probe batch with build-side data and produces batch with matched output
    ///
    /// Updates state to `FetchProbeBatch`
    fn process_probe_batch(
        &mut self,
    ) -> Result<StatefulStreamResult<Option<RecordBatch>>> {
        let state = self.state.try_as_process_probe_batch_mut()?;
        let build_side = self.build_side.try_as_ready_mut()?;

        self.join_metrics
            .probe_hit_rate
            .add_total(state.batch.num_rows());

        let timer = self.join_metrics.join_time.timer();

        // Null-aware anti join semantics:
        // For LeftAnti: output LEFT (build) rows where LEFT.key NOT IN RIGHT.key
        // 1. If RIGHT (probe) contains NULL in any batch, no LEFT rows should be output
        // 2. LEFT rows with NULL keys should not be output (handled in final stage)
        if self.null_aware {
            // Mark that we've seen a probe batch with actual rows (probe side is non-empty)
            // Only set this if batch has rows - empty batches don't count
            // Use shared atomic state so all partitions can see this global information
            if state.batch.num_rows() > 0 {
                build_side
                    .left_data
                    .probe_side_non_empty
                    .store(true, Ordering::Relaxed);
            }

            // Check if probe side (RIGHT) contains NULL
            // Since null_aware validation ensures single column join, we only check the first column
            let probe_key_column = &state.values[0];
            if probe_key_column.null_count() > 0 {
                // Found NULL in probe side - set shared flag to prevent any output
                build_side
                    .left_data
                    .probe_side_has_null
                    .store(true, Ordering::Relaxed);
            }

            // If probe side has NULL (detected in this or any other partition), return empty result
            if build_side
                .left_data
                .probe_side_has_null
                .load(Ordering::Relaxed)
            {
                timer.done();
                self.state = HashJoinStreamState::FetchProbeBatch;
                return Ok(StatefulStreamResult::Continue);
            }
        }

        let is_empty = !build_side.left_data.has_matchable_build_rows();

        if is_empty {
            let result = build_batch_empty_build_side(
                &self.schema,
                build_side.left_data.batch(),
                &state.batch,
                &self.column_indices,
                self.join_type,
            )?;
            timer.done();
            self.output_buffer.push_batch(result)?;
            self.state = HashJoinStreamState::FetchProbeBatch;

            return Ok(StatefulStreamResult::Continue);
        }

        // get the matched by join keys indices
        let (left_indices, right_indices, next_offset) = match build_side.left_data.map()
        {
            Map::HashMap(map) => lookup_join_hashmap(
                map.as_ref(),
                build_side.left_data.values(),
                &state.values,
                self.null_equality,
                &self.hashes_buffer,
                state.valid_keys.as_ref(),
                self.batch_size,
                state.offset,
                &mut self.probe_indices_buffer,
                &mut self.build_indices_buffer,
            )?,
            Map::ArrayMap(array_map) => {
                let next_offset = array_map.get_matched_indices_with_limit_offset(
                    &state.values,
                    self.batch_size,
                    state.offset,
                    &mut self.probe_indices_buffer,
                    &mut self.build_indices_buffer,
                )?;
                (
                    UInt64Array::from(self.build_indices_buffer.clone()),
                    UInt32Array::from(self.probe_indices_buffer.clone()),
                    next_offset,
                )
            }
        };

        let distinct_right_indices_count = count_distinct_sorted_indices(&right_indices);

        self.join_metrics
            .probe_hit_rate
            .add_part(distinct_right_indices_count);

        self.join_metrics.avg_fanout.add_part(left_indices.len());

        self.join_metrics
            .avg_fanout
            .add_total(distinct_right_indices_count);

        // apply join filter if exists
        let (left_indices, right_indices) = if let Some(filter) = &self.filter {
            apply_join_filter_to_indices(
                build_side.left_data.batch(),
                &state.batch,
                left_indices,
                right_indices,
                filter,
                JoinSide::Left,
                None,
                self.join_type,
            )?
        } else {
            (left_indices, right_indices)
        };

        // mark joined left-side indices as visited, if required by join type
        if need_produce_result_in_final(self.join_type) {
            let mut bitmap = build_side.left_data.visited_indices_bitmap().lock();
            left_indices.iter().flatten().for_each(|x| {
                bitmap.set_bit(x as usize, true);
            });
        }

        // The goals of index alignment for different join types are:
        //
        // 1) Right & FullJoin -- to append all missing probe-side indices between
        //    previous (excluding) and current joined indices.
        // 2) SemiJoin -- deduplicate probe indices in range between previous
        //    (excluding) and current joined indices.
        // 3) AntiJoin -- return only missing indices in range between
        //    previous and current joined indices.
        //    Inclusion/exclusion of the indices themselves don't matter
        //
        // As a summary -- alignment range can be produced based only on
        // joined (matched with filters applied) probe side indices, excluding starting one
        // (left from previous iteration).

        // if any rows have been joined -- get last joined probe-side (right) row
        // it's important that index counts as "joined" after hash collisions checks
        // and join filters applied.
        let last_joined_right_idx = match right_indices.len() {
            0 => None,
            n => Some(right_indices.value(n - 1) as usize),
        };

        // Calculate range and perform alignment.
        // In case probe batch has been processed -- align all remaining rows.
        let index_alignment_range_start = state.joined_probe_idx.map_or(0, |v| v + 1);
        let index_alignment_range_end = if next_offset.is_none() {
            state.batch.num_rows()
        } else {
            last_joined_right_idx.map_or(0, |v| v + 1)
        };

        let (left_indices, right_indices) = adjust_indices_by_join_type(
            left_indices,
            right_indices,
            index_alignment_range_start..index_alignment_range_end,
            self.join_type,
            self.right_side_ordered,
        )?;

        // Build output batch and push to coalescer
        let (build_batch, probe_batch, join_side) =
            if self.join_type == JoinType::RightMark {
                (&state.batch, build_side.left_data.batch(), JoinSide::Right)
            } else {
                (build_side.left_data.batch(), &state.batch, JoinSide::Left)
            };

        let batch = build_batch_from_indices(
            &self.schema,
            build_batch,
            probe_batch,
            &left_indices,
            &right_indices,
            &self.column_indices,
            join_side,
            self.join_type,
        )?;

        let push_status = self.output_buffer.push_batch(batch)?;

        timer.done();

        // If limit reached, finish and move to Completed state
        if push_status == PushBatchStatus::LimitReached {
            self.output_buffer.finish()?;
            self.set_state(HashJoinStreamState::Completed);
            return Ok(StatefulStreamResult::Continue);
        }

        if next_offset.is_none() {
            self.state = HashJoinStreamState::FetchProbeBatch;
        } else {
            state.advance(
                next_offset
                    .ok_or_else(|| internal_datafusion_err!("unexpected None offset"))?,
                last_joined_right_idx,
            )
        };

        Ok(StatefulStreamResult::Continue)
    }

    /// Processes unmatched build-side rows for certain join types and produces output batch
    ///
    /// Updates state to `Completed`
    fn process_unmatched_build_batch(
        &mut self,
    ) -> Result<StatefulStreamResult<Option<RecordBatch>>> {
        let timer = self.join_metrics.join_time.timer();

        if !need_produce_result_in_final(self.join_type) {
            timer.done();
            self.set_state(HashJoinStreamState::Completed);
            return Ok(StatefulStreamResult::Continue);
        }

        let left_data = Arc::clone(&self.build_side.try_as_ready()?.left_data);

        // For null-aware anti join, if probe side had NULL, no rows should be output
        // Check shared atomic state to get global knowledge across all partitions
        if self.null_aware && left_data.probe_side_has_null.load(Ordering::Relaxed) {
            timer.done();
            self.set_state(HashJoinStreamState::Completed);
            return Ok(StatefulStreamResult::Continue);
        }
        if !left_data.report_probe_completed() {
            timer.done();
            self.set_state(HashJoinStreamState::Completed);
            return Ok(StatefulStreamResult::Continue);
        }

        // use the global left bitmap to produce the left indices and right indices
        let (mut left_side, mut right_side) = get_final_indices_from_shared_bitmap(
            left_data.visited_indices_bitmap(),
            self.join_type,
            true,
        );

        // For null-aware anti join, filter out LEFT rows with NULL in join keys
        // BUT only if the probe side (RIGHT) was non-empty. If probe side is empty,
        // NULL NOT IN (empty) = TRUE, so NULL rows should be returned.
        // Use shared atomic state to get global knowledge across all partitions
        if self.null_aware
            && self.join_type == JoinType::LeftAnti
            && left_data.probe_side_non_empty.load(Ordering::Relaxed)
        {
            // Since null_aware validation ensures single column join, we only check the first column
            let build_key_column = &left_data.values()[0];

            // Filter out indices where the key is NULL
            let filtered_indices: Vec<u64> = left_side
                .iter()
                .filter_map(|idx| {
                    let idx_usize = idx.unwrap() as usize;
                    if build_key_column.is_null(idx_usize) {
                        None // Skip rows with NULL keys
                    } else {
                        Some(idx.unwrap())
                    }
                })
                .collect();

            left_side = UInt64Array::from(filtered_indices);

            // Update right_side to match the new length
            let mut builder = arrow::array::UInt32Builder::with_capacity(left_side.len());
            builder.append_nulls(left_side.len());
            right_side = builder.finish();
        }

        self.join_metrics.input_batches.add(1);
        self.join_metrics.input_rows.add(left_side.len());

        timer.done();

        self.set_state(HashJoinStreamState::Completed);

        // Push final unmatched indices to output buffer
        if !left_side.is_empty() {
            let empty_right_batch = RecordBatch::new_empty(self.right.schema());
            let batch = build_batch_from_indices(
                &self.schema,
                left_data.batch(),
                &empty_right_batch,
                &left_side,
                &right_side,
                &self.column_indices,
                JoinSide::Left,
                self.join_type,
            )?;
            let push_status = self.output_buffer.push_batch(batch)?;

            // If limit reached, finish the coalescer
            if push_status == PushBatchStatus::LimitReached {
                self.output_buffer.finish()?;
            }
        }

        Ok(StatefulStreamResult::Continue)
    }
}

impl Stream for HashJoinStream {
    type Item = Result<RecordBatch>;

    fn poll_next(
        mut self: std::pin::Pin<&mut Self>,
        cx: &mut std::task::Context<'_>,
    ) -> Poll<Option<Self::Item>> {
        self.poll_next_impl(cx)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::joins::hash_join::shared_bounds::{
        PushdownStrategy, completed_partitions_for_test,
        make_partitioned_accumulator_for_test,
    };

    fn empty_build_data(partition_id: usize) -> PartitionBuildData {
        PartitionBuildData::Partitioned {
            partition_id,
            pushdown: PushdownStrategy::Empty,
            bounds: PartitionBounds::new(vec![]),
            keys_have_null: false,
        }
    }

    fn partitioned_handle(acc: &Arc<SharedBuildAccumulator>) -> BuildReportHandle {
        BuildReportHandle::new(0, PartitionMode::Partitioned, Some(Arc::clone(acc)))
    }

    #[test]
    fn build_report_handle_cancels_scheduled_partition_on_drop() {
        let acc = Arc::new(make_partitioned_accumulator_for_test(2));

        {
            let mut handle = partitioned_handle(&acc);
            handle.schedule(empty_build_data(0));
            assert_eq!(handle.state(), &BuildReportState::Scheduled);
        }

        assert_eq!(completed_partitions_for_test(&acc), 1);
    }

    #[test]
    fn build_report_handle_does_not_cancel_delivered_partition_on_drop() {
        let acc = Arc::new(make_partitioned_accumulator_for_test(1));

        {
            let mut handle = partitioned_handle(&acc);
            handle.schedule(empty_build_data(0));
            let mut cx = std::task::Context::from_waker(futures::task::noop_waker_ref());
            assert!(matches!(handle.poll_delivery(&mut cx), Poll::Ready(Ok(()))));
            assert_eq!(handle.state(), &BuildReportState::Delivered);
        }

        assert_eq!(completed_partitions_for_test(&acc), 1);
    }

    #[test]
    fn build_report_handle_cancel_pending_is_idempotent() {
        let acc = Arc::new(make_partitioned_accumulator_for_test(2));
        let mut handle = partitioned_handle(&acc);
        handle.schedule(empty_build_data(0));

        handle.cancel_pending();
        handle.cancel_pending();

        assert_eq!(handle.state(), &BuildReportState::Canceled);
        assert_eq!(completed_partitions_for_test(&acc), 1);
    }

    #[test]
    fn build_report_handle_no_accumulator_finalizes() {
        let mut handle = BuildReportHandle::new(0, PartitionMode::Partitioned, None);

        handle.schedule(empty_build_data(0));
        handle.cancel_pending();

        assert_eq!(handle.state(), &BuildReportState::Finalized);
    }
}
