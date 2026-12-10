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

//! End-to-end and adversarial tests for native runtime adaptive build-side
//! selection inside [`HashJoinExec`].

use std::collections::{HashMap, VecDeque};
use std::fmt;
use std::pin::Pin;
use std::ptr::NonNull;
use std::sync::Arc;
use std::sync::Barrier;
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
use std::task::{Context, Poll};
use std::time::Duration;

#[cfg(not(feature = "force_hash_collisions"))]
use arrow::array::ArrayRef;
use arrow::array::{Int32Array, StringArray};
use arrow::datatypes::{DataType, Field, Schema, SchemaRef};
use arrow::record_batch::RecordBatch;
use datafusion_common::config::ConfigOptions;
use datafusion_common::test_util::batches_to_sort_string;
use datafusion_common::tree_node::TreeNodeRecursion;
use datafusion_common::utils::memory::RecordBatchMemoryCounter;
use datafusion_common::{
    DataFusionError, JoinSide, JoinType, NullEquality, Result, ScalarValue, exec_err,
};
use datafusion_common_runtime::SpawnedTask;
use datafusion_execution::TaskContext;
use datafusion_execution::config::SessionConfig;
use datafusion_execution::disk_manager::{DiskManagerBuilder, DiskManagerMode};
use datafusion_execution::memory_pool::{
    GreedyMemoryPool, MemoryConsumer, MemoryLimit, MemoryPool, MemoryReservation,
};
use datafusion_execution::runtime_env::{RuntimeEnv, RuntimeEnvBuilder};
use datafusion_expr::Operator;
#[cfg(not(feature = "force_hash_collisions"))]
use datafusion_physical_expr::expressions::CaseExpr;
use datafusion_physical_expr::expressions::{
    BinaryExpr, Column, DynamicFilterPhysicalExpr, Literal,
};
use datafusion_physical_expr::{
    EquivalenceProperties, LexOrdering, PhysicalExpr, PhysicalExprRef, PhysicalSortExpr,
};
use futures::future::join_all;
use futures::task::{ArcWake, waker_ref};
use futures::{FutureExt, Stream, StreamExt};
#[cfg(not(feature = "force_hash_collisions"))]
use parking_lot::Mutex;
use tokio::sync::{Notify, Semaphore};

use crate::execution_plan::{Boundedness, EmissionType};
use crate::filter::FilterExecBuilder;
#[cfg(not(feature = "force_hash_collisions"))]
use crate::hash_utils::create_hashes;
use crate::joins::hash_join::adaptive::{
    AdaptiveBuildCoordinator, Claim, Decision, PendingAdmission, Phase, Reason,
    ReplayStream, RetainMode, RetainedBatch, SideBuf, Ticket,
};
#[cfg(not(feature = "force_hash_collisions"))]
use crate::joins::hash_join::adaptive::{
    GateReleaseGuard, TestGate, install_filter_release_pause,
};
use crate::joins::hash_join::exec::HashJoinExec;
#[cfg(not(feature = "force_hash_collisions"))]
use crate::joins::hash_join::shared_bounds::completed_partitions_for_test;
use crate::joins::hash_join::shared_bounds::{
    SharedBuildAccumulator, make_partitioned_accumulator_for_test,
};
use crate::joins::utils::{ColumnIndex, JoinFilter};
use crate::joins::{JoinOn, PartitionMode};
use crate::metrics::{ExecutionPlanMetricsSet, MetricsSet, SpillMetrics};
#[cfg(not(feature = "force_hash_collisions"))]
use crate::repartition::REPARTITION_RANDOM_STATE;
use crate::repartition::RepartitionExec;
use crate::spill::SpillManager;
use crate::{
    ChildrenPropertiesMode, DisplayAs, DisplayFormatType, ExecutionPlan, Partitioning,
    PlanProperties, RecordBatchStream, ReplaceChildrenOptions, SendableRecordBatchStream,
    common,
};

const TEST_TIMEOUT: Duration = Duration::from_secs(15);
#[cfg(not(feature = "force_hash_collisions"))]
const GATE_TIMEOUT: Duration = Duration::from_secs(5);
/// Bounded wait for an in-flight single-batch spill write to resolve on the
/// blocking pool while manually driving a stream: such writes are tiny and
/// either complete in milliseconds or fail immediately, so this is a very
/// generous margin.
#[cfg(not(feature = "force_hash_collisions"))]
const SPILL_WRITE_WAIT: Duration = Duration::from_secs(2);

/// Wraps a [`GreedyMemoryPool`] while recording peak reserved bytes.
#[derive(Debug)]
struct PeakTrackingMemoryPool {
    inner: GreedyMemoryPool,
    peak: AtomicUsize,
    #[cfg(not(feature = "force_hash_collisions"))]
    pause_next_grow: Mutex<Option<(Arc<TestGate>, Arc<TestGate>)>>,
}

impl PeakTrackingMemoryPool {
    fn new(limit: usize) -> Self {
        Self {
            inner: GreedyMemoryPool::new(limit),
            peak: AtomicUsize::new(0),
            #[cfg(not(feature = "force_hash_collisions"))]
            pause_next_grow: Mutex::default(),
        }
    }

    fn peak_reserved(&self) -> usize {
        self.peak.load(Ordering::SeqCst)
    }

    fn update_peak(&self) {
        let cur = self.inner.reserved();
        self.peak.fetch_max(cur, Ordering::SeqCst);
    }
}

impl fmt::Display for PeakTrackingMemoryPool {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "PeakTrackingMemoryPool({})", self.inner)
    }
}

impl MemoryPool for PeakTrackingMemoryPool {
    fn name(&self) -> &str {
        "PeakTrackingMemoryPool"
    }

    fn grow(&self, reservation: &MemoryReservation, additional: usize) {
        self.inner.grow(reservation, additional);
        self.update_peak();
    }

    fn shrink(&self, reservation: &MemoryReservation, shrink: usize) {
        self.inner.shrink(reservation, shrink);
    }

    fn try_grow(&self, reservation: &MemoryReservation, additional: usize) -> Result<()> {
        #[cfg(not(feature = "force_hash_collisions"))]
        {
            let pause = self.pause_next_grow.lock().take();
            if let Some((entered, resume)) = pause {
                entered.open();
                assert!(resume.wait_timeout(GATE_TIMEOUT));
            }
        }
        self.inner.try_grow(reservation, additional)?;
        self.update_peak();
        Ok(())
    }

    fn reserved(&self) -> usize {
        self.inner.reserved()
    }

    fn memory_limit(&self) -> MemoryLimit {
        self.inner.memory_limit()
    }
}

fn is_filter_complete(filter: &DynamicFilterPhysicalExpr) -> bool {
    filter.wait_complete().now_or_never().is_some()
}

fn is_filter_unblocked_or_complete(filter: &DynamicFilterPhysicalExpr) -> bool {
    filter.wait_unblocked().now_or_never().is_some()
}

fn is_literal_true(expr: &Arc<dyn PhysicalExpr>) -> bool {
    expr.downcast_ref::<Literal>()
        .is_some_and(|lit| lit.value() == &ScalarValue::Boolean(Some(true)))
}

/// Finds a deterministic `i32` key `>= start` that hashes to `target_part` under
/// `REPARTITION_RANDOM_STATE` with `num_partitions` partitions.
#[cfg(not(feature = "force_hash_collisions"))]
fn key_for_partition_from(target_part: usize, num_partitions: usize, start: i32) -> i32 {
    let mut hash_buf = [0u64; 1];
    for candidate in start..start.saturating_add(100_000) {
        let arr: ArrayRef = Arc::new(Int32Array::from(vec![candidate]));
        hash_buf[0] = 0;
        create_hashes(
            &[arr],
            REPARTITION_RANDOM_STATE.random_state(),
            &mut hash_buf,
        )
        .unwrap();
        if (hash_buf[0] % (num_partitions as u64)) as usize == target_part {
            return candidate;
        }
    }
    panic!("failed to find key for partition {target_part}/{num_partitions}");
}

#[cfg(not(feature = "force_hash_collisions"))]
fn key_for_partition(target_part: usize, num_partitions: usize) -> i32 {
    key_for_partition_from(target_part, num_partitions, 1)
}

/// Waits briefly for background `RepartitionExec` tasks to drop after plan
/// teardown and asserts that all pool reservations return to zero.
async fn assert_pool_returns_to_zero(pool: &PeakTrackingMemoryPool) {
    for _ in 0..50 {
        if pool.reserved() == 0 {
            return;
        }
        tokio::task::yield_now().await;
    }
    assert_eq!(pool.reserved(), 0);
}

fn metric_sum(metrics: &MetricsSet, name: &str) -> usize {
    metrics.sum_by_name(name).map(|v| v.as_usize()).unwrap_or(0)
}

/// Spill manager for direct [`SideBuf`] tests: a default runtime environment
/// (temporary files on the local disk) and an unregistered metric set.
fn sidebuf_test_spiller(schema: &SchemaRef) -> SpillManager {
    SpillManager::new(
        Arc::new(RuntimeEnv::default()),
        SpillMetrics::new(&ExecutionPlanMetricsSet::new(), 0),
        Arc::clone(schema),
    )
}

fn assert_no_adaptive_metrics(metrics: &MetricsSet) {
    for name in [
        "adaptive_build_swapped",
        "adaptive_right_sampled",
        "adaptive_sampled_left_bytes",
        "adaptive_sampled_right_bytes",
        "adaptive_sample_poll_time",
        "adaptive_decision_wall_time",
        "adaptive_decision_reason_swap_right",
        "adaptive_decision_reason_left_small",
        "adaptive_decision_reason_left_guard_reached",
        "adaptive_decision_reason_right_crossed",
        "adaptive_decision_reason_right_error",
        "adaptive_decision_reason_abandoned",
        "adaptive_decision_reason_duplicate",
    ] {
        assert!(
            metrics.sum_by_name(name).is_none(),
            "expected no adaptive metric `{name}` on stock path, found {:?}",
            metrics.sum_by_name(name)
        );
    }
}

/// Builds a coordinator with explicit per-side sampling caps so asymmetric
/// probe budgets can be exercised with tiny fixtures.
fn make_coordinator_with_caps(
    p: usize,
    left_cap: usize,
    probe_cap: usize,
    probe_hash_entry_bytes: usize,
    batch_size: usize,
) -> (
    Arc<SharedBuildAccumulator>,
    Arc<AdaptiveBuildCoordinator>,
    ExecutionPlanMetricsSet,
) {
    let acc = Arc::new(make_partitioned_accumulator_for_test(p));
    let metrics = ExecutionPlanMetricsSet::new();
    let coord = AdaptiveBuildCoordinator::new_with_caps(
        p,
        left_cap,
        probe_cap,
        probe_hash_entry_bytes,
        batch_size,
        &acc,
        &metrics,
    );
    (acc, coord, metrics)
}

fn coordinator_ticket(coord: &Arc<AdaptiveBuildCoordinator>, partition: usize) -> Ticket {
    let Claim::Adaptive(t) = coord.claim(partition) else {
        panic!("expected adaptive ticket for partition {partition}");
    };
    t
}

#[test]
fn adaptive_asymmetric_probe_cap_keeps_moderate_left_and_dynamic_filter() {
    // The planned build (left) side is capped by the configured threshold on
    // retained buffer bytes alone: 5_000 sampled bytes fit the 10_000-byte
    // left cap, so the join keeps the planned build side and its dynamic
    // filter even though the bytes far exceed the tighter 200-byte probe cap.
    let (acc, coord, _metrics) = make_coordinator_with_caps(1, 10_000, 200, 16, 1024);
    let t0 = coordinator_ticket(&coord, 0);
    t0.on_batch(JoinSide::Left, 5_000, 1);
    assert_eq!(coord.phase(), Phase::SampleLeft);
    t0.on_eof(JoinSide::Left);
    assert_eq!(
        coord.phase(),
        Phase::Decided(Decision::KeepLeft(Reason::LeftSmall))
    );
    assert!(!coord.is_filter_released());
    assert!(!acc.is_filter_complete_for_test());
}

#[test]
fn adaptive_asymmetric_probe_cap_rejects_marginal_near_tie_swap() {
    // The planned build side crosses the 10_000-byte threshold, so the join
    // enters `SampleRight` after unblocking (but not finalizing) the dynamic
    // filter. This is a genuine near tie: the probe side's sampled bytes
    // (9_900) are barely below the sampled left bytes (10_001), yet they still
    // exceed the tighter 200-byte probe cap (9_900 + 1 row * 16 B effective
    // bytes). Such a low-benefit marginal swap must be rejected.
    let (acc, coord, metrics) = make_coordinator_with_caps(1, 10_000, 200, 16, 1024);
    let t0 = coordinator_ticket(&coord, 0);
    t0.on_batch(JoinSide::Left, 10_001, 2);
    assert_eq!(coord.phase(), Phase::SampleRight);
    // Deferred finalization: the filter is unblocked but neither discharged
    // nor completed; a later KeepLeft still publishes the real filter.
    assert!(!coord.is_filter_released());
    assert!(acc.is_filter_unblocked_or_complete_for_test());
    assert!(!acc.is_filter_complete_for_test());

    t0.on_batch(JoinSide::Right, 9_900, 1);
    assert_eq!(
        coord.phase(),
        Phase::Decided(Decision::KeepLeft(Reason::RightCrossed))
    );
    assert!(!coord.is_filter_released());
    assert!(!acc.is_filter_complete_for_test());
    assert_eq!(
        metric_sum(
            &metrics.clone_inner(),
            "adaptive_decision_reason_right_crossed"
        ),
        1
    );
}

#[test]
fn adaptive_asymmetric_probe_cap_swaps_within_probe_budget() {
    // Once the planned build side crosses its threshold, the planned probe
    // side swaps in when its effective bytes (sampled bytes plus the per-row
    // hash-entry estimate) fit the tighter probe cap: 100 bytes + 5 rows * 16 B
    // = 180 <= 200.
    let (acc, coord, metrics) = make_coordinator_with_caps(1, 10_000, 200, 16, 1024);
    let t0 = coordinator_ticket(&coord, 0);
    t0.on_batch(JoinSide::Left, 20_000, 2);
    assert_eq!(coord.phase(), Phase::SampleRight);
    // The filter is unblocked (awaitable waiters released) but still live.
    assert!(acc.is_filter_unblocked_or_complete_for_test());
    assert!(!acc.is_filter_complete_for_test());

    t0.on_batch(JoinSide::Right, 100, 5);
    assert_eq!(coord.phase(), Phase::SampleRight);
    t0.on_eof(JoinSide::Right);
    // The final right EOF discharges and completes the filter with
    // `lit(true)` *before* committing `SwapRight`.
    assert_eq!(coord.phase(), Phase::Decided(Decision::SwapRight));
    assert!(coord.is_filter_released());
    assert_eq!(
        metric_sum(
            &metrics.clone_inner(),
            "adaptive_decision_reason_swap_right"
        ),
        1
    );
    assert!(acc.is_filter_complete_for_test());
}

#[test]
fn adaptive_probe_hash_entry_estimate_charges_probe_rows_only() {
    // Symmetric byte caps: both sides share the same 10_000-byte budget and
    // batch/row guards, so any behavioral difference comes purely from the
    // per-row hash-entry estimate charged to the probe side alone.
    let (acc, coord, _metrics) = make_coordinator_with_caps(1, 10_000, 10_000, 16, 1024);
    let t0 = coordinator_ticket(&coord, 0);
    // 1_000 narrow (zero-byte) rows on the planned build side are not charged
    // the estimate: the left side stays within its budget, keeps the planned
    // build side, and preserves the dynamic filter.
    t0.on_batch(JoinSide::Left, 0, 1_000);
    t0.on_eof(JoinSide::Left);
    assert_eq!(
        coord.phase(),
        Phase::Decided(Decision::KeepLeft(Reason::LeftSmall))
    );
    assert!(!coord.is_filter_released());
    assert!(!acc.is_filter_complete_for_test());

    // The same 1_000 narrow rows on the planned probe side are charged 16 B of
    // hash-table state per row: 0 bytes + 1_000 * 16 B = 16_000 > 10_000, so
    // swapping is rejected even though raw probe bytes fit the budget.
    let (_acc2, coord2, _metrics2) =
        make_coordinator_with_caps(1, 10_000, 10_000, 16, 1024);
    let r0 = coordinator_ticket(&coord2, 0);
    r0.on_batch(JoinSide::Left, 20_000, 1);
    assert_eq!(coord2.phase(), Phase::SampleRight);
    r0.on_batch(JoinSide::Right, 0, 1_000);
    assert_eq!(
        coord2.phase(),
        Phase::Decided(Decision::KeepLeft(Reason::RightCrossed))
    );
}

#[test]
fn adaptive_probe_cap_clamped_to_internal_maximum_for_large_thresholds() {
    // With a large configured threshold, the planned build side is capped by
    // the full threshold while swap eligibility is clamped to the internal
    // 32 MiB probe maximum.
    let acc = Arc::new(make_partitioned_accumulator_for_test(1));
    let metrics = ExecutionPlanMetricsSet::new();
    let coord =
        AdaptiveBuildCoordinator::new(1, 256 * 1024 * 1024, 1024 * 1024, &acc, &metrics);
    let t0 = coordinator_ticket(&coord, 0);
    // A 33 MiB planned build side still fits the configured 256 MiB threshold.
    t0.on_batch(JoinSide::Left, 33 * 1024 * 1024, 1);
    assert_eq!(coord.phase(), Phase::SampleLeft);
    t0.on_eof(JoinSide::Left);
    assert_eq!(
        coord.phase(),
        Phase::Decided(Decision::KeepLeft(Reason::LeftSmall))
    );
    assert!(!coord.is_filter_released());

    // Swap eligibility is clamped to 32 MiB effective probe bytes: a probe
    // side one effective byte over the clamp is rejected even though the
    // configured threshold would admit it. One sampled right row charges the
    // 16 B/row estimate: 32 MiB - 15 raw bytes + 1 row * 16 B = 32 MiB + 1.
    let acc2 = Arc::new(make_partitioned_accumulator_for_test(1));
    let metrics2 = ExecutionPlanMetricsSet::new();
    let coord2 = AdaptiveBuildCoordinator::new(
        1,
        256 * 1024 * 1024,
        1024 * 1024,
        &acc2,
        &metrics2,
    );
    let r0 = coordinator_ticket(&coord2, 0);
    r0.on_batch(JoinSide::Left, 256 * 1024 * 1024 + 1, 1);
    assert_eq!(coord2.phase(), Phase::SampleRight);
    r0.on_batch(JoinSide::Right, 32 * 1024 * 1024 - 15, 1);
    assert_eq!(
        coord2.phase(),
        Phase::Decided(Decision::KeepLeft(Reason::RightCrossed))
    );

    // ... while a probe side exactly at the clamp stays eligible and swaps:
    // 32 MiB - 16 raw bytes + 1 row * 16 B = 32 MiB effective bytes.
    let acc3 = Arc::new(make_partitioned_accumulator_for_test(1));
    let metrics3 = ExecutionPlanMetricsSet::new();
    let coord3 = AdaptiveBuildCoordinator::new(
        1,
        256 * 1024 * 1024,
        1024 * 1024,
        &acc3,
        &metrics3,
    );
    let s0 = coordinator_ticket(&coord3, 0);
    s0.on_batch(JoinSide::Left, 256 * 1024 * 1024 + 1, 1);
    assert_eq!(coord3.phase(), Phase::SampleRight);
    s0.on_batch(JoinSide::Right, 32 * 1024 * 1024 - 16, 1);
    assert_eq!(coord3.phase(), Phase::SampleRight);
    s0.on_eof(JoinSide::Right);
    assert_eq!(coord3.phase(), Phase::Decided(Decision::SwapRight));
}

fn make_ctx_with(
    cap: usize,
    batch_size: usize,
    pool: Option<Arc<PeakTrackingMemoryPool>>,
    disable_disk: bool,
    tweak: impl FnOnce(&mut ConfigOptions),
) -> Arc<TaskContext> {
    let mut cfg = SessionConfig::default().with_batch_size(batch_size);
    let opts = cfg.options_mut();
    opts.execution.hash_join_adaptive_build_side_threshold_bytes = cap;
    opts.execution.hash_join_buffering_capacity = 0;
    tweak(opts);

    let mut rt_builder = RuntimeEnvBuilder::new();
    if let Some(pool) = pool {
        rt_builder = rt_builder.with_memory_pool(pool);
    }
    if disable_disk {
        rt_builder = rt_builder.with_disk_manager_builder(
            DiskManagerBuilder::default().with_mode(DiskManagerMode::Disabled),
        );
    }
    let rt = rt_builder.build_arc().unwrap();
    Arc::new(
        TaskContext::default()
            .with_session_config(cfg)
            .with_runtime(rt),
    )
}

fn make_ctx(
    cap: usize,
    batch_size: usize,
    pool: Option<Arc<PeakTrackingMemoryPool>>,
    disable_disk: bool,
) -> Arc<TaskContext> {
    make_ctx_with(cap, batch_size, pool, disable_disk, |_| {})
}

fn schema_with_meta(side: &str, val: &str, pad: &str) -> SchemaRef {
    let mut k_meta = HashMap::new();
    k_meta.insert("origin".to_string(), format!("{side}_key"));
    let mut v_meta = HashMap::new();
    v_meta.insert("origin".to_string(), format!("{side}_val"));
    let mut s_meta = HashMap::new();
    s_meta.insert("origin".to_string(), format!("{side}_pad"));

    Arc::new(Schema::new(vec![
        Field::new("k", DataType::Int32, true).with_metadata(k_meta),
        Field::new(val, DataType::Int32, true).with_metadata(v_meta),
        Field::new(pad, DataType::Utf8, false).with_metadata(s_meta),
    ]))
}

fn left_schema_with_meta() -> SchemaRef {
    schema_with_meta("left", "lv", "lpad")
}

fn right_schema_with_meta() -> SchemaRef {
    schema_with_meta("right", "rv", "rpad")
}

fn schemas_and_on() -> Result<(SchemaRef, SchemaRef, JoinOn)> {
    let l_schema = left_schema_with_meta();
    let r_schema = right_schema_with_meta();
    let on: JoinOn = vec![(
        Arc::new(Column::new_with_schema("k", &l_schema)?),
        Arc::new(Column::new_with_schema("k", &r_schema)?),
    )];
    Ok((l_schema, r_schema, on))
}

fn make_batch(
    schema: &SchemaRef,
    keys: &[Option<i32>],
    vals: &[Option<i32>],
    pad_len: usize,
) -> RecordBatch {
    let pad_str = "x".repeat(pad_len);
    let pads: Vec<&str> = vec![pad_str.as_str(); keys.len()];
    RecordBatch::try_new(
        Arc::clone(schema),
        vec![
            Arc::new(Int32Array::from(keys.to_vec())),
            Arc::new(Int32Array::from(vals.to_vec())),
            Arc::new(StringArray::from(pads)),
        ],
    )
    .unwrap()
}

/// Custom test `ExecutionPlan` producing per-partition streams from a factory closure.
struct CustomPlan {
    props: Arc<PlanProperties>,
    factory: Arc<
        dyn Fn(usize, Arc<TaskContext>) -> Result<SendableRecordBatchStream>
            + Send
            + Sync,
    >,
}

impl fmt::Debug for CustomPlan {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "CustomPlan")
    }
}

impl CustomPlan {
    fn new(
        schema: SchemaRef,
        partitioning: Partitioning,
        factory: impl Fn(usize, Arc<TaskContext>) -> Result<SendableRecordBatchStream>
        + Send
        + Sync
        + 'static,
    ) -> Self {
        Self::with_props(
            PlanProperties::new(
                EquivalenceProperties::new(schema),
                partitioning,
                EmissionType::Incremental,
                Boundedness::Bounded,
            ),
            factory,
        )
    }

    fn with_props(
        props: PlanProperties,
        factory: impl Fn(usize, Arc<TaskContext>) -> Result<SendableRecordBatchStream>
        + Send
        + Sync
        + 'static,
    ) -> Self {
        Self {
            props: Arc::new(props),
            factory: Arc::new(factory),
        }
    }
}

impl DisplayAs for CustomPlan {
    fn fmt_as(&self, _t: DisplayFormatType, f: &mut fmt::Formatter) -> fmt::Result {
        write!(f, "CustomPlan")
    }
}

impl ExecutionPlan for CustomPlan {
    fn name(&self) -> &'static str {
        "CustomPlan"
    }

    fn properties(&self) -> &Arc<PlanProperties> {
        &self.props
    }

    fn children(&self) -> Vec<&Arc<dyn ExecutionPlan>> {
        vec![]
    }

    fn apply_expressions(
        &self,
        _f: &mut dyn FnMut(&Arc<dyn PhysicalExpr>) -> Result<TreeNodeRecursion>,
    ) -> Result<TreeNodeRecursion> {
        Ok(TreeNodeRecursion::Continue)
    }

    fn replace_children(
        self: Arc<Self>,
        _children: Vec<Arc<dyn ExecutionPlan>>,
        _options: ReplaceChildrenOptions,
    ) -> Result<Arc<dyn ExecutionPlan>> {
        Ok(self)
    }

    fn with_new_children(
        self: Arc<Self>,
        children: Vec<Arc<dyn ExecutionPlan>>,
    ) -> Result<Arc<dyn ExecutionPlan>> {
        self.replace_children(
            children,
            ReplaceChildrenOptions::new(ChildrenPropertiesMode::Recompute),
        )
    }

    fn execute(
        &self,
        partition: usize,
        context: Arc<TaskContext>,
    ) -> Result<SendableRecordBatchStream> {
        (self.factory)(partition, context)
    }
}

/// Simple replayable in-memory stream of `Result<RecordBatch>`.
struct VecStream {
    schema: SchemaRef,
    items: VecDeque<Result<RecordBatch>>,
    drop_flag: Option<Arc<AtomicBool>>,
    poll_counter: Option<Arc<AtomicUsize>>,
    on_first_poll: Option<Arc<dyn Fn() + Send + Sync>>,
    polled_once: bool,
}

impl VecStream {
    fn new(schema: SchemaRef, items: Vec<Result<RecordBatch>>) -> Self {
        Self {
            schema,
            items: items.into(),
            drop_flag: None,
            poll_counter: None,
            on_first_poll: None,
            polled_once: false,
        }
    }

    fn with_drop_flag(mut self, flag: Arc<AtomicBool>) -> Self {
        self.drop_flag = Some(flag);
        self
    }

    #[cfg(not(feature = "force_hash_collisions"))]
    fn with_poll_counter(mut self, counter: Arc<AtomicUsize>) -> Self {
        self.poll_counter = Some(counter);
        self
    }

    #[cfg(not(feature = "force_hash_collisions"))]
    fn with_on_first_poll(mut self, cb: Arc<dyn Fn() + Send + Sync>) -> Self {
        self.on_first_poll = Some(cb);
        self
    }
}

impl Drop for VecStream {
    fn drop(&mut self) {
        if let Some(flag) = &self.drop_flag {
            flag.store(true, Ordering::SeqCst);
        }
    }
}

impl RecordBatchStream for VecStream {
    fn schema(&self) -> SchemaRef {
        Arc::clone(&self.schema)
    }
}

impl Stream for VecStream {
    type Item = Result<RecordBatch>;

    fn poll_next(
        mut self: Pin<&mut Self>,
        _cx: &mut Context<'_>,
    ) -> Poll<Option<Self::Item>> {
        if let Some(counter) = &self.poll_counter {
            counter.fetch_add(1, Ordering::SeqCst);
        }
        if !self.polled_once {
            self.polled_once = true;
            if let Some(cb) = &self.on_first_poll {
                cb();
            }
        }
        Poll::Ready(self.items.pop_front())
    }
}

/// Stream that yields items with optional async gates (`Notify`) before specified items.
enum Step {
    Batch(RecordBatch),
    Wait(Arc<Notify>),
    /// Gate backed by counted semaphore permits, which (unlike `Notify`)
    /// cannot miss a wakeup for waiters that arrive after the gate opens.
    #[cfg(not(feature = "force_hash_collisions"))]
    WaitPermits(Arc<Semaphore>),
    Sleep(Duration),
    WaitFilterUnblocked(Arc<DynamicFilterPhysicalExpr>),
    NotifyThenWait {
        signal: Arc<Notify>,
        gate: Arc<Notify>,
    },
}

struct ScriptedStream {
    schema: SchemaRef,
    steps: VecDeque<Step>,
    active_fut: Option<Pin<Box<dyn Future<Output = ()> + Send>>>,
}

impl ScriptedStream {
    fn new(schema: SchemaRef, steps: Vec<Step>) -> Self {
        Self {
            schema,
            steps: steps.into(),
            active_fut: None,
        }
    }
}

impl RecordBatchStream for ScriptedStream {
    fn schema(&self) -> SchemaRef {
        Arc::clone(&self.schema)
    }
}

impl Stream for ScriptedStream {
    type Item = Result<RecordBatch>;

    fn poll_next(
        mut self: Pin<&mut Self>,
        cx: &mut Context<'_>,
    ) -> Poll<Option<Self::Item>> {
        loop {
            if let Some(fut) = self.active_fut.as_mut() {
                match fut.as_mut().poll(cx) {
                    Poll::Pending => return Poll::Pending,
                    Poll::Ready(()) => self.active_fut = None,
                }
            }
            match self.steps.pop_front() {
                None => return Poll::Ready(None),
                Some(Step::Batch(b)) => return Poll::Ready(Some(Ok(b))),
                Some(Step::Wait(notify)) => {
                    self.active_fut = Some(Box::pin(async move {
                        notify.notified().await;
                    }));
                }
                Some(Step::Sleep(dur)) => {
                    self.active_fut = Some(Box::pin(async move {
                        tokio::time::sleep(dur).await;
                    }));
                }
                Some(Step::WaitFilterUnblocked(df)) => {
                    self.active_fut = Some(Box::pin(async move {
                        df.wait_unblocked().await;
                    }));
                }
                #[cfg(not(feature = "force_hash_collisions"))]
                Some(Step::WaitPermits(sem)) => {
                    self.active_fut = Some(Box::pin(async move {
                        let _ = sem
                            .acquire_owned()
                            .await
                            .expect("semaphore gate should not be closed");
                    }));
                }
                Some(Step::NotifyThenWait { signal, gate }) => {
                    signal.notify_one();
                    self.active_fut = Some(Box::pin(async move {
                        gate.notified().await;
                    }));
                }
            }
        }
    }
}

fn vec_plan(
    schema: SchemaRef,
    key: &PhysicalExprRef,
    partitions: usize,
    items: impl Fn(usize, &SchemaRef) -> Vec<Result<RecordBatch>> + Send + Sync + 'static,
) -> Arc<dyn ExecutionPlan> {
    let s = Arc::clone(&schema);
    Arc::new(CustomPlan::new(
        schema,
        Partitioning::Hash(vec![Arc::clone(key)], partitions),
        move |part, _| Ok(Box::pin(VecStream::new(Arc::clone(&s), items(part, &s)))),
    ))
}

fn new_dyn_filter(on: &JoinOn) -> Arc<DynamicFilterPhysicalExpr> {
    let right_keys: Vec<_> = on.iter().map(|(_, r)| Arc::clone(r)).collect();
    Arc::new(DynamicFilterPhysicalExpr::new(
        right_keys,
        datafusion_physical_expr::expressions::lit(true),
    ))
}

#[expect(clippy::too_many_arguments)]
fn wire_join(
    left: Arc<dyn ExecutionPlan>,
    right: Arc<dyn ExecutionPlan>,
    dyn_filter: &Arc<DynamicFilterPhysicalExpr>,
    on: JoinOn,
    filter: Option<JoinFilter>,
    join_type: JoinType,
    projection: Option<Vec<usize>>,
    null_equality: NullEquality,
    mode: PartitionMode,
    null_aware: bool,
) -> Result<HashJoinExec> {
    let right_filtered: Arc<dyn ExecutionPlan> = Arc::new(
        FilterExecBuilder::new(Arc::clone(dyn_filter) as Arc<dyn PhysicalExpr>, right)
            .build()?,
    );
    let mut join = HashJoinExec::try_new(
        left,
        right_filtered,
        on,
        filter,
        &join_type,
        projection,
        mode,
        null_equality,
        null_aware,
    )?;
    join.set_dynamic_filter_for_test(Arc::clone(dyn_filter));
    Ok(join)
}

/// Builds a partitioned `HashJoinExec` wired with `RepartitionExec(Hash, p)` on both
/// sides and `FilterExec(dyn_filter)` above the right repartition.
#[expect(clippy::too_many_arguments)]
fn build_partitioned_join(
    left_src: Arc<dyn ExecutionPlan>,
    right_src: Arc<dyn ExecutionPlan>,
    on: JoinOn,
    filter: Option<JoinFilter>,
    join_type: JoinType,
    projection: Option<Vec<usize>>,
    null_equality: NullEquality,
    partitions: usize,
) -> Result<(HashJoinExec, Arc<DynamicFilterPhysicalExpr>)> {
    let (left_expr, right_expr): (Vec<_>, Vec<_>) = on
        .iter()
        .map(|(l, r)| (Arc::clone(l), Arc::clone(r)))
        .unzip();

    let left_repart: Arc<dyn ExecutionPlan> = Arc::new(RepartitionExec::try_new(
        left_src,
        Partitioning::Hash(left_expr, partitions),
    )?);
    let right_repart: Arc<dyn ExecutionPlan> = Arc::new(RepartitionExec::try_new(
        right_src,
        Partitioning::Hash(right_expr, partitions),
    )?);

    build_direct_partitioned_join(
        left_repart,
        right_repart,
        on,
        filter,
        join_type,
        projection,
        null_equality,
    )
}

/// Builds a partitioned `HashJoinExec` directly on already-co-partitioned `CustomPlan`s
/// with `FilterExec(dyn_filter)` above `right`.
fn build_direct_partitioned_join(
    left: Arc<dyn ExecutionPlan>,
    right: Arc<dyn ExecutionPlan>,
    on: JoinOn,
    filter: Option<JoinFilter>,
    join_type: JoinType,
    projection: Option<Vec<usize>>,
    null_equality: NullEquality,
) -> Result<(HashJoinExec, Arc<DynamicFilterPhysicalExpr>)> {
    let dyn_filter = new_dyn_filter(&on);
    let join = wire_join(
        left,
        right,
        &dyn_filter,
        on,
        filter,
        join_type,
        projection,
        null_equality,
        PartitionMode::Partitioned,
        false,
    )?;
    Ok((join, dyn_filter))
}

async fn execute_all_partitions(
    plan: &HashJoinExec,
    partitions: usize,
    ctx: Arc<TaskContext>,
) -> Result<Vec<RecordBatch>> {
    let streams: Vec<_> = (0..partitions)
        .map(|p| plan.execute(p, Arc::clone(&ctx)))
        .collect::<Result<_>>()?;
    let results = tokio::time::timeout(
        TEST_TIMEOUT,
        join_all(streams.into_iter().map(common::collect)),
    )
    .await
    .expect("join execution timed out")
    .into_iter()
    .collect::<Result<Vec<_>>>()?;
    Ok(results
        .into_iter()
        .flatten()
        .filter(|b| b.num_rows() > 0)
        .collect())
}

async fn run_stock_vs_adaptive(
    build: impl Fn() -> Result<(HashJoinExec, Arc<DynamicFilterPhysicalExpr>)>,
    partitions: usize,
    batch_size: usize,
    adapt_ctx: Arc<TaskContext>,
) -> Result<(
    Vec<RecordBatch>,
    Vec<RecordBatch>,
    HashJoinExec,
    Arc<DynamicFilterPhysicalExpr>,
)> {
    let (stock_join, _) = build()?;
    let stock_out = execute_all_partitions(
        &stock_join,
        partitions,
        make_ctx(0, batch_size, None, false),
    )
    .await?;

    let (adapt_join, adapt_df) = build()?;
    let adapt_out = execute_all_partitions(&adapt_join, partitions, adapt_ctx).await?;

    assert_eq!(stock_join.schema(), adapt_join.schema());
    for batch in &stock_out {
        assert_eq!(batch.schema(), stock_join.schema());
    }
    for batch in &adapt_out {
        assert_eq!(batch.schema(), adapt_join.schema());
    }
    Ok((stock_out, adapt_out, adapt_join, adapt_df))
}

fn non_output_residual_filter() -> JoinFilter {
    let intermediate_schema = Arc::new(Schema::new(vec![
        Field::new("lv", DataType::Int32, true),
        Field::new("rv", DataType::Int32, true),
    ]));
    let expr = Arc::new(BinaryExpr::new(
        Arc::new(Column::new("lv", 0)),
        Operator::Lt,
        Arc::new(Column::new("rv", 1)),
    ));
    JoinFilter::new(
        expr,
        vec![
            ColumnIndex {
                index: 1,
                side: JoinSide::Left,
            },
            ColumnIndex {
                index: 1,
                side: JoinSide::Right,
            },
        ],
        intermediate_schema,
    )
}

fn make_single_partition_src(
    schema: SchemaRef,
    batches: Vec<RecordBatch>,
) -> Arc<dyn ExecutionPlan> {
    let batches = Arc::new(batches);
    let schema_cl = Arc::clone(&schema);
    Arc::new(CustomPlan::new(
        schema,
        Partitioning::UnknownPartitioning(1),
        move |p, _| {
            assert_eq!(p, 0);
            Ok(Box::pin(VecStream::new(
                Arc::clone(&schema_cl),
                batches.iter().cloned().map(Ok).collect(),
            )))
        },
    ))
}

#[tokio::test]
async fn adaptive_differential_parity_all_v1_join_types_and_modes() -> Result<()> {
    let (l_schema, r_schema, on) = schemas_and_on()?;

    // Large padded left (~400 KiB), small right (<= 200 KiB across 3 partitions after
    // FilterExec StringArray allocation) for swap/keep/tie.
    let left_batches_big = vec![
        make_batch(
            &l_schema,
            &[Some(1), Some(2), Some(2), None, Some(5)],
            &[Some(10), Some(20), Some(30), Some(40), Some(50)],
            40 * 1024,
        ),
        make_batch(
            &l_schema,
            &[Some(1), Some(3), None, Some(6), Some(2)],
            &[Some(5), Some(35), Some(45), Some(60), Some(15)],
            40 * 1024,
        ),
    ];
    let right_batches_small = vec![make_batch(
        &r_schema,
        &[Some(1), Some(2), Some(2), None, Some(4)],
        &[Some(12), Some(25), Some(18), Some(50), Some(40)],
        16,
    )];
    let right_batches_big = vec![
        make_batch(
            &r_schema,
            &[Some(1), Some(2), Some(2), None, Some(4)],
            &[Some(12), Some(25), Some(18), Some(50), Some(40)],
            40 * 1024,
        ),
        make_batch(
            &r_schema,
            &[Some(5), Some(7), None, Some(1)],
            &[Some(55), Some(70), Some(80), Some(3)],
            40 * 1024,
        ),
    ];

    let join_types = [
        JoinType::Inner,
        JoinType::Left,
        JoinType::LeftSemi,
        JoinType::RightSemi,
        JoinType::LeftAnti,
    ];
    let null_eqs = [
        NullEquality::NullEqualsNothing,
        NullEquality::NullEqualsNull,
    ];

    #[derive(Clone, Copy)]
    enum Mode {
        Keep,
        Swap,
        Tie,
    }

    for join_type in join_types {
        for with_filter in [false, true] {
            for null_equality in null_eqs {
                for mode in [Mode::Keep, Mode::Swap, Mode::Tie] {
                    let filter = with_filter.then(non_output_residual_filter);
                    let r_batches = match mode {
                        Mode::Tie => right_batches_big.clone(),
                        Mode::Keep | Mode::Swap => right_batches_small.clone(),
                    };
                    let (cap, expected_reason) = match mode {
                        Mode::Keep => {
                            (10 * 1024 * 1024, "adaptive_decision_reason_left_small")
                        }
                        Mode::Swap => (256 * 1024, "adaptive_decision_reason_swap_right"),
                        Mode::Tie => {
                            (256 * 1024, "adaptive_decision_reason_right_crossed")
                        }
                    };

                    let p = 3;
                    let pool = Arc::new(PeakTrackingMemoryPool::new(64 * 1024 * 1024));
                    let adapt_ctx = make_ctx(cap, 4, Some(Arc::clone(&pool)), false);
                    let (stock_out, adapt_out, adapt_join, adapt_df) =
                        run_stock_vs_adaptive(
                            || {
                                build_partitioned_join(
                                    make_single_partition_src(
                                        Arc::clone(&l_schema),
                                        left_batches_big.clone(),
                                    ),
                                    make_single_partition_src(
                                        Arc::clone(&r_schema),
                                        r_batches.clone(),
                                    ),
                                    on.clone(),
                                    filter.clone(),
                                    join_type,
                                    None,
                                    null_equality,
                                    p,
                                )
                            },
                            p,
                            4,
                            adapt_ctx,
                        )
                        .await?;

                    let metrics = adapt_join.metrics().unwrap();
                    assert_eq!(
                        batches_to_sort_string(&stock_out),
                        batches_to_sort_string(&adapt_out),
                        "row mismatch for {join_type:?} filter={with_filter} null_eq={null_equality:?}"
                    );
                    drop(adapt_join);
                    assert_pool_returns_to_zero(&pool).await;

                    assert_eq!(metric_sum(&metrics, expected_reason), 1);

                    if matches!(mode, Mode::Swap) {
                        assert_eq!(metric_sum(&metrics, "adaptive_build_swapped"), p);
                        assert_eq!(metric_sum(&metrics, "adaptive_right_sampled"), p);
                        assert!(is_filter_complete(&adapt_df));
                        let expr = adapt_df.current()?;
                        assert!(
                            is_literal_true(&expr),
                            "expected literal true dynamic filter on swap (null_eq={null_equality:?}), got {expr}"
                        );
                    } else if matches!(mode, Mode::Tie) {
                        assert_eq!(metric_sum(&metrics, "adaptive_build_swapped"), 0);
                        assert!(is_filter_complete(&adapt_df));
                        let expr = adapt_df.current()?;
                        // Deferred finalization: RightCrossed keeps the
                        // accumulator attached, the planned build completes, and
                        // the REAL dynamic filter is published (the probe was
                        // released earlier via `unblock()`, not completion).
                        assert!(
                            !is_literal_true(&expr),
                            "expected the real dynamic filter on RightCrossed (null_eq={null_equality:?}), got {expr}"
                        );
                    }
                }
            }
        }
    }

    Ok(())
}

#[tokio::test(start_paused = true)]
async fn adaptive_differential_parity_slow_and_waiting_right_swaps_all_v1_types()
-> Result<()> {
    let (l_schema, r_schema, on) = schemas_and_on()?;

    let l_batch = make_batch(
        &l_schema,
        &[Some(1), Some(2), None, Some(3)],
        &[Some(10), Some(20), Some(30), Some(40)],
        64 * 1024,
    );
    let r_batch = make_batch(
        &r_schema,
        &[Some(1), Some(2), None, Some(4)],
        &[Some(15), Some(15), Some(35), Some(45)],
        16,
    );

    let make_left = || {
        let lb = l_batch.clone();
        vec_plan(Arc::clone(&l_schema), &on[0].0, 1, move |_, _| {
            vec![Ok(lb.clone())]
        })
    };

    for join_type in [
        JoinType::Inner,
        JoinType::Left,
        JoinType::LeftSemi,
        JoinType::RightSemi,
        JoinType::LeftAnti,
    ] {
        let rb = r_batch.clone();
        let right_stock = vec_plan(Arc::clone(&r_schema), &on[0].1, 1, move |_, _| {
            vec![Ok(rb.clone())]
        });
        let (stock_join, _) = build_direct_partitioned_join(
            make_left(),
            right_stock,
            on.clone(),
            Some(non_output_residual_filter()),
            join_type,
            None,
            NullEquality::NullEqualsNothing,
        )?;
        let stock_out =
            execute_all_partitions(&stock_join, 1, make_ctx(0, 4, None, false)).await?;

        let dyn_filter = new_dyn_filter(&on);
        let df_wait = Arc::clone(&dyn_filter);
        let rb2 = r_batch.clone();
        let rs2 = Arc::clone(&r_schema);
        // Right waits for initial filter readiness (not completion) and then
        // sleeps (simulating a slow pipeline-breaking right child). The
        // deferred left-cap crossing only *unblocks* the filter on entering
        // `SampleRight`; `wait_unblocked()` consumers release immediately so
        // the join can finish sampling right and swap cleanly. The filter
        // completes with `lit(true)` at the final right EOF discharge.
        let right_adapt = Arc::new(CustomPlan::new(
            Arc::clone(&rs2),
            Partitioning::Hash(vec![Arc::clone(&on[0].1)], 1),
            move |_, _| {
                Ok(Box::pin(ScriptedStream::new(
                    Arc::clone(&rs2),
                    vec![
                        Step::WaitFilterUnblocked(Arc::clone(&df_wait)),
                        Step::Sleep(Duration::from_secs(5)),
                        Step::Batch(rb2.clone()),
                    ],
                )))
            },
        ));
        let adapt_join = wire_join(
            make_left(),
            right_adapt,
            &dyn_filter,
            on.clone(),
            Some(non_output_residual_filter()),
            join_type,
            None,
            NullEquality::NullEqualsNothing,
            PartitionMode::Partitioned,
            false,
        )?;
        let adapt_out =
            execute_all_partitions(&adapt_join, 1, make_ctx(128 * 1024, 4, None, false))
                .await?;

        assert_eq!(
            batches_to_sort_string(&stock_out),
            batches_to_sort_string(&adapt_out),
            "slow/waiting right swap parity failed for {join_type:?}"
        );
        assert!(is_filter_complete(&dyn_filter));
        assert!(is_literal_true(&dyn_filter.current()?));
        let metrics = adapt_join.metrics().unwrap();
        assert_eq!(
            metric_sum(&metrics, "adaptive_decision_reason_swap_right"),
            1
        );
        assert_eq!(metric_sum(&metrics, "adaptive_build_swapped"), 1);
    }

    Ok(())
}

#[tokio::test]
async fn adaptive_differential_parity_projections_and_empty_projection() -> Result<()> {
    let (l_schema, r_schema, on) = schemas_and_on()?;

    let left_batches = vec![make_batch(
        &l_schema,
        &[Some(1), Some(2), Some(2), Some(3), None],
        &[Some(10), Some(20), Some(30), Some(40), Some(50)],
        64 * 1024,
    )];
    let right_batches = vec![make_batch(
        &r_schema,
        &[Some(1), Some(2), Some(4)],
        &[Some(15), Some(25), Some(45)],
        16,
    )];

    let cases: &[(JoinType, Vec<Option<Vec<usize>>>)] = &[
        (
            JoinType::Inner,
            vec![None, Some(vec![4, 0]), Some(vec![0, 0, 3]), Some(vec![])],
        ),
        (
            JoinType::Left,
            vec![None, Some(vec![4, 1, 0]), Some(vec![3, 3]), Some(vec![])],
        ),
        (
            JoinType::LeftSemi,
            vec![None, Some(vec![2, 0]), Some(vec![0, 0]), Some(vec![])],
        ),
        (
            JoinType::RightSemi,
            vec![None, Some(vec![2, 0]), Some(vec![1, 1]), Some(vec![])],
        ),
        (
            JoinType::LeftAnti,
            vec![None, Some(vec![1, 0]), Some(vec![0, 0]), Some(vec![])],
        ),
    ];

    for (join_type, projections) in cases {
        for proj in projections {
            let p = 2;
            let (stock_out, adapt_out, adapt_join, _) = run_stock_vs_adaptive(
                || {
                    build_partitioned_join(
                        make_single_partition_src(
                            Arc::clone(&l_schema),
                            left_batches.clone(),
                        ),
                        make_single_partition_src(
                            Arc::clone(&r_schema),
                            right_batches.clone(),
                        ),
                        on.clone(),
                        Some(non_output_residual_filter()),
                        *join_type,
                        proj.clone(),
                        NullEquality::NullEqualsNothing,
                        p,
                    )
                },
                p,
                2,
                make_ctx(200 * 1024, 2, None, false),
            )
            .await?;

            if proj.as_ref().is_some_and(|v| v.is_empty()) {
                let stock_rows: usize = stock_out.iter().map(|b| b.num_rows()).sum();
                let adapt_rows: usize = adapt_out.iter().map(|b| b.num_rows()).sum();
                assert_eq!(
                    stock_rows, adapt_rows,
                    "empty projection row count mismatch for {join_type:?}"
                );
            } else {
                assert_eq!(
                    batches_to_sort_string(&stock_out),
                    batches_to_sort_string(&adapt_out),
                    "projection parity mismatch for {join_type:?} proj={proj:?}"
                );
            }
            let metrics = adapt_join.metrics().unwrap();
            assert_eq!(metric_sum(&metrics, "adaptive_build_swapped"), p);
        }
    }

    Ok(())
}

#[tokio::test]
async fn adaptive_differential_parity_edge_data_cases_and_late_duplicate_residual()
-> Result<()> {
    let (l_schema, r_schema, on) = schemas_and_on()?;

    let data_cases = vec![
        (
            "empty_left",
            vec![],
            vec![make_batch(&r_schema, &[Some(1)], &[Some(10)], 16)],
        ),
        (
            "all_null_nonempty_left",
            vec![make_batch(
                &l_schema,
                &[None, None, None],
                &[Some(1), Some(2), Some(3)],
                4096,
            )],
            vec![make_batch(
                &r_schema,
                &[Some(1), None],
                &[Some(10), Some(20)],
                16,
            )],
        ),
        (
            "late_duplicate_residual",
            vec![make_batch(
                &l_schema,
                &[Some(7), Some(7), Some(7), Some(7), Some(7)],
                &[Some(100), Some(100), Some(100), Some(100), Some(1)],
                2048,
            )],
            vec![make_batch(
                &r_schema,
                &[Some(7), Some(7), Some(7), Some(7)],
                &[Some(0), Some(0), Some(0), Some(50)],
                16,
            )],
        ),
    ];

    for (name, lb, rb) in data_cases {
        for join_type in [
            JoinType::Inner,
            JoinType::Left,
            JoinType::LeftSemi,
            JoinType::RightSemi,
            JoinType::LeftAnti,
        ] {
            for null_eq in [
                NullEquality::NullEqualsNothing,
                NullEquality::NullEqualsNull,
            ] {
                let p = 2;
                let (stock_out, adapt_out, _, _) = run_stock_vs_adaptive(
                    || {
                        build_partitioned_join(
                            make_single_partition_src(Arc::clone(&l_schema), lb.clone()),
                            make_single_partition_src(Arc::clone(&r_schema), rb.clone()),
                            on.clone(),
                            Some(non_output_residual_filter()),
                            join_type,
                            None,
                            null_eq,
                            p,
                        )
                    },
                    p,
                    2,
                    make_ctx(2048, 2, None, false),
                )
                .await?;

                assert_eq!(
                    batches_to_sort_string(&stock_out),
                    batches_to_sort_string(&adapt_out),
                    "edge case `{name}` failed for {join_type:?} null_eq={null_eq:?}"
                );
            }
        }
    }

    Ok(())
}

#[tokio::test]
async fn adaptive_swap_uses_perfect_hash_array_map() -> Result<()> {
    let (l_schema, r_schema, on) = schemas_and_on()?;

    // Dense single integer key 0..10 on small right; padded large left triggers swap.
    let left_batches = vec![make_batch(
        &l_schema,
        &(0..20).map(|i| Some(i % 10)).collect::<Vec<_>>(),
        &(0..20).map(Some).collect::<Vec<_>>(),
        16 * 1024,
    )];
    let right_batches = vec![make_batch(
        &r_schema,
        &(0..10).map(Some).collect::<Vec<_>>(),
        &(100..110).map(Some).collect::<Vec<_>>(),
        4,
    )];

    let p = 1;
    let ctx = make_ctx_with(128 * 1024, 64, None, false, |opts| {
        opts.execution.perfect_hash_join_small_build_threshold = 1024;
        opts.execution.perfect_hash_join_min_key_density = 0.0;
    });
    let (stock_out, adapt_out, adapt_join, _) = run_stock_vs_adaptive(
        || {
            build_partitioned_join(
                make_single_partition_src(Arc::clone(&l_schema), left_batches.clone()),
                make_single_partition_src(Arc::clone(&r_schema), right_batches.clone()),
                on.clone(),
                None,
                JoinType::Inner,
                None,
                NullEquality::NullEqualsNothing,
                p,
            )
        },
        p,
        64,
        ctx,
    )
    .await?;

    assert_eq!(
        batches_to_sort_string(&stock_out),
        batches_to_sort_string(&adapt_out)
    );
    let metrics = adapt_join.metrics().unwrap();
    assert_eq!(metric_sum(&metrics, "adaptive_build_swapped"), 1);
    assert!(
        metric_sum(&metrics, "array_map_created_count") >= 1,
        "expected ArrayMap to be used on swapped dense integer build side"
    );
    Ok(())
}

#[tokio::test]
async fn adaptive_swap_empty_and_all_null_right_and_early_release() -> Result<()> {
    let (l_schema, r_schema, on) = schemas_and_on()?;

    let big_left = make_batch(
        &l_schema,
        &[Some(1), Some(2), None],
        &[Some(10), Some(20), Some(30)],
        96 * 1024,
    );
    let all_null_right = make_batch(&r_schema, &[None, None], &[Some(1), Some(2)], 8);

    // Exercise swapped Left and LeftAnti joins with empty and all-NULL right inputs.
    for (r_name, r_batches) in [
        ("empty_right", vec![]),
        ("all_null_right", vec![all_null_right.clone()]),
    ] {
        for join_type in [JoinType::Left, JoinType::LeftAnti] {
            let (stock_out, adapt_out, adapt_join, _) = run_stock_vs_adaptive(
                || {
                    build_partitioned_join(
                        make_single_partition_src(
                            Arc::clone(&l_schema),
                            vec![big_left.clone()],
                        ),
                        make_single_partition_src(
                            Arc::clone(&r_schema),
                            r_batches.clone(),
                        ),
                        on.clone(),
                        None,
                        join_type,
                        None,
                        NullEquality::NullEqualsNothing,
                        2,
                    )
                },
                2,
                4,
                make_ctx(200 * 1024, 4, None, false),
            )
            .await?;
            assert_eq!(
                batches_to_sort_string(&stock_out),
                batches_to_sort_string(&adapt_out),
                "empty/all-null right `{r_name}` mismatch for {join_type:?}"
            );
            assert_eq!(
                metric_sum(&adapt_join.metrics().unwrap(), "adaptive_build_swapped"),
                2
            );
        }
    }

    // Verify empty-build inner/semi joins release the sampled left reservation before the stream is dropped.
    for join_type in [JoinType::Inner, JoinType::LeftSemi, JoinType::RightSemi] {
        let pool = Arc::new(PeakTrackingMemoryPool::new(16 * 1024 * 1024));
        let lb = big_left.clone();
        let left_plan = vec_plan(Arc::clone(&l_schema), &on[0].0, 1, move |_, _| {
            vec![Ok(lb.clone())]
        });
        let right_plan = vec_plan(Arc::clone(&r_schema), &on[0].1, 1, |_, _| vec![]);
        let (adapt_join, _) = build_direct_partitioned_join(
            left_plan,
            right_plan,
            on.clone(),
            None,
            join_type,
            None,
            NullEquality::NullEqualsNothing,
        )?;
        let ctx = make_ctx(1024, 4, Some(Arc::clone(&pool)), false);
        let mut stream = adapt_join.execute(0, ctx)?;
        assert!(stream.next().await.is_none());
        // Only the empty build map's small header may remain reserved after early completion.
        assert!(
            pool.reserved() < 4096,
            "expected sampled left replay reservation to be released immediately on early Completed for {join_type:?}, reserved={}",
            pool.reserved()
        );
        drop(stream);
        assert_eq!(pool.reserved(), 0);
    }

    Ok(())
}

/// Shared pacing state between [`PacedStream`] and [`PermitReleasingExec`].
#[cfg(not(feature = "force_hash_collisions"))]
struct PacingState {
    permits: Arc<Semaphore>,
    sent: Vec<AtomicUsize>,
    received: Vec<AtomicUsize>,
    closed: Vec<AtomicBool>,
}

#[cfg(not(feature = "force_hash_collisions"))]
impl PacingState {
    fn new(partitions: usize, max_in_flight: usize) -> Arc<Self> {
        Arc::new(Self {
            permits: Arc::new(Semaphore::new(max_in_flight)),
            sent: (0..partitions).map(|_| AtomicUsize::new(0)).collect(),
            received: (0..partitions).map(|_| AtomicUsize::new(0)).collect(),
            closed: (0..partitions).map(|_| AtomicBool::new(false)).collect(),
        })
    }
}

/// Paced producer emitting `(target_partition, batch)` pairs one at a time gated by
/// a semaphore of in-flight permits, keeping RepartitionExec queue backlog bounded
/// without spilling.
#[cfg(not(feature = "force_hash_collisions"))]
struct PacedStream {
    schema: SchemaRef,
    batches: VecDeque<(usize, RecordBatch)>,
    pacing: Arc<PacingState>,
    #[expect(clippy::type_complexity)]
    acquire_fut: Option<
        Pin<
            Box<
                dyn Future<
                        Output = std::result::Result<
                            tokio::sync::OwnedSemaphorePermit,
                            tokio::sync::AcquireError,
                        >,
                    > + Send,
            >,
        >,
    >,
}

#[cfg(not(feature = "force_hash_collisions"))]
impl PacedStream {
    fn new(
        schema: SchemaRef,
        batches: Vec<(usize, RecordBatch)>,
        pacing: Arc<PacingState>,
    ) -> Self {
        Self {
            schema,
            batches: batches.into(),
            pacing,
            acquire_fut: None,
        }
    }
}

#[cfg(not(feature = "force_hash_collisions"))]
impl RecordBatchStream for PacedStream {
    fn schema(&self) -> SchemaRef {
        Arc::clone(&self.schema)
    }
}

#[cfg(not(feature = "force_hash_collisions"))]
impl Stream for PacedStream {
    type Item = Result<RecordBatch>;

    fn poll_next(
        mut self: Pin<&mut Self>,
        cx: &mut Context<'_>,
    ) -> Poll<Option<Self::Item>> {
        loop {
            let Some(&(part, _)) = self.batches.front() else {
                return Poll::Ready(None);
            };
            if self.pacing.closed[part].load(Ordering::SeqCst) {
                self.batches.pop_front();
                continue;
            }
            let permits = Arc::clone(&self.pacing.permits);
            let fut = self.acquire_fut.get_or_insert_with(|| {
                Box::pin(async move { permits.acquire_owned().await })
            });
            match fut.as_mut().poll(cx) {
                Poll::Pending => return Poll::Pending,
                Poll::Ready(Ok(permit)) => {
                    self.acquire_fut = None;
                    let (part, batch) = self.batches.pop_front().unwrap();
                    if self.pacing.closed[part].load(Ordering::SeqCst) {
                        drop(permit);
                        continue;
                    }
                    permit.forget();
                    self.pacing.sent[part].fetch_add(1, Ordering::SeqCst);
                    return Poll::Ready(Some(Ok(batch)));
                }
                Poll::Ready(Err(_)) => return Poll::Ready(None),
            }
        }
    }
}

/// Thin pass-through plan above `RepartitionExec` that returns one semaphore
/// permit each time a downstream partition consumes a repartitioned batch.
#[cfg(not(feature = "force_hash_collisions"))]
struct PermitReleasingExec {
    child: Arc<dyn ExecutionPlan>,
    pacing: Arc<PacingState>,
}

#[cfg(not(feature = "force_hash_collisions"))]
impl fmt::Debug for PermitReleasingExec {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "PermitReleasingExec")
    }
}

#[cfg(not(feature = "force_hash_collisions"))]
impl DisplayAs for PermitReleasingExec {
    fn fmt_as(&self, _t: DisplayFormatType, f: &mut fmt::Formatter) -> fmt::Result {
        write!(f, "PermitReleasingExec")
    }
}

#[cfg(not(feature = "force_hash_collisions"))]
impl ExecutionPlan for PermitReleasingExec {
    fn name(&self) -> &'static str {
        "PermitReleasingExec"
    }

    fn properties(&self) -> &Arc<PlanProperties> {
        self.child.properties()
    }

    fn children(&self) -> Vec<&Arc<dyn ExecutionPlan>> {
        vec![&self.child]
    }

    fn apply_expressions(
        &self,
        _f: &mut dyn FnMut(&Arc<dyn PhysicalExpr>) -> Result<TreeNodeRecursion>,
    ) -> Result<TreeNodeRecursion> {
        Ok(TreeNodeRecursion::Continue)
    }

    fn replace_children(
        self: Arc<Self>,
        children: Vec<Arc<dyn ExecutionPlan>>,
        _options: ReplaceChildrenOptions,
    ) -> Result<Arc<dyn ExecutionPlan>> {
        Ok(Arc::new(Self {
            child: Arc::clone(&children[0]),
            pacing: Arc::clone(&self.pacing),
        }))
    }

    fn with_new_children(
        self: Arc<Self>,
        children: Vec<Arc<dyn ExecutionPlan>>,
    ) -> Result<Arc<dyn ExecutionPlan>> {
        self.replace_children(
            children,
            ReplaceChildrenOptions::new(ChildrenPropertiesMode::Recompute),
        )
    }

    fn execute(
        &self,
        partition: usize,
        context: Arc<TaskContext>,
    ) -> Result<SendableRecordBatchStream> {
        let inner = self.child.execute(partition, context)?;
        Ok(Box::pin(PermitReleasingStream {
            partition,
            inner,
            pacing: Arc::clone(&self.pacing),
        }))
    }
}

#[cfg(not(feature = "force_hash_collisions"))]
struct PermitReleasingStream {
    partition: usize,
    inner: SendableRecordBatchStream,
    pacing: Arc<PacingState>,
}

#[cfg(not(feature = "force_hash_collisions"))]
impl Drop for PermitReleasingStream {
    fn drop(&mut self) {
        self.pacing.closed[self.partition].store(true, Ordering::SeqCst);
        let sent = self.pacing.sent[self.partition].load(Ordering::SeqCst);
        let received = self.pacing.received[self.partition].load(Ordering::SeqCst);
        if sent > received {
            self.pacing.permits.add_permits(sent - received);
        }
    }
}

#[cfg(not(feature = "force_hash_collisions"))]
impl RecordBatchStream for PermitReleasingStream {
    fn schema(&self) -> SchemaRef {
        self.inner.schema()
    }
}

#[cfg(not(feature = "force_hash_collisions"))]
impl Stream for PermitReleasingStream {
    type Item = Result<RecordBatch>;

    fn poll_next(
        mut self: Pin<&mut Self>,
        cx: &mut Context<'_>,
    ) -> Poll<Option<Self::Item>> {
        let poll = self.inner.poll_next_unpin(cx);
        if matches!(poll, Poll::Ready(Some(Ok(_)))) {
            self.pacing.received[self.partition].fetch_add(1, Ordering::SeqCst);
            self.pacing.permits.add_permits(1);
        }
        poll
    }
}

fn make_paced_batches(
    schema: &SchemaRef,
    num_batches: usize,
    rows_per_batch: usize,
    pad_len: usize,
    skewed_key: Option<i32>,
) -> Vec<RecordBatch> {
    let mut out = Vec::with_capacity(num_batches);
    for b in 0..num_batches {
        let keys: Vec<Option<i32>> = (0..rows_per_batch)
            .map(|r| Some(skewed_key.unwrap_or((b * rows_per_batch + r) as i32)))
            .collect();
        let vals: Vec<Option<i32>> = (0..rows_per_batch)
            .map(|r| Some((b * rows_per_batch + r) as i32))
            .collect();
        out.push(make_batch(schema, &keys, &vals, pad_len));
    }
    out
}

#[cfg(not(feature = "force_hash_collisions"))]
#[tokio::test]
async fn adaptive_oom_avoidance_balanced_62_partitions() -> Result<()> {
    let p = 62;
    let l_schema = left_schema_with_meta();
    // Compact Int32-only right schema so 62-way FilterExec does not allocate a
    // 64 KiB StringBuilder buffer per partition for tiny right batches.
    let r_schema = Arc::new(Schema::new(vec![
        Field::new("k", DataType::Int32, true),
        Field::new("rv", DataType::Int32, true),
    ]));
    let on: JoinOn = vec![(
        Arc::new(Column::new_with_schema("k", &l_schema)?),
        Arc::new(Column::new_with_schema("k", &r_schema)?),
    )];

    // Route each batch to one partition and include a sparse key so stock uses JoinHashMapU32 rather than ArrayMap.
    let part_keys: Vec<i32> = (0..p).map(|part| key_for_partition(part, p)).collect();
    let sparse_keys: Vec<i32> = (0..p)
        .map(|part| key_for_partition_from(part, p, 2_000_000))
        .collect();
    let rows_per_batch = 512;
    let rounds = 3;
    let mut left_batches = Vec::with_capacity(p * rounds);
    for round in 0..rounds {
        for part in 0..p {
            let mut keys = vec![Some(part_keys[part]); rows_per_batch];
            keys[rows_per_batch - 1] = Some(sparse_keys[part]);
            let vals: Vec<Option<i32>> = (0..rows_per_batch)
                .map(|r| Some(((round * p + part) * rows_per_batch + r) as i32))
                .collect();
            left_batches.push((part, make_batch(&l_schema, &keys, &vals, 48)));
        }
    }
    // Tiny right: one row for each of the first 16 partition keys.
    let right_batches = vec![RecordBatch::try_new(
        Arc::clone(&r_schema),
        vec![
            Arc::new(Int32Array::from(
                (0..16).map(|i| Some(part_keys[i])).collect::<Vec<_>>(),
            )),
            Arc::new(Int32Array::from(
                (0..16).map(|i| Some(i * 10)).collect::<Vec<_>>(),
            )),
        ],
    )?];

    // Keep the pool limit above bounded shuffle buffering but below the stock build's peak reservation.
    let pool_limit = 7 * 1024 * 1024;
    let adaptive_cap = 1536 * 1024;
    let max_in_flight = 8;

    let build_paced_join =
        |left_batches: Vec<(usize, RecordBatch)>,
         right_batches: Vec<RecordBatch>|
         -> Result<(HashJoinExec, Arc<DynamicFilterPhysicalExpr>)> {
            let pacing = PacingState::new(p, max_in_flight);
            let lb = Arc::new(left_batches);
            let ls = Arc::clone(&l_schema);
            let pacing_prod = Arc::clone(&pacing);
            let left_src = Arc::new(CustomPlan::new(
                Arc::clone(&l_schema),
                Partitioning::UnknownPartitioning(1),
                move |_, _| {
                    Ok(Box::pin(PacedStream::new(
                        Arc::clone(&ls),
                        lb.as_ref().clone(),
                        Arc::clone(&pacing_prod),
                    )))
                },
            ));
            let left_repart: Arc<dyn ExecutionPlan> = Arc::new(RepartitionExec::try_new(
                left_src,
                Partitioning::Hash(vec![Arc::clone(&on[0].0)], p),
            )?);
            let left_paced: Arc<dyn ExecutionPlan> = Arc::new(PermitReleasingExec {
                child: left_repart,
                pacing,
            });
            let right_repart: Arc<dyn ExecutionPlan> =
                Arc::new(RepartitionExec::try_new(
                    make_single_partition_src(Arc::clone(&r_schema), right_batches),
                    Partitioning::Hash(vec![Arc::clone(&on[0].1)], p),
                )?);
            build_direct_partitioned_join(
                left_paced,
                right_repart,
                on.clone(),
                None,
                JoinType::Inner,
                None,
                NullEquality::NullEqualsNothing,
            )
        };

    let stock_pool = Arc::new(PeakTrackingMemoryPool::new(pool_limit));
    let (stock_join, _) = build_paced_join(left_batches.clone(), right_batches.clone())?;
    let stock_err = execute_all_partitions(
        &stock_join,
        p,
        make_ctx(0, rows_per_batch, Some(Arc::clone(&stock_pool)), true),
    )
    .await
    .expect_err("stock join should OOM under tight memory budget");
    assert!(
        matches!(stock_err, DataFusionError::ResourcesExhausted(_))
            || stock_err.to_string().contains("Resources exhausted"),
        "expected ResourcesExhausted, got: {stock_err}"
    );
    assert!(
        stock_err.to_string().contains("HashJoinInput"),
        "expected stock OOM to name HashJoinInput, got: {stock_err}"
    );

    let adapt_pool = Arc::new(PeakTrackingMemoryPool::new(pool_limit));
    let (adapt_join, adapt_df) = build_paced_join(left_batches, right_batches)?;
    let adapt_out = execute_all_partitions(
        &adapt_join,
        p,
        make_ctx(
            adaptive_cap,
            rows_per_batch,
            Some(Arc::clone(&adapt_pool)),
            true,
        ),
    )
    .await?;

    let total_rows: usize = adapt_out.iter().map(|b| b.num_rows()).sum();
    assert_eq!(total_rows, 16 * rounds * (rows_per_batch - 1));
    let metrics = adapt_join.metrics().unwrap();
    assert_eq!(metric_sum(&metrics, "adaptive_build_swapped"), p);
    assert_eq!(
        metric_sum(&metrics, "adaptive_decision_reason_swap_right"),
        1
    );
    // `sum_by_name` deliberately excludes spill metric values, so this assert
    // goes through the spill-specific aggregation and actually checks zero.
    assert_eq!(metrics.spill_count(), Some(0));
    assert!(adapt_pool.peak_reserved() <= pool_limit);
    drop(adapt_join);
    assert_pool_returns_to_zero(&adapt_pool).await;
    assert!(is_filter_complete(&adapt_df));
    assert!(is_literal_true(&adapt_df.current()?));

    Ok(())
}

#[tokio::test]
async fn adaptive_oom_avoidance_skewed_hot_partition() -> Result<()> {
    let p = 4;
    let (l_schema, r_schema, on) = schemas_and_on()?;

    // All left rows share key=42 -> 100% routed to one hot partition (~2 MiB).
    // Right has 2 matching rows for key=42 (~64 B).
    let hot_batches = make_paced_batches(&l_schema, 32, 8, 8 * 1024, Some(42));
    let right_batches = vec![make_batch(
        &r_schema,
        &[Some(42), Some(42)],
        &[Some(1), Some(2)],
        16,
    )];

    // Direct co-partitioned plans (putting all hot batches in partition 0) give
    // exact paced control without RepartitionExec accumulating an unpaced backlog.
    let pool_limit = 1024 * 1024;
    let adaptive_cap = 128 * 1024;

    let make_part0_plan = |schema: SchemaRef,
                           key: &PhysicalExprRef,
                           batches: Vec<RecordBatch>|
     -> Arc<dyn ExecutionPlan> {
        let batches = Arc::new(batches);
        vec_plan(schema, key, p, move |part, _| {
            if part == 0 {
                batches.iter().cloned().map(Ok).collect()
            } else {
                vec![]
            }
        })
    };

    let stock_pool = Arc::new(PeakTrackingMemoryPool::new(pool_limit));
    let (stock_join, _) = build_direct_partitioned_join(
        make_part0_plan(Arc::clone(&l_schema), &on[0].0, hot_batches.clone()),
        make_part0_plan(Arc::clone(&r_schema), &on[0].1, right_batches.clone()),
        on.clone(),
        None,
        JoinType::Inner,
        None,
        NullEquality::NullEqualsNothing,
    )?;
    let stock_err =
        execute_all_partitions(&stock_join, p, make_ctx(0, 64, Some(stock_pool), true))
            .await
            .expect_err("stock skewed join should OOM");
    assert!(
        stock_err.to_string().contains("HashJoinInput[0]"),
        "expected HashJoinInput[0] OOM, got: {stock_err}"
    );

    let adapt_pool = Arc::new(PeakTrackingMemoryPool::new(pool_limit));
    let (adapt_join, adapt_df) = build_direct_partitioned_join(
        make_part0_plan(Arc::clone(&l_schema), &on[0].0, hot_batches),
        make_part0_plan(Arc::clone(&r_schema), &on[0].1, right_batches),
        on,
        None,
        JoinType::Inner,
        None,
        NullEquality::NullEqualsNothing,
    )?;
    let adapt_out = execute_all_partitions(
        &adapt_join,
        p,
        make_ctx(adaptive_cap, 64, Some(Arc::clone(&adapt_pool)), true),
    )
    .await?;

    let total_rows: usize = adapt_out.iter().map(|b| b.num_rows()).sum();
    assert_eq!(total_rows, 32 * 8 * 2);
    assert!(adapt_pool.peak_reserved() <= pool_limit);
    assert_eq!(adapt_pool.reserved(), 0);
    assert!(is_filter_complete(&adapt_df));
    assert_eq!(
        metric_sum(&adapt_join.metrics().unwrap(), "adaptive_build_swapped"),
        p
    );

    Ok(())
}

#[tokio::test]
async fn adaptive_retained_errored_stream_sample_left() -> Result<()> {
    let p = 3;
    let (l_schema, r_schema, on) = schemas_and_on()?;

    let p2_right_dropped = Arc::new(AtomicBool::new(false));
    let p2_right_dropped_cl = Arc::clone(&p2_right_dropped);

    let rs = Arc::clone(&r_schema);
    let ok_left = make_batch(&l_schema, &[Some(1)], &[Some(10)], 64);
    let ok_right = make_batch(&r_schema, &[Some(1)], &[Some(20)], 16);

    let left_plan = vec_plan(Arc::clone(&l_schema), &on[0].0, p, move |part, ls| {
        if part == 2 {
            vec![
                Ok(make_batch(ls, &[Some(2)], &[Some(20)], 4096)),
                exec_err!("p2 left sample boom"),
            ]
        } else {
            vec![Ok(ok_left.clone())]
        }
    });
    let right_plan = Arc::new(CustomPlan::new(
        Arc::clone(&r_schema),
        Partitioning::Hash(vec![Arc::clone(&on[0].1)], p),
        move |part, _| {
            let mut s = VecStream::new(Arc::clone(&rs), vec![Ok(ok_right.clone())]);
            if part == 2 {
                s = s.with_drop_flag(Arc::clone(&p2_right_dropped_cl));
            }
            Ok(Box::pin(s))
        },
    ));

    let (join, _df) = build_direct_partitioned_join(
        left_plan,
        right_plan,
        on,
        None,
        JoinType::Inner,
        None,
        NullEquality::NullEqualsNothing,
    )?;

    let pool = Arc::new(PeakTrackingMemoryPool::new(16 * 1024 * 1024));
    let ctx = make_ctx(64 * 1024, 16, Some(Arc::clone(&pool)), false);

    let s0 = join.execute(0, Arc::clone(&ctx))?;
    let s1 = join.execute(1, Arc::clone(&ctx))?;
    let mut s2 = join.execute(2, Arc::clone(&ctx))?;

    // Keep p2's errored stream alive while its siblings finish.
    let err = s2
        .next()
        .await
        .expect("expected Err item from p2")
        .expect_err("expected Err from p2");
    assert!(err.to_string().contains("p2 left sample boom"));

    // The error must release p2's child and sampling reservations before s2 is dropped.
    assert!(
        p2_right_dropped.load(Ordering::SeqCst),
        "p2 right child must be dropped immediately on terminal error"
    );
    assert_eq!(
        pool.reserved(),
        0,
        "p2 reservations must be 0 immediately after terminal error"
    );

    let (r0, r1) = tokio::time::timeout(TEST_TIMEOUT, async {
        tokio::join!(common::collect(s0), common::collect(s1))
    })
    .await
    .expect("siblings hung while errored p2 stream was retained");
    assert!(r0.is_ok());
    assert!(r1.is_ok());

    assert!(s2.next().await.is_none());
    drop(s2);
    assert_eq!(pool.reserved(), 0);
    Ok(())
}

#[tokio::test]
async fn adaptive_retained_errored_stream_wait_build_side() -> Result<()> {
    let p = 3;
    let (l_schema, r_schema, on) = schemas_and_on()?;

    let p2_right_dropped = Arc::new(AtomicBool::new(false));
    let p2_right_dropped_cl = Arc::clone(&p2_right_dropped);

    let rs = Arc::clone(&r_schema);

    // Force right-side sampling over its limit, then fail while collecting the left tail.
    let left_plan = vec_plan(Arc::clone(&l_schema), &on[0].0, p, |part, ls| {
        if part == 2 {
            vec![
                Ok(make_batch(ls, &[Some(2)], &[Some(20)], 8192)),
                exec_err!("p2 left tail build boom"),
            ]
        } else {
            vec![Ok(make_batch(ls, &[Some(1)], &[Some(10)], 64))]
        }
    });
    let right_plan = Arc::new(CustomPlan::new(
        Arc::clone(&r_schema),
        Partitioning::Hash(vec![Arc::clone(&on[0].1)], p),
        move |part, _| {
            let batch = make_batch(&rs, &[Some(1)], &[Some(20)], 8192);
            let mut s = VecStream::new(Arc::clone(&rs), vec![Ok(batch)]);
            if part == 2 {
                s = s.with_drop_flag(Arc::clone(&p2_right_dropped_cl));
            }
            Ok(Box::pin(s))
        },
    ));

    let (join, _df) = build_direct_partitioned_join(
        left_plan,
        right_plan,
        on,
        None,
        JoinType::Inner,
        None,
        NullEquality::NullEqualsNothing,
    )?;

    let pool = Arc::new(PeakTrackingMemoryPool::new(16 * 1024 * 1024));
    let ctx = make_ctx(4096, 16, Some(Arc::clone(&pool)), false);

    let s0 = join.execute(0, Arc::clone(&ctx))?;
    let s1 = join.execute(1, Arc::clone(&ctx))?;
    let mut s2 = join.execute(2, Arc::clone(&ctx))?;

    // Keep p2's failed stream alive while verifying the other partitions finish.
    let err = s2
        .next()
        .await
        .expect("expected Err from p2 WaitBuildSide")
        .expect_err("expected Err from p2");
    assert!(err.to_string().contains("p2 left tail build boom"));
    assert!(
        p2_right_dropped.load(Ordering::SeqCst),
        "p2 right/replay stream must be dropped immediately on WaitBuildSide error"
    );
    assert_eq!(pool.reserved(), 0);

    let (r0, r1) = tokio::time::timeout(TEST_TIMEOUT, async {
        tokio::join!(common::collect(s0), common::collect(s1))
    })
    .await
    .expect("siblings hung after post-KeepLeft WaitBuildSide error");
    assert!(r0.is_ok());
    assert!(r1.is_ok());

    assert!(s2.next().await.is_none());
    drop(s2);
    assert_eq!(pool.reserved(), 0);
    Ok(())
}

#[tokio::test]
async fn adaptive_sync_right_execute_error_unblocks_sibling() -> Result<()> {
    let p = 2;
    let (l_schema, r_schema, on) = schemas_and_on()?;

    let rs = Arc::clone(&r_schema);
    let left_plan = vec_plan(Arc::clone(&l_schema), &on[0].0, p, |_, ls| {
        vec![Ok(make_batch(ls, &[Some(1)], &[Some(10)], 64))]
    });
    let right_plan = Arc::new(CustomPlan::new(
        Arc::clone(&r_schema),
        Partitioning::Hash(vec![Arc::clone(&on[0].1)], p),
        move |part, _| {
            if part == 1 {
                return exec_err!("sync right execute boom");
            }
            Ok(Box::pin(VecStream::new(
                Arc::clone(&rs),
                vec![Ok(make_batch(&rs, &[Some(1)], &[Some(20)], 16))],
            )))
        },
    ));

    let (join, df) = build_direct_partitioned_join(
        left_plan,
        right_plan,
        on,
        None,
        JoinType::Inner,
        None,
        NullEquality::NullEqualsNothing,
    )?;

    let ctx = make_ctx(64 * 1024, 16, None, false);
    let s0 = join.execute(0, Arc::clone(&ctx))?;
    let err = match join.execute(1, Arc::clone(&ctx)) {
        Ok(_) => panic!("expected sync error from partition 1 right.execute"),
        Err(err) => err,
    };
    assert!(err.to_string().contains("sync right execute boom"));

    // Returning an error from p1's execute drops its ticket and report handle, so p0 must resume and finish.
    let out0 = tokio::time::timeout(TEST_TIMEOUT, common::collect(s0))
        .await
        .expect("sibling p0 hung after sync right.execute error on p1")?;
    assert_eq!(out0.iter().map(|b| b.num_rows()).sum::<usize>(), 1);
    assert!(is_filter_complete(&df));
    Ok(())
}

#[tokio::test]
async fn adaptive_waiting_right_consumer_unblocks_on_sample_right_and_swaps_or_keeps_left()
-> Result<()> {
    let (l_schema, r_schema, on) = schemas_and_on()?;

    // Case 1 (SwapRight): probe consumers that block before yielding use
    // `wait_unblocked()`, so the deferred left-cap crossing (`unblock()`, not
    // completion) releases them — including both an early subscriber parked
    // BEFORE `SampleRight` and the per-partition late subscribers arriving
    // AFTER it starts. A strict `wait_complete()` subscriber stays pending
    // while the coordinator holds `SampleRight` and only resolves when the
    // final right EOF discharges the filter to `lit(true)` before committing
    // `SwapRight`; the join then swaps cleanly with exact stock parity.
    {
        let p = 2;
        let dyn_filter = new_dyn_filter(&on);
        let early_awaitable = SpawnedTask::spawn({
            let df = Arc::clone(&dyn_filter);
            async move {
                df.wait_unblocked().await;
            }
        });
        let complete_flag = Arc::new(AtomicBool::new(false));
        let complete_flag_cl = Arc::clone(&complete_flag);
        let strict_waiter = SpawnedTask::spawn({
            let df = Arc::clone(&dyn_filter);
            async move {
                df.wait_complete().await;
                complete_flag_cl.store(true, Ordering::SeqCst);
            }
        });
        // Give the early waiters a chance to park before sampling begins.
        tokio::task::yield_now().await;

        let left_batches = vec![make_batch(
            &l_schema,
            &[Some(1), Some(2), Some(3), None],
            &[Some(10), Some(20), Some(30), Some(40)],
            64 * 1024,
        )];
        let right_batches = vec![make_batch(
            &r_schema,
            &[Some(1), Some(2), Some(4)],
            &[Some(100), Some(200), Some(400)],
            16,
        )];

        let (stock_join, _) = build_partitioned_join(
            make_single_partition_src(Arc::clone(&l_schema), left_batches.clone()),
            make_single_partition_src(Arc::clone(&r_schema), right_batches.clone()),
            on.clone(),
            None,
            JoinType::Inner,
            None,
            NullEquality::NullEqualsNothing,
            p,
        )?;
        let stock_out =
            execute_all_partitions(&stock_join, p, make_ctx(0, 16, None, false)).await?;

        let left_repart: Arc<dyn ExecutionPlan> = Arc::new(RepartitionExec::try_new(
            make_single_partition_src(Arc::clone(&l_schema), left_batches),
            Partitioning::Hash(vec![Arc::clone(&on[0].0)], p),
        )?);
        let right_repart: Arc<dyn ExecutionPlan> = Arc::new(RepartitionExec::try_new(
            make_single_partition_src(Arc::clone(&r_schema), right_batches),
            Partitioning::Hash(vec![Arc::clone(&on[0].1)], p),
        )?);

        // Wrap right partitions so each first awaits initial filter readiness
        // via `wait_unblocked()` (released by the deferred `unblock()` on
        // entering `SampleRight`) and then holds on a counted-permit gate, so
        // the coordinator deterministically stays in `SampleRight` while the
        // test asserts the strict subscriber is still blocked.
        let df_wait = Arc::clone(&dyn_filter);
        let right_gate = Arc::new(Semaphore::new(0));
        let right_gate_cl = Arc::clone(&right_gate);
        let rs = Arc::clone(&r_schema);
        let right_waiting = Arc::new(CustomPlan::new(
            Arc::clone(&rs),
            Partitioning::Hash(vec![Arc::clone(&on[0].1)], p),
            move |part, ctx| {
                let inner = right_repart.execute(part, ctx)?;
                let df = Arc::clone(&df_wait);
                let gate = Arc::clone(&right_gate_cl);
                let schema = inner.schema();
                let stream = futures::stream::once(async move {
                    // Late subscriber arriving once right sampling starts.
                    df.wait_unblocked().await;
                    let _permit =
                        gate.acquire_owned().await.expect("gate semaphore closed");
                    inner
                })
                .flatten();
                Ok(Box::pin(crate::stream::RecordBatchStreamAdapter::new(
                    schema, stream,
                )))
            },
        ));

        let join = wire_join(
            left_repart,
            right_waiting,
            &dyn_filter,
            on.clone(),
            None,
            JoinType::Inner,
            None,
            NullEquality::NullEqualsNothing,
            PartitionMode::Partitioned,
            false,
        )?;

        let pool = Arc::new(PeakTrackingMemoryPool::new(16 * 1024 * 1024));
        let task_pool = Arc::clone(&pool);
        let join = Arc::new(join);
        let join_cl = Arc::clone(&join);
        let adapt_task = SpawnedTask::spawn(async move {
            execute_all_partitions(
                &join_cl,
                p,
                make_ctx(200 * 1024, 16, Some(task_pool), false),
            )
            .await
        });

        // The deferred left-cap crossing released the awaitable waiters...
        tokio::time::timeout(TEST_TIMEOUT, early_awaitable)
            .await
            .expect("early wait_unblocked subscriber did not unblock on SampleRight")
            .unwrap();
        // ...but the filter is still neither completed nor finalized: the
        // strict waiter stays pending while right EOFs are gated off.
        assert!(is_filter_unblocked_or_complete(&dyn_filter));
        assert!(!is_filter_complete(&dyn_filter));
        assert!(!complete_flag.load(Ordering::SeqCst));

        // Open the gate: the right side finishes within its budget, the final
        // right EOF discharges the filter (`lit(true)`) before `SwapRight`, and
        // the strict waiter resolves.
        right_gate.add_permits(p);
        let adapt_out = adapt_task.await.expect("adaptive join task panicked")?;

        tokio::time::timeout(TEST_TIMEOUT, strict_waiter)
            .await
            .expect("strict wait_complete subscriber did not resolve after SwapRight")
            .unwrap();
        assert!(complete_flag.load(Ordering::SeqCst));
        assert_eq!(
            batches_to_sort_string(&stock_out),
            batches_to_sort_string(&adapt_out)
        );
        assert!(is_filter_complete(&dyn_filter));
        assert!(is_literal_true(&dyn_filter.current()?));
        let metrics = join.metrics().unwrap();
        assert_eq!(
            metric_sum(&metrics, "adaptive_decision_reason_swap_right"),
            1
        );
        assert_eq!(metric_sum(&metrics, "adaptive_build_swapped"), p);
        drop(join);
        assert_pool_returns_to_zero(&pool).await;
    }

    // Case 2 (KeepLeft(RightCrossed)): consumers again await via
    // `wait_unblocked()`; the strict `wait_complete()` subscriber stays
    // pending for all of `SampleRight`, resolves only after the left build
    // completes and the accumulator publishes the REAL dynamic filter, and
    // `current()` holds that non-trivial filter (not `lit(true)`).
    #[cfg(not(feature = "force_hash_collisions"))]
    {
        let p = 2;
        let dyn_filter = new_dyn_filter(&on);
        let complete_flag = Arc::new(AtomicBool::new(false));
        let complete_flag_cl = Arc::clone(&complete_flag);
        let strict_waiter = SpawnedTask::spawn({
            let df = Arc::clone(&dyn_filter);
            async move {
                df.wait_complete().await;
                complete_flag_cl.store(true, Ordering::SeqCst);
            }
        });
        // Synchronizes the test with the deferred left-cap crossing (`unblock()`),
        // so the strict-waiter assertions below run deterministically while
        // the coordinator is still in `SampleRight`.
        let awaitable_released = SpawnedTask::spawn({
            let df = Arc::clone(&dyn_filter);
            async move {
                df.wait_unblocked().await;
            }
        });
        tokio::task::yield_now().await;

        let rs = Arc::clone(&r_schema);
        let df_wait = Arc::clone(&dyn_filter);
        let right_gate = Arc::new(Semaphore::new(0));
        let right_gate_cl = Arc::clone(&right_gate);

        let left_batches_per_part = move |part: usize, ls: &SchemaRef| {
            let key = key_for_partition(part, p);
            vec![Ok(make_batch(
                ls,
                &[Some(key), Some(key)],
                &[Some(10), Some(20)],
                4096,
            ))]
        };
        let right_batches_per_part = move |part: usize, r_s: &SchemaRef| {
            let key = key_for_partition(part, p);
            vec![Ok(make_batch(r_s, &[Some(key)], &[Some(100)], 4096))]
        };

        let (stock_join, _) = build_direct_partitioned_join(
            vec_plan(Arc::clone(&l_schema), &on[0].0, p, left_batches_per_part),
            vec_plan(Arc::clone(&r_schema), &on[0].1, p, right_batches_per_part),
            on.clone(),
            None,
            JoinType::Inner,
            None,
            NullEquality::NullEqualsNothing,
        )?;
        let stock_out =
            execute_all_partitions(&stock_join, p, make_ctx(0, 16, None, false)).await?;

        // Right partitions first await initial filter readiness via
        // `wait_unblocked()`, then hold on a counted-permit gate, and finally
        // yield an over-budget batch that forces `KeepLeft(RightCrossed)`.
        let right_waiting = Arc::new(CustomPlan::new(
            Arc::clone(&rs),
            Partitioning::Hash(vec![Arc::clone(&on[0].1)], p),
            move |part, _| {
                let key = key_for_partition(part, p);
                Ok(Box::pin(ScriptedStream::new(
                    Arc::clone(&rs),
                    vec![
                        Step::WaitFilterUnblocked(Arc::clone(&df_wait)),
                        Step::WaitPermits(Arc::clone(&right_gate_cl)),
                        Step::Batch(make_batch(&rs, &[Some(key)], &[Some(100)], 4096)),
                    ],
                )))
            },
        ));
        let adapt_join = wire_join(
            vec_plan(Arc::clone(&l_schema), &on[0].0, p, left_batches_per_part),
            right_waiting,
            &dyn_filter,
            on.clone(),
            None,
            JoinType::Inner,
            None,
            NullEquality::NullEqualsNothing,
            PartitionMode::Partitioned,
            false,
        )?;

        let pool = Arc::new(PeakTrackingMemoryPool::new(16 * 1024 * 1024));
        let task_pool = Arc::clone(&pool);
        let adapt_join = Arc::new(adapt_join);
        let adapt_join_cl = Arc::clone(&adapt_join);
        let adapt_task = SpawnedTask::spawn(async move {
            execute_all_partitions(
                &adapt_join_cl,
                p,
                make_ctx(1024, 16, Some(task_pool), false),
            )
            .await
        });

        // The deferred crossing released awaitable consumers, but the strict
        // subscriber stays pending for all of SampleRight: the right EOFs (and
        // with them the probe-cap crossing and the left build) are gated off.
        tokio::time::timeout(TEST_TIMEOUT, awaitable_released)
            .await
            .expect("awaitable release task did not unblock on SampleRight")
            .unwrap();
        assert!(is_filter_unblocked_or_complete(&dyn_filter));
        assert!(!is_filter_complete(&dyn_filter));
        assert!(!complete_flag.load(Ordering::SeqCst));

        // Open the gate: the probe side crosses its cap -> RightCrossed, the
        // planned build side is built, the accumulator publishes the REAL
        // filter, and only then does the strict subscriber resolve.
        right_gate.add_permits(p);
        let adapt_out = adapt_task.await.expect("adaptive join task panicked")?;

        tokio::time::timeout(TEST_TIMEOUT, strict_waiter)
            .await
            .expect(
                "strict wait_complete subscriber did not resolve after the real filter was published",
            )
            .unwrap();
        assert!(complete_flag.load(Ordering::SeqCst));
        assert_eq!(
            batches_to_sort_string(&stock_out),
            batches_to_sort_string(&adapt_out)
        );
        assert!(is_filter_complete(&dyn_filter));
        let current = dyn_filter.current()?;
        assert!(
            !is_literal_true(&current),
            "RightCrossed must publish the real dynamic filter, got {current:?}"
        );
        let metrics = adapt_join.metrics().unwrap();
        assert_eq!(
            metric_sum(&metrics, "adaptive_decision_reason_right_crossed"),
            1
        );
        assert_eq!(metric_sum(&metrics, "adaptive_build_swapped"), 0);
        // Late execute() after RightCrossed takes the (still attached) Stock
        // path cleanly without hanging: the accumulator already finalized.
        let late_stream = adapt_join.execute(0, make_ctx(1024, 16, None, false))?;
        let late_out = tokio::time::timeout(TEST_TIMEOUT, common::collect(late_stream))
            .await
            .expect("late Stock partition hung after RightCrossed")?;
        assert_eq!(late_out.iter().map(|b| b.num_rows()).sum::<usize>(), 2);
        drop(adapt_join);
        assert_pool_returns_to_zero(&pool).await;
    }

    Ok(())
}

#[cfg(not(feature = "force_hash_collisions"))]
#[tokio::test]
async fn adaptive_decision_wall_time_recorded_once_and_sample_poll_time_separate()
-> Result<()> {
    let p = 4;
    let (l_schema, r_schema, on) = schemas_and_on()?;
    let rs = Arc::clone(&r_schema);

    let left_plan = vec_plan(Arc::clone(&l_schema), &on[0].0, p, move |part, ls| {
        let key = key_for_partition(part, p);
        vec![Ok(make_batch(ls, &[Some(key)], &[Some(10)], 128 * 1024))]
    });
    let right_delay = Duration::from_millis(80);
    let right_plan = Arc::new(CustomPlan::new(
        Arc::clone(&r_schema),
        Partitioning::Hash(vec![Arc::clone(&on[0].1)], p),
        move |part, _| {
            let key = key_for_partition(part, p);
            Ok(Box::pin(ScriptedStream::new(
                Arc::clone(&rs),
                vec![
                    Step::Sleep(right_delay),
                    Step::Batch(make_batch(&rs, &[Some(key)], &[Some(20)], 16)),
                ],
            )))
        },
    ));

    let (join, _) = build_direct_partitioned_join(
        left_plan,
        right_plan,
        on,
        None,
        JoinType::Inner,
        None,
        NullEquality::NullEqualsNothing,
    )?;

    let wall_start = datafusion_common::instant::Instant::now();
    let out =
        execute_all_partitions(&join, p, make_ctx(400 * 1024, 16, None, false)).await?;
    let total_elapsed = wall_start.elapsed();
    assert_eq!(out.iter().map(|b| b.num_rows()).sum::<usize>(), p);

    let metrics = join.metrics().unwrap();
    assert_eq!(
        metric_sum(&metrics, "adaptive_decision_reason_swap_right"),
        1
    );

    // `adaptive_decision_wall_time` must be recorded once join-wide (partition = None),
    // not summed P times across all partitions.
    let wall_entries: Vec<_> = metrics
        .iter()
        .filter(|m| m.value().name() == "adaptive_decision_wall_time")
        .collect();
    assert_eq!(
        wall_entries.len(),
        1,
        "expected exactly one global adaptive_decision_wall_time metric"
    );
    assert!(
        wall_entries[0].partition().is_none(),
        "adaptive_decision_wall_time must be a global (unpartitioned) metric"
    );
    let wall_ns = wall_entries[0].value().as_usize() as u64;
    let wall_dur = Duration::from_nanos(wall_ns);
    assert!(
        wall_dur >= Duration::from_millis(60),
        "expected adaptive_decision_wall_time ({wall_dur:?}) to include the ~80ms parked right delay"
    );
    assert!(
        wall_dur <= total_elapsed + Duration::from_millis(50),
        "adaptive_decision_wall_time ({wall_dur:?}) exceeded single-run elapsed ({total_elapsed:?}), indicating multi-partition summation"
    );

    // `adaptive_sample_poll_time` is per-partition inline CPU poll time (excludes parked sleep).
    let poll_entries: Vec<_> = metrics
        .iter()
        .filter(|m| m.value().name() == "adaptive_sample_poll_time")
        .collect();
    assert_eq!(
        poll_entries.len(),
        p,
        "expected one adaptive_sample_poll_time metric per partition"
    );
    assert!(poll_entries.iter().all(|m| m.partition().is_some()));
    let poll_sum =
        Duration::from_nanos(metric_sum(&metrics, "adaptive_sample_poll_time") as u64);
    assert!(
        poll_sum > Duration::ZERO,
        "expected nonzero inline adaptive_sample_poll_time"
    );
    assert!(
        poll_sum < wall_dur,
        "expected summed inline poll CPU time ({poll_sum:?}) to stay below parked wall time ({wall_dur:?})"
    );
    Ok(())
}

#[cfg(not(feature = "force_hash_collisions"))]
#[tokio::test]
async fn adaptive_selective_filter_preserved_when_left_small() -> Result<()> {
    let p = 2;
    let (l_schema, r_schema, on) = schemas_and_on()?;
    let dyn_filter = new_dyn_filter(&on);

    let scan_polls = Arc::new(AtomicUsize::new(0));
    let filter_complete_at_first_poll = Arc::new(AtomicBool::new(false));
    let filter_selective_at_first_poll = Arc::new(AtomicBool::new(false));

    let rs = Arc::clone(&r_schema);
    let left_plan = vec_plan(Arc::clone(&l_schema), &on[0].0, p, move |part, ls| {
        let key = key_for_partition(part, p);
        vec![Ok(make_batch(ls, &[Some(key)], &[Some(10)], 16))]
    });

    let scan_polls_cl = Arc::clone(&scan_polls);
    let df_check = Arc::clone(&dyn_filter);
    let complete_flag = Arc::clone(&filter_complete_at_first_poll);
    let selective_flag = Arc::clone(&filter_selective_at_first_poll);
    let right_leaf = Arc::new(CustomPlan::new(
        Arc::clone(&r_schema),
        Partitioning::Hash(vec![Arc::clone(&on[0].1)], p),
        move |part, _| {
            let key = key_for_partition(part, p);
            let df_inner = Arc::clone(&df_check);
            let complete_inner = Arc::clone(&complete_flag);
            let selective_inner = Arc::clone(&selective_flag);
            let cb = Arc::new(move || {
                complete_inner.store(is_filter_complete(&df_inner), Ordering::SeqCst);
                let expr = df_inner.current().unwrap();
                selective_inner.store(!is_literal_true(&expr), Ordering::SeqCst);
            });
            Ok(Box::pin(
                VecStream::new(
                    Arc::clone(&rs),
                    vec![Ok(make_batch(
                        &rs,
                        &[Some(key), Some(999)],
                        &[Some(1), Some(2)],
                        16,
                    ))],
                )
                .with_poll_counter(Arc::clone(&scan_polls_cl))
                .with_on_first_poll(cb),
            ))
        },
    ));
    let join = wire_join(
        left_plan,
        right_leaf,
        &dyn_filter,
        on,
        None,
        JoinType::Inner,
        None,
        NullEquality::NullEqualsNothing,
        PartitionMode::Partitioned,
        false,
    )?;

    let out =
        execute_all_partitions(&join, p, make_ctx(1024 * 1024, 16, None, false)).await?;
    assert_eq!(out.iter().map(|b| b.num_rows()).sum::<usize>(), 2);
    assert!(scan_polls.load(Ordering::SeqCst) > 0);
    assert!(
        filter_complete_at_first_poll.load(Ordering::SeqCst),
        "right leaf scan must not be polled before dynamic filter completes"
    );
    assert!(
        filter_selective_at_first_poll.load(Ordering::SeqCst),
        "dynamic filter must be selective (not literal true) at first scan poll"
    );

    let metrics = join.metrics().unwrap();
    assert_eq!(metric_sum(&metrics, "adaptive_right_sampled"), 0);
    assert_eq!(metric_sum(&metrics, "adaptive_build_swapped"), 0);
    assert_eq!(
        metric_sum(&metrics, "adaptive_decision_reason_left_small"),
        1
    );
    Ok(())
}

#[cfg(not(feature = "force_hash_collisions"))]
#[tokio::test]
async fn adaptive_liveness_dropped_partition_in_sample_right() -> Result<()> {
    let p = 3;
    let (l_schema, r_schema, on) = schemas_and_on()?;

    let rs = Arc::clone(&r_schema);
    let p2_entered_right = Arc::new(Notify::new());
    let p2_entered_right_cl = Arc::clone(&p2_entered_right);
    let never = Arc::new(Notify::new());

    let left_plan = vec_plan(Arc::clone(&l_schema), &on[0].0, p, move |part, ls| {
        let key = key_for_partition(part, p);
        vec![Ok(make_batch(ls, &[Some(key)], &[Some(10)], 256 * 1024))]
    });
    let right_plan = Arc::new(CustomPlan::new(
        Arc::clone(&r_schema),
        Partitioning::Hash(vec![Arc::clone(&on[0].1)], p),
        move |part, _| {
            if part == 2 {
                Ok(Box::pin(ScriptedStream::new(
                    Arc::clone(&rs),
                    vec![Step::NotifyThenWait {
                        signal: Arc::clone(&p2_entered_right_cl),
                        gate: Arc::clone(&never),
                    }],
                )))
            } else {
                let key = key_for_partition(part, p);
                Ok(Box::pin(VecStream::new(
                    Arc::clone(&rs),
                    vec![Ok(make_batch(&rs, &[Some(key)], &[Some(20)], 16))],
                )))
            }
        },
    ));

    let (join, df) = build_direct_partitioned_join(
        left_plan,
        right_plan,
        on,
        None,
        JoinType::Inner,
        None,
        NullEquality::NullEqualsNothing,
    )?;

    let pool = Arc::new(PeakTrackingMemoryPool::new(16 * 1024 * 1024));
    let ctx = make_ctx(200 * 1024, 16, Some(Arc::clone(&pool)), false);
    let s0 = join.execute(0, Arc::clone(&ctx))?;
    let s1 = join.execute(1, Arc::clone(&ctx))?;
    let mut s2 = join.execute(2, Arc::clone(&ctx))?;

    // Dropping a partition stalled in SampleRight must unblock its siblings.
    let drop_task = SpawnedTask::spawn(async move {
        tokio::select! {
            _ = p2_entered_right.notified() => {},
            _ = s2.next() => {},
        };
        drop(s2);
    });

    let (r0, r1) = tokio::time::timeout(TEST_TIMEOUT, async {
        let res = tokio::join!(common::collect(s0), common::collect(s1));
        drop_task.await.unwrap();
        res
    })
    .await
    .expect("siblings hung after p2 dropped in SampleRight");
    assert!(r0.is_ok());
    assert!(r1.is_ok());
    assert_eq!(pool.reserved(), 0);
    assert_eq!(
        metric_sum(
            &join.metrics().unwrap(),
            "adaptive_decision_reason_abandoned"
        ),
        1
    );
    // Deferred finalization: the dropped partition's accumulator slot settles
    // as canceled while the surviving siblings build and report, so
    // `wait_complete()` terminates cleanly with a real (permissive-routed)
    // filter rather than hanging forever.
    assert!(is_filter_complete(&df));
    assert!(!is_literal_true(&df.current()?));
    Ok(())
}

#[cfg(not(feature = "force_hash_collisions"))]
#[tokio::test]
async fn adaptive_liveness_dual_waker_pending_left_switches_to_right() -> Result<()> {
    let p = 2;
    let (l_schema, r_schema, on) = schemas_and_on()?;

    let p0_left_parked = Arc::new(Notify::new());
    let p0_left_parked_cl = Arc::clone(&p0_left_parked);
    let unblock_p0_left = Arc::new(Notify::new());
    let unblock_p0_left_cl = Arc::clone(&unblock_p0_left);
    let unblock_p0_left_on_right = Arc::clone(&unblock_p0_left);
    let p0_polled_right = Arc::new(AtomicBool::new(false));
    let p0_polled_right_cl = Arc::clone(&p0_polled_right);

    let ls = Arc::clone(&l_schema);
    let rs = Arc::clone(&r_schema);

    // Keep p0's left stream pending until its right stream is polled.
    let left_plan = Arc::new(CustomPlan::new(
        Arc::clone(&l_schema),
        Partitioning::Hash(vec![Arc::clone(&on[0].0)], p),
        move |part, _| {
            let key = key_for_partition(part, p);
            if part == 0 {
                Ok(Box::pin(ScriptedStream::new(
                    Arc::clone(&ls),
                    vec![
                        Step::NotifyThenWait {
                            signal: Arc::clone(&p0_left_parked_cl),
                            gate: Arc::clone(&unblock_p0_left_cl),
                        },
                        Step::Batch(make_batch(&ls, &[Some(key)], &[Some(10)], 16)),
                    ],
                )))
            } else {
                Ok(Box::pin(ScriptedStream::new(
                    Arc::clone(&ls),
                    vec![
                        Step::Wait(Arc::clone(&p0_left_parked)),
                        Step::Batch(make_batch(
                            &ls,
                            &[Some(key)],
                            &[Some(20)],
                            256 * 1024,
                        )),
                    ],
                )))
            }
        },
    ));
    let right_plan = Arc::new(CustomPlan::new(
        Arc::clone(&r_schema),
        Partitioning::Hash(vec![Arc::clone(&on[0].1)], p),
        move |part, _| {
            let key = key_for_partition(part, p);
            let mut s = VecStream::new(
                Arc::clone(&rs),
                vec![Ok(make_batch(&rs, &[Some(key)], &[Some(100)], 16))],
            );
            if part == 0 {
                let flag = Arc::clone(&p0_polled_right_cl);
                let notify = Arc::clone(&unblock_p0_left_on_right);
                s = s.with_on_first_poll(Arc::new(move || {
                    flag.store(true, Ordering::SeqCst);
                    notify.notify_one();
                }));
            }
            Ok(Box::pin(s))
        },
    ));

    let (join, _) = build_direct_partitioned_join(
        left_plan,
        right_plan,
        on,
        None,
        JoinType::Inner,
        None,
        NullEquality::NullEqualsNothing,
    )?;

    let pool = Arc::new(PeakTrackingMemoryPool::new(16 * 1024 * 1024));
    let out = execute_all_partitions(
        &join,
        p,
        make_ctx(200 * 1024, 16, Some(Arc::clone(&pool)), false),
    )
    .await?;
    assert!(
        p0_polled_right.load(Ordering::SeqCst),
        "p0 must switch from pending left to sampling right"
    );
    assert_eq!(out.iter().map(|b| b.num_rows()).sum::<usize>(), 2);
    assert_eq!(
        metric_sum(&join.metrics().unwrap(), "adaptive_build_swapped"),
        p
    );
    assert_eq!(pool.reserved(), 0);
    Ok(())
}

#[tokio::test]
async fn adaptive_liveness_nested_partitioned_hash_join_on_right() -> Result<()> {
    let p = 2;
    let l_schema = left_schema_with_meta();
    let r_schema = right_schema_with_meta();

    let inner_on: JoinOn = vec![(
        Arc::new(Column::new_with_schema("k", &r_schema)?),
        Arc::new(Column::new_with_schema("k", &r_schema)?),
    )];
    let (inner_join, _) = build_partitioned_join(
        make_single_partition_src(
            Arc::clone(&r_schema),
            vec![make_batch(
                &r_schema,
                &[Some(1), Some(2)],
                &[Some(10), Some(20)],
                16,
            )],
        ),
        make_single_partition_src(
            Arc::clone(&r_schema),
            vec![make_batch(
                &r_schema,
                &[Some(1), Some(2)],
                &[Some(100), Some(200)],
                16,
            )],
        ),
        inner_on,
        None,
        JoinType::Inner,
        Some(vec![0, 1, 2]),
        NullEquality::NullEqualsNothing,
        p,
    )?;

    let outer_on: JoinOn = vec![(
        Arc::new(Column::new_with_schema("k", &l_schema)?),
        Arc::new(Column::new_with_schema("k", &inner_join.schema())?),
    )];
    let outer_left = Arc::new(RepartitionExec::try_new(
        make_single_partition_src(
            Arc::clone(&l_schema),
            vec![make_batch(
                &l_schema,
                &[Some(1), Some(2), Some(3)],
                &[Some(5), Some(6), Some(7)],
                96 * 1024,
            )],
        ),
        Partitioning::Hash(vec![Arc::clone(&outer_on[0].0)], p),
    )?);

    let (outer_join, _) = build_direct_partitioned_join(
        outer_left,
        Arc::new(inner_join),
        outer_on,
        None,
        JoinType::Inner,
        None,
        NullEquality::NullEqualsNothing,
    )?;

    let pool = Arc::new(PeakTrackingMemoryPool::new(32 * 1024 * 1024));
    let out = execute_all_partitions(
        &outer_join,
        p,
        make_ctx(200 * 1024, 16, Some(Arc::clone(&pool)), false),
    )
    .await?;
    assert_eq!(out.iter().map(|b| b.num_rows()).sum::<usize>(), 2);
    let metrics = outer_join.metrics().unwrap();
    drop(outer_join);
    assert_pool_returns_to_zero(&pool).await;
    assert_eq!(metric_sum(&metrics, "adaptive_build_swapped"), p);
    Ok(())
}

#[tokio::test]
async fn adaptive_liveness_asymmetric_eof_tie() -> Result<()> {
    let p = 2;
    let (l_schema, r_schema, on) = schemas_and_on()?;

    let left_plan = vec_plan(Arc::clone(&l_schema), &on[0].0, p, |part, ls| {
        let key = (part as i32) + 1;
        vec![Ok(make_batch(ls, &[Some(key)], &[Some(10)], 4096))]
    });
    // Combine an empty right stream on one partition with an over-limit batch on another.
    let right_plan = vec_plan(Arc::clone(&r_schema), &on[0].1, p, |part, rs| {
        if part == 0 {
            vec![]
        } else {
            vec![Ok(make_batch(rs, &[Some(2)], &[Some(20)], 4096))]
        }
    });

    let (join, _) = build_direct_partitioned_join(
        left_plan,
        right_plan,
        on,
        None,
        JoinType::Inner,
        None,
        NullEquality::NullEqualsNothing,
    )?;

    let pool = Arc::new(PeakTrackingMemoryPool::new(16 * 1024 * 1024));
    let out = execute_all_partitions(
        &join,
        p,
        make_ctx(1024, 16, Some(Arc::clone(&pool)), false),
    )
    .await?;
    assert_eq!(out.iter().map(|b| b.num_rows()).sum::<usize>(), 1);
    assert_eq!(pool.reserved(), 0);
    let metrics = join.metrics().unwrap();
    assert_eq!(
        metric_sum(&metrics, "adaptive_decision_reason_right_crossed"),
        1
    );
    assert_eq!(metric_sum(&metrics, "adaptive_build_swapped"), 0);
    Ok(())
}

#[tokio::test]
async fn adaptive_right_error_in_sample_right_replay_and_empty_inner() -> Result<()> {
    let (l_schema, r_schema, on) = schemas_and_on()?;

    // A right-side sampling error must surface after buffered batches are replayed.
    {
        let rs = Arc::clone(&r_schema);
        let right_tail_dropped = Arc::new(AtomicBool::new(false));
        let dropped_cl = Arc::clone(&right_tail_dropped);

        let left_plan = vec_plan(Arc::clone(&l_schema), &on[0].0, 1, |_, ls| {
            vec![Ok(make_batch(ls, &[Some(1)], &[Some(10)], 200 * 1024))]
        });
        let right_plan = Arc::new(CustomPlan::new(
            Arc::clone(&r_schema),
            Partitioning::Hash(vec![Arc::clone(&on[0].1)], 1),
            move |_, _| {
                Ok(Box::pin(
                    VecStream::new(
                        Arc::clone(&rs),
                        vec![
                            Ok(make_batch(&rs, &[Some(1)], &[Some(20)], 16)),
                            exec_err!("right sample boom"),
                        ],
                    )
                    .with_drop_flag(Arc::clone(&dropped_cl)),
                ))
            },
        ));

        let (join, df) = build_direct_partitioned_join(
            left_plan,
            right_plan,
            on.clone(),
            None,
            JoinType::Inner,
            None,
            NullEquality::NullEqualsNothing,
        )?;
        let pool = Arc::new(PeakTrackingMemoryPool::new(16 * 1024 * 1024));
        let err = execute_all_partitions(
            &join,
            1,
            make_ctx(128 * 1024, 16, Some(Arc::clone(&pool)), false),
        )
        .await
        .expect_err("expected right sample error to surface on replay");
        assert!(err.to_string().contains("right sample boom"));
        assert!(right_tail_dropped.load(Ordering::SeqCst));
        assert_eq!(pool.reserved(), 0);
        assert_eq!(
            metric_sum(
                &join.metrics().unwrap(),
                "adaptive_decision_reason_right_error"
            ),
            1
        );
        // Deferred finalization: RightError keeps the accumulator attached, so
        // the planned build still reports and `wait_complete()` terminates
        // cleanly with the real filter instead of hanging.
        assert!(is_filter_complete(&df));
        assert!(!is_literal_true(&df.current()?));
    }

    // An empty inner build discards a right-side sampling error, matching the stock path.
    #[cfg(not(feature = "force_hash_collisions"))]
    {
        let p1_key = key_for_partition(1, 2);
        let left_plan = vec_plan(Arc::clone(&l_schema), &on[0].0, 2, move |part, ls| {
            if part == 0 {
                vec![]
            } else {
                vec![Ok(make_batch(ls, &[Some(p1_key)], &[Some(20)], 200 * 1024))]
            }
        });
        let right_plan = vec_plan(Arc::clone(&r_schema), &on[0].1, 2, move |part, rs| {
            if part == 0 {
                vec![exec_err!("p0 right error hidden by empty inner build")]
            } else {
                vec![Ok(make_batch(rs, &[Some(p1_key)], &[Some(200)], 16))]
            }
        });

        let (join, df) = build_direct_partitioned_join(
            left_plan,
            right_plan,
            on,
            None,
            JoinType::Inner,
            None,
            NullEquality::NullEqualsNothing,
        )?;
        let pool = Arc::new(PeakTrackingMemoryPool::new(16 * 1024 * 1024));
        let out = execute_all_partitions(
            &join,
            2,
            make_ctx(128 * 1024, 16, Some(Arc::clone(&pool)), false),
        )
        .await?;
        assert_eq!(out.iter().map(|b| b.num_rows()).sum::<usize>(), 1);
        assert_eq!(pool.reserved(), 0);
        assert_eq!(
            metric_sum(
                &join.metrics().unwrap(),
                "adaptive_decision_reason_right_error"
            ),
            1
        );
        // The empty-inner partition still reports its (empty) build data, so
        // the generation finalizes and `wait_complete()` terminates cleanly.
        assert!(is_filter_complete(&df));
    }

    Ok(())
}

#[cfg(not(feature = "force_hash_collisions"))]
#[tokio::test]
async fn adaptive_duplicate_execute_abandons_safely() -> Result<()> {
    let p = 2;
    let (l_schema, r_schema, on) = schemas_and_on()?;

    let left_plan = vec_plan(Arc::clone(&l_schema), &on[0].0, p, move |part, ls| {
        let key = key_for_partition(part, p);
        vec![Ok(make_batch(ls, &[Some(key)], &[Some(10)], 64))]
    });
    let right_plan = vec_plan(Arc::clone(&r_schema), &on[0].1, p, move |part, rs| {
        let key = key_for_partition(part, p);
        vec![Ok(make_batch(rs, &[Some(key)], &[Some(20)], 16))]
    });

    let (join, _) = build_direct_partitioned_join(
        left_plan,
        right_plan,
        on,
        None,
        JoinType::Inner,
        None,
        NullEquality::NullEqualsNothing,
    )?;

    let pool = Arc::new(PeakTrackingMemoryPool::new(16 * 1024 * 1024));
    let ctx = make_ctx(64 * 1024, 16, Some(Arc::clone(&pool)), false);

    let s0_orig = join.execute(0, Arc::clone(&ctx))?;
    let s0_dup = join.execute(0, Arc::clone(&ctx))?;
    let s1 = join.execute(1, Arc::clone(&ctx))?;

    let (r0_orig, r0_dup, r1) = tokio::time::timeout(TEST_TIMEOUT, async {
        tokio::join!(
            common::collect(s0_orig),
            common::collect(s0_dup),
            common::collect(s1)
        )
    })
    .await
    .expect("duplicate execute hung");

    assert_eq!(r0_orig?.iter().map(|b| b.num_rows()).sum::<usize>(), 1);
    assert_eq!(r0_dup?.iter().map(|b| b.num_rows()).sum::<usize>(), 1);
    assert_eq!(r1?.iter().map(|b| b.num_rows()).sum::<usize>(), 1);
    assert_eq!(pool.reserved(), 0);
    assert_eq!(
        metric_sum(
            &join.metrics().unwrap(),
            "adaptive_decision_reason_duplicate"
        ),
        1
    );
    Ok(())
}

#[tokio::test]
async fn adaptive_replay_holds_full_shared_buffer_reservation_until_drained() -> Result<()>
{
    let schema = left_schema_with_meta();
    let big = make_batch(
        &schema,
        &[Some(1), Some(2), Some(3), Some(4)],
        &[Some(10), Some(20), Some(30), Some(40)],
        64 * 1024,
    );
    // Two zero-copy slices sharing the same backing buffer: charged [~256 KiB, 0].
    let slice0 = big.slice(0, 2);
    let slice1 = big.slice(2, 2);
    let tail_slice = big.slice(0, 1);

    let pool = Arc::new(PeakTrackingMemoryPool::new(16 * 1024 * 1024));
    let res = MemoryConsumer::new("HashJoinInput[0]")
        .register(&(Arc::clone(&pool) as Arc<dyn MemoryPool>));
    let mut buf = SideBuf::new(res, sidebuf_test_spiller(&schema));
    let b0_bytes = buf.counter.peek_batch(&slice0);
    let b0_bytes = buf
        .retain_batch(slice0, b0_bytes, RetainMode::ReservedOnly)
        .await?;
    let b1_bytes = buf.counter.peek_batch(&slice1);
    let b1_bytes = buf
        .retain_batch(slice1, b1_bytes, RetainMode::ReservedOnly)
        .await?;
    assert!(
        b0_bytes >= 200 * 1024,
        "first slice should charge whole shared buffer"
    );
    assert_eq!(b1_bytes, 0, "second slice shares the same backing buffer");
    let shared_alloc = pool.reserved();
    assert_eq!(shared_alloc, b0_bytes);

    let tail_gate = Arc::new(Notify::new());
    let tail = Box::pin(ScriptedStream::new(
        schema,
        vec![Step::Wait(Arc::clone(&tail_gate)), Step::Batch(tail_slice)],
    ));
    let mut replay = ReplayStream::new(buf, tail);

    // Keep the shared backing allocation reserved until both prefix slices are yielded.
    let first = replay.next().await.unwrap()?;
    assert_eq!(first.num_rows(), 2);
    assert!(
        pool.reserved() >= shared_alloc,
        "intermediate reserved {} dropped below shared allocation {}",
        pool.reserved(),
        shared_alloc
    );

    // Release the prefix reservation as soon as the final slice is yielded.
    let second = replay.next().await.unwrap()?;
    assert_eq!(second.num_rows(), 2);
    assert_eq!(pool.reserved(), 0);

    tail_gate.notify_one();
    let third = replay.next().await.unwrap()?;
    assert_eq!(third.num_rows(), 1);
    assert!(replay.next().await.is_none());
    assert_eq!(pool.reserved(), 0);
    Ok(())
}

/// A spilled trailing batch is replayed (decoded on demand) after the reserved
/// prefix and before the live tail, and the replay reservation is released as
/// soon as no charged batch remains, even while the spill file is still
/// unread: spilled trailing batches retain only file handles.
#[tokio::test]
async fn adaptive_replay_spilled_trailing_after_reserved_prefix() -> Result<()> {
    let schema = left_schema_with_meta();
    let reserved = make_batch(
        &schema,
        &[Some(1), Some(2), Some(3), Some(4)],
        &[Some(10), Some(20), Some(30), Some(40)],
        64 * 1024,
    );
    // Fresh backing buffers, deliberately larger than the room left after
    // `reserved` so its retention spills.
    let spilled = make_batch(
        &schema,
        &[Some(5), Some(6), Some(7), Some(8)],
        &[Some(50), Some(60), Some(70), Some(80)],
        64 * 1024,
    );
    let tail_slice = reserved.slice(0, 1);

    let charge_reserved = RecordBatchMemoryCounter::new().count_batch(&reserved);
    let charge_spilled = RecordBatchMemoryCounter::new().count_batch(&spilled);
    assert!(charge_reserved >= 200 * 1024);
    assert!(charge_spilled >= 200 * 1024);

    // Room for exactly the first (charged) batch: the trailing batch spills.
    let pool_limit = charge_reserved + charge_spilled / 8;
    let pool = Arc::new(PeakTrackingMemoryPool::new(pool_limit));
    let res = MemoryConsumer::new("HashJoinInput[0]")
        .register(&(Arc::clone(&pool) as Arc<dyn MemoryPool>));
    let mut buf = SideBuf::new(res, sidebuf_test_spiller(&schema));

    let r0 = buf
        .retain_batch(
            reserved.clone(),
            charge_reserved,
            RetainMode::ReservedOrSpilled,
        )
        .await?;
    assert_eq!(r0, charge_reserved);
    assert_eq!(pool.reserved(), charge_reserved);

    let r1 = buf
        .retain_batch(
            spilled.clone(),
            charge_spilled,
            RetainMode::ReservedOrSpilled,
        )
        .await?;
    assert_eq!(
        r1, charge_spilled,
        "spilled trailing batch still reports its full incremental bytes"
    );
    assert!(
        matches!(buf.retained.back(), Some(RetainedBatch::Spilled(_))),
        "trailing batch that does not fit must be retained as a spill file"
    );
    assert_eq!(
        pool.reserved(),
        charge_reserved,
        "spilled trailing batch must not grow the reservation"
    );

    let tail_gate = Arc::new(Notify::new());
    let tail = Box::pin(ScriptedStream::new(
        Arc::clone(&schema),
        vec![Step::Wait(Arc::clone(&tail_gate)), Step::Batch(tail_slice)],
    ));
    let mut replay = ReplayStream::new(buf, tail);

    // The charged prefix batch is yielded first; since only the spilled
    // trailing batch remains, the reservation is already released here.
    let first = replay.next().await.unwrap()?;
    assert_eq!(first, reserved);
    assert_eq!(pool.reserved(), 0);

    // The spilled trailing batch is decoded on demand after the prefix.
    let second = replay.next().await.unwrap()?;
    assert_eq!(second, spilled);
    assert_eq!(pool.reserved(), 0);

    tail_gate.notify_one();
    let third = replay.next().await.unwrap()?;
    assert_eq!(third.num_rows(), 1);
    assert!(replay.next().await.is_none());
    assert_eq!(pool.reserved(), 0);
    Ok(())
}

/// A failed or spilled retention must never commit the batch's buffer
/// addresses into the side's `RecordBatchMemoryCounter`: later batches sharing
/// those backing buffers must be charged in full, never silently under-
/// charged (the failed/spilled batch is dropped, so its buffers are not
/// actually retained).
#[tokio::test]
async fn adaptive_sidebuf_spilled_retention_never_leaks_counter_addresses() -> Result<()>
{
    let schema = left_schema_with_meta();
    let batch_a = make_batch(
        &schema,
        &[Some(1), Some(2), Some(3), Some(4)],
        &[Some(10), Some(20), Some(30), Some(40)],
        2 * 1024,
    );
    let batch_b = make_batch(
        &schema,
        &[Some(5), Some(6), Some(7), Some(8)],
        &[Some(50), Some(60), Some(70), Some(80)],
        2 * 1024,
    );
    let charge_a = RecordBatchMemoryCounter::new().count_batch(&batch_a);
    let charge_b = RecordBatchMemoryCounter::new().count_batch(&batch_b);
    assert!(charge_a > 0 && charge_b > 0);

    // Room for exactly `batch_a`: `batch_b` spills, and any later batch sharing
    // `batch_b`'s backing buffers must be charged in full (not 0 incremental).
    let pool = Arc::new(PeakTrackingMemoryPool::new(charge_a + charge_a / 8));
    let res = MemoryConsumer::new("HashJoinInput[0]")
        .register(&(Arc::clone(&pool) as Arc<dyn MemoryPool>));
    let mut buf = SideBuf::new(res, sidebuf_test_spiller(&schema));

    let a_bytes = buf
        .retain_batch(batch_a.clone(), charge_a, RetainMode::ReservedOrSpilled)
        .await?;
    assert_eq!(a_bytes, charge_a);
    assert!(matches!(
        buf.retained.back(),
        Some(RetainedBatch::Reserved(_))
    ));

    // `batch_b` does not fit: it spills and its backing buffers are dropped.
    let b_bytes = buf
        .retain_batch(batch_b.clone(), charge_b, RetainMode::ReservedOrSpilled)
        .await?;
    assert_eq!(b_bytes, charge_b);
    assert!(matches!(
        buf.retained.back(),
        Some(RetainedBatch::Spilled(_))
    ));
    assert_eq!(pool.reserved(), charge_a);
    assert_eq!(buf.counter.memory_usage(), charge_a);

    // A slice of the charged `batch_a` shares counted buffers: 0 incremental,
    // appended charged (addresses were committed only on success).
    let a_slice = batch_a.slice(0, 1);
    let a_slice_bytes = buf
        .retain_batch(a_slice, 0, RetainMode::ReservedOnly)
        .await?;
    assert_eq!(a_slice_bytes, 0);
    assert!(matches!(
        buf.retained.back(),
        Some(RetainedBatch::Reserved(_))
    ));

    // A slice of the spilled `batch_b` shares UNCOUNTED buffers: it must be
    // charged in full. Had the failed retention leaked `batch_b`'s addresses
    // into the counter, this would silently under-charge as 0 and fit.
    let b_slice = batch_b.slice(0, 1);
    let b_slice_bytes = buf.counter.peek_batch(&b_slice);
    let b_slice_bytes = buf
        .retain_batch(b_slice, b_slice_bytes, RetainMode::ReservedOrSpilled)
        .await?;
    assert_eq!(
        b_slice_bytes, charge_b,
        "spilled batch's addresses must never leak into the counter"
    );
    assert!(matches!(
        buf.retained.back(),
        Some(RetainedBatch::Spilled(_))
    ));
    assert_eq!(buf.counter.memory_usage(), charge_a);
    assert_eq!(pool.reserved(), charge_a);
    Ok(())
}

#[tokio::test]
async fn adaptive_swapped_empty_build_skips_planned_left_error() -> Result<()> {
    let (l_schema, r_schema, on) = schemas_and_on()?;

    for join_type in [JoinType::Inner, JoinType::LeftSemi, JoinType::RightSemi] {
        let left_plan = vec_plan(Arc::clone(&l_schema), &on[0].0, 1, |_, ls| {
            vec![
                Ok(make_batch(ls, &[Some(1)], &[Some(10)], 8192)),
                exec_err!("planned-left tail error"),
            ]
        });
        let right_plan = vec_plan(Arc::clone(&r_schema), &on[0].1, 1, |_, _| vec![]);

        let (join, _) = build_direct_partitioned_join(
            left_plan,
            right_plan,
            on.clone(),
            None,
            join_type,
            None,
            NullEquality::NullEqualsNothing,
        )?;
        let pool = Arc::new(PeakTrackingMemoryPool::new(16 * 1024 * 1024));
        let out = execute_all_partitions(
            &join,
            1,
            make_ctx(1024, 16, Some(Arc::clone(&pool)), false),
        )
        .await?;
        assert!(
            out.is_empty(),
            "expected empty output for swapped empty {join_type:?}"
        );
        assert_eq!(pool.reserved(), 0);
        assert_eq!(
            metric_sum(&join.metrics().unwrap(), "adaptive_build_swapped"),
            1
        );
    }

    Ok(())
}

/// Stream whose first poll returns `Poll::Pending` without waking `cx.waker()`,
/// letting the test reach the watch-construction window inside `poll_adaptive_sample`.
#[cfg(not(feature = "force_hash_collisions"))]
struct PendingOnceStream {
    schema: SchemaRef,
    pending_once: bool,
    items: VecDeque<Result<RecordBatch>>,
}

#[cfg(not(feature = "force_hash_collisions"))]
impl RecordBatchStream for PendingOnceStream {
    fn schema(&self) -> SchemaRef {
        Arc::clone(&self.schema)
    }
}

#[cfg(not(feature = "force_hash_collisions"))]
impl Stream for PendingOnceStream {
    type Item = Result<RecordBatch>;

    fn poll_next(
        mut self: Pin<&mut Self>,
        _cx: &mut Context<'_>,
    ) -> Poll<Option<Self::Item>> {
        if self.pending_once {
            self.pending_once = false;
            return Poll::Pending;
        }
        Poll::Ready(self.items.pop_front())
    }
}

struct FlagWaker {
    woken: AtomicBool,
}

/// Waits up to `timeout` for a [`FlagWaker`] to be woken (an already-set
/// flag returns immediately), as when a pending single-batch spill write
/// resolves on the blocking pool and wakes the registered waker.
#[cfg(not(feature = "force_hash_collisions"))]
fn wait_flag_woken(flag: &FlagWaker, timeout: Duration) -> bool {
    let deadline = datafusion_common::instant::Instant::now() + timeout;
    while !flag.woken.load(Ordering::SeqCst) {
        if datafusion_common::instant::Instant::now() >= deadline {
            return false;
        }
        std::thread::sleep(Duration::from_millis(1));
    }
    true
}

/// Polls `s0` once, re-polling (bounded by `timeout`) while a pending
/// single-batch spill write resolves on the blocking pool and wakes the
/// registered waker: a stream parked on the coordinator phase watch instead
/// stays pending once the bounded wait lapses.
#[cfg(not(feature = "force_hash_collisions"))]
fn poll_until_spill_write_resolves(
    s0: &mut SendableRecordBatchStream,
    flag_waker: &Arc<FlagWaker>,
    cx: &mut Context<'_>,
    timeout: Duration,
) -> Poll<Option<Result<RecordBatch>>> {
    let deadline = datafusion_common::instant::Instant::now() + timeout;
    loop {
        // Clear the wake flag BEFORE the poll that (re-)registers the waker,
        // so a write resolving while the stream is pending cannot be missed.
        flag_waker.woken.store(false, Ordering::SeqCst);
        let poll = s0.poll_next_unpin(cx);
        match poll {
            Poll::Pending => {
                if !wait_flag_woken(
                    flag_waker,
                    deadline.saturating_duration_since(
                        datafusion_common::instant::Instant::now(),
                    ),
                ) {
                    return Poll::Pending;
                }
            }
            completed => return completed,
        }
    }
}

impl ArcWake for FlagWaker {
    fn wake_by_ref(arc_self: &Arc<Self>) {
        arc_self.woken.store(true, Ordering::SeqCst);
    }
}

#[cfg(not(feature = "force_hash_collisions"))]
#[tokio::test]
async fn adaptive_forced_lost_wakeup_reloops_and_builds() -> Result<()> {
    let p = 2;
    let (l_schema, r_schema, on) = schemas_and_on()?;

    let s1_slot: Arc<Mutex<Option<SendableRecordBatchStream>>> =
        Arc::new(Mutex::new(None));
    let transitioned_before_watch = Arc::new(AtomicBool::new(false));

    let ls = Arc::clone(&l_schema);
    let left_plan = Arc::new(CustomPlan::new(
        Arc::clone(&l_schema),
        Partitioning::Hash(vec![Arc::clone(&on[0].0)], p),
        move |part, _| {
            let key = key_for_partition(part, p);
            if part == 0 {
                Ok(Box::pin(PendingOnceStream {
                    schema: Arc::clone(&ls),
                    pending_once: true,
                    items: VecDeque::from(vec![Ok(make_batch(
                        &ls,
                        &[Some(key)],
                        &[Some(10)],
                        16,
                    ))]),
                }))
            } else {
                Ok(Box::pin(VecStream::new(
                    Arc::clone(&ls),
                    vec![Ok(make_batch(&ls, &[Some(key)], &[Some(20)], 8192))],
                )))
            }
        },
    ));
    let right_plan = vec_plan(Arc::clone(&r_schema), &on[0].1, p, move |part, rs| {
        let key = key_for_partition(part, p);
        let pad = if part == 1 { 8192 } else { 16 };
        vec![Ok(make_batch(rs, &[Some(key)], &[Some(100)], pad))]
    });

    let (join, _) = build_direct_partitioned_join(
        left_plan,
        right_plan,
        on,
        None,
        JoinType::Inner,
        None,
        NullEquality::NullEqualsNothing,
    )?;

    let ctx = make_ctx(1024, 16, None, false);
    let mut s0 = join.execute(0, Arc::clone(&ctx))?;
    let s1 = join.execute(1, Arc::clone(&ctx))?;

    let coord = join
        .adaptive_coordinator_for_test()
        .expect("adaptive coordinator should exist");
    *s1_slot.lock() = Some(s1);

    // Force p1's KeepLeft(RightCrossed) transition strictly after p0's last
    // phase recheck and right before p0 constructs its `watch::Receiver::wait_for`
    // future, proving that pinning `seen = phase` prevents a lost wakeup.
    let s1_slot_hook = Arc::clone(&s1_slot);
    let s1_early_batches: Arc<Mutex<Vec<RecordBatch>>> = Arc::new(Mutex::new(Vec::new()));
    let s1_early_hook = Arc::clone(&s1_early_batches);
    let coord_hook = Arc::clone(&coord);
    let transitioned_hook = Arc::clone(&transitioned_before_watch);
    coord.set_before_watch_build_hook(Some(Box::new(move || {
        let noop = futures::task::noop_waker();
        let mut noop_cx = Context::from_waker(&noop);
        let mut guard = s1_slot_hook.lock();
        let s1 = guard.as_mut().expect("s1 must be stored before polling s0");
        // RightCrossed keeps s1 attached to the accumulator (deferred
        // finalization), so s1 applies the decision, builds its left side,
        // schedules its bounds report, and parks waiting for p0's report; the
        // noop waker means the poll below cannot make progress past that.
        if let Poll::Ready(Some(batch)) = s1.poll_next_unpin(&mut noop_cx) {
            s1_early_hook
                .lock()
                .push(batch.expect("s1 batch should succeed"));
        }
        assert_eq!(
            coord_hook.phase(),
            Phase::Decided(Decision::KeepLeft(Reason::RightCrossed))
        );
        transitioned_hook.store(true, Ordering::SeqCst);
    })));

    // Poll s0 with a strict waker loop that refuses to re-poll after Pending
    // unless s0's own waker was actually fired.
    let flag_waker = Arc::new(FlagWaker {
        woken: AtomicBool::new(true),
    });
    let waker = waker_ref(&flag_waker);
    let mut cx = Context::from_waker(&waker);
    let mut r0 = Vec::new();
    loop {
        assert!(
            flag_waker.woken.swap(false, Ordering::SeqCst),
            "s0 returned Pending without firing a wakeup"
        );
        match s0.poll_next_unpin(&mut cx) {
            Poll::Ready(Some(Ok(batch))) => {
                r0.push(batch);
                flag_waker.woken.store(true, Ordering::SeqCst);
            }
            Poll::Ready(Some(Err(err))) => return Err(err),
            Poll::Ready(None) => break,
            Poll::Pending => {
                assert!(
                    flag_waker.woken.load(Ordering::SeqCst),
                    "s0 parked Pending with no wakeup after p1 transitioned before watch construction"
                );
            }
        }
    }

    assert!(transitioned_before_watch.load(Ordering::SeqCst));
    assert_eq!(r0.iter().map(|b| b.num_rows()).sum::<usize>(), 1);

    let s1 = s1_slot.lock().take().expect("s1 should still be present");
    let mut r1 = std::mem::take(&mut *s1_early_batches.lock());
    r1.extend(
        tokio::time::timeout(TEST_TIMEOUT, common::collect(s1))
            .await
            .expect("s1 hung after s0 completed")?,
    );
    assert_eq!(r1.iter().map(|b| b.num_rows()).sum::<usize>(), 1);
    Ok(())
}

#[cfg(not(feature = "force_hash_collisions"))]
#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn adaptive_filter_releaser_paused_before_discharge_hides_swap_right_from_peer()
-> Result<()> {
    let p = 2;
    let (l_schema, r_schema, on) = schemas_and_on()?;

    let left_plan = vec_plan(Arc::clone(&l_schema), &on[0].0, p, move |part, ls| {
        let key = key_for_partition(part, p);
        vec![Ok(make_batch(ls, &[Some(key)], &[Some(10)], 256 * 1024))]
    });
    let right_plan = vec_plan(Arc::clone(&r_schema), &on[0].1, p, move |part, rs| {
        let key = key_for_partition(part, p);
        vec![Ok(make_batch(rs, &[Some(key)], &[Some(20)], 16))]
    });

    let (join, df) = build_direct_partitioned_join(
        left_plan,
        right_plan,
        on,
        None,
        JoinType::Inner,
        None,
        NullEquality::NullEqualsNothing,
    )?;

    let ctx = make_ctx(200 * 1024, 16, None, false);
    let s0 = join.execute(0, Arc::clone(&ctx))?;
    let s1 = join.execute(1, Arc::clone(&ctx))?;

    let coord = join
        .adaptive_coordinator_for_test()
        .expect("adaptive coordinator should exist");

    let (entered, release_guard) = install_filter_release_pause(&coord, GATE_TIMEOUT);

    // Run s0 and s1 on multi-thread tasks so the synchronous gate hook
    // can pause the releaser without blocking the peer observation thread.
    let t0 = SpawnedTask::spawn(common::collect(s0));
    let t1 = SpawnedTask::spawn(common::collect(s1));

    // Both partitions crossed the left cap (SampleRight published, filter
    // unblocked); whichever partition hits the final right EOF owns the
    // discharge and pauses inside the pre-discharge hook.

    let coord_obs = Arc::clone(&coord);
    let df_obs = Arc::clone(&df);
    SpawnedTask::spawn_blocking(move || {
        let _release_guard = release_guard;
        assert!(
            entered.wait_timeout(GATE_TIMEOUT),
            "releaser never reached pre-release hook within timeout"
        );
        // Peers observe ReleasingFilter (not SwapRight) until all accumulator
        // slots are discharged and the filter completed. The filter is
        // unblocked (awaitable waiters released) but not yet complete.
        assert_eq!(coord_obs.phase(), Phase::ReleasingFilter);
        assert!(coord_obs.is_filter_released());
        assert!(is_filter_unblocked_or_complete(&df_obs));
        assert!(!is_filter_complete(&df_obs));
    })
    .await
    .unwrap();

    let (r0, r1) = tokio::time::timeout(TEST_TIMEOUT, async {
        let a = t0.await.unwrap()?;
        let b = t1.await.unwrap()?;
        Ok::<_, DataFusionError>((a, b))
    })
    .await
    .expect("filter release test timed out")?;

    assert!(is_filter_complete(&df));
    assert!(is_literal_true(&df.current()?));
    assert_eq!(r0.iter().map(|b| b.num_rows()).sum::<usize>(), 1);
    assert_eq!(r1.iter().map(|b| b.num_rows()).sum::<usize>(), 1);
    let metrics = join.metrics().unwrap();
    assert_eq!(
        metric_sum(&metrics, "adaptive_decision_reason_swap_right"),
        1
    );
    assert_eq!(metric_sum(&metrics, "adaptive_build_swapped"), p);
    Ok(())
}

#[cfg(not(feature = "force_hash_collisions"))]
#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn adaptive_dropping_peer_during_filter_release_detaches_without_overwriting()
-> Result<()> {
    let p = 2;
    let (l_schema, r_schema, on) = schemas_and_on()?;

    let left_plan = vec_plan(Arc::clone(&l_schema), &on[0].0, p, move |part, ls| {
        let key = key_for_partition(part, p);
        let pad = if part == 0 { 256 * 1024 } else { 16 };
        vec![Ok(make_batch(ls, &[Some(key)], &[Some(10)], pad))]
    });
    // Partition 0's right stream holds on a counted-permit gate so partition 1
    // deterministically hits right EOF first; opening the gate afterwards makes
    // partition 0's right EOF the final one that owns the discharge.
    let right_gate = Arc::new(Semaphore::new(0));
    let right_gate_cl = Arc::clone(&right_gate);
    let rs = Arc::clone(&r_schema);
    let right_plan = Arc::new(CustomPlan::new(
        Arc::clone(&r_schema),
        Partitioning::Hash(vec![Arc::clone(&on[0].1)], p),
        move |part, _| {
            let key = key_for_partition(part, p);
            let mut steps =
                vec![Step::Batch(make_batch(&rs, &[Some(key)], &[Some(20)], 16))];
            if part == 0 {
                steps.insert(0, Step::WaitPermits(Arc::clone(&right_gate_cl)));
            }
            Ok(Box::pin(ScriptedStream::new(Arc::clone(&rs), steps)))
        },
    ));

    let (join, df) = build_direct_partitioned_join(
        left_plan,
        right_plan,
        on,
        None,
        JoinType::Inner,
        None,
        NullEquality::NullEqualsNothing,
    )?;

    let ctx = make_ctx(200 * 1024, 16, None, false);
    let s0 = join.execute(0, Arc::clone(&ctx))?;
    let mut s1 = join.execute(1, Arc::clone(&ctx))?;

    let coord = join
        .adaptive_coordinator_for_test()
        .expect("adaptive coordinator should exist");

    // Advance p1 to left EOF and park it in SampleLeft before p0 crosses the cap.
    let noop = futures::task::noop_waker();
    let mut noop_cx = Context::from_waker(&noop);
    assert!(s1.poll_next_unpin(&mut noop_cx).is_pending());
    assert_eq!(coord.phase(), Phase::SampleLeft);

    let (entered, release_guard) = install_filter_release_pause(&coord, GATE_TIMEOUT);

    let t0 = SpawnedTask::spawn(common::collect(s0));

    // p0 crosses the left cap (SampleRight + unblock) and parks at its right
    // gate; p1 wakes and drains its right side to EOF, parking on the phase
    // watch with its right EOF recorded.
    {
        let mut phase_rx = coord.subscribe();
        tokio::time::timeout(
            GATE_TIMEOUT,
            phase_rx.wait_for(|ph| *ph == Phase::SampleRight),
        )
        .await
        .expect("coordinator did not reach SampleRight")
        .expect("phase watch should not be closed");
    }
    assert!(s1.poll_next_unpin(&mut noop_cx).is_pending());
    assert_eq!(coord.phase(), Phase::SampleRight);

    // Opening the gate lets p0's right EOF become the final one; the discharge
    // (ReleasingFilter) pauses inside the hook on p0's task thread.
    right_gate.add_permits(1);

    let coord_obs = Arc::clone(&coord);
    let df_obs = Arc::clone(&df);
    SpawnedTask::spawn_blocking(move || {
        let _release_guard = release_guard;
        assert!(
            entered.wait_timeout(GATE_TIMEOUT),
            "releaser never reached pre-release hook within timeout"
        );
        assert_eq!(coord_obs.phase(), Phase::ReleasingFilter);
        assert_eq!(coord_obs.accumulator_completed_partitions_for_test(), 0);
        assert!(!is_filter_complete(&df_obs));
        // Dropping p1 once the discharge is reserved must detach without
        // competing to finalize the accumulator (the discharger owns settling
        // every slot, so p1's slot stays Pending here), and must transition the
        // coordinator to KeepLeft(Abandoned) without being overwritten by the
        // pending SwapRight commit.
        drop(s1);
        assert_eq!(coord_obs.accumulator_completed_partitions_for_test(), 0);
        assert_eq!(
            coord_obs.phase(),
            Phase::Decided(Decision::KeepLeft(Reason::Abandoned))
        );
        assert!(!is_filter_complete(&df_obs));
    })
    .await
    .unwrap();

    let r0 = tokio::time::timeout(TEST_TIMEOUT, t0)
        .await
        .expect("releaser timed out after peer drop")
        .unwrap()?;

    assert_eq!(coord.accumulator_completed_partitions_for_test(), p);
    assert!(is_filter_complete(&df));
    assert!(is_literal_true(&df.current()?));
    assert_eq!(
        coord.phase(),
        Phase::Decided(Decision::KeepLeft(Reason::Abandoned))
    );
    assert_eq!(r0.iter().map(|b| b.num_rows()).sum::<usize>(), 1);
    let metrics = join.metrics().unwrap();
    assert_eq!(
        metric_sum(&metrics, "adaptive_decision_reason_abandoned"),
        1
    );
    assert_eq!(metric_sum(&metrics, "adaptive_build_swapped"), 0);
    Ok(())
}

#[cfg(not(feature = "force_hash_collisions"))]
#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn adaptive_swap_right_discharge_under_tight_pool_streams_left_as_probe()
-> Result<()> {
    let p = 2;
    let peer_batches = 20;
    let pool_limit = 640 * 1024;
    let (l_schema, r_schema, on) = schemas_and_on()?;

    let p1_left_polls = Arc::new(AtomicUsize::new(0));
    let p1_left_polls_cl = Arc::clone(&p1_left_polls);
    let ls = Arc::clone(&l_schema);
    let left_plan = Arc::new(CustomPlan::new(
        Arc::clone(&l_schema),
        Partitioning::Hash(vec![Arc::clone(&on[0].0)], p),
        move |part, _| {
            let key = key_for_partition(part, p);
            if part == 0 {
                Ok(Box::pin(VecStream::new(
                    Arc::clone(&ls),
                    vec![Ok(make_batch(&ls, &[Some(key)], &[Some(10)], 256 * 1024))],
                )))
            } else {
                // 20 ready 128 KiB batches (~2.5 MiB total) >> 640 KiB tight memory pool.
                let items = (0..peer_batches)
                    .map(|i| {
                        Ok(make_batch(&ls, &[Some(key)], &[Some(i as i32)], 128 * 1024))
                    })
                    .collect();
                Ok(Box::pin(
                    VecStream::new(Arc::clone(&ls), items)
                        .with_poll_counter(Arc::clone(&p1_left_polls_cl)),
                ))
            }
        },
    ));
    let right_plan = vec_plan(Arc::clone(&r_schema), &on[0].1, p, move |part, rs| {
        let key = key_for_partition(part, p);
        vec![Ok(make_batch(rs, &[Some(key)], &[Some(20)], 16))]
    });

    let (join, df) = build_direct_partitioned_join(
        left_plan,
        right_plan,
        on,
        None,
        JoinType::Inner,
        None,
        NullEquality::NullEqualsNothing,
    )?;

    let pool = Arc::new(PeakTrackingMemoryPool::new(pool_limit));
    let ctx = make_ctx(200 * 1024, 16, Some(Arc::clone(&pool)), true);
    let s0 = join.execute(0, Arc::clone(&ctx))?;
    let s1 = join.execute(1, Arc::clone(&ctx))?;

    let coord = join
        .adaptive_coordinator_for_test()
        .expect("adaptive coordinator should exist");
    let (entered, release_guard) = install_filter_release_pause(&coord, GATE_TIMEOUT);

    // p0 crosses the left cap (SampleRight + unblock), drains its right side to
    // EOF, and parks on the phase watch with its right EOF recorded.
    let t0 = SpawnedTask::spawn(common::collect(s0));
    {
        let mut phase_rx = coord.subscribe();
        tokio::time::timeout(
            GATE_TIMEOUT,
            phase_rx.wait_for(|ph| *ph == Phase::SampleRight),
        )
        .await
        .expect("coordinator did not reach SampleRight")
        .expect("phase watch should not be closed");
    }

    // p1 (20 ready 128 KiB left batches still untouched) now samples right,
    // hits the final right EOF, and pauses inside the discharge hook on this
    // blocking task before committing `SwapRight`. The structural proof that
    // p1 buffered no left batch during the pause: its 20 ready 128 KiB left
    // batches were never polled even once, and the pool stays below its
    // limit.
    let s1_poll = SpawnedTask::spawn_blocking(move || {
        let mut s1 = s1;
        let flag_waker = Arc::new(FlagWaker {
            woken: AtomicBool::new(false),
        });
        let waker = waker_ref(&flag_waker);
        let mut cx = Context::from_waker(&waker);
        let poll = s1.poll_next_unpin(&mut cx);
        (s1, poll, flag_waker)
    });

    SpawnedTask::spawn_blocking(move || {
        assert!(
            entered.wait_timeout(GATE_TIMEOUT),
            "releaser never reached pre-release hook within timeout"
        );
    })
    .await
    .unwrap();

    assert_eq!(coord.phase(), Phase::ReleasingFilter);
    // p1 entered the discharge synchronously inside its own `poll_next`, so
    // it polled no left batch while paused: 0 child polls and a pool below
    // its limit prove it structurally. (A byte-precise pool bound is not
    // reliable here because arrow counts buffer *capacity*, whose allocation
    // rounding varies with allocation history for micro batches.)
    assert_eq!(p1_left_polls.load(Ordering::SeqCst), 0);
    assert!(pool.reserved() < pool_limit);

    // Resume the discharge and verify SwapRight succeeds under the tight pool.
    drop(release_guard);
    let (s1, poll, _flag_waker) = tokio::time::timeout(TEST_TIMEOUT, s1_poll)
        .await
        .expect("tight-pool releaser poll timed out")
        .unwrap();
    // The poll either parked on the phase watch or already produced the first
    // swapped-probe batch; both are healthy outcomes. Merge a consumed output
    // batch back in so the row counts below stay exact.
    assert!(poll.is_pending() || matches!(poll, Poll::Ready(Some(Ok(_)))));
    let mut r1 = Vec::new();
    if let Poll::Ready(Some(Ok(batch))) = poll {
        r1.push(batch);
    }
    let t1 = SpawnedTask::spawn(common::collect(s1));

    let r0 = tokio::time::timeout(TEST_TIMEOUT, t0)
        .await
        .expect("tight-pool peer timed out")
        .unwrap()?;
    r1.extend(
        tokio::time::timeout(TEST_TIMEOUT, t1)
            .await
            .expect("tight-pool releaser collect timed out")
            .unwrap()?,
    );

    assert!(is_filter_complete(&df));
    assert!(is_literal_true(&df.current()?));
    assert_eq!(r0.iter().map(|b| b.num_rows()).sum::<usize>(), 1);
    assert_eq!(r1.iter().map(|b| b.num_rows()).sum::<usize>(), peer_batches);
    // All 20 left batches stream through as the swapped probe side, plus one
    // final EOF poll: exactly peer_batches + 1 child polls in total.
    assert_eq!(p1_left_polls.load(Ordering::SeqCst), peer_batches + 1);
    assert!(pool.peak_reserved() <= pool_limit);
    assert_eq!(pool.reserved(), 0);
    let metrics = join.metrics().unwrap();
    assert_eq!(
        metric_sum(&metrics, "adaptive_decision_reason_swap_right"),
        1
    );
    assert_eq!(metric_sum(&metrics, "adaptive_build_swapped"), p);
    Ok(())
}

/// Stream that pauses synchronously inside `poll_next` on a designated batch
/// index so a test can interleave another partition's phase transition while
/// this partition's child poll is actively in-flight.
#[cfg(not(feature = "force_hash_collisions"))]
struct BlockingGatedPollStream {
    schema: SchemaRef,
    items: VecDeque<RecordBatch>,
    polls: Arc<AtomicUsize>,
    gate_on_poll: usize,
    entered: Arc<TestGate>,
    allow: Arc<TestGate>,
}

#[cfg(not(feature = "force_hash_collisions"))]
impl RecordBatchStream for BlockingGatedPollStream {
    fn schema(&self) -> SchemaRef {
        Arc::clone(&self.schema)
    }
}

#[cfg(not(feature = "force_hash_collisions"))]
impl Stream for BlockingGatedPollStream {
    type Item = Result<RecordBatch>;

    fn poll_next(
        mut self: Pin<&mut Self>,
        _cx: &mut Context<'_>,
    ) -> Poll<Option<Self::Item>> {
        let poll_idx = self.polls.fetch_add(1, Ordering::SeqCst);
        if poll_idx == self.gate_on_poll {
            self.entered.open();
            assert!(
                self.allow.wait_timeout(GATE_TIMEOUT),
                "in-flight poll gate timed out waiting to be released"
            );
        }
        Poll::Ready(self.items.pop_front().map(Ok))
    }
}

fn collect_i32_column(batches: &[RecordBatch], name: &str) -> Vec<i32> {
    let mut vals = Vec::new();
    for batch in batches {
        let col = batch
            .column_by_name(name)
            .unwrap()
            .as_any()
            .downcast_ref::<Int32Array>()
            .unwrap();
        for i in 0..col.len() {
            vals.push(col.value(i));
        }
    }
    vals
}

/// Materials and drives the in-flight late-left-batch-during-`SampleRight`
/// scenario: p0's second left batch returns from a gated in-flight poll after
/// p1's crossing left batch already published `SampleRight` (deferred
/// finalization unblocks the filter without discharging it), so p0's batch
/// is late and must be retained reserved-or-spilled without counting toward
/// the sampling decision (never parked unreserved, never failing while the
/// pool still has honest room).
#[cfg(not(feature = "force_hash_collisions"))]
struct InflightLateLeftOutcome {
    pool: Arc<PeakTrackingMemoryPool>,
    join: HashJoinExec,
    df: Arc<DynamicFilterPhysicalExpr>,
    /// Pool reservation immediately before p0's in-flight batch returns.
    reserved_before: usize,
    /// Pool reservation immediately after p0's in-flight batch returns.
    reserved_after: usize,
    /// Whether p0's first poll parked pending (late batch retained) instead
    /// of surfacing an error.
    first_poll_pending: bool,
    /// The terminal error surfaced by p0's first poll, if any.
    first_poll_err: Option<DataFusionError>,
    r0: Result<Vec<RecordBatch>>,
    r1: Result<Vec<RecordBatch>>,
}

#[cfg(not(feature = "force_hash_collisions"))]
async fn run_inflight_late_left_during_sample_right(
    pool_limit: usize,
    inflight_pad: usize,
    disable_disk: bool,
) -> Result<InflightLateLeftOutcome> {
    let p = 2;
    let (l_schema, r_schema, on) = schemas_and_on()?;

    let p0_left_polls = Arc::new(AtomicUsize::new(0));
    let p0_poll_entered = TestGate::new();
    let p0_allow_return = TestGate::new();
    let p0_allow_guard = GateReleaseGuard(Arc::clone(&p0_allow_return));
    let p1_right_polls = Arc::new(AtomicUsize::new(0));
    let p1_right_entered = TestGate::new();
    let p1_right_allow = TestGate::new();
    let p1_right_allow_guard = GateReleaseGuard(Arc::clone(&p1_right_allow));
    // p0's right batch is also held behind a gate (an async semaphore gate:
    // p0's manual poll must return Pending, not block its thread): after
    // p0's late left batch resolves, its first right poll parks inside this
    // gate instead of admitting an in-phase right sample, so the pool
    // reservation read right afterwards reflects exactly the late left
    // batch's retention.
    let p0_right_gate = Arc::new(Semaphore::new(0));

    let p0_left_polls_cl = Arc::clone(&p0_left_polls);
    let p0_poll_entered_cl = Arc::clone(&p0_poll_entered);
    let p0_allow_return_cl = Arc::clone(&p0_allow_return);
    let p1_right_polls_cl = Arc::clone(&p1_right_polls);
    let p1_right_entered_cl = Arc::clone(&p1_right_entered);
    let p1_right_allow_cl = Arc::clone(&p1_right_allow);
    let p0_right_gate_cl = Arc::clone(&p0_right_gate);
    let ls = Arc::clone(&l_schema);
    let left_plan = Arc::new(CustomPlan::new(
        Arc::clone(&l_schema),
        Partitioning::Hash(vec![Arc::clone(&on[0].0)], p),
        move |part, _| {
            let key = key_for_partition(part, p);
            if part == 0 {
                // Batch 0 is sampled & reserved during SampleLeft; batch 1 is
                // returned from an in-flight poll after the coordinator already
                // published `SampleRight` (and is larger than the remaining
                // pool); batch 2 remains in the left tail for SwapRight probe
                // replay.
                let items = VecDeque::from(vec![
                    make_batch(&ls, &[Some(key)], &[Some(100)], 16),
                    make_batch(&ls, &[Some(key)], &[Some(101)], inflight_pad),
                    make_batch(&ls, &[Some(key)], &[Some(102)], 16),
                ]);
                Ok(Box::pin(BlockingGatedPollStream {
                    schema: Arc::clone(&ls),
                    items,
                    polls: Arc::clone(&p0_left_polls_cl),
                    gate_on_poll: 1,
                    entered: Arc::clone(&p0_poll_entered_cl),
                    allow: Arc::clone(&p0_allow_return_cl),
                }))
            } else {
                Ok(Box::pin(VecStream::new(
                    Arc::clone(&ls),
                    vec![Ok(make_batch(&ls, &[Some(key)], &[Some(200)], 256 * 1024))],
                )))
            }
        },
    ));
    let rs = Arc::clone(&r_schema);
    let right_plan = Arc::new(CustomPlan::new(
        Arc::clone(&r_schema),
        Partitioning::Hash(vec![Arc::clone(&on[0].1)], p),
        move |part, _| {
            let key = key_for_partition(part, p);
            if part == 0 {
                // p0's right batch is held behind an async semaphore gate so
                // the manual poll parks Pending (never blocking its thread)
                // until the harness releases it: its in-phase right sample
                // stays out of the `reserved_after` reading.
                Ok(Box::pin(ScriptedStream::new(
                    Arc::clone(&rs),
                    vec![
                        Step::WaitPermits(Arc::clone(&p0_right_gate_cl)),
                        Step::Batch(make_batch(&rs, &[Some(key)], &[Some(300)], 16)),
                    ],
                )))
            } else {
                // p1's right batch is held behind a blocking gate: p1 parking
                // inside this in-flight right poll proves it already admitted
                // (and reserved) its crossing left batch and recorded left
                // EOF, which is the deterministic barrier for reading the
                // pool reservation before p0's late left batch returns.
                Ok(Box::pin(BlockingGatedPollStream {
                    schema: Arc::clone(&rs),
                    items: VecDeque::from(vec![make_batch(
                        &rs,
                        &[Some(key)],
                        &[Some(300)],
                        16,
                    )]),
                    polls: Arc::clone(&p1_right_polls_cl),
                    gate_on_poll: 0,
                    entered: Arc::clone(&p1_right_entered_cl),
                    allow: Arc::clone(&p1_right_allow_cl),
                }))
            }
        },
    ));

    let (join, df) = build_direct_partitioned_join(
        left_plan,
        right_plan,
        on,
        None,
        JoinType::Inner,
        None,
        NullEquality::NullEqualsNothing,
    )?;

    let pool = Arc::new(PeakTrackingMemoryPool::new(pool_limit));
    let ctx = make_ctx(200 * 1024, 16, Some(Arc::clone(&pool)), disable_disk);
    let s0 = join.execute(0, Arc::clone(&ctx))?;
    let s1 = join.execute(1, Arc::clone(&ctx))?;

    let coord = join
        .adaptive_coordinator_for_test()
        .expect("adaptive coordinator should exist");

    // Start polling p0 while phase == SampleLeft. It will reserve batch 0 and
    // pause inside its in-flight left.poll_next() for batch 1.
    let s0_poll = SpawnedTask::spawn_blocking(move || {
        let mut s0 = s0;
        let flag_waker = Arc::new(FlagWaker {
            woken: AtomicBool::new(false),
        });
        let waker = waker_ref(&flag_waker);
        let mut cx = Context::from_waker(&waker);
        let poll = poll_until_spill_write_resolves(
            &mut s0,
            &flag_waker,
            &mut cx,
            SPILL_WRITE_WAIT,
        );
        (s0, poll, flag_waker)
    });

    SpawnedTask::spawn_blocking(move || {
        assert!(
            p0_poll_entered.wait_timeout(GATE_TIMEOUT),
            "p0 never entered in-flight left poll within timeout"
        );
    })
    .await
    .unwrap();
    assert_eq!(coord.phase(), Phase::SampleLeft);

    // Now drive p1 to trip the left cap: deferred finalization publishes
    // `SampleRight` immediately (no `ReleasingFilter` pause, no discharge) and
    // unblocks the dynamic filter. p1 admits its crossing batch, records its
    // left EOF, and then parks inside its gated in-flight right poll: that
    // barrier proves the crossing batch's retention is complete, so the pool
    // reservation read below is deterministic (exactly p0's reserved batch 0
    // plus p1's crossing batch).
    let t1 = SpawnedTask::spawn(common::collect(s1));
    SpawnedTask::spawn_blocking(move || {
        assert!(
            p1_right_entered.wait_timeout(GATE_TIMEOUT),
            "p1 never entered its gated right poll within timeout"
        );
    })
    .await
    .unwrap();
    assert_eq!(coord.phase(), Phase::SampleRight);
    assert!(!coord.is_filter_released());
    // The coordinator publishes `SampleRight` under its lock and only then
    // unblocks the filter outside the lock; p1 parks in its gated right poll
    // only after both, so the unblock future is provably resolved here.
    tokio::time::timeout(GATE_TIMEOUT, df.wait_unblocked())
        .await
        .expect("filter was not unblocked after entering SampleRight");
    assert!(is_filter_unblocked_or_complete(&df));
    assert!(!is_filter_complete(&df));
    let reserved_before = pool.reserved();

    // Release p0's in-flight left batch while `SampleRight` is active: the
    // batch is late (its side's sampling phase already ended), so it must be
    // retained reserved-or-spilled without counting toward the sampling
    // decision or metrics — never parked off the books, never failing while
    // the pool still has honest room.
    drop(p0_allow_guard);
    let (s0, poll, _flag_waker) = tokio::time::timeout(TEST_TIMEOUT, s0_poll)
        .await
        .expect("p0 in-flight poll timed out")
        .unwrap();
    let first_poll_pending = poll.is_pending();
    let first_poll_err = match poll {
        Poll::Ready(Some(Err(err))) => Some(err),
        _ => None,
    };
    let reserved_after = pool.reserved();
    assert_eq!(
        p0_left_polls.load(Ordering::SeqCst),
        2,
        "p0 must have polled its gated left batch exactly once more"
    );

    // Let both partitions finish their gated right sides: both report right
    // EOF, the final one discharges the dynamic filter (`lit(true)`) before
    // committing `SwapRight`, and both replay their retained prefixes.
    p0_right_gate.add_permits(1);
    drop(p1_right_allow_guard);
    let t0 = SpawnedTask::spawn(common::collect(s0));
    let (r0, r1) = tokio::time::timeout(TEST_TIMEOUT, async {
        let a = t0.await.unwrap();
        let b = t1.await.unwrap();
        (a, b)
    })
    .await
    .expect("in-flight SampleRight test timed out");

    Ok(InflightLateLeftOutcome {
        pool,
        join,
        df,
        reserved_before,
        reserved_after,
        first_poll_pending,
        first_poll_err,
        r0,
        r1,
    })
}

/// Late in-flight left batch with enough pool room: appended charged to the
/// replay reservation (accounted, but excluded from decision totals and
/// sampled metrics) and replayed in exact order on SwapRight.
#[cfg(not(feature = "force_hash_collisions"))]
#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn adaptive_inflight_left_poll_during_sample_right_reserves_and_replays_swap_right()
-> Result<()> {
    let inflight_pad = 512 * 1024;
    let out =
        run_inflight_late_left_during_sample_right(4 * 1024 * 1024, inflight_pad, true)
            .await?;

    assert!(
        out.first_poll_pending,
        "expected p0 to park in SampleRight, got err {:?}",
        out.first_poll_err
    );
    assert!(
        out.reserved_after >= out.reserved_before + inflight_pad,
        "late left batch must be charged to the replay reservation ({} -> {})",
        out.reserved_before,
        out.reserved_after
    );
    // The late batch is excluded from the sampling decision and metrics: only
    // the two in-phase batches count, which is exactly what was reserved
    // before the late batch arrived.
    let metrics = out.join.metrics().unwrap();
    assert_eq!(
        metric_sum(&metrics, "adaptive_sampled_left_bytes"),
        out.reserved_before
    );

    let r0 = out.r0?;
    let r1 = out.r1?;
    assert!(is_filter_complete(&out.df));
    assert!(is_literal_true(&out.df.current()?));
    assert_eq!(collect_i32_column(&r0, "lv"), vec![100, 101, 102]);
    assert_eq!(collect_i32_column(&r1, "lv"), vec![200]);
    assert!(out.pool.peak_reserved() <= 4 * 1024 * 1024);
    assert_eq!(out.pool.reserved(), 0);
    assert_eq!(
        metric_sum(&metrics, "adaptive_decision_reason_swap_right"),
        1
    );
    assert_eq!(metric_sum(&metrics, "adaptive_build_swapped"), 2);
    Ok(())
}

/// Late in-flight left batch in a tight pool with disk enabled: written to a
/// single-batch spill file outside the coordinator lock (never parked
/// unreserved), decoded back in exact replay order on SwapRight, and the final
/// reservation returns to zero.
#[cfg(not(feature = "force_hash_collisions"))]
#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn adaptive_inflight_left_poll_during_sample_right_spills_and_replays_swap_right()
-> Result<()> {
    let pool_limit = 512 * 1024;
    let inflight_pad = 512 * 1024;
    let out = run_inflight_late_left_during_sample_right(pool_limit, inflight_pad, false)
        .await?;

    assert!(
        pool_limit - out.reserved_before < inflight_pad,
        "in-flight batch ({inflight_pad}) must exceed remaining pool ({})",
        pool_limit - out.reserved_before
    );
    assert!(
        out.first_poll_pending,
        "expected p0 to park in SampleRight, got err {:?}",
        out.first_poll_err
    );
    assert_eq!(
        out.reserved_after, out.reserved_before,
        "spilled trailing batch must not grow the reservation"
    );
    // The spilled late batch is excluded from decision totals and metrics.
    let metrics = out.join.metrics().unwrap();
    assert_eq!(
        metric_sum(&metrics, "adaptive_sampled_left_bytes"),
        out.reserved_before
    );
    assert!(
        metrics.spill_count().unwrap_or(0) >= 1,
        "late in-flight batch must spill in a tight pool"
    );

    let r0 = out.r0?;
    let r1 = out.r1?;
    assert!(is_filter_complete(&out.df));
    assert!(is_literal_true(&out.df.current()?));
    // Reserved batch 0, spilled batch 1 (decoded), and tail batch 2 replay in
    // exact order.
    assert_eq!(collect_i32_column(&r0, "lv"), vec![100, 101, 102]);
    assert_eq!(collect_i32_column(&r1, "lv"), vec![200]);
    assert!(out.pool.peak_reserved() <= pool_limit);
    assert_eq!(out.pool.reserved(), 0);
    assert_eq!(
        metric_sum(&metrics, "adaptive_decision_reason_swap_right"),
        1
    );
    assert_eq!(metric_sum(&metrics, "adaptive_build_swapped"), 2);
    Ok(())
}

/// Late in-flight left batch in a tight pool with the disk manager disabled:
/// there is no honest way to retain it, so the join fails with a clean
/// resource error naming the spill attempt instead of parking the batch
/// off the books, and the sibling partition still completes.
#[cfg(not(feature = "force_hash_collisions"))]
#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn adaptive_inflight_left_poll_during_sample_right_without_disk_fails_cleanly()
-> Result<()> {
    let pool_limit = 512 * 1024;
    let inflight_pad = 512 * 1024;
    let out = run_inflight_late_left_during_sample_right(pool_limit, inflight_pad, true)
        .await?;

    assert!(
        pool_limit - out.reserved_before < inflight_pad,
        "in-flight batch ({inflight_pad}) must exceed remaining pool ({})",
        pool_limit - out.reserved_before
    );
    assert!(!out.first_poll_pending);
    let err = out
        .first_poll_err
        .expect("expected a terminal error without disk");
    assert!(
        err.to_string().contains("DiskManager is disabled"),
        "expected clean disk-disabled resource error, got: {err}"
    );
    assert!(
        err.to_string()
            .contains("HashJoinExec adaptive sampling spill"),
        "error should name the trailing-batch spill attempt, got: {err}"
    );

    // The sibling partition completes after the errored partition abandons.
    let r1 = out.r1?;
    assert_eq!(collect_i32_column(&r1, "lv"), vec![200]);
    drop(out.join);
    assert_pool_returns_to_zero(&out.pool).await;
    Ok(())
}

#[cfg(not(feature = "force_hash_collisions"))]
#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn adaptive_inflight_left_poll_during_sample_right_replays_into_keep_left_build()
-> Result<()> {
    let p = 2;
    let pool_limit = 4 * 1024 * 1024;
    let inflight_pad = 64 * 1024;
    let (l_schema, r_schema, on) = schemas_and_on()?;

    let p0_left_polls = Arc::new(AtomicUsize::new(0));
    let p0_poll_entered = TestGate::new();
    let p0_allow_return = TestGate::new();
    let p0_allow_guard = GateReleaseGuard(Arc::clone(&p0_allow_return));

    let p0_left_polls_cl = Arc::clone(&p0_left_polls);
    let p0_poll_entered_cl = Arc::clone(&p0_poll_entered);
    let p0_allow_return_cl = Arc::clone(&p0_allow_return);
    let ls = Arc::clone(&l_schema);
    let left_plan = Arc::new(CustomPlan::new(
        Arc::clone(&l_schema),
        Partitioning::Hash(vec![Arc::clone(&on[0].0)], p),
        move |part, _| {
            let key = key_for_partition(part, p);
            if part == 0 {
                // Batch 0 is sampled & reserved during SampleLeft; batch 1 is
                // returned from an in-flight poll after the coordinator already
                // published `SampleRight`; batch 2 remains in the left tail for
                // the KeepLeft build replay.
                let items = VecDeque::from(vec![
                    make_batch(&ls, &[Some(key)], &[Some(100)], 16),
                    make_batch(&ls, &[Some(key)], &[Some(101)], inflight_pad),
                    make_batch(&ls, &[Some(key)], &[Some(102)], 16),
                ]);
                Ok(Box::pin(BlockingGatedPollStream {
                    schema: Arc::clone(&ls),
                    items,
                    polls: Arc::clone(&p0_left_polls_cl),
                    gate_on_poll: 1,
                    entered: Arc::clone(&p0_poll_entered_cl),
                    allow: Arc::clone(&p0_allow_return_cl),
                }))
            } else {
                Ok(Box::pin(VecStream::new(
                    Arc::clone(&ls),
                    vec![Ok(make_batch(&ls, &[Some(key)], &[Some(200)], 256 * 1024))],
                )))
            }
        },
    ));
    // Right also exceeds the 200 KiB cap so sampling decides KeepLeft(RightCrossed).
    let right_plan = vec_plan(Arc::clone(&r_schema), &on[0].1, p, move |part, rs| {
        let key = key_for_partition(part, p);
        let pad = if part == 1 { 256 * 1024 } else { 16 };
        vec![Ok(make_batch(rs, &[Some(key)], &[Some(300)], pad))]
    });

    let (join, df) = build_direct_partitioned_join(
        left_plan,
        right_plan,
        on,
        None,
        JoinType::Inner,
        None,
        NullEquality::NullEqualsNothing,
    )?;

    let pool = Arc::new(PeakTrackingMemoryPool::new(pool_limit));
    let ctx = make_ctx(200 * 1024, 16, Some(Arc::clone(&pool)), true);
    let s0 = join.execute(0, Arc::clone(&ctx))?;
    let s1 = join.execute(1, Arc::clone(&ctx))?;

    let coord = join
        .adaptive_coordinator_for_test()
        .expect("adaptive coordinator should exist");

    let s0_poll = SpawnedTask::spawn_blocking(move || {
        let mut s0 = s0;
        let flag_waker = Arc::new(FlagWaker {
            woken: AtomicBool::new(false),
        });
        let waker = waker_ref(&flag_waker);
        let mut cx = Context::from_waker(&waker);
        let poll = poll_until_spill_write_resolves(
            &mut s0,
            &flag_waker,
            &mut cx,
            SPILL_WRITE_WAIT,
        );
        (s0, poll, flag_waker)
    });

    SpawnedTask::spawn_blocking(move || {
        assert!(
            p0_poll_entered.wait_timeout(GATE_TIMEOUT),
            "p0 never entered in-flight left poll within timeout"
        );
    })
    .await
    .unwrap();

    // p1 trips the left cap (SampleRight + unblock, no pause); its over-cap
    // right batch then decides KeepLeft(RightCrossed). The watch may coalesce
    // transitions, so also accept an already-decided phase.
    let t1 = SpawnedTask::spawn(common::collect(s1));
    {
        let mut phase_rx = coord.subscribe();
        tokio::time::timeout(
            GATE_TIMEOUT,
            phase_rx.wait_for(|ph| matches!(ph, Phase::SampleRight | Phase::Decided(_))),
        )
        .await
        .expect("coordinator did not leave SampleLeft")
        .expect("phase watch should not be closed");
    }
    assert!(!coord.is_filter_released());
    // Awaiting the unblock future (not just observing the phase publication)
    // before asserting filter state: the coordinator publishes `SampleRight`
    // under its lock and unblocks the filter afterwards, outside the lock.
    tokio::time::timeout(GATE_TIMEOUT, df.wait_unblocked())
        .await
        .expect("filter was not unblocked after leaving SampleLeft");
    assert!(is_filter_unblocked_or_complete(&df));
    assert!(!is_filter_complete(&df));

    drop(p0_allow_guard);
    let (s0, poll, _flag_waker) = tokio::time::timeout(TEST_TIMEOUT, s0_poll)
        .await
        .expect("p0 in-flight poll timed out")
        .unwrap();
    assert!(!matches!(poll, Poll::Ready(Some(Err(_)))));
    // The late in-flight batch fits the pool, so it is retained charged to
    // the replay reservation (excluded from decision totals and metrics,
    // never parked unreserved); the KeepLeft build then consumes the whole
    // replayed prefix exactly once. A pool-delta assertion is not possible
    // here: the same manual poll chain may already complete p0's build and
    // bounds report, letting sibling p1 finish and free its reservations
    // before this point (the SwapRight harness variants prove the late
    // batch's reservation accounting deterministically instead).
    // The gated left poll fired (batch 0 plus the gated late batch); the
    // same manual poll chain may already drain the build tail too.
    assert!(p0_left_polls.load(Ordering::SeqCst) >= 2);
    // The manual poll may already have consumed the first output batch; merge
    // it back in before collecting the rest.
    let mut r0 = Vec::new();
    if let Poll::Ready(Some(Ok(batch))) = poll {
        r0.push(batch);
    }

    let t0 = SpawnedTask::spawn(common::collect(s0));
    r0.extend(
        tokio::time::timeout(TEST_TIMEOUT, t0)
            .await
            .expect("in-flight SampleRight KeepLeft build timed out")
            .unwrap()?,
    );
    let r1 = tokio::time::timeout(TEST_TIMEOUT, t1)
        .await
        .expect("in-flight SampleRight peer timed out")
        .unwrap()?;

    // Deferred finalization: RightCrossed keeps the accumulator attached, the
    // planned build side is built from the reserved prefix, the unreserved
    // in-flight batch, and the tail, and the REAL dynamic filter (not
    // `lit(true)`) is published once both builds report.
    assert!(is_filter_complete(&df));
    assert!(!is_literal_true(&df.current()?));
    let mut p0_vals = collect_i32_column(&r0, "lv");
    p0_vals.sort();
    assert_eq!(p0_vals, vec![100, 101, 102]);
    assert_eq!(collect_i32_column(&r1, "lv"), vec![200]);
    assert_eq!(pool.reserved(), 0);
    let metrics = join.metrics().unwrap();
    assert_eq!(
        metric_sum(&metrics, "adaptive_decision_reason_right_crossed"),
        1
    );
    assert_eq!(metric_sum(&metrics, "adaptive_build_swapped"), 0);
    Ok(())
}

/// A duplicate `execute()` claim while the coordinator is still in
/// `SampleRight` (filter unblocked but live) takes the DETACHED stock path
/// under deferred finalization: only the original adaptive stream owns the
/// partition's accumulator slot, so the duplicate builds and recomputes its
/// output without reporting (and, crucially, without being able to cancel)
/// the original's slot. The generation still finalizes the REAL dynamic
/// filter once the original siblings report, and no stream hangs or leaks
/// reservations.
#[cfg(not(feature = "force_hash_collisions"))]
#[tokio::test]
async fn adaptive_duplicate_claim_during_sample_right_detaches_and_finalizes()
-> Result<()> {
    let p = 2;
    let (l_schema, r_schema, on) = schemas_and_on()?;

    // 1 MiB byte threshold so the padded (8,192-char) left batches cross
    // BYTES: the row cap (64 * p * batch_size = 256) is also exceeded, but
    // byte overflow takes precedence and still enters `SampleRight` (a
    // count-only guard crossing would keep the planned build side
    // immediately). The tiny right batches stay far below the probe budget.
    let left_batches_per_part = move |part: usize, ls: &SchemaRef| {
        let key = key_for_partition(part, p);
        let keys: Vec<Option<i32>> = std::iter::repeat_n(Some(key), 300).collect();
        let vals: Vec<Option<i32>> = std::iter::repeat_n(Some(10), 300).collect();
        vec![Ok(make_batch(ls, &keys, &vals, 8192))]
    };
    // Partition 1's right stream holds on a counted-permit gate so the
    // coordinator stays in `SampleRight` deterministically while the test
    // performs the duplicate `execute()`; partition 0's right stream is plain.
    let right_gate = Arc::new(Semaphore::new(0));
    let right_gate_cl = Arc::clone(&right_gate);
    let rs = Arc::clone(&r_schema);
    let right_plan = Arc::new(CustomPlan::new(
        Arc::clone(&r_schema),
        Partitioning::Hash(vec![Arc::clone(&on[0].1)], p),
        move |part, _| {
            let key = key_for_partition(part, p);
            let mut steps =
                vec![Step::Batch(make_batch(&rs, &[Some(key)], &[Some(100)], 16))];
            if part == 1 {
                steps.insert(0, Step::WaitPermits(Arc::clone(&right_gate_cl)));
            }
            Ok(Box::pin(ScriptedStream::new(Arc::clone(&rs), steps)))
        },
    ));

    let stock_join = wire_join(
        vec_plan(Arc::clone(&l_schema), &on[0].0, p, left_batches_per_part),
        vec_plan(Arc::clone(&r_schema), &on[0].1, p, move |part, r_s| {
            let key = key_for_partition(part, p);
            vec![Ok(make_batch(r_s, &[Some(key)], &[Some(100)], 16))]
        }),
        &new_dyn_filter(&on),
        on.clone(),
        None,
        JoinType::Inner,
        None,
        NullEquality::NullEqualsNothing,
        PartitionMode::Partitioned,
        false,
    )?;
    let stock_out =
        execute_all_partitions(&stock_join, p, make_ctx(0, 2, None, false)).await?;
    let stock_rows: usize = stock_out.iter().map(|b| b.num_rows()).sum();

    let dyn_filter = new_dyn_filter(&on);
    let adapt_join = wire_join(
        vec_plan(Arc::clone(&l_schema), &on[0].0, p, left_batches_per_part),
        right_plan,
        &dyn_filter,
        on.clone(),
        None,
        JoinType::Inner,
        None,
        NullEquality::NullEqualsNothing,
        PartitionMode::Partitioned,
        false,
    )?;

    let pool = Arc::new(PeakTrackingMemoryPool::new(32 * 1024 * 1024));
    let ctx = make_ctx_with(1 << 20, 2, Some(Arc::clone(&pool)), false, |_| {});

    let s0 = adapt_join.execute(0, Arc::clone(&ctx))?;
    let s1 = adapt_join.execute(1, Arc::clone(&ctx))?;
    let t0 = SpawnedTask::spawn(common::collect(s0));
    let t1 = SpawnedTask::spawn(common::collect(s1));

    // Wait until the left crossing published `SampleRight` (partition 0's
    // plain right side may already have hit EOF).
    let coord = adapt_join
        .adaptive_coordinator_for_test()
        .expect("adaptive coordinator should exist");
    {
        let mut phase_rx = coord.subscribe();
        tokio::time::timeout(
            GATE_TIMEOUT,
            phase_rx.wait_for(|ph| *ph == Phase::SampleRight),
        )
        .await
        .unwrap_or_else(|_| {
            panic!(
                "coordinator did not reach SampleRight, phase = {:?}",
                coord.phase()
            )
        })
        .expect("phase watch should not be closed");
    }
    assert!(is_filter_unblocked_or_complete(&dyn_filter));
    assert!(!is_filter_complete(&dyn_filter));

    // Duplicate execute of partition 0 while still in `SampleRight`: the
    // filter has NOT been discharged (deferred finalization), but the
    // duplicate still takes the DETACHED stock path — the original adaptive
    // stream is the sole owner of the partition's accumulator slot.
    let s0_dup = adapt_join.execute(0, Arc::clone(&ctx))?;
    assert_eq!(
        coord.phase(),
        Phase::Decided(Decision::KeepLeft(Reason::Duplicate))
    );
    assert!(!coord.is_filter_released());

    // Open the gate: the adaptive originals build the planned left side,
    // report their slots (slot 0 owned solely by the original s0 stream), and
    // the REAL dynamic filter is published once for the whole generation.
    // The detached duplicate merely recomputes partition 0's output.
    right_gate.add_permits(1);
    let t_dup = SpawnedTask::spawn(common::collect(s0_dup));

    let (r0, r1, r_dup) = tokio::time::timeout(TEST_TIMEOUT, async {
        let a = t0.await.unwrap()?;
        let b = t1.await.unwrap()?;
        let c = t_dup.await.unwrap()?;
        Ok::<_, DataFusionError>((a, b, c))
    })
    .await
    .expect("duplicate-claim join hung")?;

    let rows0: usize = r0.iter().map(|b| b.num_rows()).sum();
    let rows1: usize = r1.iter().map(|b| b.num_rows()).sum();
    let rows_dup: usize = r_dup.iter().map(|b| b.num_rows()).sum();
    assert_eq!(rows0 + rows1, stock_rows);
    // The duplicate stock stream recomputes partition 0's output.
    assert_eq!(rows_dup, rows0);
    assert!(rows0 > 0);

    // The generation finalized the REAL filter (not the permissive
    // `lit(true)` a pre-decision discharge would publish), so `wait_complete()`
    // terminated cleanly for any strict consumer.
    assert!(is_filter_complete(&dyn_filter));
    assert!(!is_literal_true(&dyn_filter.current()?));
    let metrics = adapt_join.metrics().unwrap();
    assert_eq!(
        metric_sum(&metrics, "adaptive_decision_reason_duplicate"),
        1
    );
    assert_eq!(metric_sum(&metrics, "adaptive_build_swapped"), 0);
    drop(adapt_join);
    assert_pool_returns_to_zero(&pool).await;
    Ok(())
}

#[tokio::test]
async fn adaptive_gate_negatives_take_stock_path_with_zero_adaptive_metrics() -> Result<()>
{
    let (l_schema, r_schema, on) = schemas_and_on()?;

    let lb = vec![make_batch(
        &l_schema,
        &[Some(1), Some(2)],
        &[Some(10), Some(20)],
        4096,
    )];
    let rb = vec![make_batch(
        &r_schema,
        &[Some(1), Some(2)],
        &[Some(30), Some(40)],
        16,
    )];

    let make_plain = |schema: SchemaRef,
                      batches: Vec<RecordBatch>,
                      partitioning: Partitioning,
                      boundedness: Boundedness,
                      ordered: bool|
     -> Arc<dyn ExecutionPlan> {
        let sc_cl = Arc::clone(&schema);
        let mut eq = EquivalenceProperties::new(Arc::clone(&schema));
        if ordered {
            eq.add_ordering(
                LexOrdering::new(vec![PhysicalSortExpr::new_default(Arc::new(
                    Column::new("k", 0),
                ))])
                .unwrap(),
            );
        }
        Arc::new(CustomPlan::with_props(
            PlanProperties::new(eq, partitioning, EmissionType::Incremental, boundedness),
            move |_, _| {
                Ok(Box::pin(VecStream::new(
                    Arc::clone(&sc_cl),
                    batches.iter().cloned().map(Ok).collect(),
                )))
            },
        ))
    };

    let plain_join = |join_type: JoinType,
                      right_boundedness: Boundedness,
                      right_ordered: bool|
     -> Result<HashJoinExec> {
        let (join, _) = build_direct_partitioned_join(
            make_plain(
                Arc::clone(&l_schema),
                lb.clone(),
                Partitioning::Hash(vec![Arc::clone(&on[0].0)], 1),
                Boundedness::Bounded,
                false,
            ),
            make_plain(
                Arc::clone(&r_schema),
                rb.clone(),
                Partitioning::Hash(vec![Arc::clone(&on[0].1)], 1),
                right_boundedness,
                right_ordered,
            ),
            on.clone(),
            None,
            join_type,
            None,
            NullEquality::NullEqualsNothing,
        )?;
        Ok(join)
    };

    let default_ctx = || make_ctx(1024, 16, None, false);

    {
        let df = new_dyn_filter(&on);
        let join = wire_join(
            make_plain(
                Arc::clone(&l_schema),
                lb.clone(),
                Partitioning::UnknownPartitioning(1),
                Boundedness::Bounded,
                false,
            ),
            make_plain(
                Arc::clone(&r_schema),
                rb.clone(),
                Partitioning::UnknownPartitioning(1),
                Boundedness::Bounded,
                false,
            ),
            &df,
            on.clone(),
            None,
            JoinType::Inner,
            None,
            NullEquality::NullEqualsNothing,
            PartitionMode::CollectLeft,
            false,
        )?;
        let _ = execute_all_partitions(&join, 1, default_ctx()).await?;
        assert_no_adaptive_metrics(&join.metrics().unwrap());
    }

    // Null-aware anti joins are ineligible even when non-null keys permit dynamic filtering.
    {
        let nn_left_schema =
            Arc::new(Schema::new(vec![Field::new("k", DataType::Int32, false)]));
        let nn_right_schema =
            Arc::new(Schema::new(vec![Field::new("k", DataType::Int32, false)]));
        let nn_on: JoinOn =
            vec![(Arc::new(Column::new("k", 0)), Arc::new(Column::new("k", 0)))];
        let left_p = vec_plan(Arc::clone(&nn_left_schema), &nn_on[0].0, 1, |_, sc| {
            vec![Ok(RecordBatch::try_new(
                Arc::clone(sc),
                vec![Arc::new(Int32Array::from(vec![1, 2]))],
            )
            .unwrap())]
        });
        let right_p = vec_plan(Arc::clone(&nn_right_schema), &nn_on[0].1, 1, |_, sc| {
            vec![Ok(RecordBatch::try_new(
                Arc::clone(sc),
                vec![Arc::new(Int32Array::from(vec![1]))],
            )
            .unwrap())]
        });
        let df = new_dyn_filter(&nn_on);
        let join = wire_join(
            left_p,
            right_p,
            &df,
            nn_on,
            None,
            JoinType::LeftAnti,
            None,
            NullEquality::NullEqualsNothing,
            PartitionMode::Partitioned,
            true,
        )?;
        let _ = execute_all_partitions(&join, 1, default_ctx()).await?;
        assert_no_adaptive_metrics(&join.metrics().unwrap());
    }

    // Joins that preserve output ordering remain on the stock path.
    {
        let join = plain_join(JoinType::Inner, Boundedness::Bounded, true)?;
        assert!(join.properties().output_ordering().is_some());
        let _ = execute_all_partitions(&join, 1, default_ctx()).await?;
        assert_no_adaptive_metrics(&join.metrics().unwrap());
    }

    // Fetch-limited joins remain on the stock path.
    {
        let join = plain_join(JoinType::Inner, Boundedness::Bounded, false)?;
        let join = join.builder().with_fetch(Some(1)).build()?;
        let _ = execute_all_partitions(&join, 1, default_ctx()).await?;
        assert_no_adaptive_metrics(&join.metrics().unwrap());
    }

    // An unbounded input is ineligible for adaptive sampling.
    {
        let join = plain_join(
            JoinType::Inner,
            Boundedness::Unbounded {
                requires_infinite_memory: false,
            },
            false,
        )?;
        let _ = execute_all_partitions(&join, 1, default_ctx()).await?;
        assert_no_adaptive_metrics(&join.metrics().unwrap());
    }

    // Nonzero hash-join buffering disables adaptive sampling.
    {
        let join = plain_join(JoinType::Inner, Boundedness::Bounded, false)?;
        let ctx = make_ctx_with(1024, 16, None, false, |opts| {
            opts.execution.hash_join_buffering_capacity = 4096;
        });
        let _ = execute_all_partitions(&join, 1, ctx).await?;
        assert_no_adaptive_metrics(&join.metrics().unwrap());
    }

    // Adaptive sampling is disabled when join reordering is off.
    {
        let join = plain_join(JoinType::Inner, Boundedness::Bounded, false)?;
        let ctx = make_ctx_with(1024, 16, None, false, |opts| {
            opts.optimizer.join_reordering = false;
        });
        let _ = execute_all_partitions(&join, 1, ctx).await?;
        assert_no_adaptive_metrics(&join.metrics().unwrap());
    }

    // LeftMark, Right, and Full joins are ineligible for adaptive sampling.
    for ineligible_type in [JoinType::LeftMark, JoinType::Right, JoinType::Full] {
        let join = plain_join(ineligible_type, Boundedness::Bounded, false)?;
        let _ = execute_all_partitions(&join, 1, default_ctx()).await?;
        assert_no_adaptive_metrics(&join.metrics().unwrap());
    }

    // A zero threshold disables adaptive sampling.
    {
        let join = plain_join(JoinType::Inner, Boundedness::Bounded, false)?;
        let _ = execute_all_partitions(&join, 1, make_ctx(0, 16, None, false)).await?;
        assert_no_adaptive_metrics(&join.metrics().unwrap());
    }

    Ok(())
}

/// An oversized crossing probe batch must fall back to the planned build
/// side instead of failing its reservation.
///
/// With a 128 KiB pool, a 16 KiB threshold, a 32 KiB left, and a 576 KiB first
/// probe batch, the coordinator evaluates the prospective join-wide probe
/// totals (this batch's incremental unique backing bytes, row charge, and
/// batch count) under its lock BEFORE any reservation attempt, so it publishes
/// `KeepLeft(RightCrossed)` first; a failing reservation can never preempt the
/// fallback decision. The crossing batch is then retained by spilling just
/// that batch (disk enabled) and replayed as probe input on demand, keeping
/// the join's reservations within the tight pool.
#[tokio::test]
async fn adaptive_probe_batch_larger_than_budget_falls_back() -> Result<()> {
    let (l_schema, r_schema, on) = schemas_and_on()?;

    let left_batches = vec![make_batch(&l_schema, &[Some(1)], &[Some(10)], 32 * 1024)];
    let right_batches = vec![make_batch(&r_schema, &[Some(1)], &[Some(20)], 576 * 1024)];

    let pool = Arc::new(PeakTrackingMemoryPool::new(128 * 1024));
    let (stock_out, adapt_out, adapt_join, adapt_df) = run_stock_vs_adaptive(
        || {
            build_direct_partitioned_join(
                make_single_partition_src(Arc::clone(&l_schema), left_batches.clone()),
                make_single_partition_src(Arc::clone(&r_schema), right_batches.clone()),
                on.clone(),
                None,
                JoinType::Inner,
                None,
                NullEquality::NullEqualsNothing,
            )
        },
        1,
        16,
        make_ctx(16 * 1024, 16, Some(Arc::clone(&pool)), false),
    )
    .await?;

    // Stock-equivalent rows.
    assert_eq!(
        batches_to_sort_string(&stock_out),
        batches_to_sort_string(&adapt_out),
        "crossing probe batch must fall back to the planned build side with stock output"
    );
    assert_eq!(stock_out.iter().map(|b| b.num_rows()).sum::<usize>(), 1);

    let metrics = adapt_join.metrics().unwrap();
    assert_eq!(
        metric_sum(&metrics, "adaptive_decision_reason_right_crossed"),
        1,
        "the oversized probe batch must publish RightCrossed before reserving"
    );
    assert_eq!(metric_sum(&metrics, "adaptive_build_swapped"), 0);
    assert_eq!(metric_sum(&metrics, "adaptive_right_sampled"), 1);
    // The crossing batch is excluded from sampled metrics (it forced the
    // fallback, it did not complete a sample) and retained via a spill file.
    assert_eq!(metric_sum(&metrics, "adaptive_sampled_right_bytes"), 0);
    assert!(
        metrics.spill_count().unwrap_or(0) >= 1,
        "the 576 KiB crossing batch cannot fit the 128 KiB pool, so it must spill"
    );

    assert!(
        pool.peak_reserved() <= 128 * 1024,
        "peak reservation {} must stay within the 128 KiB pool",
        pool.peak_reserved()
    );
    assert!(is_filter_complete(&adapt_df));
    // Deferred finalization: RightCrossed keeps the accumulator attached, so
    // the filter completes with the REAL build-side bounds once the planned
    // left build finishes — it is never discharged to `lit(true)` on this
    // path.
    assert!(
        !is_literal_true(&adapt_df.current()?),
        "RightCrossed must publish the real dynamic filter, got {:?}",
        adapt_df.current()?
    );
    drop(adapt_join);
    assert_pool_returns_to_zero(&pool).await;
    Ok(())
}

/// With the disk manager disabled, a crossing probe batch that cannot be
/// retained makes the join return a clean resource error naming the spill
/// attempt instead of parking the batch off the books (and instead of failing
/// the reservation before the fallback decision could be published).
#[tokio::test]
async fn adaptive_probe_batch_larger_than_budget_without_disk_fails_cleanly() -> Result<()>
{
    let (l_schema, r_schema, on) = schemas_and_on()?;

    let left_batches = vec![make_batch(&l_schema, &[Some(1)], &[Some(10)], 32 * 1024)];
    let right_batches = vec![make_batch(&r_schema, &[Some(1)], &[Some(20)], 576 * 1024)];

    let (join, df) = build_direct_partitioned_join(
        make_single_partition_src(Arc::clone(&l_schema), left_batches),
        make_single_partition_src(Arc::clone(&r_schema), right_batches),
        on,
        None,
        JoinType::Inner,
        None,
        NullEquality::NullEqualsNothing,
    )?;

    let pool = Arc::new(PeakTrackingMemoryPool::new(128 * 1024));
    let err = execute_all_partitions(
        &join,
        1,
        make_ctx(16 * 1024, 16, Some(Arc::clone(&pool)), true),
    )
    .await
    .expect_err("crossing probe batch without disk must fail cleanly");
    let err_str = err.to_string();
    assert!(
        err_str.contains("HashJoinExec adaptive sampling spill"),
        "error should name the trailing-batch spill attempt, got: {err_str}"
    );
    assert!(
        err_str.contains("DiskManager is disabled"),
        "expected clean disk-disabled resource error, got: {err_str}"
    );

    // The fallback decision was still published before the failed retention.
    assert_eq!(
        metric_sum(
            &join.metrics().unwrap(),
            "adaptive_decision_reason_right_crossed"
        ),
        1
    );
    drop(join);
    assert_pool_returns_to_zero(&pool).await;
    // The errored partition's slot cancel settles the generation with no
    // build data, so the still-live filter completes on its untouched
    // placeholder (`lit(true)` in these tests) instead of hanging: deferred
    // finalization never discharged it on this path.
    assert!(is_filter_complete(&df));
    assert!(is_literal_true(&df.current()?));
    Ok(())
}

/// 65 one-row left batches against a single 8,192-row right batch. The 65th
/// left batch trips only the internal batch-count guard (64 * P) while left
/// retained bytes are far below the threshold, so the join must keep the
/// (much smaller) planned build side immediately instead of sampling the right
/// side and swapping onto the 8,192-row build.
#[tokio::test]
async fn adaptive_tiny_batches_keep_the_smaller_build() -> Result<()> {
    let (l_schema, r_schema, on) = schemas_and_on()?;

    // 65 one-row left batches (bytes far below the 1 MiB threshold).
    let left_batches: Vec<RecordBatch> = (0..65)
        .map(|i| make_batch(&l_schema, &[Some(1)], &[Some(i)], 4))
        .collect();
    // One 8,192-row right batch whose effective bytes (~74 KiB raw + 8,192
    // rows * 16 B hash-entry estimate ~= 202 KiB) would fit the probe budget:
    // treating a count-guard crossing as evidence that the probe side is
    // smaller would swap onto this 8,192-row build side.
    let right_keys: Vec<Option<i32>> = (0..8192)
        .map(|i| {
            if i % 100 == 0 {
                Some(1)
            } else {
                Some(1000 + i)
            }
        })
        .collect();
    let right_vals: Vec<Option<i32>> = (0..8192).map(Some).collect();
    let right_batches = vec![make_batch(&r_schema, &right_keys, &right_vals, 1)];

    let pool = Arc::new(PeakTrackingMemoryPool::new(1024 * 1024));
    let (stock_out, adapt_out, adapt_join, adapt_df) = run_stock_vs_adaptive(
        || {
            build_direct_partitioned_join(
                make_single_partition_src(Arc::clone(&l_schema), left_batches.clone()),
                make_single_partition_src(Arc::clone(&r_schema), right_batches.clone()),
                on.clone(),
                None,
                JoinType::Inner,
                None,
                NullEquality::NullEqualsNothing,
            )
        },
        1,
        8192,
        make_ctx(1024 * 1024, 8192, Some(Arc::clone(&pool)), false),
    )
    .await?;

    assert_eq!(
        batches_to_sort_string(&stock_out),
        batches_to_sort_string(&adapt_out),
        "count-only guard must keep the planned build side with stock output"
    );
    let expected_rows: usize = 65 * 82;
    assert_eq!(
        stock_out.iter().map(|b| b.num_rows()).sum::<usize>(),
        expected_rows
    );

    let metrics = adapt_join.metrics().unwrap();
    assert_eq!(
        metric_sum(&metrics, "adaptive_decision_reason_left_guard_reached"),
        1,
        "count-only guard must decide KeepLeft(LeftGuardReached)"
    );
    assert_eq!(metric_sum(&metrics, "adaptive_build_swapped"), 0);
    assert_eq!(metric_sum(&metrics, "adaptive_right_sampled"), 0);
    assert_eq!(metric_sum(&metrics, "adaptive_sampled_right_bytes"), 0);

    // The dynamic filter was never released: it completes with real left
    // bounds instead of being discharged to `lit(true)`.
    assert!(is_filter_complete(&adapt_df));
    assert!(
        !is_literal_true(&adapt_df.current()?),
        "LeftGuardReached must keep the live dynamic filter"
    );

    // The planned 65-row build keeps the peak reservation tiny: swapping
    // onto the 8,192-row build instead would have reserved well over 128 KiB.
    assert!(
        pool.peak_reserved() < 128 * 1024,
        "peak reservation {} must stay tiny for the 65-row build",
        pool.peak_reserved()
    );
    drop(adapt_join);
    assert_pool_returns_to_zero(&pool).await;
    Ok(())
}

/// Row-count-only guard: 63 left batches of 17 rows cross only the internal
/// row guard (64 * P * batch_size = 1,024) while
/// retained bytes stay below the threshold. The join must keep the planned
/// build side without ever polling the right side during sampling: the right
/// leaf's first poll observes a completed, selective dynamic filter (bounds
/// are only reported after the build), proving no probe poll preceded the
/// build.
#[cfg(not(feature = "force_hash_collisions"))]
#[tokio::test]
async fn adaptive_row_count_guard_keeps_left_without_polling_right() -> Result<()> {
    let (l_schema, r_schema, on) = schemas_and_on()?;
    let dyn_filter = new_dyn_filter(&on);

    let left_batches: Vec<RecordBatch> = (0..63)
        .map(|_| {
            make_batch(
                &l_schema,
                &[Some(1); 17],
                &(0..17).map(Some).collect::<Vec<_>>(),
                4,
            )
        })
        .collect();

    let scan_polls = Arc::new(AtomicUsize::new(0));
    let filter_complete_at_first_poll = Arc::new(AtomicBool::new(false));
    let filter_selective_at_first_poll = Arc::new(AtomicBool::new(false));

    let left_plan = make_single_partition_src(Arc::clone(&l_schema), left_batches);
    let rs = Arc::clone(&r_schema);
    let scan_polls_cl = Arc::clone(&scan_polls);
    let df_check = Arc::clone(&dyn_filter);
    let complete_flag = Arc::clone(&filter_complete_at_first_poll);
    let selective_flag = Arc::clone(&filter_selective_at_first_poll);
    let right_leaf = Arc::new(CustomPlan::new(
        Arc::clone(&r_schema),
        Partitioning::Hash(vec![Arc::clone(&on[0].1)], 1),
        move |_, _| {
            let df_inner = Arc::clone(&df_check);
            let complete_inner = Arc::clone(&complete_flag);
            let selective_inner = Arc::clone(&selective_flag);
            let cb = Arc::new(move || {
                complete_inner.store(is_filter_complete(&df_inner), Ordering::SeqCst);
                let expr = df_inner.current().unwrap();
                selective_inner.store(!is_literal_true(&expr), Ordering::SeqCst);
            });
            Ok(Box::pin(
                VecStream::new(
                    Arc::clone(&rs),
                    vec![Ok(make_batch(&rs, &[Some(1)], &[Some(100)], 16))],
                )
                .with_poll_counter(Arc::clone(&scan_polls_cl))
                .with_on_first_poll(cb),
            ))
        },
    ));
    let join = wire_join(
        left_plan,
        right_leaf,
        &dyn_filter,
        on,
        None,
        JoinType::Inner,
        None,
        NullEquality::NullEqualsNothing,
        PartitionMode::Partitioned,
        false,
    )?;

    let out =
        execute_all_partitions(&join, 1, make_ctx(1024 * 1024, 16, None, false)).await?;
    // 1,071 build rows x 1 matching probe row.
    assert_eq!(out.iter().map(|b| b.num_rows()).sum::<usize>(), 1071);
    assert!(scan_polls.load(Ordering::SeqCst) > 0);
    assert!(
        filter_complete_at_first_poll.load(Ordering::SeqCst),
        "right leaf must not be polled before the (post-build) filter completes"
    );
    assert!(
        filter_selective_at_first_poll.load(Ordering::SeqCst),
        "dynamic filter must be selective (not literal true) at the first scan poll"
    );

    let metrics = join.metrics().unwrap();
    assert_eq!(
        metric_sum(&metrics, "adaptive_decision_reason_left_guard_reached"),
        1
    );
    assert_eq!(metric_sum(&metrics, "adaptive_build_swapped"), 0);
    assert_eq!(metric_sum(&metrics, "adaptive_right_sampled"), 0);
    assert!(is_filter_complete(&dyn_filter));
    assert!(!is_literal_true(&dyn_filter.current()?));
    Ok(())
}

/// Byte precedence: when the byte threshold and
/// the batch-count guard trip on the same left batch (the 65th batch, whose
/// padding also pushes retained bytes over the 1 MiB threshold), the byte
/// overflow wins: the join still unblocks the filter (deferred finalization:
/// the pre-`SwapRight` discharge happens later, on the final right EOF),
/// samples the probe side,
/// and swaps so the genuinely large build side does not stay as build.
#[tokio::test]
async fn adaptive_simultaneous_byte_and_count_overflow_still_swaps() -> Result<()> {
    let (l_schema, r_schema, on) = schemas_and_on()?;

    // 64 tiny batches (bytes stay below the 1 MiB threshold), then a 65th
    // batch that crosses BOTH the byte threshold and the 64-batch guard.
    let mut left_batches: Vec<RecordBatch> = (0..64)
        .map(|i| make_batch(&l_schema, &[Some(1)], &[Some(i)], 2))
        .collect();
    left_batches.push(make_batch(&l_schema, &[Some(1)], &[Some(999)], 1024 * 1024));
    let right_batches = vec![make_batch(&r_schema, &[Some(1)], &[Some(20)], 16)];

    let pool = Arc::new(PeakTrackingMemoryPool::new(8 * 1024 * 1024));
    let (stock_out, adapt_out, adapt_join, adapt_df) = run_stock_vs_adaptive(
        || {
            build_direct_partitioned_join(
                make_single_partition_src(Arc::clone(&l_schema), left_batches.clone()),
                make_single_partition_src(Arc::clone(&r_schema), right_batches.clone()),
                on.clone(),
                None,
                JoinType::Inner,
                None,
                NullEquality::NullEqualsNothing,
            )
        },
        1,
        16,
        make_ctx(1024 * 1024, 16, Some(Arc::clone(&pool)), false),
    )
    .await?;

    assert_eq!(
        batches_to_sort_string(&stock_out),
        batches_to_sort_string(&adapt_out),
        "simultaneous byte + count crossing must still swap with stock output"
    );
    let metrics = adapt_join.metrics().unwrap();
    assert_eq!(metric_sum(&metrics, "adaptive_build_swapped"), 1);
    assert_eq!(
        metric_sum(&metrics, "adaptive_decision_reason_swap_right"),
        1
    );
    assert_eq!(
        metric_sum(&metrics, "adaptive_decision_reason_left_guard_reached"),
        0,
        "byte overflow must take precedence over the count guard"
    );
    assert!(is_filter_complete(&adapt_df));
    assert!(is_literal_true(&adapt_df.current()?));
    drop(adapt_join);
    assert_pool_returns_to_zero(&pool).await;
    Ok(())
}

/// Bounded wait until the coordinator reaches a phase accepted by `accept`,
/// panicking with `label` otherwise.
#[cfg(not(feature = "force_hash_collisions"))]
async fn wait_for_coordinator_phase(
    coord: &Arc<AdaptiveBuildCoordinator>,
    label: &str,
    accept: impl Fn(Phase) -> bool,
) {
    for _ in 0..3000 {
        if accept(coord.phase()) {
            return;
        }
        tokio::time::sleep(Duration::from_millis(5)).await;
    }
    panic!(
        "{label} not reached within {TEST_TIMEOUT:?}, phase = {:?}",
        coord.phase()
    );
}

/// A duplicate `execute(0)` during `SampleRight` must not own partition 0's
/// accumulator slot: the original adaptive stream is the slot's sole owner,
/// so dropping the duplicate can never `cancel_pending()` the original's
/// slot behind its back.
///
/// The original partition 0's left build is held pending behind a gate; the
/// test executes and drops the duplicate during `SampleRight`, then lets
/// partition 1 report. The filter must NOT complete until the original
/// partition 0 reports its real build: a duplicate-canceled slot 0 would let
/// partition 1's report alone finalize the generation early with a
/// permissive branch for partition 0. The final predicate must carry real
/// membership branches for BOTH partitions, which an early canceled-slot
/// finalize could never produce (a late report cannot re-publish once
/// completion has left `Pending`).
#[cfg(not(feature = "force_hash_collisions"))]
#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn adaptive_duplicate_drop_does_not_settle_original_slot_before_real_build()
-> Result<()> {
    let p = 2;
    let (l_schema, r_schema, on) = schemas_and_on()?;

    // Partition 0's left build tail is gated closed until the test opens it;
    // its right side is gated closed so the coordinator deterministically
    // stays in `SampleRight` while the duplicate `execute(0)` is performed.
    let p0_left_gate = Arc::new(Semaphore::new(0));
    let p0_right_gate = Arc::new(Semaphore::new(0));

    let p0_left_gate_cl = Arc::clone(&p0_left_gate);
    let p0_right_gate_cl = Arc::clone(&p0_right_gate);
    let ls = Arc::clone(&l_schema);
    let left_plan = Arc::new(CustomPlan::new(
        Arc::clone(&l_schema),
        Partitioning::Hash(vec![Arc::clone(&on[0].0)], p),
        move |part, _| {
            let key = key_for_partition(part, p);
            if part == 0 {
                // Batch 0 crosses the left cap (SampleRight + unblock); the
                // gated tail keeps the ORIGINAL partition 0's left build
                // pending until the test opens the gate.
                let steps = vec![
                    Step::Batch(make_batch(&ls, &[Some(key)], &[Some(10)], 256 * 1024)),
                    Step::WaitPermits(Arc::clone(&p0_left_gate_cl)),
                    Step::Batch(make_batch(&ls, &[Some(key)], &[Some(11)], 16)),
                ];
                Ok(Box::pin(ScriptedStream::new(Arc::clone(&ls), steps)))
            } else {
                Ok(Box::pin(VecStream::new(
                    Arc::clone(&ls),
                    vec![Ok(make_batch(&ls, &[Some(key)], &[Some(20)], 16))],
                )))
            }
        },
    ));
    let rs = Arc::clone(&r_schema);
    let right_plan = Arc::new(CustomPlan::new(
        Arc::clone(&r_schema),
        Partitioning::Hash(vec![Arc::clone(&on[0].1)], p),
        move |part, _| {
            let key = key_for_partition(part, p);
            if part == 0 {
                // One sampled batch, then gated: partition 0's right EOF is
                // withheld (keeping the coordinator in `SampleRight`) until
                // after the duplicate claim.
                let steps = vec![
                    Step::Batch(make_batch(&rs, &[Some(key)], &[Some(100)], 16)),
                    Step::WaitPermits(Arc::clone(&p0_right_gate_cl)),
                ];
                Ok(Box::pin(ScriptedStream::new(Arc::clone(&rs), steps)))
            } else {
                Ok(Box::pin(VecStream::new(
                    Arc::clone(&rs),
                    vec![Ok(make_batch(&rs, &[Some(key)], &[Some(200)], 16))],
                )))
            }
        },
    ));

    let (join, df) = build_direct_partitioned_join(
        left_plan,
        right_plan,
        on,
        None,
        JoinType::Inner,
        None,
        NullEquality::NullEqualsNothing,
    )?;

    let pool = Arc::new(PeakTrackingMemoryPool::new(32 * 1024 * 1024));
    let ctx = make_ctx(128 * 1024, 16, Some(Arc::clone(&pool)), false);
    let s0 = join.execute(0, Arc::clone(&ctx))?;
    let s1 = join.execute(1, Arc::clone(&ctx))?;
    let t0 = SpawnedTask::spawn(common::collect(s0));
    let t1 = SpawnedTask::spawn(common::collect(s1));

    let coord = join
        .adaptive_coordinator_for_test()
        .expect("adaptive coordinator should exist");
    let acc = join
        .shared_build_accumulator_for_test()
        .expect("shared build accumulator should exist");
    {
        let mut phase_rx = coord.subscribe();
        tokio::time::timeout(
            GATE_TIMEOUT,
            phase_rx.wait_for(|ph| *ph == Phase::SampleRight),
        )
        .await
        .expect("coordinator did not reach SampleRight")
        .expect("phase watch should not be closed");
    }
    tokio::time::timeout(GATE_TIMEOUT, df.wait_unblocked())
        .await
        .expect("filter was not unblocked after entering SampleRight");

    // Duplicate execute of partition 0 during `SampleRight`, dropped without
    // ever polling it. If the duplicate owned the slot (the pre-fix
    // `Claim::Stock` behavior), this drop would cancel partition 0's slot
    // behind the original's back and settle it prematurely.
    drop(join.execute(0, Arc::clone(&ctx))?);
    assert_eq!(
        coord.phase(),
        Phase::Decided(Decision::KeepLeft(Reason::Duplicate))
    );

    // Let both originals progress past right sampling. The original p0
    // parks building its gated left tail; p1 builds its plain left side and
    // reports its slot.
    p0_right_gate.add_permits(1);

    // Wait (bounded) until one slot has settled. With the single-owner fix
    // this is exactly p1's report; if the duplicate's drop had canceled
    // partition 0's slot, partition 1's report would settle the SECOND slot
    // and finalize the filter early.
    let deadline = datafusion_common::instant::Instant::now() + Duration::from_secs(5);
    while completed_partitions_for_test(&acc) < 1 {
        assert!(
            datafusion_common::instant::Instant::now() < deadline,
            "no partition reported its build within the timeout"
        );
        tokio::task::yield_now().await;
    }
    // Allow any (buggy) early finalize to land, then require the filter to
    // still be incomplete: the original partition 0's build is gated, so
    // nothing else may settle its slot.
    tokio::time::sleep(Duration::from_millis(300)).await;
    assert!(
        !is_filter_complete(&df),
        "filter completed while the original partition 0's build was still gated; \
         the dropped duplicate must not own (or cancel) the original's slot"
    );

    // Open the original's gate: its build completes, it reports its real
    // build, and only then does the generation finalize.
    p0_left_gate.add_permits(1);
    let r0 = tokio::time::timeout(TEST_TIMEOUT, t0)
        .await
        .expect("original partition 0 hung after opening its left gate")
        .unwrap()?;
    let r1 = tokio::time::timeout(TEST_TIMEOUT, t1)
        .await
        .expect("partition 1 hung after the original reported")
        .unwrap()?;

    assert!(is_filter_complete(&df));
    // The finalized predicate carries a real membership branch for BOTH
    // partitions. A premature finalize from a duplicate-canceled slot 0
    // would have produced a single branch with a permissive `lit(true)`
    // else for partition 0, and the original's late report could never
    // re-publish.
    let expr = df.current()?;
    let case = expr
        .downcast_ref::<CaseExpr>()
        .expect("the real partitioned dynamic filter routes with a CASE");
    assert_eq!(
        case.when_then_expr().len(),
        2,
        "expected real membership branches for both partitions, got {expr:?}"
    );
    assert_eq!(r0.iter().map(|b| b.num_rows()).sum::<usize>(), 2);
    assert_eq!(r1.iter().map(|b| b.num_rows()).sum::<usize>(), 1);
    assert_eq!(
        metric_sum(
            &join.metrics().unwrap(),
            "adaptive_decision_reason_duplicate"
        ),
        1
    );
    assert_eq!(
        metric_sum(&join.metrics().unwrap(), "adaptive_build_swapped"),
        0
    );
    drop(join);
    assert_pool_returns_to_zero(&pool).await;
    Ok(())
}

/// A right-side error observed during `SampleRight` on a partition whose own
/// local left build proves the probe replay runs (nonempty build) must
/// surface to the caller WITHOUT parking at the generation-wide bounds
/// barrier behind unrelated still-pending sibling left builds: the erroring
/// partition reports its build non-blocking and proceeds straight to probe
/// replay, preserving prefix-before-error ordering.
///
/// Partition 0's build is nonempty and its right side errors mid-sample;
/// partition 1's left build is held behind a gate. Partition 0's error must
/// surface while that gate is still closed — parking behind partition 1's
/// pending slot (the pre-fix behavior) would hang the bounded collect
/// instead.
#[cfg(not(feature = "force_hash_collisions"))]
#[tokio::test]
async fn adaptive_right_error_surfaces_before_pending_sibling_left_build() -> Result<()> {
    let p = 2;
    let (l_schema, r_schema, on) = schemas_and_on()?;

    let p1_left_gate = Arc::new(Semaphore::new(0));
    let p1_left_gate_cl = Arc::clone(&p1_left_gate);
    let ls = Arc::clone(&l_schema);
    let left_plan = Arc::new(CustomPlan::new(
        Arc::clone(&l_schema),
        Partitioning::Hash(vec![Arc::clone(&on[0].0)], p),
        move |part, _| {
            let key = key_for_partition(part, p);
            if part == 0 {
                // Nonempty build whose first batch crosses the left cap.
                Ok(Box::pin(VecStream::new(
                    Arc::clone(&ls),
                    vec![Ok(make_batch(&ls, &[Some(key)], &[Some(10)], 256 * 1024))],
                )))
            } else {
                // A small sampled prefix, then a gated tail: partition 1's
                // build — and therefore its build report — stays pending
                // until the test opens the gate.
                let steps = vec![
                    Step::Batch(make_batch(&ls, &[Some(key)], &[Some(20)], 16)),
                    Step::WaitPermits(Arc::clone(&p1_left_gate_cl)),
                    Step::Batch(make_batch(&ls, &[Some(key)], &[Some(21)], 16)),
                ];
                Ok(Box::pin(ScriptedStream::new(Arc::clone(&ls), steps)))
            }
        },
    ));
    let rs = Arc::clone(&r_schema);
    let right_plan = Arc::new(CustomPlan::new(
        Arc::clone(&r_schema),
        Partitioning::Hash(vec![Arc::clone(&on[0].1)], p),
        move |part, _| {
            let key = key_for_partition(part, p);
            if part == 0 {
                // One matching batch is sampled (replayed before the error),
                // then the right side errors mid-sample.
                Ok(Box::pin(VecStream::new(
                    Arc::clone(&rs),
                    vec![
                        Ok(make_batch(&rs, &[Some(key)], &[Some(100)], 16)),
                        exec_err!("p0 right boom behind gated sibling build"),
                    ],
                )))
            } else {
                Ok(Box::pin(VecStream::new(
                    Arc::clone(&rs),
                    vec![Ok(make_batch(&rs, &[Some(key)], &[Some(200)], 16))],
                )))
            }
        },
    ));

    let (join, df) = build_direct_partitioned_join(
        left_plan,
        right_plan,
        on,
        None,
        JoinType::Inner,
        None,
        NullEquality::NullEqualsNothing,
    )?;

    let pool = Arc::new(PeakTrackingMemoryPool::new(16 * 1024 * 1024));
    let ctx = make_ctx(128 * 1024, 16, Some(Arc::clone(&pool)), false);
    let mut s0 = join.execute(0, Arc::clone(&ctx))?;
    let s1 = join.execute(1, Arc::clone(&ctx))?;
    let t1 = SpawnedTask::spawn(common::collect(s1));

    // Partition 0 crosses the left cap, samples right, and hits the right
    // error. Its own left build is nonempty, so the error must surface while
    // partition 1's left build is still gated. Keep `s0` alive through `t1`'s
    // completion so Drop cancellation cannot mask a missing real report.
    let err = tokio::time::timeout(TEST_TIMEOUT, async {
        while let Some(item) = s0.next().await {
            if let Err(err) = item {
                return err;
            }
        }
        panic!("expected the stashed right error to surface");
    })
    .await
    .expect("right error did not surface while the sibling build was gated");
    assert!(err.to_string().contains("p0 right boom"));

    // The error surfaced before partition 1's slot settled: the filter is
    // still incomplete while the sibling gate is closed (partition 0's
    // non-blocking report settled exactly 1 of 2 slots).
    assert!(!is_filter_complete(&df));

    // Open the sibling gate while `s0` is still alive: partition 1 finishes
    // its build, reports, and the generation finalizes the REAL dynamic
    // filter with both partitions' real branches (not a canceled branch for p0).
    p1_left_gate.add_permits(1);
    let r1 = tokio::time::timeout(TEST_TIMEOUT, t1)
        .await
        .expect("sibling partition hung after opening its left gate")
        .unwrap()?;
    assert_eq!(r1.iter().map(|b| b.num_rows()).sum::<usize>(), 2);
    assert!(is_filter_complete(&df));
    let final_filter_str = format!("{}", df.current()?);
    assert!(!is_literal_true(&df.current()?));
    assert!(
        final_filter_str.contains("WHEN 0") && final_filter_str.contains("WHEN 1"),
        "expected both real partition branches in final filter, got: {final_filter_str}"
    );
    drop(s0);
    assert_eq!(pool.reserved(), 0);
    assert_eq!(
        metric_sum(
            &join.metrics().unwrap(),
            "adaptive_decision_reason_right_error"
        ),
        1
    );
    Ok(())
}

/// A late right batch forced to interleave AFTER `KeepLeft(RightCrossed)` is
/// decided. p0's first right poll parks
/// in-flight behind a gate; only once that poll is provably in flight does
/// p1's right batch return and cross the probe budget, publishing the
/// `KeepLeft` fallback. When p0's in-flight batch then returns, it must be
/// retained by the same reserved-or-spilled trailing path (here: 800 KiB
/// against a 768 KiB pool, so it spills), never failing or parking off the
/// books, and it must replay as probe input in exact order.
#[cfg(not(feature = "force_hash_collisions"))]
#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn adaptive_late_right_after_keep_left_spills_oversized_batch() -> Result<()> {
    let p = 2;
    let cap = 200 * 1024;
    let pool_limit = 768 * 1024;
    let (l_schema, r_schema, on) = schemas_and_on()?;

    let p0_right_entered = TestGate::new();
    let p0_right_allow = TestGate::new();
    let p0_right_allow_guard = GateReleaseGuard(Arc::clone(&p0_right_allow));
    let p0_right_polls = Arc::new(AtomicUsize::new(0));
    // Fired (from a blocking watcher) once p0's right poll is provably
    // in flight, releasing p1's crossing batch strictly afterwards.
    let p1_right_go = Arc::new(Notify::new());

    let ls = Arc::clone(&l_schema);
    let left_plan = Arc::new(CustomPlan::new(
        Arc::clone(&l_schema),
        Partitioning::Hash(vec![Arc::clone(&on[0].0)], p),
        move |part, _| {
            let key = key_for_partition(part, p);
            // p0 stays under the cap; p1's 256 KiB batch crosses it and makes
            // p1 the left-crossing winner (which unblocks the filter without
            // discharging it).
            let pad = if part == 0 { 16 } else { 256 * 1024 };
            Ok(Box::pin(VecStream::new(
                Arc::clone(&ls),
                vec![Ok(make_batch(
                    &ls,
                    &[Some(key)],
                    &[Some((part as i32 + 1) * 100)],
                    pad,
                ))],
            )))
        },
    ));
    let p0_right_polls_cl = Arc::clone(&p0_right_polls);
    let p0_right_entered_cl = Arc::clone(&p0_right_entered);
    let p0_right_allow_cl = Arc::clone(&p0_right_allow);
    let p1_right_go_cl = Arc::clone(&p1_right_go);
    let rs = Arc::clone(&r_schema);
    let right_plan = Arc::new(CustomPlan::new(
        Arc::clone(&r_schema),
        Partitioning::Hash(vec![Arc::clone(&on[0].1)], p),
        move |part, _| {
            let key = key_for_partition(part, p);
            if part == 0 {
                // p0's right batch (800 KiB) is held in an in-flight poll
                // behind a gate; it is larger than the entire pool, so once it
                // returns after the decision it can only spill.
                Ok(Box::pin(BlockingGatedPollStream {
                    schema: Arc::clone(&rs),
                    items: VecDeque::from(vec![make_batch(
                        &rs,
                        &[Some(key)],
                        &[Some(300)],
                        800 * 1024,
                    )]),
                    polls: Arc::clone(&p0_right_polls_cl),
                    gate_on_poll: 0,
                    entered: Arc::clone(&p0_right_entered_cl),
                    allow: Arc::clone(&p0_right_allow_cl),
                }))
            } else {
                // p1's right batch (240 KiB + hash estimate) crosses the
                // 200 KiB probe budget; it is released strictly after p0's
                // right poll is in flight so p1 decides `KeepLeft(RightCrossed)`
                // while p0's batch is still in flight.
                Ok(Box::pin(ScriptedStream::new(
                    Arc::clone(&rs),
                    vec![
                        Step::Wait(Arc::clone(&p1_right_go_cl)),
                        Step::Batch(make_batch(
                            &rs,
                            &[Some(key)],
                            &[Some(300)],
                            240 * 1024,
                        )),
                    ],
                )))
            }
        },
    ));

    let (join, df) = build_direct_partitioned_join(
        left_plan,
        right_plan,
        on,
        None,
        JoinType::Inner,
        None,
        NullEquality::NullEqualsNothing,
    )?;

    let pool = Arc::new(PeakTrackingMemoryPool::new(pool_limit));
    let ctx = make_ctx(cap, 16, Some(Arc::clone(&pool)), false);
    let s0 = join.execute(0, Arc::clone(&ctx))?;
    let s1 = join.execute(1, Arc::clone(&ctx))?;

    let coord = join
        .adaptive_coordinator_for_test()
        .expect("adaptive coordinator should exist");

    let t0 = SpawnedTask::spawn(common::collect(s0));
    let t1 = SpawnedTask::spawn(common::collect(s1));

    // p1 crosses the left cap: deferred finalization publishes `SampleRight`
    // immediately (no `ReleasingFilter` pause, no discharge) and unblocks the
    // still-live filter. p0's stream then wakes on the phase change and
    // enters its gated in-flight right poll.
    {
        let mut phase_rx = coord.subscribe();
        tokio::time::timeout(
            GATE_TIMEOUT,
            phase_rx.wait_for(|ph| *ph == Phase::SampleRight),
        )
        .await
        .expect("coordinator did not reach SampleRight")
        .expect("phase watch should not be closed");
    }

    // Once p0's right poll is provably in flight, release p1's crossing batch
    // strictly afterwards: p1 publishes KeepLeft(RightCrossed) before any
    // reservation attempt and retains its crossing batch charged (240 KiB
    // fits the remaining pool).
    let p0_right_entered_w = Arc::clone(&p0_right_entered);
    let p1_right_go_w = Arc::clone(&p1_right_go);
    SpawnedTask::spawn_blocking(move || {
        assert!(
            p0_right_entered_w.wait_timeout(GATE_TIMEOUT),
            "p0 never entered in-flight right poll within timeout"
        );
        p1_right_go_w.notify_one();
    })
    .await
    .unwrap();
    assert!(p0_right_polls.load(Ordering::SeqCst) >= 1);

    wait_for_coordinator_phase(&coord, "RightCrossed decision", |ph| {
        ph == Phase::Decided(Decision::KeepLeft(Reason::RightCrossed))
    })
    .await;

    // Release p0's in-flight right poll AFTER the decision: the late right
    // batch (800 KiB vs the 768 KiB pool) must spill, never fail and never
    // park off the books.
    drop(p0_right_allow_guard);

    let (r0, r1) = tokio::time::timeout(TEST_TIMEOUT, async {
        let a = t0.await.unwrap();
        let b = t1.await.unwrap();
        (a, b)
    })
    .await
    .expect("late-right-after-KeepLeft test timed out");
    let r0 = r0?;
    let r1 = r1?;

    // Exact stock parity per partition: one build row joins one probe row.
    assert_eq!(collect_i32_column(&r0, "lv"), vec![100]);
    assert_eq!(collect_i32_column(&r1, "lv"), vec![200]);
    assert_eq!(collect_i32_column(&r0, "rv"), vec![300]);
    assert_eq!(collect_i32_column(&r1, "rv"), vec![300]);

    let metrics = join.metrics().unwrap();
    assert_eq!(
        metric_sum(&metrics, "adaptive_decision_reason_right_crossed"),
        1
    );
    assert_eq!(metric_sum(&metrics, "adaptive_build_swapped"), 0);
    // Both right batches (p1's crossing winner and p0's late sibling) are
    // excluded from the sampling metrics.
    assert_eq!(metric_sum(&metrics, "adaptive_sampled_right_bytes"), 0);
    assert!(
        metrics.spill_count().unwrap_or(0) >= 1,
        "p0's late right batch must spill against the tight pool"
    );
    assert!(pool.peak_reserved() <= pool_limit);
    // Deferred finalization: RightCrossed keeps the accumulator attached, so
    // the filter completes with the REAL build-side bounds once both planned
    // left builds finish — never discharged to `lit(true)` on this path.
    assert!(is_filter_complete(&df));
    assert!(
        !is_literal_true(&df.current()?),
        "RightCrossed must publish the real dynamic filter, got {:?}",
        df.current()?
    );
    drop(join);
    assert_pool_returns_to_zero(&pool).await;
    Ok(())
}

/// A late left batch forced to interleave after `KeepLeft(LeftGuardReached)`
/// is decided (p1's final batch trips the join-wide batch-count guard while
/// p0's second left poll is parked in-flight). The
/// late batch must be retained charged (it fits) and transferred into the
/// build prefix without double-charging, and the join must keep its live
/// dynamic filter (never released, never polling right during sampling).
#[cfg(not(feature = "force_hash_collisions"))]
#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn adaptive_late_left_after_guard_transfers_into_build_prefix() -> Result<()> {
    let p = 2;
    let (l_schema, r_schema, on) = schemas_and_on()?;

    let p0_left_polls = Arc::new(AtomicUsize::new(0));
    let p0_poll_entered = TestGate::new();
    let p0_allow_return = TestGate::new();
    let p0_allow_guard = GateReleaseGuard(Arc::clone(&p0_allow_return));

    let p0_left_polls_cl = Arc::clone(&p0_left_polls);
    let p0_poll_entered_cl = Arc::clone(&p0_poll_entered);
    let p0_allow_return_cl = Arc::clone(&p0_allow_return);
    let ls = Arc::clone(&l_schema);
    let left_plan = Arc::new(CustomPlan::new(
        Arc::clone(&l_schema),
        Partitioning::Hash(vec![Arc::clone(&on[0].0)], p),
        move |part, _| {
            let key = key_for_partition(part, p);
            if part == 0 {
                // Batch 0 sampled in-phase; batch 1 returned from an in-flight
                // poll after p1's 65th batch trips the count guard; batch 2
                // remains in the build tail.
                let items = VecDeque::from(vec![
                    make_batch(&ls, &[Some(key)], &[Some(100)], 16),
                    make_batch(&ls, &[Some(key)], &[Some(101)], 16),
                    make_batch(&ls, &[Some(key)], &[Some(102)], 16),
                ]);
                Ok(Box::pin(BlockingGatedPollStream {
                    schema: Arc::clone(&ls),
                    items,
                    polls: Arc::clone(&p0_left_polls_cl),
                    gate_on_poll: 1,
                    entered: Arc::clone(&p0_poll_entered_cl),
                    allow: Arc::clone(&p0_allow_return_cl),
                }))
            } else {
                // 128 one-row batches: with p0's already-sampled batch the
                // join-wide batch count reaches 129 > 64 * P = 128 while
                // retained bytes stay far below the threshold.
                let items: Vec<Result<RecordBatch>> = (0..128)
                    .map(|i| Ok(make_batch(&ls, &[Some(key)], &[Some(200 + i)], 16)))
                    .collect();
                Ok(Box::pin(VecStream::new(Arc::clone(&ls), items)))
            }
        },
    ));
    let right_plan = vec_plan(Arc::clone(&r_schema), &on[0].1, p, move |part, rs| {
        let key = key_for_partition(part, p);
        vec![Ok(make_batch(rs, &[Some(key)], &[Some(300)], 16))]
    });

    let (join, df) = build_direct_partitioned_join(
        left_plan,
        right_plan,
        on,
        None,
        JoinType::Inner,
        None,
        NullEquality::NullEqualsNothing,
    )?;

    let pool = Arc::new(PeakTrackingMemoryPool::new(1024 * 1024));
    let ctx = make_ctx(1024 * 1024, 16, Some(Arc::clone(&pool)), false);
    let s0 = join.execute(0, Arc::clone(&ctx))?;
    let s1 = join.execute(1, Arc::clone(&ctx))?;

    let coord = join
        .adaptive_coordinator_for_test()
        .expect("adaptive coordinator should exist");

    // Start p0: samples batch 0 and parks inside the gated in-flight left poll.
    let s0_poll = SpawnedTask::spawn_blocking(move || {
        let mut s0 = s0;
        let flag_waker = Arc::new(FlagWaker {
            woken: AtomicBool::new(false),
        });
        let waker = waker_ref(&flag_waker);
        let mut cx = Context::from_waker(&waker);
        let poll = s0.poll_next_unpin(&mut cx);
        (s0, poll, flag_waker)
    });
    SpawnedTask::spawn_blocking(move || {
        assert!(
            p0_poll_entered.wait_timeout(GATE_TIMEOUT),
            "p0 never entered in-flight left poll within timeout"
        );
    })
    .await
    .unwrap();

    // Drive p1 through its 128 batches: the last one trips the count-only
    // guard (join-wide batch count 129 > 64 * P) and decides
    // KeepLeft(LeftGuardReached) while p0's poll is still in-flight.
    let t1 = SpawnedTask::spawn(common::collect(s1));
    wait_for_coordinator_phase(&coord, "LeftGuardReached decision", |ph| {
        ph == Phase::Decided(Decision::KeepLeft(Reason::LeftGuardReached))
    })
    .await;
    assert!(!coord.is_filter_released());

    // Release p0's in-flight left batch: it is late (phase already decided)
    // and must be retained charged for exact-order replay into the build.
    drop(p0_allow_guard);
    let (s0, first_poll, _flag_waker) = tokio::time::timeout(TEST_TIMEOUT, s0_poll)
        .await
        .expect("p0 in-flight poll timed out")
        .unwrap();
    // The gated left poll fired (b0 plus the gated late batch); later polls
    // may already have drained the build tail within the same poll_next.
    // (The late batch's charge cannot be asserted via a pool delta here: the
    // same poll can complete p0's build and bounds report, letting sibling
    // p1 finish and free its reservations before this point.)
    assert!(p0_left_polls.load(Ordering::SeqCst) >= 2);
    assert!(
        pool.reserved() > 0,
        "late left batch must be retained, not dropped"
    );
    // The same poll may already drive the build, probe, and first output
    // batch (nothing parks it); keep that batch for the collected output.
    let first_batch = match first_poll {
        Poll::Ready(Some(Ok(batch))) => Some(batch),
        Poll::Ready(Some(Err(err))) => return Err(err),
        _ => None,
    };

    let t0 = SpawnedTask::spawn(common::collect(s0));
    let (r0, r1) = tokio::time::timeout(TEST_TIMEOUT, async {
        let a = t0.await.unwrap()?;
        let b = t1.await.unwrap()?;
        Ok::<_, DataFusionError>((a, b))
    })
    .await
    .expect("late-left-after-guard test timed out")?;
    let mut r0 = r0;
    if let Some(batch) = first_batch {
        r0.insert(0, batch);
    }

    // The late batch reached the build (all three p0 batches present) and
    // all 128 p1 batches built cleanly.
    let mut p0_vals = collect_i32_column(&r0, "lv");
    p0_vals.sort();
    assert_eq!(p0_vals, vec![100, 101, 102]);
    let mut p1_vals = collect_i32_column(&r1, "lv");
    p1_vals.sort();
    assert_eq!(p1_vals, (200..328).collect::<Vec<_>>());

    let metrics = join.metrics().unwrap();
    assert_eq!(
        metric_sum(&metrics, "adaptive_decision_reason_left_guard_reached"),
        1
    );
    assert_eq!(metric_sum(&metrics, "adaptive_build_swapped"), 0);
    assert_eq!(metric_sum(&metrics, "adaptive_right_sampled"), 0);
    // The guard decision kept the live dynamic filter: it completes with real
    // bounds instead of being discharged to lit(true).
    assert!(is_filter_complete(&df));
    assert!(!is_literal_true(&df.current()?));
    assert_eq!(pool.reserved(), 0);
    drop(join);
    assert_pool_returns_to_zero(&pool).await;
    Ok(())
}
/// Backing allocation whose destruction is observable: it proves the real
/// backing bytes of a spilled batch were freed, not merely the array wrapper
/// (a cloned Arrow `Buffer` could otherwise keep the same allocation alive
/// long after the original `StringArray` died).
struct TrackedAllocation {
    /// The tracked memory region; freed when this owner (and thus every
    /// `Buffer` sharing it) is dropped.
    bytes: Box<[u8]>,
    /// Set once the allocation owner is destroyed.
    dropped: Arc<AtomicBool>,
}

impl Drop for TrackedAllocation {
    fn drop(&mut self) {
        self.dropped.store(true, Ordering::SeqCst);
    }
}

/// Builds a one-row batch whose `pad` column's value buffer is the tracked
/// allocation, so observing the owner's destruction proves the backing bytes
/// themselves were released.
fn make_tracked_pad_batch(
    r_schema: &SchemaRef,
    dropped: &Arc<AtomicBool>,
) -> Result<RecordBatch> {
    let pad_len = 576 * 1024;
    let alloc = TrackedAllocation {
        bytes: vec![b'y'; pad_len].into_boxed_slice(),
        dropped: Arc::clone(dropped),
    };
    let ptr = NonNull::new(alloc.bytes.as_ptr() as *mut u8)
        .expect("tracked pad allocation is non-null");
    let len = alloc.bytes.len();
    // SAFETY: `ptr..ptr+len` addresses exactly the `Box<[u8]>` owned by
    // `alloc`, which every resulting `Buffer` clone keeps alive through its
    // `Arc<dyn Allocation>` owner, so the region stays valid for exactly as
    // long as any buffer referencing it.
    let values = unsafe {
        arrow::buffer::Buffer::from_custom_allocation(ptr, len, Arc::new(alloc))
    };
    let offsets = arrow::buffer::Buffer::from_vec(vec![0i32, pad_len as i32]);
    let data = arrow::array::ArrayDataBuilder::new(DataType::Utf8)
        .len(1)
        .add_buffer(offsets)
        .add_buffer(values)
        .build()?;
    let pad = Arc::new(StringArray::from(data));
    Ok(RecordBatch::try_new(
        Arc::clone(r_schema),
        vec![
            Arc::new(Int32Array::from(vec![Some(1)])),
            Arc::new(Int32Array::from(vec![Some(20)])),
            pad,
        ],
    )?)
}

/// One-shot stream that constructs its single batch lazily on the first
/// poll, so no strong reference to the batch (or any of its backing
/// buffers) exists before the join starts polling this child.
struct LazyFirstPollBatchStream {
    schema: SchemaRef,
    make_batch: Option<Box<dyn FnOnce() -> Result<RecordBatch> + Send>>,
}

impl RecordBatchStream for LazyFirstPollBatchStream {
    fn schema(&self) -> SchemaRef {
        Arc::clone(&self.schema)
    }
}

impl Stream for LazyFirstPollBatchStream {
    type Item = Result<RecordBatch>;

    fn poll_next(
        mut self: Pin<&mut Self>,
        _cx: &mut Context<'_>,
    ) -> Poll<Option<Self::Item>> {
        Poll::Ready(self.make_batch.take().map(|make| make()))
    }
}

/// When a crossing probe batch spills, the join must release the batch's
/// real backing bytes immediately (retaining only the spill-file handle), so
/// they are freed BEFORE the left build completes.
///
/// The probe batch is constructed lazily on the first child poll and its pad
/// column's value buffer is a custom Arrow allocation whose owner's drop is
/// observable: a pool-peak assertion or a weak array reference cannot
/// establish this (a cloned buffer could pin the same allocation after the
/// array wrapper died), while the drop sentinel proves the backing bytes are
/// freed while the build is still paused at the gated left tail.
#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn adaptive_crossing_probe_spill_releases_source_buffer_before_build_completes()
-> Result<()> {
    let (l_schema, r_schema, on) = schemas_and_on()?;

    // Left: a 32 KiB batch (crosses the 16 KiB threshold), then a gated tail
    // batch so the build pauses verifiably before completing.
    let big_left = make_batch(&l_schema, &[Some(1)], &[Some(10)], 32 * 1024);
    let small_left = make_batch(&l_schema, &[Some(1)], &[Some(11)], 16);
    let tail_reached = Arc::new(Notify::new());
    let tail_gate = Arc::new(Notify::new());
    let tail_reached_in_plan = Arc::clone(&tail_reached);
    let tail_gate_in_plan = Arc::clone(&tail_gate);
    let left_plan = Arc::new(CustomPlan::new(
        Arc::clone(&l_schema),
        Partitioning::Hash(vec![Arc::clone(&on[0].0)], 1),
        move |_, _| {
            Ok(Box::pin(ScriptedStream::new(
                Arc::clone(&l_schema),
                vec![
                    Step::Batch(big_left.clone()),
                    Step::NotifyThenWait {
                        signal: Arc::clone(&tail_reached_in_plan),
                        gate: Arc::clone(&tail_gate_in_plan),
                    },
                    Step::Batch(small_left.clone()),
                ],
            )))
        },
    ));

    // Right: one 576 KiB batch whose pad column's value buffer is the
    // tracked allocation; the batch is constructed on the first poll so the
    // stream owns the only strong reference to it (and its buffers).
    let allocation_dropped = Arc::new(AtomicBool::new(false));
    let right_plan = Arc::new(CustomPlan::new(
        Arc::clone(&r_schema),
        Partitioning::Hash(vec![Arc::clone(&on[0].1)], 1),
        {
            let dropped = Arc::clone(&allocation_dropped);
            let rs = Arc::clone(&r_schema);
            move |_, _| {
                let dropped = Arc::clone(&dropped);
                let rs = Arc::clone(&rs);
                Ok(Box::pin(LazyFirstPollBatchStream {
                    schema: Arc::clone(&rs),
                    make_batch: Some(Box::new(move || {
                        make_tracked_pad_batch(&rs, &dropped)
                    })),
                }))
            }
        },
    ));

    let (join, df) = build_direct_partitioned_join(
        left_plan,
        right_plan,
        on,
        None,
        JoinType::Inner,
        None,
        NullEquality::NullEqualsNothing,
    )?;

    let pool = Arc::new(PeakTrackingMemoryPool::new(128 * 1024));
    let ctx = make_ctx(16 * 1024, 16, Some(Arc::clone(&pool)), false);
    let s0 = join.execute(0, Arc::clone(&ctx))?;

    // Drive the join: left crossing (SampleRight published, filter unblocked
    // without discharge), the crossing probe batch (RightCrossed published,
    // then spilled and dropped), the KeepLeft build up to the gated left
    // tail.
    let t0 = SpawnedTask::spawn(common::collect(s0));
    tokio::time::timeout(TEST_TIMEOUT, tail_reached.notified())
        .await
        .expect("build never reached the gated left tail within timeout");

    // The crossing probe batch's real backing bytes are released before the
    // build completes: only the spill-file handle is retained. The tracked
    // allocation's owner is destroyed with the batch once the spill write
    // finishes, so the sentinel fires while the build is still paused.
    assert!(
        allocation_dropped.load(Ordering::SeqCst),
        "spilled crossing probe batch must release its real backing bytes while the build is paused"
    );
    assert!(
        join.metrics().unwrap().spill_count().unwrap_or(0) >= 1,
        "the crossing probe batch must have spilled"
    );
    assert!(
        pool.reserved() <= 128 * 1024,
        "peak reservation {} must stay within the pool while the build is paused",
        pool.reserved()
    );
    assert_eq!(
        metric_sum(
            &join.metrics().unwrap(),
            "adaptive_decision_reason_right_crossed"
        ),
        1
    );
    // Deferred finalization: the filter stays live (unblocked, never
    // discharged) while the planned build is paused at its gated tail — it
    // completes only once that build finishes.
    assert!(!is_filter_complete(&df));

    // Resume the build tail and verify the spilled probe batch decodes back
    // with stock-equivalent output (2 build rows x 1 probe row).
    tail_gate.notify_one();
    let out = tokio::time::timeout(TEST_TIMEOUT, t0)
        .await
        .expect("post-gate collection timed out")
        .unwrap()?;
    let mut lv_vals = collect_i32_column(&out, "lv");
    lv_vals.sort();
    assert_eq!(lv_vals, vec![10, 11]);
    assert_eq!(collect_i32_column(&out, "rv"), vec![20, 20]);
    // The completed build published the REAL filter bounds: RightCrossed
    // keeps the accumulator attached instead of discharging `lit(true)`.
    assert!(is_filter_complete(&df));
    assert!(!is_literal_true(&df.current()?));
    drop(join);
    assert_pool_returns_to_zero(&pool).await;
    Ok(())
}

/// Mixed retained-queue build handoff: `[Reserved, Spilled, Reserved/shared]`
/// plus a live tail. `into_prefix_and_tail` must split at the first spill,
/// transfer the charged counter and the reservation covering BOTH reserved
/// batches (the shared trailing slice adds zero incremental bytes), replay
/// the trailing run ahead of the live tail in exact arrival order, and
/// delete the spill file once the replay is fully drained.
#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn adaptive_mixed_retained_build_replay_fifo_without_double_charging() -> Result<()>
{
    let schema = left_schema_with_meta();
    // b0: charged in memory; b1: fresh backing buffers, spills; b2: zero-copy
    // slice of b0 (shares its charged backing buffers).
    let b0 = make_batch(
        &schema,
        &[Some(1), Some(2), Some(3), Some(4)],
        &[Some(10), Some(20), Some(30), Some(40)],
        64 * 1024,
    );
    let b1 = make_batch(
        &schema,
        &[Some(5), Some(6), Some(7), Some(8)],
        &[Some(50), Some(60), Some(70), Some(80)],
        64 * 1024,
    );
    let b2 = b0.slice(2, 2);
    // Fresh tail batch with distinct values.
    let b3 = make_batch(&schema, &[Some(9)], &[Some(90)], 16);

    let charge_b0 = RecordBatchMemoryCounter::new().count_batch(&b0);
    let charge_b1 = RecordBatchMemoryCounter::new().count_batch(&b1);
    assert!(charge_b0 >= 200 * 1024 && charge_b1 >= 200 * 1024);

    // Room for exactly b0: b1 spills, and b2 (sharing b0's charged buffers)
    // adds zero incremental bytes so it still fits.
    let pool = Arc::new(PeakTrackingMemoryPool::new(charge_b0 + charge_b1 / 8));
    let res = MemoryConsumer::new("HashJoinInput[0]")
        .register(&(Arc::clone(&pool) as Arc<dyn MemoryPool>));
    let mut buf = SideBuf::new(res, sidebuf_test_spiller(&schema));

    let b0_bytes = buf
        .retain_batch(b0.clone(), charge_b0, RetainMode::ReservedOrSpilled)
        .await?;
    assert_eq!(b0_bytes, charge_b0);
    let b1_bytes = buf
        .retain_batch(b1.clone(), charge_b1, RetainMode::ReservedOrSpilled)
        .await?;
    assert_eq!(b1_bytes, charge_b1);
    assert!(matches!(
        buf.retained.back(),
        Some(RetainedBatch::Spilled(_))
    ));
    let b2_bytes = buf.counter.peek_batch(&b2);
    let b2_bytes = buf
        .retain_batch(b2.clone(), b2_bytes, RetainMode::ReservedOrSpilled)
        .await?;
    assert_eq!(
        b2_bytes, 0,
        "trailing slice shares the charged prefix's backing buffers: zero incremental"
    );
    assert_eq!(
        pool.reserved(),
        charge_b0,
        "exactly one backing allocation charged for both reserved batches"
    );

    // Capture the spill file's path so its deletion can be observed.
    let spill_path = match buf.retained.get(1) {
        Some(RetainedBatch::Spilled(file)) => file
            .path()
            .expect("local spill file has a path")
            .to_path_buf(),
        Some(RetainedBatch::Reserved(_)) => {
            panic!("expected the second retained entry to be spilled, got reserved")
        }
        None => panic!("expected two retained entries, got none"),
    };
    assert!(spill_path.exists(), "spill file must exist while retained");

    // Split: the prefix takes the leading reserved run (only b0); the
    // trailing run `[Spilled(b1), Reserved(b2)]` replays ahead of the live
    // tail (gated, then b3).
    let tail_gate = Arc::new(Notify::new());
    let tail = Box::pin(ScriptedStream::new(
        Arc::clone(&schema),
        vec![Step::Wait(Arc::clone(&tail_gate)), Step::Batch(b3.clone())],
    ));
    let (prefix, tail_stream) = buf.into_prefix_and_tail(tail);
    assert_eq!(prefix.batches, vec![b0.clone()]);
    assert_eq!(prefix.reservation.size(), charge_b0);
    assert_eq!(prefix.counter.memory_usage(), charge_b0);

    // Exact FIFO replay order: decoded b1, then the shared b2, then the live
    // tail b3 after the gate opens.
    let mut tail_stream = tail_stream;
    let first = tail_stream.next().await.unwrap()?;
    assert_eq!(first, b1);
    let second = tail_stream.next().await.unwrap()?;
    assert_eq!(second, b2);
    tail_gate.notify_one();
    let third = tail_stream.next().await.unwrap()?;
    assert_eq!(third, b3);
    assert!(tail_stream.next().await.is_none());

    // The spill file is deleted once fully drained, and dropping the charged
    // prefix frees the whole reservation.
    assert!(
        !spill_path.exists(),
        "spill file must be deleted once the replay is fully drained"
    );
    drop(prefix);
    assert_eq!(pool.reserved(), 0);
    Ok(())
}

/// A trailing batch that does not fit its reservation may only spill
/// through the blocking pool of a Tokio runtime: replaying a local spill
/// file opens it through `tokio::fs::File::open`, which requires a runtime.
/// Outside any runtime (manually-driven streams) the retention must fail
/// cleanly instead of writing a file that could never be read back.
#[test]
fn sidebuf_spill_outside_tokio_runtime_fails_cleanly() {
    let schema = left_schema_with_meta();
    let batch = make_batch(&schema, &[Some(1)], &[Some(10)], 64 * 1024);
    let charge = RecordBatchMemoryCounter::new().count_batch(&batch);
    // The pool is far smaller than the batch, so its retention must spill.
    let pool = Arc::new(PeakTrackingMemoryPool::new(charge / 8));
    let res = MemoryConsumer::new("HashJoinInput[0]")
        .register(&(Arc::clone(&pool) as Arc<dyn MemoryPool>));
    let mut buf = SideBuf::new(res, sidebuf_test_spiller(&schema));

    let err = buf
        .begin_retain(
            batch,
            charge,
            RetainMode::ReservedOrSpilled,
            PendingAdmission::Uncounted,
        )
        .expect_err("a spill attempt outside a Tokio runtime must fail cleanly");
    assert!(
        err.to_string().contains("outside a Tokio runtime"),
        "expected a clean no-Tokio-runtime error, got: {err}"
    );
    assert!(
        buf.retained.is_empty(),
        "nothing may be retained when the spill attempt fails"
    );
    assert_eq!(pool.reserved(), 0);
}

/// A left spill can start probe sampling only after it finishes, and only if
/// no sibling has abandoned sampling in the meantime.
#[tokio::test]
async fn adaptive_left_spill_completion_respects_phase() -> Result<()> {
    for abandon in [false, true] {
        let (acc, coord, _) = make_coordinator_with_caps(2, 1024, 1024, 16, 16);
        let winner = coordinator_ticket(&coord, 0);
        let peer = coordinator_ticket(&coord, 1);
        let pool: Arc<dyn MemoryPool> = Arc::new(GreedyMemoryPool::new(1024));
        let schema = left_schema_with_meta();
        let mut buf = SideBuf::new(
            MemoryConsumer::new("left").register(&pool),
            sidebuf_test_spiller(&schema),
        );
        let batch = make_batch(&schema, &[Some(1)], &[Some(2)], 8 * 1024);
        let bytes = RecordBatchMemoryCounter::new().count_batch(&batch);
        winner.admit_batch(JoinSide::Left, &mut buf, batch)?;
        assert_eq!(coord.phase(), Phase::RetainingLeft);
        assert!(!acc.is_filter_unblocked_or_complete_for_test());
        if abandon {
            peer.abandon(Reason::Abandoned);
        }
        let sampled =
            futures::future::poll_fn(|cx| winner.poll_admission(&mut buf, cx)).await?;
        assert_eq!(sampled, Some(bytes));
        assert!(matches!(
            buf.retained.front(),
            Some(RetainedBatch::Spilled(_))
        ));
        if abandon {
            assert_eq!(
                coord.phase(),
                Phase::Decided(Decision::KeepLeft(Reason::Abandoned))
            );
            assert!(!acc.is_filter_unblocked_or_complete_for_test());
        } else {
            assert_eq!(coord.phase(), Phase::SampleRight);
            assert!(acc.is_filter_unblocked_or_complete_for_test());
        }
        assert!(!coord.is_filter_released());
        assert!(!acc.is_filter_complete_for_test());
    }
    Ok(())
}

/// Give a sibling with a ready probe input a turn exactly when the crossing
/// build batch asks the pool for memory, but before the pool grants it.
#[cfg(not(feature = "force_hash_collisions"))]
#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn adaptive_crossing_left_reserves_before_peer_samples_right() -> Result<()> {
    const LARGE: usize = 80 * 1024;
    const SMALL: usize = 64;
    let (ls, rs, on) = schemas_and_on()?;
    let input = |schema, key: &PhysicalExprRef, large_partition, base: i32| {
        vec_plan(schema, key, 2, move |p, schema| {
            let bytes = if p == large_partition { LARGE } else { SMALL };
            // Two i32 columns and two i32 string offsets; all remaining
            // bytes are live string data, not capacity lost on spill replay.
            let len = bytes - 4 * size_of::<i32>();
            let pad = StringArray::new(
                arrow::buffer::OffsetBuffer::new(vec![0, len as i32].into()),
                vec![b'x'; len].into(),
                None,
            );
            let batch = RecordBatch::try_new(
                Arc::clone(schema),
                vec![
                    Arc::new(Int32Array::from(vec![key_for_partition(p, 2)])),
                    Arc::new(Int32Array::from(vec![base + p as i32])),
                    Arc::new(pad),
                ],
            )
            .unwrap();
            assert_eq!(RecordBatchMemoryCounter::new().count_batch(&batch), bytes);
            vec![Ok(batch)]
        })
    };
    let left = input(ls, &on[0].0, 0, 10);
    let right = input(Arc::clone(&rs), &on[0].1, 1, 20);
    let df = new_dyn_filter(&on);
    // Do not coalesce the one-row probe batches into larger backing buffers.
    let right = FilterExecBuilder::new(Arc::clone(&df) as _, right)
        .with_batch_size(1)
        .build()?;
    let mut join = HashJoinExec::try_new(
        left,
        Arc::new(right),
        on,
        None,
        &JoinType::Inner,
        Some(vec![1, 4]),
        PartitionMode::Partitioned,
        NullEquality::NullEqualsNothing,
        false,
    )?;
    join.set_dynamic_filter_for_test(Arc::clone(&df));
    let pool = Arc::new(PeakTrackingMemoryPool::new(128 * 1024));
    let ctx = make_ctx(16 * 1024, 16, Some(Arc::clone(&pool)), false);
    let mut s0 = join.execute(0, Arc::clone(&ctx))?;
    let mut s1 = join.execute(1, ctx)?;
    let coord = join.adaptive_coordinator_for_test().unwrap();

    let entered = TestGate::new();
    let resume = GateReleaseGuard(TestGate::new());
    *pool.pause_next_grow.lock() = Some((Arc::clone(&entered), Arc::clone(&resume.0)));
    let p0 = SpawnedTask::spawn_blocking(move || {
        assert!(s0.next().now_or_never().is_none());
        s0
    });
    assert!(entered.wait_timeout(GATE_TIMEOUT));
    assert!(s1.next().now_or_never().is_none());
    assert_eq!(pool.reserved(), 0, "the peer must not reserve the probe");
    assert_eq!(coord.phase(), Phase::RetainingLeft);
    assert!(!is_filter_unblocked_or_complete(&df));

    drop(resume);
    let s0 = p0.await.unwrap();
    assert_eq!(coord.phase(), Phase::SampleRight);
    assert_eq!(pool.reserved(), LARGE + SMALL);
    assert!(is_filter_unblocked_or_complete(&df));
    assert!(s1.next().now_or_never().is_none());
    assert_eq!(
        coord.phase(),
        Phase::Decided(Decision::KeepLeft(Reason::RightCrossed))
    );
    assert!(!coord.is_filter_released());
    assert!(!is_filter_complete(&df));

    let (out0, out1) = tokio::time::timeout(
        TEST_TIMEOUT,
        futures::future::try_join(common::collect(s0), common::collect(s1)),
    )
    .await
    .expect("KeepLeft build and probe replay must finish")?;
    for (p, out) in [out0, out1].into_iter().enumerate() {
        assert_eq!(collect_i32_column(&out, "lv"), vec![10 + p as i32]);
        assert_eq!(collect_i32_column(&out, "rv"), vec![20 + p as i32]);
    }
    let metrics = join.metrics().unwrap();
    assert_eq!(metrics.spill_count(), Some(1));
    assert_eq!(
        metrics
            .sum(|m| m.partition() == Some(1)
                && matches!(m.value(), crate::metrics::MetricValue::SpillCount(_)))
            .unwrap()
            .as_usize(),
        1
    );
    assert!(is_filter_complete(&df));
    let keys = [
        Some(key_for_partition(0, 2)),
        Some(key_for_partition(1, 2)),
        Some(-1),
    ];
    let probe = make_batch(&rs, &keys, &keys, 0);
    let mask = df.evaluate(&probe)?.into_array(keys.len())?;
    assert_eq!(
        datafusion_common::cast::as_boolean_array(&mask)?
            .iter()
            .collect::<Vec<_>>(),
        vec![Some(true), Some(true), Some(false)]
    );
    drop(join);
    assert_pool_returns_to_zero(&pool).await;
    Ok(())
}

/// A failed spill of the left crossing batch must abandon sampling without
/// releasing the filter. The sibling can then publish its real build bounds
/// even while the caller holds the errored stream alive.
#[cfg(not(feature = "force_hash_collisions"))]
#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn adaptive_failing_left_crossing_winner_abandons_and_sibling_finalizes()
-> Result<()> {
    let p = 2;
    let (l_schema, r_schema, on) = schemas_and_on()?;
    let key0 = key_for_partition(0, p);
    let key1 = key_for_partition(1, p);

    // p0: a single 800 KiB left batch (crosses the 16 KiB threshold and
    // cannot fit the 512 KiB pool). p1: small left batches.
    let ls = Arc::clone(&l_schema);
    let left_plan = Arc::new(CustomPlan::new(
        Arc::clone(&l_schema),
        Partitioning::Hash(vec![Arc::clone(&on[0].0)], p),
        move |part, _| {
            let key = if part == 0 { key0 } else { key1 };
            let pad = if part == 0 { 800 * 1024 } else { 16 };
            Ok(Box::pin(VecStream::new(
                Arc::clone(&ls),
                vec![Ok(make_batch(
                    &ls,
                    &[Some(key)],
                    &[Some((part as i32 + 1) * 100)],
                    pad,
                ))],
            )))
        },
    ));
    let right_plan = vec_plan(Arc::clone(&r_schema), &on[0].1, p, move |part, rs| {
        let key = if part == 0 { key0 } else { key1 };
        vec![Ok(make_batch(rs, &[Some(key)], &[Some(300)], 16))]
    });

    let (join, df) = build_direct_partitioned_join(
        left_plan,
        right_plan,
        on,
        None,
        JoinType::Inner,
        None,
        NullEquality::NullEqualsNothing,
    )?;

    let pool = Arc::new(PeakTrackingMemoryPool::new(512 * 1024));
    let ctx = make_ctx(16 * 1024, 16, Some(Arc::clone(&pool)), true);
    let mut s0 = join.execute(0, Arc::clone(&ctx))?;
    let s1 = join.execute(1, Arc::clone(&ctx))?;

    let coord = join.adaptive_coordinator_for_test().unwrap();
    let err = tokio::time::timeout(TEST_TIMEOUT, s0.next())
        .await
        .expect("crossing spill must resolve")
        .unwrap()
        .unwrap_err();
    assert_eq!(
        coord.phase(),
        Phase::Decided(Decision::KeepLeft(Reason::Abandoned))
    );
    assert!(!coord.is_filter_released());
    assert!(!is_filter_unblocked_or_complete(&df));
    assert!(
        err.to_string().contains("DiskManager is disabled"),
        "expected clean disk-disabled resource error, got: {err}"
    );
    assert!(
        err.to_string()
            .contains("HashJoinExec adaptive sampling spill"),
        "error should name the trailing-batch spill attempt, got: {err}"
    );

    let r1 = tokio::time::timeout(TEST_TIMEOUT, common::collect(s1))
        .await
        .expect("sibling must build without waiting for the failed stream to drop")?;
    assert!(
        is_filter_complete(&df),
        "the sibling's build must settle the generation and complete the filter"
    );
    assert!(
        !is_literal_true(&df.current()?),
        "the completed filter must carry the sibling's real build bounds"
    );

    // The sibling keeps making progress: it builds the planned left side and
    // produces its matched rows.
    assert_eq!(collect_i32_column(&r1, "lv"), vec![200]);
    assert_eq!(collect_i32_column(&r1, "rv"), vec![300]);

    let metrics = join.metrics().unwrap();
    assert_eq!(
        metric_sum(&metrics, "adaptive_decision_reason_abandoned"),
        1,
        "the failed spill's terminal cleanup abandons the coordinator"
    );
    assert_eq!(metric_sum(&metrics, "adaptive_build_swapped"), 0);
    assert_eq!(metric_sum(&metrics, "adaptive_right_sampled"), 0);

    // Terminal cleanup does not depend on dropping the errored stream.
    drop(join);
    assert_pool_returns_to_zero(&pool).await;
    Ok(())
}

/// Dropping the left-crossing winner's stream while its single-batch spill
/// write is still queued behind a fully-occupied blocking pool must reclaim
/// the queued batch immediately: its real backing allocation is freed before
/// any blocking worker becomes available, the filter remains blocked, and
/// the sibling partition finishes under the terminal `KeepLeft(Abandoned)`
/// decision, completing the filter with its REAL build bounds. Afterwards
/// the aborted write leaves no spill file and no pool reservation behind.
///
/// The runtime exposes a single blocking worker, which a gate task occupies
/// before the winner is polled into its pending spill write, so the write
/// task deterministically sits in Tokio's blocking queue when the winner's
/// stream is dropped without polling it again. The winner's crossing left
/// batch uses the tracked allocation so the release of its real backing
/// bytes is observable, and the batch is constructed lazily so the dropped
/// stream owns the only strong reference to it.
#[test]
fn adaptive_dropping_pending_spill_winner_reclaims_queued_batch_immediately() {
    let runtime = tokio::runtime::Builder::new_multi_thread()
        .worker_threads(2)
        .max_blocking_threads(1)
        .enable_all()
        .build()
        .expect("failed to build the single-blocking-worker test runtime");
    runtime
        .block_on(async {
            let p = 2;
            let (l_schema, r_schema, on) = schemas_and_on()?;

            // p0: a single ~576 KiB tracked left batch (crosses the 16 KiB
            // threshold and cannot fit the 512 KiB pool, so its retention
            // goes through a pending single-batch spill write). p1: one
            // small left batch.
            let allocation_dropped = Arc::new(AtomicBool::new(false));
            let batch_constructed = Arc::new(AtomicBool::new(false));
            let ls = Arc::clone(&l_schema);
            let dropped_in_plan = Arc::clone(&allocation_dropped);
            let constructed_in_plan = Arc::clone(&batch_constructed);
            let left_plan = Arc::new(CustomPlan::new(
                Arc::clone(&l_schema),
                Partitioning::Hash(vec![Arc::clone(&on[0].0)], p),
                move |part, _| {
                    let ls = Arc::clone(&ls);
                    if part == 0 {
                        let dropped = Arc::clone(&dropped_in_plan);
                        let constructed = Arc::clone(&constructed_in_plan);
                        Ok(Box::pin(LazyFirstPollBatchStream {
                            schema: Arc::clone(&ls),
                            make_batch: Some(Box::new(move || {
                                constructed.store(true, Ordering::SeqCst);
                                make_tracked_pad_batch(&ls, &dropped)
                            })),
                        }))
                    } else {
                        Ok(Box::pin(VecStream::new(
                            Arc::clone(&ls),
                            vec![Ok(make_batch(&ls, &[Some(1)], &[Some(100)], 16))],
                        )))
                    }
                },
            ));
            // Both right partitions carry the same fixed key, so partition 1
            // matches its own left row without depending on hash routing.
            let right_plan = vec_plan(Arc::clone(&r_schema), &on[0].1, p, |_, rs| {
                vec![Ok(make_batch(rs, &[Some(1)], &[Some(300)], 16))]
            });

            let (join, df) = build_direct_partitioned_join(
                left_plan,
                right_plan,
                on,
                None,
                JoinType::Inner,
                None,
                NullEquality::NullEqualsNothing,
            )?;

            let pool = Arc::new(PeakTrackingMemoryPool::new(512 * 1024));
            // The disk manager is enabled: the spill write would create a
            // file if it ever ran.
            let ctx = make_ctx(16 * 1024, 16, Some(Arc::clone(&pool)), false);
            let mut s0 = join.execute(0, Arc::clone(&ctx))?;
            let mut s1 = join.execute(1, Arc::clone(&ctx))?;

            // Occupy the sole blocking worker before any spill write can be
            // spawned, so the winner's write task is deterministically queued
            // behind it.
            let gate_entered = Arc::new(Barrier::new(2));
            // Dropping the sender also releases the worker on assertion failure.
            let (gate_release, release) = std::sync::mpsc::channel::<()>();
            let gate_task = {
                let entered = Arc::clone(&gate_entered);
                SpawnedTask::spawn_blocking(move || {
                    entered.wait();
                    let _ = release.recv();
                })
            };
            gate_entered.wait();

            // Poll the winner once: its crossing left spill write is queued
            // behind the occupied worker, so the stream parks pending.
            let noop = futures::task::noop_waker();
            let mut cx = Context::from_waker(&noop);
            assert!(
                s0.poll_next_unpin(&mut cx).is_pending(),
                "the winner must park on its queued spill write"
            );
            assert!(
                batch_constructed.load(Ordering::SeqCst),
                "the winner's crossing left batch must have been admitted"
            );
            assert!(
                !allocation_dropped.load(Ordering::SeqCst),
                "the queued spill payload must still be alive before the stream is dropped"
            );
            // Park the peer on the phase watch; only abandoning the queued
            // winner can wake it since the blocking worker is still occupied.
            assert!(!is_filter_unblocked_or_complete(&df));
            let flag = Arc::new(FlagWaker { woken: AtomicBool::new(false) });
            let peer_waker = waker_ref(&flag);
            assert!(s1.poll_next_unpin(&mut Context::from_waker(&peer_waker)).is_pending());
            assert!(!flag.woken.load(Ordering::SeqCst));
            drop(s0);
            assert!(flag.woken.load(Ordering::SeqCst));

            // The queued batch's real backing bytes were reclaimed
            // immediately, even though the sole blocking worker is still
            // occupied and the aborted write task still sits in the blocking
            // queue.
            assert!(
                allocation_dropped.load(Ordering::SeqCst),
                "dropping the stream must reclaim the queued spill payload's \
                 backing bytes before the blocking worker becomes available"
            );
            // The dropped winner canceled only its slot. The sibling still
            // owns the build report that will complete the blocked filter.
            assert!(!is_filter_unblocked_or_complete(&df));

            // The sibling finishes under the terminal `KeepLeft(Abandoned)`
            // decision while the blocking worker is still occupied: it
            // builds its small planned left side, probes through the real
            // filter, and produces its matched row.
            let r1 = tokio::time::timeout(TEST_TIMEOUT, common::collect(s1))
                .await
                .expect("sibling must complete while the blocking worker is occupied")?;
            assert_eq!(collect_i32_column(&r1, "lv"), vec![100]);
            assert_eq!(collect_i32_column(&r1, "rv"), vec![300]);
            // The sibling's build settles the generation: the filter completes
            // with the REAL build bounds (never discharged to `lit(true)`).
            assert!(is_filter_complete(&df));
            assert!(!is_literal_true(&df.current()?));

            let metrics = join.metrics().unwrap();
            assert_eq!(
                metric_sum(&metrics, "adaptive_decision_reason_abandoned"),
                1,
                "the dropped winner's ticket must abandon the coordinator"
            );
            assert_eq!(metric_sum(&metrics, "adaptive_build_swapped"), 0);
            assert_eq!(metric_sum(&metrics, "adaptive_right_sampled"), 0);
            assert_eq!(
                metrics.spill_count().unwrap_or(0),
                0,
                "the aborted spill write must never create a spill file"
            );

            // Release the sole blocking worker: the aborted write task
            // leaves the queue (cancelled without running) and leaves no
            // file or reservation behind.
            drop(gate_release);
            gate_task
                .join()
                .await
                .expect("gate task must not panic");
            drop(join);
            assert_pool_returns_to_zero(&pool).await;
            Ok::<(), DataFusionError>(())
        })
        .unwrap();
}

/// Partial-startup teardown must not strand a strict `wait_complete()`
/// waiter on the dynamic filter: a two-partition join executes only
/// partition 0, which crosses its adaptive left byte threshold but cannot
/// unblock the filter yet: it parks in a pending single-batch
/// spill write queued behind an occupied blocking worker. Dropping that
/// stream and the `HashJoinExec` without ever starting partition 1 leaves
/// partition 1's accumulator slot `Pending`: nobody settles it, so the
/// generation can never finalize and no watch-channel closure releases the
/// waiter either (the strict subscriber's filter reference keeps the sender
/// alive). The accumulator's last-owner drop must complete the filter
/// (`mark_complete()`), promptly resolving the strict waiter holding the
/// `DynamicFilterPhysicalExpr` even though no build ever reported — the
/// completed filter keeps its untouched placeholder expression, and
/// completion also releases `wait_unblocked()` consumers.
/// The occupied blocking worker is released through a drop-safe
/// gate guard so a failed assertion can never hang the
/// single-blocking-worker test runtime.
#[test]
fn adaptive_partial_startup_teardown_completes_strict_filter_waiter() {
    let runtime = tokio::runtime::Builder::new_multi_thread()
        .worker_threads(2)
        .max_blocking_threads(1)
        .enable_all()
        .build()
        .expect("failed to build the single-blocking-worker test runtime");
    runtime
        .block_on(async {
            let p = 2;
            let (l_schema, r_schema, on) = schemas_and_on()?;

            // p0: a single ~576 KiB tracked left batch (crosses the 16 KiB
            // threshold and cannot fit the 512 KiB pool, so its retention
            // goes through a pending single-batch spill write). p1: one
            // small left batch — but partition 1 is NEVER executed below, so
            // its accumulator slot stays `Pending` for the entire test.
            let allocation_dropped = Arc::new(AtomicBool::new(false));
            let batch_constructed = Arc::new(AtomicBool::new(false));
            let ls = Arc::clone(&l_schema);
            let dropped_in_plan = Arc::clone(&allocation_dropped);
            let constructed_in_plan = Arc::clone(&batch_constructed);
            let left_plan = Arc::new(CustomPlan::new(
                Arc::clone(&l_schema),
                Partitioning::Hash(vec![Arc::clone(&on[0].0)], p),
                move |part, _| {
                    let ls = Arc::clone(&ls);
                    if part == 0 {
                        let dropped = Arc::clone(&dropped_in_plan);
                        let constructed = Arc::clone(&constructed_in_plan);
                        Ok(Box::pin(LazyFirstPollBatchStream {
                            schema: Arc::clone(&ls),
                            make_batch: Some(Box::new(move || {
                                constructed.store(true, Ordering::SeqCst);
                                make_tracked_pad_batch(&ls, &dropped)
                            })),
                        }))
                    } else {
                        Ok(Box::pin(VecStream::new(
                            Arc::clone(&ls),
                            vec![Ok(make_batch(&ls, &[Some(1)], &[Some(100)], 16))],
                        )))
                    }
                },
            ));
            // Both right partitions carry the same fixed key, so the (never
            // executed) sibling would have matched its own left row without
            // depending on hash routing.
            let right_plan = vec_plan(Arc::clone(&r_schema), &on[0].1, p, |_, rs| {
                vec![Ok(make_batch(rs, &[Some(1)], &[Some(300)], 16))]
            });

            let (join, df) = build_direct_partitioned_join(
                left_plan,
                right_plan,
                on,
                None,
                JoinType::Inner,
                None,
                NullEquality::NullEqualsNothing,
            )?;

            let pool = Arc::new(PeakTrackingMemoryPool::new(512 * 1024));
            // The disk manager is enabled: the spill write would create a
            // file if it ever ran.
            let ctx = make_ctx(16 * 1024, 16, Some(Arc::clone(&pool)), false);
            // Execute ONLY partition 0: partition 1's accumulator slot stays
            // `Pending`, and no sibling build can ever settle the generation.
            let mut s0 = join.execute(0, Arc::clone(&ctx))?;

            // Park a strict `wait_complete()` waiter holding its own filter
            // reference, like a probe-side consumer that gates on the final
            // value: it must stay pending while the generation is live and
            // resolve once the abandoned accumulator loses its last owner.
            let complete_flag = Arc::new(AtomicBool::new(false));
            let complete_flag_cl = Arc::clone(&complete_flag);
            let strict_waiter = SpawnedTask::spawn({
                let df = Arc::clone(&df);
                async move {
                    df.wait_complete().await;
                    complete_flag_cl.store(true, Ordering::SeqCst);
                }
            });
            // Give the strict waiter a chance to park before the teardown.
            tokio::task::yield_now().await;

            // Occupy the sole blocking worker before any spill write can be
            // spawned, so the winner's write task is deterministically queued
            // behind it.
            let gate_entered = Arc::new(Barrier::new(2));
            let gate_release = Arc::new(Barrier::new(2));
            let gate_released = Arc::new(AtomicBool::new(false));
            let gate_task = {
                let entered = Arc::clone(&gate_entered);
                let release = Arc::clone(&gate_release);
                SpawnedTask::spawn_blocking(move || {
                    entered.wait();
                    release.wait();
                })
            };
            gate_entered.wait();

            // Drop-safe gate release: even if an assertion below fails before
            // the explicit release, dropping this guard opens the gate exactly
            // once so the occupied blocking worker (and with it the test
            // runtime) can never hang on teardown. The gate task is already
            // parked at `release.wait()`, so the guard's own wait returns
            // promptly.
            struct ReleaseGateOnDrop {
                release: Arc<Barrier>,
                released: Arc<AtomicBool>,
            }
            impl Drop for ReleaseGateOnDrop {
                fn drop(&mut self) {
                    if !self.released.swap(true, Ordering::SeqCst) {
                        self.release.wait();
                    }
                }
            }
            let gate_guard = ReleaseGateOnDrop {
                release: Arc::clone(&gate_release),
                released: Arc::clone(&gate_released),
            };

            // Poll the winner once: its crossing left spill write is queued
            // behind the occupied worker, so the stream parks pending.
            let noop = futures::task::noop_waker();
            let mut cx = Context::from_waker(&noop);
            assert!(
                s0.poll_next_unpin(&mut cx).is_pending(),
                "the winner must park on its queued spill write"
            );
            assert!(
                batch_constructed.load(Ordering::SeqCst),
                "the winner's crossing left batch must have been admitted"
            );
            assert!(
                !allocation_dropped.load(Ordering::SeqCst),
                "the queued spill payload must still be alive before the stream is dropped"
            );
            // Neither unblock nor completion was published: the crossing
            // batch is not retained, and partition 1 never starts.
            assert!(!is_filter_unblocked_or_complete(&df));
            assert!(
                !is_filter_complete(&df),
                "the filter must stay live while the write is queued and partition 1 never starts"
            );
            assert!(!complete_flag.load(Ordering::SeqCst));

            // Partial-startup teardown: drop the winner mid-write, without
            // polling it again and without ever starting partition 1.
            drop(s0);
            assert!(
                allocation_dropped.load(Ordering::SeqCst),
                "dropping the stream must reclaim the queued spill payload's backing bytes"
            );
            // The filter is still live here: the dropped winner's slot
            // canceled at the stream drop, but the `HashJoinExec` still pins
            // the generation through its build-generation reference.
            assert!(!is_filter_complete(&df));
            let metrics = join.metrics().unwrap();
            assert_eq!(
                metric_sum(&metrics, "adaptive_decision_reason_abandoned"),
                1,
                "the dropped winner's ticket must abandon the coordinator"
            );
            assert_eq!(metric_sum(&metrics, "adaptive_build_swapped"), 0);
            assert_eq!(metric_sum(&metrics, "adaptive_right_sampled"), 0);
            assert_eq!(
                metrics.spill_count().unwrap_or(0),
                0,
                "the aborted spill write must never create a spill file"
            );

            // Drop the join too: the accumulator loses its LAST owner while
            // its generation is still incomplete (partition 1's slot is
            // `Pending`), so only its drop can complete the filter.
            drop(join);

            // The strict waiter resolves promptly after the teardown: the
            // abandoned accumulator's last-owner drop completed the filter,
            // whose expression keeps the untouched placeholder (no build ever
            // reported, so nothing was published).
            tokio::time::timeout(TEST_TIMEOUT, strict_waiter)
                .await
                .expect(
                    "strict wait_complete subscriber must resolve after \
                     partial-startup teardown",
                )
                .unwrap();
            assert!(complete_flag.load(Ordering::SeqCst));
            assert!(is_filter_complete(&df));
            assert!(is_literal_true(&df.current()?));

            // Release the sole blocking worker (the drop-safe guard already
            // covers the failure path): the aborted write task leaves the
            // queue (cancelled without running) and leaves no file or
            // reservation behind.
            if !gate_released.swap(true, Ordering::SeqCst) {
                gate_release.wait();
            }
            gate_task
                .join()
                .await
                .expect("gate task must not panic");
            drop(gate_guard);
            assert_pool_returns_to_zero(&pool).await;
            Ok::<(), DataFusionError>(())
        })
        .unwrap();
}

/// An in-phase under-budget right sample that does not fit the pool fails
/// with the original pool error instead of spilling, even with the disk
/// manager enabled: ordinary sampled-prefix admission is strictly reserved so
/// repeated zero-copy slices of one allocation can never inflate decision
/// bytes (a spilled batch never commits its buffer addresses), while only
/// crossing or late batches may spill.
#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn adaptive_in_phase_right_sample_never_spills_it_fails_with_pool_error()
-> Result<()> {
    let (l_schema, r_schema, on) = schemas_and_on()?;

    // Left: one ~512 KiB batch crossing the 256 KiB threshold (the winner
    // reserves ~512 KiB of the 640 KiB pool and unblocks the filter). The
    // right child passes through a `FilterExec`, whose output batches carry
    // ~64 KiB of default-capacity buffer overhead beyond the raw pads, so
    // the pads are chosen large enough for that overhead to be immaterial.
    let left_batches = vec![make_batch(&l_schema, &[Some(1)], &[Some(10)], 512 * 1024)];
    // Right: one ~160 KiB batch (96 KiB pad plus `FilterExec` buffer
    // overhead), comfortably under the 256 KiB probe budget, but larger than
    // the ~128 KiB left in the pool.
    let right_batches = vec![make_batch(&r_schema, &[Some(1)], &[Some(20)], 96 * 1024)];

    let (join, df) = build_direct_partitioned_join(
        make_single_partition_src(Arc::clone(&l_schema), left_batches),
        make_single_partition_src(Arc::clone(&r_schema), right_batches),
        on,
        None,
        JoinType::Inner,
        None,
        NullEquality::NullEqualsNothing,
    )?;

    let pool = Arc::new(PeakTrackingMemoryPool::new(640 * 1024));
    let err = execute_all_partitions(
        &join,
        1,
        make_ctx(256 * 1024, 16, Some(Arc::clone(&pool)), false),
    )
    .await
    .expect_err("the in-phase right sample must fail its reservation cleanly");

    // The original pool error surfaces (naming the input reservation), not a
    // spill attempt: in-phase sampled-prefix batches are never spilled.
    let err_str = err.to_string();
    assert!(
        err_str.contains("HashJoinInput"),
        "expected the original pool error, got: {err_str}"
    );
    assert!(
        !err_str.contains("adaptive sampling spill"),
        "an in-phase right sample must never spill, got: {err_str}"
    );

    // The left winner unblocked the filter (deferred finalization: no
    // discharge) before the failing right sample; the errored partition's
    // slot cancel settles the generation with no build data, so the filter
    // completes on its untouched placeholder (`lit(true)` in these tests)
    // instead of hanging.
    assert!(is_filter_complete(&df));
    assert!(is_literal_true(&df.current()?));
    let metrics = join.metrics().unwrap();
    assert_eq!(metric_sum(&metrics, "adaptive_right_sampled"), 1);
    assert_eq!(
        metrics.spill_count().unwrap_or(0),
        0,
        "no batch may spill: the left winner fits, the right sample must not spill"
    );
    drop(join);
    assert_pool_returns_to_zero(&pool).await;
    Ok(())
}

/// Test-only `PhysicalExpr` wrapper that records `pool.reserved()` every time
/// `evaluate` is invoked, delegating schema/children/evaluation to `inner` so
/// `collect_columns` still sees all referenced columns.
struct PoolObservingExpr {
    inner: PhysicalExprRef,
    pool: Arc<PeakTrackingMemoryPool>,
    observed_reserved: Arc<std::sync::Mutex<Vec<usize>>>,
}

impl PoolObservingExpr {
    fn new(
        inner: PhysicalExprRef,
        pool: Arc<PeakTrackingMemoryPool>,
    ) -> (Arc<Self>, Arc<std::sync::Mutex<Vec<usize>>>) {
        let observed_reserved = Arc::new(std::sync::Mutex::new(Vec::new()));
        let expr = Arc::new(Self {
            inner,
            pool,
            observed_reserved: Arc::clone(&observed_reserved),
        });
        (expr, observed_reserved)
    }
}

impl fmt::Debug for PoolObservingExpr {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "PoolObservingExpr({})", self.inner)
    }
}

impl fmt::Display for PoolObservingExpr {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "{}", self.inner)
    }
}

impl PartialEq for PoolObservingExpr {
    fn eq(&self, other: &Self) -> bool {
        self.inner.as_ref() == other.inner.as_ref()
            && Arc::ptr_eq(&self.observed_reserved, &other.observed_reserved)
    }
}

impl Eq for PoolObservingExpr {}

impl std::hash::Hash for PoolObservingExpr {
    fn hash<H: std::hash::Hasher>(&self, state: &mut H) {
        use datafusion_physical_expr_common::physical_expr::DynHash;
        self.inner.dyn_hash(state);
        Arc::as_ptr(&self.observed_reserved).hash(state);
    }
}

impl PhysicalExpr for PoolObservingExpr {
    fn data_type(&self, input_schema: &Schema) -> Result<DataType> {
        self.inner.data_type(input_schema)
    }

    fn nullable(&self, input_schema: &Schema) -> Result<bool> {
        self.inner.nullable(input_schema)
    }

    fn evaluate(&self, batch: &RecordBatch) -> Result<datafusion_expr::ColumnarValue> {
        self.observed_reserved
            .lock()
            .unwrap()
            .push(self.pool.reserved());
        self.inner.evaluate(batch)
    }

    fn children(&self) -> Vec<&Arc<dyn PhysicalExpr>> {
        vec![&self.inner]
    }

    fn with_new_children(
        self: Arc<Self>,
        children: Vec<Arc<dyn PhysicalExpr>>,
    ) -> Result<Arc<dyn PhysicalExpr>> {
        Ok(Arc::new(Self {
            inner: Arc::clone(&children[0]),
            pool: Arc::clone(&self.pool),
            observed_reserved: Arc::clone(&self.observed_reserved),
        }))
    }

    fn fmt_sql(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        self.inner.fmt_sql(f)
    }
}

/// Multi-batch adaptive `BuildPrefix` must seed `batches_mem_bytes` with
/// `prefix.reservation.size()` so `concat_batches_tracked` releases the
/// prefix reservation after dropping the input batches instead of permanently
/// double-counting it before `ArrayMap` reserves its own memory.
#[tokio::test]
async fn adaptive_build_prefix_concat_releases_prefix_reservation_for_array_map()
-> Result<()> {
    use crate::joins::ArrayMap;
    use arrow::array::Int64Array;

    let rows_per_batch = 131_072_i64;
    let total_rows = (rows_per_batch * 2) as usize;
    let schema = Arc::new(Schema::new(vec![
        Field::new("k", DataType::Int64, false),
        Field::new("v", DataType::Int64, false),
    ]));
    let make_dense_batch = |start: i64| {
        RecordBatch::try_new(
            Arc::clone(&schema),
            vec![
                Arc::new(Int64Array::from_iter_values(
                    start..(start + rows_per_batch),
                )),
                Arc::new(Int64Array::from_iter_values(
                    start..(start + rows_per_batch),
                )),
            ],
        )
        .unwrap()
    };
    let b1 = make_dense_batch(0);
    let b2 = make_dense_batch(rows_per_batch);
    let mut prefix_counter = RecordBatchMemoryCounter::new();
    let prefix_bytes = prefix_counter.count_batch(&b1) + prefix_counter.count_batch(&b2);
    let concat_batch = arrow::compute::concat_batches(&schema, [&b1, &b2])?;
    let concat_bytes = RecordBatchMemoryCounter::new().count_batch(&concat_batch);
    assert_eq!(prefix_bytes, concat_bytes);
    let map_est = ArrayMap::estimate_memory_size(0, (total_rows - 1) as u64, total_rows);

    // Pool sits strictly between max(prefix + concat, concat + map_est) and
    // prefix + concat + map_est: failing to release the pre-sampled prefix
    // reservation after `concat_batches` would demand prefix + concat + map_est
    // and fail with ResourcesExhausted.
    let true_peak = (prefix_bytes + concat_bytes).max(concat_bytes + map_est);
    let double_counted_peak = prefix_bytes + concat_bytes + map_est;
    let limit = true_peak + (double_counted_peak - true_peak) / 2;
    assert!(limit > true_peak && limit < double_counted_peak);
    // `concat_bytes + map_est <= prefix_bytes + concat_bytes`, so the overlap
    // during `concat_batches_tracked` defines the exact `build_mem_used` peak.
    assert!(concat_bytes + map_est <= prefix_bytes + concat_bytes);

    let on: JoinOn = vec![(
        Arc::new(Column::new_with_schema("k", &schema)?),
        Arc::new(Column::new_with_schema("k", &schema)?),
    )];
    let (join, _df) = build_direct_partitioned_join(
        make_single_partition_src(Arc::clone(&schema), vec![b1.clone(), b2]),
        make_single_partition_src(Arc::clone(&schema), vec![b1.slice(0, 16)]),
        on,
        None,
        JoinType::Inner,
        None,
        NullEquality::NullEqualsNothing,
    )?;

    let pool = Arc::new(PeakTrackingMemoryPool::new(limit));
    let ctx = make_ctx(prefix_bytes * 2, 8192, Some(Arc::clone(&pool)), true);
    let out = execute_all_partitions(&join, 1, ctx).await?;
    let rows: usize = out.iter().map(RecordBatch::num_rows).sum();
    assert_eq!(rows, 16);

    let metrics = join.metrics().unwrap();
    assert_eq!(metric_sum(&metrics, "array_map_created_count"), 1);
    assert_eq!(metric_sum(&metrics, "adaptive_build_swapped"), 0);
    assert_eq!(
        metric_sum(&metrics, "adaptive_decision_reason_left_small"),
        1,
        "must prove the adaptive KeepLeft BuildPrefix path ran"
    );
    assert_eq!(
        metric_sum(&metrics, "adaptive_sampled_left_bytes"),
        prefix_bytes
    );
    assert_eq!(
        metric_sum(&metrics, "build_mem_used"),
        prefix_bytes + concat_bytes,
        "exact peak rules out both prefix double-counting and over-reporting"
    );
    assert_eq!(pool.peak_reserved(), true_peak);

    drop(join);
    assert_pool_returns_to_zero(&pool).await;
    Ok(())
}

/// Adaptive build paths (`KeepLeft`, `SwapRight`, and computed join keys)
/// share `collect_left_input`'s transient `concat_batches` and computed-key
/// memory reservations without bypassing the memory pool or leaking on drop.
#[tokio::test]
async fn adaptive_build_prefix_reserves_transient_concat_and_computed_keys() -> Result<()>
{
    use crate::joins::join_hash_map::JoinHashMapU32;
    use datafusion_common::utils::memory::estimate_memory_size;

    let (l_schema, r_schema, on) = schemas_and_on()?;

    // Sparse keys force HashMap (not ArrayMap) across two independent ~128 KiB
    // batches (~256 KiB total).
    let l1 = make_batch(
        &l_schema,
        &[Some(1), Some(1_000_000)],
        &[Some(10), Some(11)],
        64 * 1024,
    );
    let l2 = make_batch(
        &l_schema,
        &[Some(2), Some(2_000_000)],
        &[Some(20), Some(21)],
        64 * 1024,
    );
    let mut left_counter = RecordBatchMemoryCounter::new();
    let left_two_bytes = left_counter.count_batch(&l1) + left_counter.count_batch(&l2);
    let left_rows = l1.num_rows() + l2.num_rows();
    let left_hash_map_est =
        estimate_memory_size::<(u32, u64)>(left_rows, size_of::<JoinHashMapU32>())?
            .saturating_add(left_rows * size_of::<u32>());
    let r_small = make_batch(&r_schema, &[Some(1), Some(2)], &[Some(100), Some(200)], 16);

    // 1. KeepLeft: tight pool fits 1x BuildPrefix + hash map, not 2x transient concat copy.
    {
        let (join, _df) = build_direct_partitioned_join(
            make_single_partition_src(
                Arc::clone(&l_schema),
                vec![l1.clone(), l2.clone()],
            ),
            make_single_partition_src(Arc::clone(&r_schema), vec![r_small.clone()]),
            on.clone(),
            None,
            JoinType::Inner,
            None,
            NullEquality::NullEqualsNothing,
        )?;
        let pool = Arc::new(PeakTrackingMemoryPool::new(left_two_bytes + 48 * 1024));
        let err = execute_all_partitions(
            &join,
            1,
            make_ctx(left_two_bytes * 2, 16, Some(Arc::clone(&pool)), true),
        )
        .await
        .expect_err("KeepLeft multi-batch concat must fail under a 1x pool");
        assert!(
            err.to_string().contains("Resources exhausted"),
            "unexpected error: {err}"
        );
        // Prove the failure happened AFTER committing adaptive KeepLeft
        // (during concat_batches), not on the stock path or during sampling.
        let metrics = join.metrics().unwrap();
        assert_eq!(
            metric_sum(&metrics, "adaptive_decision_reason_left_small"),
            1
        );
        assert_eq!(
            metric_sum(&metrics, "adaptive_sampled_left_bytes"),
            left_two_bytes
        );
        assert_eq!(metric_sum(&metrics, "adaptive_build_swapped"), 0);
        drop(join);
        assert_pool_returns_to_zero(&pool).await;
    }

    // 2. KeepLeft: 2x pool succeeds without double-counting the prefix.
    {
        let (join, _df) = build_direct_partitioned_join(
            make_single_partition_src(
                Arc::clone(&l_schema),
                vec![l1.clone(), l2.clone()],
            ),
            make_single_partition_src(Arc::clone(&r_schema), vec![r_small.clone()]),
            on.clone(),
            None,
            JoinType::Inner,
            None,
            NullEquality::NullEqualsNothing,
        )?;
        let pool = Arc::new(PeakTrackingMemoryPool::new(left_two_bytes * 2 + 128 * 1024));
        let out = execute_all_partitions(
            &join,
            1,
            make_ctx(left_two_bytes * 2, 16, Some(Arc::clone(&pool)), true),
        )
        .await?;
        assert_eq!(out.iter().map(RecordBatch::num_rows).sum::<usize>(), 2);
        let metrics = join.metrics().unwrap();
        assert_eq!(metric_sum(&metrics, "adaptive_build_swapped"), 0);
        assert_eq!(
            metric_sum(&metrics, "adaptive_decision_reason_left_small"),
            1
        );
        assert_eq!(
            metric_sum(&metrics, "adaptive_sampled_left_bytes"),
            left_two_bytes
        );
        assert_eq!(metric_sum(&metrics, "array_map_created_count"), 0);
        // Peak build memory must equal hash_map + sampled BuildPrefix +
        // concatenated output batch being live simultaneously.
        let mut concat_counter = RecordBatchMemoryCounter::new();
        let concat_left = arrow::compute::concat_batches(&l_schema, [&l2, &l1])?;
        let concat_left_bytes = concat_counter.count_batch(&concat_left);
        assert_eq!(
            metric_sum(&metrics, "build_mem_used"),
            left_hash_map_est + left_two_bytes + concat_left_bytes,
            "expected exact build_mem_used == map ({left_hash_map_est}) + prefix ({left_two_bytes}) + concat ({concat_left_bytes})"
        );
        drop(join);
        assert_pool_returns_to_zero(&pool).await;
    }

    // 3. SwapRight: large left crosses threshold, small multi-batch right swaps
    // into build via BuildPrefix and must reserve its transient concat copy.
    // Give `swap_threshold` ample headroom for FilterExec's per-batch coalescer
    // buffer overhead (~64 KiB per emitted batch) while staying well below `l_big`.
    let l_big = make_batch(
        &l_schema,
        &[Some(1), Some(2)],
        &[Some(10), Some(20)],
        512 * 1024,
    );
    let r1 = make_batch(
        &r_schema,
        &[Some(1), Some(1_000_000)],
        &[Some(100), Some(101)],
        64 * 1024,
    );
    let r2 = make_batch(
        &r_schema,
        &[Some(2), Some(2_000_000)],
        &[Some(200), Some(201)],
        64 * 1024,
    );
    let left_big_bytes = RecordBatchMemoryCounter::new().count_batch(&l_big);
    let mut right_counter = RecordBatchMemoryCounter::new();
    let right_two_bytes = right_counter.count_batch(&r1) + right_counter.count_batch(&r2);
    let mut concat_right_counter = RecordBatchMemoryCounter::new();
    let concat_right = arrow::compute::concat_batches(&r_schema, [&r2, &r1])?;
    let concat_right_bytes = concat_right_counter.count_batch(&concat_right);
    let swap_threshold = 640 * 1024;
    assert!(left_big_bytes > swap_threshold && right_two_bytes < swap_threshold);

    {
        let (join, _df) = build_direct_partitioned_join(
            make_single_partition_src(Arc::clone(&l_schema), vec![l_big.clone()]),
            make_single_partition_src(
                Arc::clone(&r_schema),
                vec![r1.clone(), r2.clone()],
            ),
            on.clone(),
            None,
            JoinType::Inner,
            None,
            NullEquality::NullEqualsNothing,
        )?;
        // Fits ReplayStream(left_big) + sampled right (including FilterExec overhead) + hash map,
        // but NOT the transient ~256 KiB concat_batches copy of right.
        // Flush FilterExec's coalescer on every batch so HashJoinExec receives r1 and r2 separately.
        let pool = Arc::new(PeakTrackingMemoryPool::new(
            left_big_bytes + right_two_bytes + 192 * 1024,
        ));
        let err = execute_all_partitions(
            &join,
            1,
            make_ctx_with(swap_threshold, 16, Some(Arc::clone(&pool)), true, |opts| {
                opts.execution.max_coalesce_batch_bytes = Some(0);
            }),
        )
        .await
        .expect_err("SwapRight multi-batch concat must fail without transient headroom");
        assert!(
            err.to_string().contains("Resources exhausted"),
            "unexpected error: {err}"
        );
        // Verify the failure occurred after committing SwapRight (during concat_batches),
        // not during sampling.
        let metrics = join.metrics().unwrap();
        assert_eq!(metric_sum(&metrics, "adaptive_build_swapped"), 1);
        assert_eq!(
            metric_sum(&metrics, "adaptive_decision_reason_swap_right"),
            1
        );
        drop(join);
        assert_pool_returns_to_zero(&pool).await;
    }

    {
        let (join, _df) = build_direct_partitioned_join(
            make_single_partition_src(Arc::clone(&l_schema), vec![l_big]),
            make_single_partition_src(Arc::clone(&r_schema), vec![r1, r2]),
            on,
            None,
            JoinType::Inner,
            None,
            NullEquality::NullEqualsNothing,
        )?;
        let pool = Arc::new(PeakTrackingMemoryPool::new(
            left_big_bytes + right_two_bytes * 2 + 384 * 1024,
        ));
        let out = execute_all_partitions(
            &join,
            1,
            make_ctx_with(swap_threshold, 16, Some(Arc::clone(&pool)), true, |opts| {
                opts.execution.max_coalesce_batch_bytes = Some(0);
            }),
        )
        .await?;
        assert_eq!(out.iter().map(RecordBatch::num_rows).sum::<usize>(), 2);
        let metrics = join.metrics().unwrap();
        assert_eq!(metric_sum(&metrics, "adaptive_build_swapped"), 1);
        assert_eq!(
            metric_sum(&metrics, "adaptive_decision_reason_swap_right"),
            1
        );
        assert!(
            metric_sum(&metrics, "build_mem_used")
                >= right_two_bytes + concat_right_bytes,
            "expected build_mem_used ({}) >= prefix ({right_two_bytes}) + concat ({concat_right_bytes})",
            metric_sum(&metrics, "build_mem_used")
        );
        drop(join);
        assert_pool_returns_to_zero(&pool).await;
    }

    // 4. Computed join key on adaptive BuildPrefix reserves `estimated_bytes`
    // BEFORE evaluating the consolidated expression (`evaluate_build_keys_tracked`).
    // Use an instrumented expression (`PoolObservingExpr`) on `on_left` to observe
    // `pool.reserved()` inside `evaluate` itself, so dropping the pre-allocation
    // `reservation.try_grow(estimated_bytes)` immediately fails both subcases.
    {
        use arrow::array::Int64Array;

        let n = 4096_i64;
        let schema = Arc::new(Schema::new(vec![
            Field::new("a", DataType::Int64, false),
            Field::new("b", DataType::Int64, false),
        ]));
        let batch = RecordBatch::try_new(
            Arc::clone(&schema),
            vec![
                Arc::new(Int64Array::from_iter_values(0..n)),
                Arc::new(Int64Array::from_iter_values(0..n)),
            ],
        )
        .unwrap();
        let batch_bytes = RecordBatchMemoryCounter::new().count_batch(&batch);
        let computed_key_bytes = (n as usize) * size_of::<i64>();
        // `a + b` references both Int64 columns (2 * 32 KiB = 64 KiB), while
        // the fixed-width output is 32 KiB, so `estimate_computed_key_bytes`
        // reserves `max(input_bytes, fixed_output_bytes) = batch_bytes`.
        let estimated_key_bytes = batch.column(0).get_array_memory_size()
            + batch.column(1).get_array_memory_size();
        assert!(estimated_key_bytes > computed_key_bytes);

        let base_key: PhysicalExprRef = Arc::new(BinaryExpr::new(
            Arc::new(Column::new_with_schema("a", &schema)?),
            Operator::Plus,
            Arc::new(Column::new_with_schema("b", &schema)?),
        ));

        // 4a. Tight pool strictly between `batch + actual_key` and
        // `batch + estimated_key`: `try_grow(estimated_bytes)` must reject
        // BEFORE consolidated key evaluation runs.
        {
            let pool = Arc::new(PeakTrackingMemoryPool::new(
                batch_bytes + estimated_key_bytes - 1,
            ));
            let (observing_left_key, observed_reserved) =
                PoolObservingExpr::new(Arc::clone(&base_key), Arc::clone(&pool));
            let computed_on: JoinOn = vec![(observing_left_key, Arc::clone(&base_key))];
            let (join, _df) = build_direct_partitioned_join(
                make_single_partition_src(Arc::clone(&schema), vec![batch.clone()]),
                make_single_partition_src(Arc::clone(&schema), vec![batch.clone()]),
                computed_on,
                None,
                JoinType::Inner,
                None,
                NullEquality::NullEqualsNothing,
            )?;
            let err = execute_all_partitions(
                &join,
                1,
                make_ctx(batch_bytes * 4, 8192, Some(Arc::clone(&pool)), true),
            )
            .await
            .expect_err(
                "pre-allocation try_grow(estimated_bytes) must fail before evaluating consolidated computed key",
            );
            assert!(
                err.to_string().contains("Resources exhausted"),
                "unexpected error: {err}"
            );
            let metrics = join.metrics().unwrap();
            assert_eq!(
                metric_sum(&metrics, "adaptive_decision_reason_left_small"),
                1
            );
            assert_eq!(
                metric_sum(&metrics, "adaptive_sampled_left_bytes"),
                batch_bytes
            );
            assert_eq!(metric_sum(&metrics, "adaptive_build_swapped"), 0);
            // Only the bounds-accumulator pass ran (at `batch_bytes`);
            // `evaluate_build_keys_tracked` rejected before evaluating.
            let observed = observed_reserved.lock().unwrap().clone();
            assert_eq!(
                observed,
                vec![batch_bytes],
                "consolidated computed key must not be evaluated when pre-allocation try_grow fails"
            );
            drop(join);
            assert_pool_returns_to_zero(&pool).await;
        }

        // 4b. Sufficient pool: `evaluate` on the consolidated batch must
        // observe `batch_bytes + estimated_key_bytes` already reserved in the
        // pool *during* evaluation, before post-evaluation reconciliation.
        {
            let pool = Arc::new(PeakTrackingMemoryPool::new(10 * 1024 * 1024));
            let (observing_left_key, observed_reserved) =
                PoolObservingExpr::new(Arc::clone(&base_key), Arc::clone(&pool));
            let computed_on: JoinOn = vec![(observing_left_key, base_key)];
            let (join, _df) = build_direct_partitioned_join(
                make_single_partition_src(Arc::clone(&schema), vec![batch.clone()]),
                make_single_partition_src(Arc::clone(&schema), vec![batch]),
                computed_on,
                None,
                JoinType::Inner,
                None,
                NullEquality::NullEqualsNothing,
            )?;
            let out = execute_all_partitions(
                &join,
                1,
                make_ctx(batch_bytes * 4, 8192, Some(Arc::clone(&pool)), true),
            )
            .await?;
            assert_eq!(
                out.iter().map(RecordBatch::num_rows).sum::<usize>(),
                n as usize
            );
            let metrics = join.metrics().unwrap();
            assert_eq!(
                metric_sum(&metrics, "adaptive_decision_reason_left_small"),
                1
            );
            assert_eq!(
                metric_sum(&metrics, "adaptive_sampled_left_bytes"),
                batch_bytes
            );
            assert_eq!(metric_sum(&metrics, "adaptive_build_swapped"), 0);
            let observed = observed_reserved.lock().unwrap().clone();
            assert_eq!(
                observed,
                vec![batch_bytes, batch_bytes + estimated_key_bytes],
                "consolidated computed key evaluation must observe estimated_bytes already reserved in pool"
            );
            assert!(
                metric_sum(&metrics, "build_mem_used")
                    >= batch_bytes + computed_key_bytes,
                "expected build_mem_used ({}) >= batch ({batch_bytes}) + computed key ({computed_key_bytes})",
                metric_sum(&metrics, "build_mem_used")
            );
            drop(join);
            assert_pool_returns_to_zero(&pool).await;
        }
    }

    Ok(())
}

/// Direct handoff of a mixed `[Reserved(B1), Spilled(B2), Reserved(B3_unique)]`
/// `SideBuf` into `collect_left_input`: `prefix.batches` contains only `B1`
/// while `prefix.reservation` covers BOTH `B1` and the unique-buffer trailing
/// `B3`. `BuildSideState::try_new_with_prefix` must seed `batches_mem_bytes`
/// from `prefix.reservation.size()` so `concat_batches_tracked` releases the
/// entire `prefix_mem` (including `B3`'s unique trailing reservation) and
/// dropping `JoinLeftData` returns pool usage to zero.
#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn adaptive_mixed_spill_prefix_handoff_releases_prefix_mem_in_collect_left_input()
-> Result<()> {
    use crate::joins::hash_join::exec::collect_left_input;
    use crate::joins::join_hash_map::JoinHashMapU32;
    use crate::joins::utils::BuildProbeJoinMetrics;
    use crate::metrics::Count;
    use datafusion_common::hash_utils::RandomState;
    use datafusion_common::utils::memory::estimate_memory_size;

    let schema = left_schema_with_meta();
    // Three independent batches with sparse keys (forces JoinHashMapU32).
    let b1 = make_batch(
        &schema,
        &[Some(1), Some(1_000_000)],
        &[Some(10), Some(11)],
        64 * 1024,
    );
    let b2 = make_batch(
        &schema,
        &[Some(2), Some(2_000_000)],
        &[Some(20), Some(21)],
        64 * 1024,
    );
    let b3 = make_batch(
        &schema,
        &[Some(3), Some(3_000_000)],
        &[Some(30), Some(31)],
        64 * 1024,
    );

    let charge_b1 = RecordBatchMemoryCounter::new().count_batch(&b1);
    let charge_b2 = RecordBatchMemoryCounter::new().count_batch(&b2);
    let charge_b3 = RecordBatchMemoryCounter::new().count_batch(&b3);
    assert!(charge_b1 > 0 && charge_b2 > 0 && charge_b3 > 0);

    // Generous total pool for `collect_left_input`; a temporary blocker
    // reservation forces only `b2` to spill during `SideBuf` retention while
    // `b1` and `b3` stay `Reserved` with independent backing buffers.
    let pool_limit = (charge_b1 + charge_b2 + charge_b3) * 4;
    let pool = Arc::new(PeakTrackingMemoryPool::new(pool_limit));
    let pool_dyn = Arc::clone(&pool) as Arc<dyn MemoryPool>;
    let res = MemoryConsumer::new("HashJoinInput[0]").register(&pool_dyn);
    let mut buf = SideBuf::new(res, sidebuf_test_spiller(&schema));

    let retained_b1 = buf
        .retain_batch(b1.clone(), charge_b1, RetainMode::ReservedOrSpilled)
        .await?;
    assert_eq!(retained_b1, charge_b1);
    assert!(matches!(
        buf.retained.back(),
        Some(RetainedBatch::Reserved(_))
    ));

    // Temporarily occupy almost all remaining pool headroom so `b2` spills.
    let blocker = MemoryConsumer::new("test_spill_blocker").register(&pool_dyn);
    blocker.try_grow(pool_limit - pool.reserved() - charge_b2 / 2)?;
    let retained_b2 = buf
        .retain_batch(b2.clone(), charge_b2, RetainMode::ReservedOrSpilled)
        .await?;
    assert_eq!(retained_b2, charge_b2);
    assert!(matches!(
        buf.retained.back(),
        Some(RetainedBatch::Spilled(_))
    ));
    let spill_path = match buf.retained.get(1) {
        Some(RetainedBatch::Spilled(file)) => file
            .path()
            .expect("local spill file has a path")
            .to_path_buf(),
        Some(RetainedBatch::Reserved(_)) => {
            panic!("expected Spilled at index 1, got Reserved")
        }
        None => panic!("expected retained entry at index 1, got None"),
    };
    assert!(spill_path.exists());
    drop(blocker);

    // `b3` has independent backing buffers and fits in memory after the spill.
    let peek_b3 = buf.counter.peek_batch(&b3);
    assert_eq!(peek_b3, charge_b3);
    let retained_b3 = buf
        .retain_batch(b3.clone(), peek_b3, RetainMode::ReservedOrSpilled)
        .await?;
    assert_eq!(retained_b3, charge_b3);
    assert!(matches!(
        buf.retained.back(),
        Some(RetainedBatch::Reserved(_))
    ));

    // Handoff: `prefix.batches` contains only `b1`, while `prefix.reservation`
    // covers BOTH `b1` and `b3`.
    let empty_tail = Box::pin(VecStream::new(Arc::clone(&schema), vec![]));
    let (prefix, tail_stream) = buf.into_prefix_and_tail(empty_tail);
    assert_eq!(prefix.batches.len(), 1);
    assert_eq!(prefix.reservation.size(), charge_b1 + charge_b3);
    assert_eq!(prefix.counter.memory_usage(), charge_b1 + charge_b3);

    let on_left: Vec<PhysicalExprRef> =
        vec![Arc::new(Column::new_with_schema("k", &schema)?)];
    let metrics_set = ExecutionPlanMetricsSet::new();
    let join_metrics = BuildProbeJoinMetrics::new(0, &metrics_set);
    let array_map_count = Count::new();

    let left_data = collect_left_input(
        RandomState::with_seed(0),
        prefix,
        tail_stream,
        on_left,
        join_metrics,
        false,
        1,
        false,
        Arc::new(ConfigOptions::default()),
        NullEquality::NullEqualsNothing,
        array_map_count.clone(),
    )
    .await?;

    let total_rows = b1.num_rows() + b2.num_rows() + b3.num_rows();
    assert_eq!(left_data.batch().num_rows(), total_rows);
    assert_eq!(array_map_count.value(), 0);
    assert!(
        !spill_path.exists(),
        "spill file must be deleted once collect_left_input drains the replay stream"
    );

    // While `left_data` is still live, its reservation must cover ONLY the
    // hash map plus the consolidated batch — zero bytes leaked from `prefix_mem`
    // (including `b3`'s unique trailing reservation).
    let expected_map_est =
        estimate_memory_size::<(u32, u64)>(total_rows, size_of::<JoinHashMapU32>())?
            .saturating_add(total_rows * size_of::<u32>());
    let consolidated_bytes =
        RecordBatchMemoryCounter::new().count_batch(left_data.batch());
    assert_eq!(
        pool.reserved(),
        expected_map_est + consolidated_bytes,
        "prefix_mem (including trailing unique B3) must be fully released after concat_batches_tracked"
    );

    drop(left_data);
    assert_eq!(pool.reserved(), 0);
    Ok(())
}
