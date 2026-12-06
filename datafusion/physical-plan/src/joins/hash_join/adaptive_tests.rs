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
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
use std::task::{Context, Poll};
use std::time::Duration;

#[cfg(not(feature = "force_hash_collisions"))]
use arrow::array::ArrayRef;
use arrow::array::{Int32Array, StringArray};
use arrow::datatypes::{DataType, Field, Schema, SchemaRef};
use arrow::record_batch::RecordBatch;
#[cfg(not(feature = "force_hash_collisions"))]
use datafusion_common::DataFusionError;
use datafusion_common::config::ConfigOptions;
use datafusion_common::test_util::batches_to_sort_string;
use datafusion_common::tree_node::TreeNodeRecursion;
use datafusion_common::{
    JoinSide, JoinType, NullEquality, Result, ScalarValue, exec_err,
};
use datafusion_common_runtime::SpawnedTask;
use datafusion_execution::TaskContext;
use datafusion_execution::config::SessionConfig;
use datafusion_execution::disk_manager::{DiskManagerBuilder, DiskManagerMode};
use datafusion_execution::memory_pool::{
    GreedyMemoryPool, MemoryConsumer, MemoryLimit, MemoryPool, MemoryReservation,
};
use datafusion_execution::runtime_env::RuntimeEnvBuilder;
use datafusion_expr::Operator;
use datafusion_physical_expr::expressions::{
    BinaryExpr, Column, DynamicFilterPhysicalExpr, Literal,
};
use datafusion_physical_expr::{
    EquivalenceProperties, LexOrdering, PhysicalExpr, PhysicalExprRef, PhysicalSortExpr,
};
use futures::future::join_all;
#[cfg(not(feature = "force_hash_collisions"))]
use futures::task::{ArcWake, waker_ref};
use futures::{FutureExt, Stream, StreamExt};
#[cfg(not(feature = "force_hash_collisions"))]
use parking_lot::Mutex;
use tokio::sync::Notify;
#[cfg(not(feature = "force_hash_collisions"))]
use tokio::sync::Semaphore;

use crate::execution_plan::{Boundedness, EmissionType};
use crate::filter::FilterExecBuilder;
#[cfg(not(feature = "force_hash_collisions"))]
use crate::hash_utils::create_hashes;
use crate::joins::hash_join::adaptive::{
    AdaptiveBuildCoordinator, Claim, Decision, Phase, Reason, ReplayStream, SideBuf,
    Ticket,
};
#[cfg(not(feature = "force_hash_collisions"))]
use crate::joins::hash_join::adaptive::{
    GateReleaseGuard, TestGate, install_filter_release_pause,
};
use crate::joins::hash_join::exec::HashJoinExec;
use crate::joins::hash_join::shared_bounds::{
    SharedBuildAccumulator, make_partitioned_accumulator_for_test,
};
use crate::joins::utils::{ColumnIndex, JoinFilter};
use crate::joins::{JoinOn, PartitionMode};
use crate::metrics::{ExecutionPlanMetricsSet, MetricsSet};
#[cfg(not(feature = "force_hash_collisions"))]
use crate::repartition::REPARTITION_RANDOM_STATE;
use crate::repartition::RepartitionExec;
use crate::{
    ChildrenPropertiesMode, DisplayAs, DisplayFormatType, ExecutionPlan, Partitioning,
    PlanProperties, RecordBatchStream, ReplaceChildrenOptions, SendableRecordBatchStream,
    common,
};

const TEST_TIMEOUT: Duration = Duration::from_secs(15);
#[cfg(not(feature = "force_hash_collisions"))]
const GATE_TIMEOUT: Duration = Duration::from_secs(5);

/// Wraps a [`GreedyMemoryPool`] while recording peak reserved bytes.
#[derive(Debug)]
struct PeakTrackingMemoryPool {
    inner: GreedyMemoryPool,
    peak: AtomicUsize,
}

impl PeakTrackingMemoryPool {
    fn new(limit: usize) -> Self {
        Self {
            inner: GreedyMemoryPool::new(limit),
            peak: AtomicUsize::new(0),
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
    // The planned build side crosses the 10_000-byte threshold, so the dynamic
    // filter is released and the planned probe side is sampled. This is a
    // genuine near tie: the probe side's sampled bytes (9_900) are barely
    // below the sampled left bytes (10_001), yet they still exceed the tighter
    // 200-byte probe cap (9_900 + 1 row * 16 B effective bytes). Such a
    // low-benefit marginal swap must be rejected.
    let (acc, coord, metrics) = make_coordinator_with_caps(1, 10_000, 200, 16, 1024);
    let t0 = coordinator_ticket(&coord, 0);
    t0.on_batch(JoinSide::Left, 10_001, 2);
    assert_eq!(coord.phase(), Phase::SampleRight);
    assert!(coord.is_filter_released());
    assert!(acc.is_filter_complete_for_test());

    t0.on_batch(JoinSide::Right, 9_900, 1);
    assert_eq!(
        coord.phase(),
        Phase::Decided(Decision::KeepLeft(Reason::RightCrossed))
    );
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

    t0.on_batch(JoinSide::Right, 100, 5);
    assert_eq!(coord.phase(), Phase::SampleRight);
    t0.on_eof(JoinSide::Right);
    assert_eq!(coord.phase(), Phase::Decided(Decision::SwapRight));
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
    Sleep(Duration),
    WaitFilterComplete(Arc<DynamicFilterPhysicalExpr>),
    #[cfg(not(feature = "force_hash_collisions"))]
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
                Some(Step::WaitFilterComplete(df)) => {
                    self.active_fut = Some(Box::pin(async move {
                        df.wait_complete().await;
                    }));
                }
                #[cfg(not(feature = "force_hash_collisions"))]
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
                        assert!(
                            is_literal_true(&expr),
                            "expected literal true dynamic filter on RightCrossed after early release (null_eq={null_equality:?}), got {expr}"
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
        // Right waits on dynamic filter completion and then sleeps (simulating a slow
        // pipeline-breaking right child). Releasing the filter on entering SampleRight
        // unblocks wait_complete immediately and allows the join to swap cleanly.
        let right_adapt = Arc::new(CustomPlan::new(
            Arc::clone(&rs2),
            Partitioning::Hash(vec![Arc::clone(&on[0].1)], 1),
            move |_, _| {
                Ok(Box::pin(ScriptedStream::new(
                    Arc::clone(&rs2),
                    vec![
                        Step::WaitFilterComplete(Arc::clone(&df_wait)),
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
    assert_eq!(metric_sum(&metrics, "spill_count"), 0);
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

    // Case 1: Blocking consumer calling `wait_complete().await` (including both an
    // early background waiter subscribed BEFORE `SampleRight` and a late subscriber
    // arriving AFTER `SampleRight` starts) unblocks immediately on `SampleRight`
    // and the join still swaps cleanly (`SwapRight`) with exact stock parity.
    {
        let p = 2;
        let dyn_filter = new_dyn_filter(&on);
        let early_waiter = SpawnedTask::spawn({
            let df = Arc::clone(&dyn_filter);
            async move {
                df.wait_complete().await;
            }
        });
        // Give the early waiter a chance to park before sampling begins.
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

        // Wrap right partitions so partition 0 waits on `wait_complete()` before
        // yielding (arriving AFTER `SampleRight` starts) while partition 1 also
        // subscribes to `wait_complete()` after `SampleRight` starts.
        let df_wait = Arc::clone(&dyn_filter);
        let rs = Arc::clone(&r_schema);
        let right_waiting = Arc::new(CustomPlan::new(
            Arc::clone(&rs),
            Partitioning::Hash(vec![Arc::clone(&on[0].1)], p),
            move |part, ctx| {
                let inner = right_repart.execute(part, ctx)?;
                let df = Arc::clone(&df_wait);
                let schema = inner.schema();
                let stream = futures::stream::once(async move {
                    // Late subscriber arriving once right sampling starts.
                    df.wait_complete().await;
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
        let adapt_out = execute_all_partitions(
            &join,
            p,
            make_ctx(200 * 1024, 16, Some(Arc::clone(&pool)), false),
        )
        .await?;

        tokio::time::timeout(TEST_TIMEOUT, early_waiter)
            .await
            .expect("early wait_complete subscriber did not unblock")
            .unwrap();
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

    // Case 2: Blocking consumer calling `wait_complete().await` unblocks on
    // `SampleRight`, then right exceeds cap -> `KeepLeft(RightCrossed)` with filter
    // finalized to `lit(true)`, exact stock parity, and clean accumulator detach.
    #[cfg(not(feature = "force_hash_collisions"))]
    {
        let p = 2;
        let dyn_filter = new_dyn_filter(&on);
        let rs = Arc::clone(&r_schema);
        let df_wait = Arc::clone(&dyn_filter);

        let left_batches_per_part = move |part: usize, ls: &SchemaRef| {
            let key = key_for_partition(part, p);
            vec![Ok(make_batch(
                ls,
                &[Some(key), Some(key)],
                &[Some(10), Some(20)],
                4096,
            ))]
        };
        let right_batches_per_part = move |part: usize, rs: &SchemaRef| {
            let key = key_for_partition(part, p);
            vec![Ok(make_batch(rs, &[Some(key)], &[Some(100)], 4096))]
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

        let right_waiting = Arc::new(CustomPlan::new(
            Arc::clone(&rs),
            Partitioning::Hash(vec![Arc::clone(&on[0].1)], p),
            move |part, _| {
                let key = key_for_partition(part, p);
                Ok(Box::pin(ScriptedStream::new(
                    Arc::clone(&rs),
                    vec![
                        Step::WaitFilterComplete(Arc::clone(&df_wait)),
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
        let adapt_out = execute_all_partitions(
            &adapt_join,
            p,
            make_ctx(1024, 16, Some(Arc::clone(&pool)), false),
        )
        .await?;

        assert_eq!(
            batches_to_sort_string(&stock_out),
            batches_to_sort_string(&adapt_out)
        );
        assert!(is_filter_complete(&dyn_filter));
        assert!(is_literal_true(&dyn_filter.current()?));
        let metrics = adapt_join.metrics().unwrap();
        assert_eq!(
            metric_sum(&metrics, "adaptive_decision_reason_right_crossed"),
            1
        );
        assert_eq!(metric_sum(&metrics, "adaptive_build_swapped"), 0);
        // Late execute() after RightCrossed (post filter release) takes StockDetached
        // cleanly without hanging or touching the discharged accumulator.
        let late_stream = adapt_join.execute(0, make_ctx(1024, 16, None, false))?;
        let late_out = tokio::time::timeout(TEST_TIMEOUT, common::collect(late_stream))
            .await
            .expect("late StockDetached partition hung after RightCrossed")?;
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

        let (join, _) = build_direct_partitioned_join(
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
    let mut buf = SideBuf::new(res);
    let b0_bytes = buf.push_batch(slice0)?;
    let b1_bytes = buf.push_batch(slice1)?;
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

#[tokio::test]
async fn adaptive_replay_holds_reservation_until_unreserved_slice_drained() -> Result<()>
{
    let schema = left_schema_with_meta();
    let big = make_batch(
        &schema,
        &[Some(1), Some(2), Some(3), Some(4)],
        &[Some(10), Some(20), Some(30), Some(40)],
        64 * 1024,
    );
    // Two zero-copy slices sharing the same backing buffer: first reserved in
    // `batches`, second trailing in `unreserved`.
    let slice0 = big.slice(0, 2);
    let slice1 = big.slice(2, 2);
    let tail_slice = big.slice(0, 1);

    let pool = Arc::new(PeakTrackingMemoryPool::new(16 * 1024 * 1024));
    let res = MemoryConsumer::new("HashJoinInput[0]")
        .register(&(Arc::clone(&pool) as Arc<dyn MemoryPool>));
    let mut buf = SideBuf::new(res);
    let b0_bytes = buf.push_batch(slice0)?;
    buf.push_unreserved(slice1);
    assert!(
        b0_bytes >= 200 * 1024,
        "first slice should charge whole shared buffer"
    );
    let shared_alloc = pool.reserved();
    assert_eq!(shared_alloc, b0_bytes);

    let tail_gate = Arc::new(Notify::new());
    let tail = Box::pin(ScriptedStream::new(
        schema,
        vec![Step::Wait(Arc::clone(&tail_gate)), Step::Batch(tail_slice)],
    ));
    let mut replay = ReplayStream::new(buf, tail);

    // Reservation must stay live after yielding the reserved slice while the
    // unreserved slice sharing its backing buffer is still buffered.
    let first = replay.next().await.unwrap()?;
    assert_eq!(first.num_rows(), 2);
    assert!(
        pool.reserved() > 0 && pool.reserved() >= shared_alloc,
        "intermediate reserved {} dropped below shared allocation {}",
        pool.reserved(),
        shared_alloc
    );

    // Release the prefix reservation once the final unreserved slice is yielded.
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

#[cfg(not(feature = "force_hash_collisions"))]
struct FlagWaker {
    woken: AtomicBool,
}

#[cfg(not(feature = "force_hash_collisions"))]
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
        // Since RightCrossed detaches the already-released accumulator, s1 may
        // immediately produce its output batch without waiting for p0's bounds.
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
async fn adaptive_filter_releaser_paused_before_discharge_hides_sample_right_from_peer()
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

    let coord_obs = Arc::clone(&coord);
    let df_obs = Arc::clone(&df);
    SpawnedTask::spawn_blocking(move || {
        let _release_guard = release_guard;
        assert!(
            entered.wait_timeout(GATE_TIMEOUT),
            "releaser never reached pre-release hook within timeout"
        );
        // Peers observe ReleasingFilter (not SampleRight) until all accumulator slots are discharged.
        assert_eq!(coord_obs.phase(), Phase::ReleasingFilter);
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
    assert_eq!(
        metric_sum(&join.metrics().unwrap(), "adaptive_build_swapped"),
        p
    );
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
        // Dropping p1 after filter release is reserved must detach without
        // competing to finalize the accumulator, and must transition the
        // coordinator to KeepLeft(Abandoned) without being overwritten by SampleRight.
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
async fn adaptive_peer_parks_during_releasing_filter_without_consuming_tight_pool()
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
    let mut s1 = join.execute(1, Arc::clone(&ctx))?;

    let coord = join
        .adaptive_coordinator_for_test()
        .expect("adaptive coordinator should exist");
    let (entered, release_guard) = install_filter_release_pause(&coord, GATE_TIMEOUT);

    // Let p0 trip the left limit and pause inside ReleasingFilter.
    let t0 = SpawnedTask::spawn(common::collect(s0));
    SpawnedTask::spawn_blocking(move || {
        assert!(
            entered.wait_timeout(GATE_TIMEOUT),
            "releaser never reached pre-release hook within timeout"
        );
    })
    .await
    .unwrap();

    assert_eq!(coord.phase(), Phase::ReleasingFilter);
    let reserved_before_peer = pool.reserved();

    // Polling p1 during ReleasingFilter must park without polling or buffering left.
    let flag_waker = Arc::new(FlagWaker {
        woken: AtomicBool::new(false),
    });
    let waker = waker_ref(&flag_waker);
    let mut cx = Context::from_waker(&waker);
    assert!(s1.poll_next_unpin(&mut cx).is_pending());
    assert!(!flag_waker.woken.load(Ordering::SeqCst));
    assert_eq!(p1_left_polls.load(Ordering::SeqCst), 0);
    assert_eq!(pool.reserved(), reserved_before_peer);

    // Even when spawned and scheduled concurrently while release is paused, p1 stays parked.
    let t1 = SpawnedTask::spawn(common::collect(s1));
    for _ in 0..16 {
        tokio::task::yield_now().await;
    }
    assert_eq!(p1_left_polls.load(Ordering::SeqCst), 0);
    assert_eq!(pool.reserved(), reserved_before_peer);

    // Resume filter release and verify SwapRight succeeds under the tight pool.
    drop(release_guard);
    let (r0, r1) = tokio::time::timeout(TEST_TIMEOUT, async {
        let a = t0.await.unwrap()?;
        let b = t1.await.unwrap()?;
        Ok::<_, DataFusionError>((a, b))
    })
    .await
    .expect("tight-pool ReleasingFilter test timed out")?;

    assert!(is_filter_complete(&df));
    assert!(is_literal_true(&df.current()?));
    assert_eq!(r0.iter().map(|b| b.num_rows()).sum::<usize>(), 1);
    assert_eq!(r1.iter().map(|b| b.num_rows()).sum::<usize>(), peer_batches);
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

#[cfg(not(feature = "force_hash_collisions"))]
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

#[cfg(not(feature = "force_hash_collisions"))]
#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn adaptive_inflight_left_poll_during_releasing_filter_skips_reservation_and_replays_swap_right()
-> Result<()> {
    let p = 2;
    let pool_limit = 512 * 1024;
    let inflight_pad = 512 * 1024;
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
                // returned from an in-flight poll after p1 transitions to
                // ReleasingFilter (and is larger than the remaining pool);
                // batch 2 remains in the left tail for SwapRight probe replay.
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

    let pool = Arc::new(PeakTrackingMemoryPool::new(pool_limit));
    let ctx = make_ctx(200 * 1024, 16, Some(Arc::clone(&pool)), true);
    let s0 = join.execute(0, Arc::clone(&ctx))?;
    let s1 = join.execute(1, Arc::clone(&ctx))?;

    let coord = join
        .adaptive_coordinator_for_test()
        .expect("adaptive coordinator should exist");
    let (filter_entered, filter_release_guard) =
        install_filter_release_pause(&coord, GATE_TIMEOUT);

    // Start polling p0 while phase == SampleLeft. It will reserve batch 0 and
    // pause inside its in-flight left.poll_next() for batch 1.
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
    assert_eq!(coord.phase(), Phase::SampleLeft);

    // Now drive p1 to trip the left cap and pause inside ReleasingFilter.
    let t1 = SpawnedTask::spawn(common::collect(s1));
    SpawnedTask::spawn_blocking(move || {
        assert!(
            filter_entered.wait_timeout(GATE_TIMEOUT),
            "releaser never reached pre-release hook within timeout"
        );
    })
    .await
    .unwrap();

    assert_eq!(coord.phase(), Phase::ReleasingFilter);
    let reserved_before = pool.reserved();
    assert!(
        pool_limit - reserved_before < inflight_pad,
        "in-flight batch ({inflight_pad}) must exceed remaining pool ({})",
        pool_limit - reserved_before
    );

    // Release p0's in-flight left batch while ReleasingFilter is active.
    // p0 must NOT grow its reservation or fail with ResourcesExhausted; it must
    // preserve the batch unreserved for replay and park in ReleasingFilter.
    drop(p0_allow_guard);
    let (s0, poll, flag_waker) = tokio::time::timeout(TEST_TIMEOUT, s0_poll)
        .await
        .expect("p0 in-flight poll timed out")
        .unwrap();
    assert!(
        poll.is_pending(),
        "expected p0 to park in ReleasingFilter, got {poll:?}"
    );
    assert!(!flag_waker.woken.load(Ordering::SeqCst));
    assert_eq!(pool.reserved(), reserved_before);
    assert_eq!(p0_left_polls.load(Ordering::SeqCst), 2);

    // Resume filter release and verify SwapRight replays batch 0 (reserved),
    // batch 1 (unreserved in-flight), and batch 2 (tail) in exact order.
    let t0 = SpawnedTask::spawn(common::collect(s0));
    drop(filter_release_guard);
    let (r0, r1) = tokio::time::timeout(TEST_TIMEOUT, async {
        let a = t0.await.unwrap()?;
        let b = t1.await.unwrap()?;
        Ok::<_, DataFusionError>((a, b))
    })
    .await
    .expect("in-flight ReleasingFilter SwapRight test timed out")?;

    assert!(is_filter_complete(&df));
    assert!(is_literal_true(&df.current()?));
    assert_eq!(collect_i32_column(&r0, "lv"), vec![100, 101, 102]);
    assert_eq!(collect_i32_column(&r1, "lv"), vec![200]);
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

#[cfg(not(feature = "force_hash_collisions"))]
#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn adaptive_inflight_left_poll_during_releasing_filter_replays_into_keep_left_build()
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
    let (filter_entered, filter_release_guard) =
        install_filter_release_pause(&coord, GATE_TIMEOUT);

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

    let t1 = SpawnedTask::spawn(common::collect(s1));
    SpawnedTask::spawn_blocking(move || {
        assert!(
            filter_entered.wait_timeout(GATE_TIMEOUT),
            "releaser never reached pre-release hook within timeout"
        );
    })
    .await
    .unwrap();

    assert_eq!(coord.phase(), Phase::ReleasingFilter);
    let reserved_before = pool.reserved();

    drop(p0_allow_guard);
    let (s0, poll, flag_waker) = tokio::time::timeout(TEST_TIMEOUT, s0_poll)
        .await
        .expect("p0 in-flight poll timed out")
        .unwrap();
    assert!(poll.is_pending());
    assert!(!flag_waker.woken.load(Ordering::SeqCst));
    assert_eq!(pool.reserved(), reserved_before);
    assert_eq!(p0_left_polls.load(Ordering::SeqCst), 2);

    let t0 = SpawnedTask::spawn(common::collect(s0));
    drop(filter_release_guard);
    let (r0, r1) = tokio::time::timeout(TEST_TIMEOUT, async {
        let a = t0.await.unwrap()?;
        let b = t1.await.unwrap()?;
        Ok::<_, DataFusionError>((a, b))
    })
    .await
    .expect("in-flight ReleasingFilter KeepLeft test timed out")?;

    assert!(is_filter_complete(&df));
    assert!(is_literal_true(&df.current()?));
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
