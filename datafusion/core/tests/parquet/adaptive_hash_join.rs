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

//! End-to-end adaptive hash-join dynamic-filter tests over real Parquet probe
//! files.

use std::sync::Arc;
use std::time::Duration;

use arrow::array::{ArrayRef, Int32Array};
use arrow::datatypes::{DataType, Field, Schema, SchemaRef};
use arrow::record_batch::RecordBatch;
use datafusion::datasource::memory::MemorySourceConfig;
use datafusion::datasource::object_store::ObjectStoreUrl;
use datafusion::datasource::physical_plan::{
    FileGroup, FileScanConfigBuilder, ParquetSource,
};
use datafusion::datasource::source::DataSourceExec;
use datafusion::logical_expr::JoinType;
use datafusion::parquet::arrow::arrow_writer::ArrowWriter;
use datafusion::physical_plan::Partitioning;
use datafusion::physical_plan::common::collect;
use datafusion::physical_plan::execution_plan::ExecutionPlan;
use datafusion::physical_plan::expressions::{
    Column, DynamicFilterPhysicalExpr, Literal, lit,
};
use datafusion::physical_plan::joins::{HashJoinExec, PartitionMode};
use datafusion::physical_plan::metrics::MetricsSet;
use datafusion::physical_plan::repartition::RepartitionExec;
use datafusion::prelude::{SessionConfig, SessionContext};
use datafusion_common::test_util::batches_to_sort_string;
use datafusion_common::{NullEquality, Result, ScalarValue};
use datafusion_datasource::PartitionedFile;
use datafusion_physical_expr::PhysicalExpr;
use futures::FutureExt;
use futures::future::try_join_all;

/// Schema shared by the (left) build side and the (right) probe side file.
fn join_schema() -> SchemaRef {
    Arc::new(Schema::new(vec![
        Field::new("k", DataType::Int32, true),
        Field::new("v", DataType::Int32, true),
    ]))
}

fn make_batch(schema: &SchemaRef, keys: Vec<i32>, vals: Vec<i32>) -> RecordBatch {
    let keys: Vec<Option<i32>> = keys.into_iter().map(Some).collect();
    let vals: Vec<Option<i32>> = vals.into_iter().map(Some).collect();
    RecordBatch::try_new(
        Arc::clone(schema),
        vec![
            Arc::new(Int32Array::from(keys)) as ArrayRef,
            Arc::new(Int32Array::from(vals)),
        ],
    )
    .unwrap()
}

fn metric_sum(metrics: &MetricsSet, name: &str) -> usize {
    metrics.sum_by_name(name).map(|v| v.as_usize()).unwrap_or(0)
}

fn is_filter_complete(filter: &DynamicFilterPhysicalExpr) -> bool {
    filter.wait_complete().now_or_never().is_some()
}

fn is_literal_true(expr: &Arc<dyn PhysicalExpr>) -> bool {
    expr.downcast_ref::<Literal>()
        .is_some_and(|lit| lit.value() == &ScalarValue::Boolean(Some(true)))
}

/// Finds one deterministic `i32` key per output partition of a
/// `RepartitionExec(Hash)` with `num_partitions` outputs, so fixture data can
/// reference keys that are guaranteed to land in distinct hash partitions.
async fn one_key_per_partition(
    ctx: &SessionContext,
    num_partitions: usize,
) -> Result<Vec<i32>> {
    let schema = join_schema();
    let probe = make_batch(
        &schema,
        (1..=256).collect::<Vec<_>>(),
        (1..=256).collect::<Vec<_>>(),
    );
    let source =
        MemorySourceConfig::try_new_exec(&[vec![probe]], Arc::clone(&schema), None)?;
    let repart = RepartitionExec::try_new(
        source,
        Partitioning::Hash(
            vec![Arc::new(Column::new("k", 0)) as Arc<dyn PhysicalExpr>],
            num_partitions,
        ),
    )?;
    let futs = (0..num_partitions)
        .map(|part| {
            let stream = repart.execute(part, ctx.task_ctx());
            async move { collect(stream?).await }
        })
        .collect::<Vec<_>>();
    let all_batches = try_join_all(futs).await?;
    let mut keys = Vec::with_capacity(num_partitions);
    for batches in all_batches {
        let key = batches
            .iter()
            .flat_map(|b| {
                b.column(0)
                    .as_any()
                    .downcast_ref::<Int32Array>()
                    .unwrap()
                    .iter()
                    .flatten()
            })
            .next()
            .expect("each hash partition must receive at least one key");
        keys.push(key);
    }
    Ok(keys)
}

fn new_dyn_filter() -> Arc<DynamicFilterPhysicalExpr> {
    Arc::new(DynamicFilterPhysicalExpr::new(
        vec![Arc::new(Column::new("k", 0)) as Arc<dyn PhysicalExpr>],
        lit(true),
    ))
}

/// Number of rows per distinct key on the (left) build side.
const LEFT_ROWS_PER_KEY: usize = 300;

/// Number of Parquet probe files, each holding `FILLER_PER_FILE` non-matching
/// filler rows with a distinct non-matching key so hash repartitioning
/// populates every output channel (closing the distributor gate once the
/// probe sampling cap is crossed) and later files/row groups decode after the
/// real dynamic filter is published.
const PROBE_FILES: usize = 8;

/// Non-matching filler rows per Parquet probe file.
const FILLER_PER_FILE: usize = 512;

/// Distinct probe payload of the late-tail matching row (see
/// `LATE_TAIL_MATCH_FILE`), so a dropped or wrongly replayed matching tail row is
/// detectable in the full-column parity comparison.
const LATE_TAIL_PROBE_PAYLOAD: i32 = 777;

/// Probe file carrying one extra matching row *after* the sample boundary
/// (the join-wide probe row cap is crossed well inside file 0), proving the
/// late real filter keeps valid matches from the replay tail.
const LATE_TAIL_MATCH_FILE: usize = 6;

/// Builds a `HashJoinExec` whose left (build) side is an in-memory source and
/// whose right (probe) side consists of real Parquet probe files, both
/// hash-repartitioned like a production partitioned join. The ParquetSource
/// carries the dynamic-filter predicate with `pushdown_filters` enabled,
/// exactly as the optimizer would wire it.
///
/// The probe side holds two rows per distinct build key (file 0) plus 512
/// non-matching filler rows in each of `PROBE_FILES` files, and one additional
/// matching row with a distinct probe payload in file
/// `LATE_TAIL_MATCH_FILE`: only the key rows join, the fillers exist so the
/// late real dynamic filter can prune them, and the late-tail match verifies
/// rows from the replay tail survive the late filter.
fn make_join(
    tmp: &std::path::Path,
    keys: &[i32],
    dyn_filter: &Arc<DynamicFilterPhysicalExpr>,
    num_partitions: usize,
) -> Result<HashJoinExec> {
    let schema = join_schema();
    let left_key: Arc<dyn PhysicalExpr> = Arc::new(Column::new("k", 0));
    let right_key: Arc<dyn PhysicalExpr> = Arc::new(Column::new("k", 0));
    let on: Vec<(Arc<dyn PhysicalExpr>, Arc<dyn PhysicalExpr>)> =
        vec![(Arc::clone(&left_key), Arc::clone(&right_key))];

    // Left (planned build) side: LEFT_ROWS_PER_KEY rows per key in one
    // partition, hash-repartitioned so each join partition receives only the
    // rows whose key hashes to it.
    let left_keys: Vec<i32> = keys
        .iter()
        .flat_map(|k| std::iter::repeat_n(*k, LEFT_ROWS_PER_KEY))
        .collect();
    let left_vals: Vec<i32> = std::iter::repeat_n(10, left_keys.len()).collect();
    let left_batch = make_batch(&schema, left_keys, left_vals);
    let left_source =
        MemorySourceConfig::try_new_exec(&[vec![left_batch]], Arc::clone(&schema), None)?;
    let left: Arc<dyn ExecutionPlan> = Arc::new(RepartitionExec::try_new(
        left_source,
        Partitioning::Hash(vec![left_key], num_partitions),
    )?);

    // Right (probe) side: `PROBE_FILES` Parquet files scanned with the
    // dynamic-filter predicate pushed into the ParquetSource, then
    // hash-repartitioned with the same partitioning as the left side.
    let mut files = Vec::new();
    for f in 0..PROBE_FILES {
        let probe_path = tmp.join(format!("probe_{f}.parquet"));
        let mut probe_keys: Vec<i32> = Vec::new();
        let mut probe_vals: Vec<i32> = Vec::new();
        if f == 0 {
            // Two matching rows per distinct build key.
            for key in keys {
                probe_keys.extend(std::iter::repeat_n(*key, 2));
                probe_vals.extend(std::iter::repeat_n(100, 2));
            }
        }
        if f == LATE_TAIL_MATCH_FILE {
            // One matching row well after the sample boundary, carrying a
            // distinct probe payload so its loss or corruption breaks parity.
            probe_keys.push(keys[0]);
            probe_vals.push(LATE_TAIL_PROBE_PAYLOAD);
        }
        let base: i32 = 1_000_000 + (f as i32) * 10_000;
        for i in 0..FILLER_PER_FILE {
            probe_keys.push(base + i as i32);
            probe_vals.push(100);
        }
        let batch = make_batch(&schema, probe_keys, probe_vals);
        let file = std::fs::File::create(&probe_path)?;
        let mut writer = ArrowWriter::try_new(file, Arc::clone(&schema), None)?;
        writer.write(&batch)?;
        writer.close()?;
        let size = std::fs::metadata(&probe_path)?.len();
        files.push(PartitionedFile::new(
            probe_path.to_str().expect("utf8 temp path").to_string(),
            size,
        ));
    }
    let file_source = Arc::new(
        ParquetSource::new(Arc::clone(&schema))
            .with_predicate(Arc::clone(dyn_filter) as Arc<dyn PhysicalExpr>)
            .with_pushdown_filters(true),
    );
    let scan_config =
        FileScanConfigBuilder::new(ObjectStoreUrl::local_filesystem(), file_source)
            .with_file_groups(vec![FileGroup::new(files)])
            .with_batch_size(Some(2))
            .build();
    let scan = DataSourceExec::from_data_source(scan_config);
    let right: Arc<dyn ExecutionPlan> = Arc::new(RepartitionExec::try_new(
        scan,
        Partitioning::Hash(vec![right_key], num_partitions),
    )?);

    HashJoinExec::try_new(
        left,
        right,
        on,
        None,
        &JoinType::Inner,
        None,
        PartitionMode::Partitioned,
        NullEquality::NullEqualsNothing,
        false,
    )?
    .with_dynamic_filter_expr(Arc::clone(dyn_filter))
}

async fn execute_all(
    ctx: &SessionContext,
    join: &HashJoinExec,
    partitions: usize,
) -> Result<Vec<RecordBatch>> {
    let futs = (0..partitions)
        .map(|part| {
            let stream = join.execute(part, ctx.task_ctx());
            async move { collect(stream?).await }
        })
        .collect::<Vec<_>>();
    Ok(try_join_all(futs).await?.into_iter().flatten().collect())
}

fn session_ctx(threshold_bytes: usize, num_partitions: usize) -> SessionContext {
    let mut cfg = SessionConfig::new()
        .with_batch_size(2)
        .with_target_partitions(num_partitions);
    cfg.options_mut()
        .execution
        .hash_join_adaptive_build_side_threshold_bytes = threshold_bytes;
    SessionContext::new_with_config(cfg)
}

/// End-to-end `Partitioned` join over real Parquet probe files: both sides
/// cross their sampling caps (`RightCrossed`), the planned build side is
/// kept, and the REAL dynamic filter is published *late* — once the left
/// build completes — pruning the remaining probe rows inside the Parquet
/// scan (`pushdown_rows_pruned > 0`) with 100% result parity against the
/// stock path. All output columns are compared, so the late-tail matching
/// row (with its distinct probe payload) verifies that matching rows from
/// the replay tail survive the late filter.
#[tokio::test]
async fn adaptive_right_crossed_publishes_late_real_filter_and_prunes_parquet_probe()
-> Result<()> {
    let num_partitions = 2;

    // Stock baseline: identical join with adaptive sampling disabled; its
    // probe waits for the bounds report, so the real filter is already live
    // before any probe row is decoded.
    let stock_ctx = session_ctx(0, num_partitions);
    let keys = one_key_per_partition(&stock_ctx, num_partitions).await?;
    let stock_tmp = tempfile::tempdir()?;
    let stock_df = new_dyn_filter();
    let stock_join = make_join(stock_tmp.path(), &keys, &stock_df, num_partitions)?;
    let stock_out = execute_all(&stock_ctx, &stock_join, num_partitions).await?;
    // Every distinct build key matches its 2 probe rows in file 0, and
    // keys[0]'s partition additionally matches the single late-tail row in
    // file 6: 300 x (2 x num_partitions + 1) joined rows.
    assert_eq!(
        stock_out.iter().map(|b| b.num_rows()).sum::<usize>(),
        (2 * num_partitions + 1) * LEFT_ROWS_PER_KEY,
        "expected LEFT_ROWS_PER_KEY x (2 probe rows per key + the late-tail match)"
    );
    assert!(is_filter_complete(&stock_df));
    assert!(!is_literal_true(&stock_df.current()?));
    // The stock path publishes the real filter before reading any probe row,
    // so every filler row is pruned inside the scan already.
    let stock_scan_metrics = stock_join
        .right()
        .downcast_ref::<RepartitionExec>()
        .expect("right child is a RepartitionExec")
        .input()
        .metrics()
        .expect("parquet scan metrics");
    assert!(metric_sum(&stock_scan_metrics, "pushdown_rows_pruned") > 0);

    // Adaptive run: a small byte threshold so the BYTE cap drives the left
    // crossing (the build side's 600 rows x 8 raw bytes ~ 4.8 KiB cross 1 KiB;
    // the 256-row count cap also trips, but byte overflow takes precedence
    // and still enters `SampleRight` — a count-only guard crossing would
    // keep the planned build side immediately and never sample the probe).
    // The probe side's 4,101 rows cross the 1 KiB probe budget (16 bytes of
    // hash-entry estimate per row) well inside file 0, so the late-tail
    // match in file 6 must survive the replay tail. The adaptive collection
    // is bounded so a stranded partition fails the test instead of hanging
    // it.
    let adapt_ctx = session_ctx(1024, num_partitions);
    let adapt_tmp = tempfile::tempdir()?;
    let adapt_df = new_dyn_filter();
    let adapt_join = make_join(adapt_tmp.path(), &keys, &adapt_df, num_partitions)?;
    let adapt_out = tokio::time::timeout(
        Duration::from_secs(30),
        execute_all(&adapt_ctx, &adapt_join, num_partitions),
    )
    .await
    .expect("adaptive hash join hung (bounded to 30 seconds)")?;

    // 100% parity on ALL output columns (including the probe payload columns
    // and the late-tail row's distinct payload).
    assert_eq!(
        batches_to_sort_string(&stock_out),
        batches_to_sort_string(&adapt_out),
        "100% result parity required between stock and late-filter adaptive"
    );
    let metrics = adapt_join.metrics().unwrap();
    assert_eq!(
        metric_sum(&metrics, "adaptive_decision_reason_right_crossed"),
        1
    );
    assert_eq!(metric_sum(&metrics, "adaptive_build_swapped"), 0);
    // The REAL dynamic filter was published late (after the left build), not
    // discharged to `lit(true)` — and `wait_complete()` terminated cleanly.
    assert!(is_filter_complete(&adapt_df));
    assert!(!is_literal_true(&adapt_df.current()?));
    // The late real filter actually pruned the remaining probe rows inside
    // the Parquet scan: the sampled prefix decoded under the initial
    // `lit(true)` placeholder, the tail decoded under the real filter.
    let adapt_scan_metrics = adapt_join
        .right()
        .downcast_ref::<RepartitionExec>()
        .expect("right child is a RepartitionExec")
        .input()
        .metrics()
        .expect("parquet scan metrics");
    let pruned = metric_sum(&adapt_scan_metrics, "pushdown_rows_pruned");
    assert!(
        pruned > 0,
        "expected the late real dynamic filter to prune remaining probe rows, \
         got pushdown_rows_pruned={pruned}"
    );

    Ok(())
}
