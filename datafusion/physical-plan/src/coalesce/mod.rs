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

use std::collections::VecDeque;
use std::mem::size_of;
use std::sync::Arc;

use arrow::array::{
    Array, ArrayRef, AsArray, GenericByteViewArray, GenericListArray, MapArray,
    OffsetSizeTrait, RecordBatch, StructArray, new_empty_array,
};
use arrow::buffer::ScalarBuffer;
use arrow::compute::{BatchCoalescer, concat};
use arrow::datatypes::{
    BinaryViewType, ByteViewType, DataType, Schema, SchemaRef, StringViewType,
};
use arrow::util::bit_util;
use datafusion_common::{Result, assert_or_internal_err};

/// Default maximum buffered payload bytes before [`LimitedBatchCoalescer`]
/// flushes an in-progress batch early rather than waiting for
/// `target_batch_size` rows.
///
/// Prevents wide-row operators (`FilterExec`, `RepartitionExec`,
/// `HashJoinStream`, `AsyncFuncExec`, `CoalesceBatchesExec`) from buffering
/// hundreds of megabytes per partition outside DataFusion's `MemoryPool` when
/// rows carry large strings, JSON, or nested maps/lists. Narrow batches remain
/// well below 16 MiB at 8,192 rows and continue coalescing to
/// `target_batch_size`.
pub const DEFAULT_MAX_COALESCE_BATCH_BYTES: usize = 16 * 1024 * 1024;

/// Returns true if Arrow's [`BatchCoalescer`] handles `data_type` via its
/// specialized copy-on-push builders (`InProgressPrimitiveArray` or
/// `InProgressByteViewArray`) rather than `GenericInProgressArray`.
fn is_specialized_coalesce_type(data_type: &DataType) -> bool {
    data_type.primitive_width().is_some()
        || matches!(data_type, DataType::Utf8View | DataType::BinaryView)
}

/// Fixed per-column slot buffer capacity that Arrow's [`BatchCoalescer`]
/// preallocates for `target_batch_size` rows on the first write after a flush.
///
/// Subtracting this baseline from `BatchCoalescer::size()` ensures wide tables
/// (e.g. 128 `Utf8View` or 256 `Int64` columns) do not hit the byte cap on row
/// 1 purely from empty preallocated slot buffers.
fn fixed_slot_baseline_bytes(schema: &Schema, target_batch_size: usize) -> usize {
    let null_bitmap_bytes = bit_util::ceil(target_batch_size, 8).next_multiple_of(64);
    schema
        .fields()
        .iter()
        .map(|field| {
            let slot_bytes = match field.data_type() {
                dt if dt.primitive_width().is_some() => {
                    target_batch_size.saturating_mul(dt.primitive_width().unwrap())
                }
                DataType::Utf8View | DataType::BinaryView => {
                    target_batch_size.saturating_mul(size_of::<u128>())
                }
                _ => return 0,
            };
            if field.is_nullable() {
                slot_bytes.saturating_add(null_bitmap_bytes)
            } else {
                slot_bytes
            }
        })
        .fold(0usize, usize::saturating_add)
}

fn null_bytes_for(array: &dyn Array) -> usize {
    if array.null_count() > 0 {
        bit_util::ceil(array.len(), 8)
    } else {
        0
    }
}

/// Estimate the compact live byte footprint of `array`, ignoring unreferenced
/// regions of parent buffers retained by slices or filtered byte views.
fn estimated_live_bytes(array: &dyn Array) -> usize {
    let len = array.len();
    let null_bytes = null_bytes_for(array);
    let data_bytes = match array.data_type() {
        dt if dt.primitive_width().is_some() => {
            len.saturating_mul(dt.primitive_width().unwrap())
        }
        DataType::Boolean => bit_util::ceil(len, 8),
        DataType::FixedSizeBinary(w) => {
            len.saturating_mul(usize::try_from(*w).unwrap_or(0))
        }
        DataType::Utf8 => {
            let a = array.as_string::<i32>();
            let offsets = a.value_offsets();
            let payload = usize::try_from(offsets[len] - offsets[0]).unwrap_or(0);
            payload.saturating_add(len.saturating_add(1).saturating_mul(size_of::<i32>()))
        }
        DataType::LargeUtf8 => {
            let a = array.as_string::<i64>();
            let offsets = a.value_offsets();
            let payload = usize::try_from(offsets[len] - offsets[0]).unwrap_or(0);
            payload.saturating_add(len.saturating_add(1).saturating_mul(size_of::<i64>()))
        }
        DataType::Binary => {
            let a = array.as_binary::<i32>();
            let offsets = a.value_offsets();
            let payload = usize::try_from(offsets[len] - offsets[0]).unwrap_or(0);
            payload.saturating_add(len.saturating_add(1).saturating_mul(size_of::<i32>()))
        }
        DataType::LargeBinary => {
            let a = array.as_binary::<i64>();
            let offsets = a.value_offsets();
            let payload = usize::try_from(offsets[len] - offsets[0]).unwrap_or(0);
            payload.saturating_add(len.saturating_add(1).saturating_mul(size_of::<i64>()))
        }
        DataType::Utf8View => {
            let a = array.as_string_view();
            a.total_buffer_bytes_used()
                .saturating_add(len.saturating_mul(size_of::<u128>()))
        }
        DataType::BinaryView => {
            let a = array.as_binary_view();
            a.total_buffer_bytes_used()
                .saturating_add(len.saturating_mul(size_of::<u128>()))
        }
        DataType::Struct(_) => array
            .as_struct()
            .columns()
            .iter()
            .map(|c| estimated_live_bytes(c.as_ref()))
            .fold(0usize, usize::saturating_add),
        DataType::List(_) => {
            let a = array.as_list::<i32>();
            let offsets = a.value_offsets();
            let start = usize::try_from(offsets[0]).unwrap_or(0);
            let end = usize::try_from(offsets[len]).unwrap_or(start);
            let sliced = a.values().slice(start, end.saturating_sub(start));
            estimated_live_bytes(sliced.as_ref())
                .saturating_add(len.saturating_add(1).saturating_mul(size_of::<i32>()))
        }
        DataType::LargeList(_) => {
            let a = array.as_list::<i64>();
            let offsets = a.value_offsets();
            let start = usize::try_from(offsets[0]).unwrap_or(0);
            let end = usize::try_from(offsets[len]).unwrap_or(start);
            let sliced = a.values().slice(start, end.saturating_sub(start));
            estimated_live_bytes(sliced.as_ref())
                .saturating_add(len.saturating_add(1).saturating_mul(size_of::<i64>()))
        }
        DataType::Map(_, _) => {
            let a = array.as_map();
            let offsets = a.value_offsets();
            let start = usize::try_from(offsets[0]).unwrap_or(0);
            let end = usize::try_from(offsets[len]).unwrap_or(start);
            let sliced = a.entries().slice(start, end.saturating_sub(start));
            estimated_live_bytes(&sliced)
                .saturating_add(len.saturating_add(1).saturating_mul(size_of::<i32>()))
        }
        _ => return array.get_array_memory_size(),
    };
    data_bytes.saturating_add(null_bytes)
}

fn compact_via_concat(array: &ArrayRef) -> Result<ArrayRef> {
    let empty = new_empty_array(array.data_type());
    Ok(concat(&[array.as_ref(), empty.as_ref()])?)
}

fn compact_byte_view_array<T: ByteViewType>(
    array: &GenericByteViewArray<T>,
    min_bytes: usize,
) -> Option<ArrayRef> {
    let mem = array.get_array_memory_size();
    if mem < min_bytes {
        return None;
    }
    let live = array
        .total_buffer_bytes_used()
        .saturating_add(array.len().saturating_mul(size_of::<u128>()))
        .saturating_add(null_bytes_for(array));
    if mem <= live.saturating_mul(2) {
        return None;
    }
    let gc = array.gc();
    // If all remaining views are inline (`data_buffers` empty) and `views`
    // itself is a small slice of a large parent views buffer, detach `views`.
    if gc.data_buffers().is_empty()
        && gc.views().inner().len()
            > gc.len().saturating_mul(size_of::<u128>()).saturating_mul(2)
    {
        let tight_views = ScalarBuffer::from(gc.views().to_vec());
        // SAFETY: `tight_views` contains the exact validated inline views from
        // `gc`, with no out-of-line data buffers and matching null buffer.
        let detached = unsafe {
            GenericByteViewArray::<T>::new_unchecked(
                tight_views,
                vec![],
                gc.nulls().cloned(),
            )
        };
        return Some(Arc::new(detached));
    }
    Some(Arc::new(gc))
}

fn compact_list_array<O: OffsetSizeTrait>(
    array: &ArrayRef,
    list: &GenericListArray<O>,
    min_bytes: usize,
) -> Result<Option<ArrayRef>> {
    let mut current: Option<ArrayRef> = None;
    let offsets = list.value_offsets();
    let start = offsets[0].as_usize();
    let end = offsets[list.len()].as_usize();
    let is_sliced = start > 0 || end < list.values().len();
    if is_sliced {
        let mem = array.get_array_memory_size();
        let live = estimated_live_bytes(array.as_ref());
        if mem > live.saturating_mul(2) {
            current = Some(compact_via_concat(array)?);
        }
    }
    let active_ref = current.as_ref().unwrap_or(array);
    let active_list = active_ref.as_list::<O>();
    // `concat` does not GC nested `Utf8View`/`BinaryView` data buffers, so
    // recurse into the list's values array when it may still retain dead bytes.
    if let Some(compacted_values) = compact_sparse_array(active_list.values(), min_bytes)?
    {
        let (DataType::List(field) | DataType::LargeList(field)) =
            active_list.data_type()
        else {
            unreachable!()
        };
        let rebuilt = GenericListArray::<O>::try_new(
            Arc::clone(field),
            active_list.offsets().clone(),
            compacted_values,
            active_list.nulls().cloned(),
        )?;
        return Ok(Some(Arc::new(rebuilt)));
    }
    Ok(current)
}

/// Compact `array` if its backing buffers hold at least `min_bytes` and exceed
/// `2x` its live footprint (e.g. a small slice of a large `Utf8`/`List`/`Map`
/// batch from hash repartitioning or a filtered `Struct<Utf8View>`).
///
/// Returns `Ok(None)` when `array` is already dense or below `min_bytes`.
fn compact_sparse_array(array: &ArrayRef, min_bytes: usize) -> Result<Option<ArrayRef>> {
    let mem = array.get_array_memory_size();
    if array.is_empty() || mem < min_bytes {
        return Ok(None);
    }
    match array.data_type() {
        DataType::Utf8View => Ok(compact_byte_view_array::<StringViewType>(
            array.as_string_view(),
            min_bytes,
        )),
        DataType::BinaryView => Ok(compact_byte_view_array::<BinaryViewType>(
            array.as_binary_view(),
            min_bytes,
        )),
        DataType::Utf8
        | DataType::LargeUtf8
        | DataType::Binary
        | DataType::LargeBinary
        | DataType::Boolean
        | DataType::FixedSizeBinary(_) => {
            let live = estimated_live_bytes(array.as_ref());
            if mem > live.saturating_mul(2) {
                Ok(Some(compact_via_concat(array)?))
            } else {
                Ok(None)
            }
        }
        dt if dt.primitive_width().is_some() => {
            let live = estimated_live_bytes(array.as_ref());
            if mem > live.saturating_mul(2) {
                Ok(Some(compact_via_concat(array)?))
            } else {
                Ok(None)
            }
        }
        DataType::Struct(fields) => {
            let s = array.as_struct();
            let mut changed = false;
            let mut new_cols = Vec::with_capacity(s.num_columns());
            for col in s.columns() {
                if let Some(compacted) = compact_sparse_array(col, min_bytes)? {
                    changed = true;
                    new_cols.push(compacted);
                } else {
                    new_cols.push(Arc::clone(col));
                }
            }
            if changed {
                let rebuilt =
                    StructArray::try_new(fields.clone(), new_cols, s.nulls().cloned())?;
                Ok(Some(Arc::new(rebuilt)))
            } else {
                Ok(None)
            }
        }
        DataType::List(_) => {
            compact_list_array::<i32>(array, array.as_list::<i32>(), min_bytes)
        }
        DataType::LargeList(_) => {
            compact_list_array::<i64>(array, array.as_list::<i64>(), min_bytes)
        }
        DataType::Map(field, ordered) => {
            let map = array.as_map();
            let mut current: Option<ArrayRef> = None;
            let offsets = map.value_offsets();
            let start = usize::try_from(offsets[0]).unwrap_or(0);
            let end = usize::try_from(offsets[map.len()]).unwrap_or(start);
            if start > 0 || end < map.entries().len() {
                let live = estimated_live_bytes(array.as_ref());
                if mem > live.saturating_mul(2) {
                    current = Some(compact_via_concat(array)?);
                }
            }
            let active_ref = current.as_ref().unwrap_or(array);
            let active_map = active_ref.as_map();
            let entries_ref: ArrayRef = Arc::new(active_map.entries().clone());
            if let Some(compacted_entries) =
                compact_sparse_array(&entries_ref, min_bytes)?
            {
                let rebuilt = MapArray::try_new(
                    Arc::clone(field),
                    active_map.offsets().clone(),
                    compacted_entries.as_struct().clone(),
                    active_map.nulls().cloned(),
                    *ordered,
                )?;
                return Ok(Some(Arc::new(rebuilt)));
            }
            Ok(current)
        }
        _ => Ok(None),
    }
}

/// Compact sparse generic-path columns in `batch` before pushing into
/// `BatchCoalescer` so small slices of large parent arrays do not inflate
/// `GenericInProgressArray::size()` or pin parent buffers downstream on a
/// single-slice flush.
fn compact_sparse_generic_columns(
    batch: RecordBatch,
    min_bytes: usize,
) -> Result<RecordBatch> {
    let schema = batch.schema();
    let mut new_columns: Option<Vec<ArrayRef>> = None;
    for (i, (field, col)) in schema.fields().iter().zip(batch.columns()).enumerate() {
        if is_specialized_coalesce_type(field.data_type()) {
            continue;
        }
        if let Some(compacted) = compact_sparse_array(col, min_bytes)? {
            let cols = new_columns.get_or_insert_with(|| batch.columns().to_vec());
            cols[i] = compacted;
        }
    }
    match new_columns {
        Some(cols) => Ok(RecordBatch::try_new(schema, cols)?),
        None => Ok(batch),
    }
}

/// Concatenate multiple [`RecordBatch`]es and apply a limit
///
/// See [`BatchCoalescer`] for more details on how this works.
#[derive(Debug)]
pub struct LimitedBatchCoalescer {
    /// The arrow structure that builds the output batches
    inner: BatchCoalescer,
    /// Completed batches drained from `inner` so `inner.size()` reflects only
    /// the currently buffered in-progress tail.
    completed_batches: VecDeque<RecordBatch>,
    /// Preallocated fixed-slot capacity for `target_batch_size` rows,
    /// subtracted from `inner.size()` before comparing against
    /// `max_batch_bytes`.
    fixed_slot_baseline: usize,
    /// True if any top-level schema column uses Arrow's `GenericInProgressArray`.
    has_generic_columns: bool,
    /// Total number of rows returned so far
    total_rows: usize,
    /// Limit: maximum number of rows to fetch, `None` means fetch all rows
    fetch: Option<usize>,
    /// Soft post-push buffered payload byte threshold before flushing an
    /// in-progress batch early. `None` disables byte-based flushing; `Some(0)`
    /// flushes on every non-empty push.
    max_batch_bytes: Option<usize>,
    /// Indicates if the coalescer is finished
    finished: bool,
}

/// Status returned by [`LimitedBatchCoalescer::push_batch`]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum PushBatchStatus {
    /// The limit has **not** been reached, and more batches can be pushed
    Continue,
    /// The limit **has** been reached after processing this batch
    /// The caller should call [`LimitedBatchCoalescer::finish`]
    /// to flush any buffered rows and stop pushing more batches.
    LimitReached,
}

impl LimitedBatchCoalescer {
    /// Create a new `LimitedBatchCoalescer`
    ///
    /// Buffers incoming batches until either `target_batch_size` rows are
    /// reached or buffered payload bytes (excluding preallocated fixed-slot
    /// capacity) reach the soft post-push byte threshold (defaulting to
    /// [`DEFAULT_MAX_COALESCE_BATCH_BYTES`]).
    ///
    /// # Arguments
    /// - `schema` - the schema of the output batches
    /// - `target_batch_size` - target number of rows for each output batch
    ///   (flushed earlier if `fetch` or `max_batch_bytes` is reached)
    /// - `fetch` - the maximum number of rows to fetch, `None` means fetch all rows
    pub fn new(
        schema: SchemaRef,
        target_batch_size: usize,
        fetch: Option<usize>,
    ) -> Self {
        let fixed_slot_baseline = fixed_slot_baseline_bytes(&schema, target_batch_size);
        let has_generic_columns = schema
            .fields()
            .iter()
            .any(|f| !is_specialized_coalesce_type(f.data_type()));
        Self {
            inner: BatchCoalescer::new(schema, target_batch_size)
                .with_biggest_coalesce_batch_size(Some(target_batch_size / 2)),
            completed_batches: VecDeque::new(),
            fixed_slot_baseline,
            has_generic_columns,
            total_rows: 0,
            fetch,
            max_batch_bytes: Some(DEFAULT_MAX_COALESCE_BATCH_BYTES),
            finished: false,
        }
    }

    /// Override the soft post-push buffered payload byte threshold before
    /// flushing an in-progress batch early.
    ///
    /// - `None` disables byte-based flushing (flush strictly by row count).
    /// - `Some(0)` flushes the in-progress buffer on every non-empty push.
    pub fn with_max_batch_bytes(mut self, max_batch_bytes: Option<usize>) -> Self {
        self.max_batch_bytes = max_batch_bytes;
        self
    }

    /// Return the schema of the output batches
    pub fn schema(&self) -> SchemaRef {
        self.inner.schema()
    }

    fn drain_inner_completed(&mut self) {
        while let Some(batch) = self.inner.next_completed_batch() {
            self.completed_batches.push_back(batch);
        }
    }

    /// Pushes the next [`RecordBatch`] into the coalescer and returns its status.
    ///
    /// # Arguments
    /// * `batch` - The [`RecordBatch`] to append.
    ///
    /// # Returns
    /// * [`PushBatchStatus::Continue`] - More batches can still be pushed.
    /// * [`PushBatchStatus::LimitReached`] - The row limit was reached after processing
    ///   this batch. The caller should call [`Self::finish`] before retrieving the
    ///   remaining buffered batches.
    ///
    /// # Errors
    /// Returns an error if called after [`Self::finish`] or if the internal push
    /// operation fails.
    pub fn push_batch(&mut self, batch: RecordBatch) -> Result<PushBatchStatus> {
        assert_or_internal_err!(
            !self.finished,
            "LimitedBatchCoalescer: cannot push batch after finish"
        );

        // if we are at the limit, return LimitReached
        if let Some(fetch) = self.fetch {
            // limit previously reached
            if self.total_rows >= fetch {
                return Ok(PushBatchStatus::LimitReached);
            }

            // limit now reached
            if self.total_rows + batch.num_rows() >= fetch {
                // Limit is reached
                let remaining_rows = fetch - self.total_rows;
                debug_assert!(remaining_rows > 0);

                let batch_head = batch.slice(0, remaining_rows);
                self.total_rows += batch_head.num_rows();
                self.inner.push_batch(batch_head)?;
                self.drain_inner_completed();
                return Ok(PushBatchStatus::LimitReached);
            }
        }

        // Compact sparse generic-path slices (e.g. repartitioned Utf8/List/Map
        // or filtered Struct<Utf8View>) before buffering so parent buffers are
        // released instead of prematurely tripping the byte cap on a single slice.
        let batch = if let Some(max_bytes) = self.max_batch_bytes
            && max_bytes > 0
            && self.has_generic_columns
        {
            let min_bytes = (max_bytes / 16).clamp(1, 64 * 1024);
            compact_sparse_generic_columns(batch, min_bytes)?
        } else {
            batch
        };

        // Limit not reached, push the entire batch
        self.total_rows += batch.num_rows();
        self.inner.push_batch(batch)?;
        self.drain_inner_completed();

        // Now that `inner` holds no completed batches, `inner.size()` reflects
        // only the in-progress tail. Subtract preallocated fixed-slot capacity
        // so wide schemas do not flush on empty slots.
        if let Some(max_bytes) = self.max_batch_bytes
            && self.inner.get_buffered_rows() > 0
            && self.inner.size().saturating_sub(self.fixed_slot_baseline) >= max_bytes
        {
            self.inner.finish_buffered_batch()?;
            self.drain_inner_completed();
        }

        Ok(PushBatchStatus::Continue)
    }

    /// Return true if there is no data buffered
    pub fn is_empty(&self) -> bool {
        self.completed_batches.is_empty() && self.inner.is_empty()
    }

    /// Complete the current buffered batch and finish the coalescer
    ///
    /// Any subsequent calls to `push_batch()` will return an Err
    pub fn finish(&mut self) -> Result<()> {
        self.inner.finish_buffered_batch()?;
        self.drain_inner_completed();
        self.finished = true;
        Ok(())
    }

    pub(crate) fn is_finished(&self) -> bool {
        self.finished
    }

    /// Return the next completed batch, if any
    pub fn next_completed_batch(&mut self) -> Option<RecordBatch> {
        self.completed_batches.pop_front()
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::ops::Range;
    use std::sync::Arc;

    use arrow::array::UInt32Array;
    use arrow::compute::concat_batches;
    use arrow::datatypes::{DataType, Field, Schema};

    #[test]
    fn test_coalesce() {
        let batch = uint32_batch(0..8);
        Test::new()
            .with_batches(std::iter::repeat_n(batch, 10))
            // expected output is batches of exactly 21 rows (except for the final batch)
            .with_target_batch_size(21)
            .with_expected_output_sizes(vec![21, 21, 21, 17])
            .run()
    }

    #[test]
    fn test_coalesce_with_fetch_larger_than_input_size() {
        let batch = uint32_batch(0..8);
        Test::new()
            .with_batches(std::iter::repeat_n(batch, 10))
            // input is 10 batches x 8 rows (80 rows) with fetch limit of 100
            // expected to behave the same as `test_concat_batches`
            .with_target_batch_size(21)
            .with_fetch(Some(100))
            .with_expected_output_sizes(vec![21, 21, 21, 17])
            .run();
    }

    #[test]
    fn test_coalesce_with_fetch_less_than_input_size() {
        let batch = uint32_batch(0..8);
        Test::new()
            .with_batches(std::iter::repeat_n(batch, 10))
            // input is 10 batches x 8 rows (80 rows) with fetch limit of 50
            .with_target_batch_size(21)
            .with_fetch(Some(50))
            .with_expected_output_sizes(vec![21, 21, 8])
            .run();
    }

    #[test]
    fn test_coalesce_with_fetch_less_than_target_and_no_remaining_rows() {
        let batch = uint32_batch(0..8);
        Test::new()
            .with_batches(std::iter::repeat_n(batch, 10))
            // input is 10 batches x 8 rows (80 rows) with fetch limit of 48
            .with_target_batch_size(24)
            .with_fetch(Some(48))
            .with_expected_output_sizes(vec![24, 24])
            .run();
    }

    #[test]
    fn test_coalesce_with_fetch_less_target_batch_size() {
        let batch = uint32_batch(0..8);
        Test::new()
            .with_batches(std::iter::repeat_n(batch, 10))
            // input is 10 batches x 8 rows (80 rows) with fetch limit of 10
            .with_target_batch_size(21)
            .with_fetch(Some(10))
            .with_expected_output_sizes(vec![10])
            .run();
    }

    #[test]
    fn test_coalesce_single_large_batch_over_fetch() {
        let large_batch = uint32_batch(0..100);
        Test::new()
            .with_batch(large_batch)
            .with_target_batch_size(20)
            .with_fetch(Some(7))
            .with_expected_output_sizes(vec![7])
            .run()
    }

    /// Test for [`LimitedBatchCoalescer`]
    ///
    /// Pushes the input batches to the coalescer and verifies that the resulting
    /// batches have the expected number of rows and contents.
    #[derive(Debug, Clone, Default)]
    struct Test {
        /// Batches to feed to the coalescer. Tests must have at least one
        /// schema
        input_batches: Vec<RecordBatch>,
        /// Expected output sizes of the resulting batches
        expected_output_sizes: Vec<usize>,
        /// target batch size
        target_batch_size: usize,
        /// Fetch (limit)
        fetch: Option<usize>,
    }

    impl Test {
        fn new() -> Self {
            Self::default()
        }

        /// Set the target batch size
        fn with_target_batch_size(mut self, target_batch_size: usize) -> Self {
            self.target_batch_size = target_batch_size;
            self
        }

        /// Set the fetch (limit)
        fn with_fetch(mut self, fetch: Option<usize>) -> Self {
            self.fetch = fetch;
            self
        }

        /// Extend the input batches with `batch`
        fn with_batch(mut self, batch: RecordBatch) -> Self {
            self.input_batches.push(batch);
            self
        }

        /// Extends the input batches with `batches`
        fn with_batches(
            mut self,
            batches: impl IntoIterator<Item = RecordBatch>,
        ) -> Self {
            self.input_batches.extend(batches);
            self
        }

        /// Extends `sizes` to expected output sizes
        fn with_expected_output_sizes(
            mut self,
            sizes: impl IntoIterator<Item = usize>,
        ) -> Self {
            self.expected_output_sizes.extend(sizes);
            self
        }

        /// Runs the test -- see documentation on [`Test`] for details
        fn run(self) {
            let Self {
                input_batches,
                target_batch_size,
                fetch,
                expected_output_sizes,
            } = self;

            let schema = input_batches[0].schema();

            // create a single large input batch for output comparison
            let single_input_batch = concat_batches(&schema, &input_batches).unwrap();

            let mut coalescer =
                LimitedBatchCoalescer::new(Arc::clone(&schema), target_batch_size, fetch);

            let mut output_batches = vec![];
            for batch in input_batches {
                match coalescer.push_batch(batch).unwrap() {
                    PushBatchStatus::Continue => {
                        // continue pushing batches
                    }
                    PushBatchStatus::LimitReached => {
                        break;
                    }
                }
            }
            coalescer.finish().unwrap();
            while let Some(batch) = coalescer.next_completed_batch() {
                output_batches.push(batch);
            }

            let actual_output_sizes: Vec<usize> =
                output_batches.iter().map(|b| b.num_rows()).collect();
            assert_eq!(
                expected_output_sizes, actual_output_sizes,
                "Unexpected number of rows in output batches\n\
                Expected\n{expected_output_sizes:#?}\nActual:{actual_output_sizes:#?}"
            );

            // make sure we got the expected number of output batches and content
            let mut starting_idx = 0;
            assert_eq!(expected_output_sizes.len(), output_batches.len());
            for (i, (expected_size, batch)) in
                expected_output_sizes.iter().zip(output_batches).enumerate()
            {
                assert_eq!(
                    *expected_size,
                    batch.num_rows(),
                    "Unexpected number of rows in Batch {i}"
                );

                // compare the contents of the batch (using `==` compares the
                // underlying memory layout too)
                let expected_batch =
                    single_input_batch.slice(starting_idx, *expected_size);
                let batch_strings = batch_to_pretty_strings(&batch);
                let expected_batch_strings = batch_to_pretty_strings(&expected_batch);
                let batch_strings = batch_strings.lines().collect::<Vec<_>>();
                let expected_batch_strings =
                    expected_batch_strings.lines().collect::<Vec<_>>();
                assert_eq!(
                    expected_batch_strings, batch_strings,
                    "Unexpected content in Batch {i}:\
                    \n\nExpected:\n{expected_batch_strings:#?}\n\nActual:\n{batch_strings:#?}"
                );
                starting_idx += *expected_size;
            }
        }
    }

    /// Return a batch of  UInt32 with the specified range
    fn uint32_batch(range: Range<u32>) -> RecordBatch {
        let schema =
            Arc::new(Schema::new(vec![Field::new("c0", DataType::UInt32, false)]));

        RecordBatch::try_new(
            Arc::clone(&schema),
            vec![Arc::new(UInt32Array::from_iter_values(range))],
        )
        .unwrap()
    }

    fn batch_to_pretty_strings(batch: &RecordBatch) -> String {
        arrow::util::pretty::pretty_format_batches(std::slice::from_ref(batch))
            .unwrap()
            .to_string()
    }

    #[test]
    fn test_coalesce_flushes_early_when_byte_cap_reached() {
        let schema = Arc::new(Schema::new(vec![Field::new(
            "s",
            DataType::Utf8View,
            false,
        )]));
        // Each batch holds 64 KiB of out-of-line string payload (64 rows x 1 KiB).
        // With a 256 KiB payload cap (well above the 128 KiB preallocated slot
        // baseline), push 1 must NOT flush, and pushing 12 batches (~768 KiB)
        // must flush multiple times well before target_batch_size = 8192.
        let wide_val = "a".repeat(1024);
        let make_batch = |rows: usize| {
            let arr = arrow::array::StringViewArray::from(vec![wide_val.as_str(); rows]);
            RecordBatch::try_new(Arc::clone(&schema), vec![Arc::new(arr)]).unwrap()
        };

        let mut coalescer = LimitedBatchCoalescer::new(Arc::clone(&schema), 8192, None)
            .with_max_batch_bytes(Some(256 * 1024));
        assert_eq!(
            coalescer.push_batch(make_batch(64)).unwrap(),
            PushBatchStatus::Continue
        );
        assert!(
            coalescer.next_completed_batch().is_none(),
            "first 64 KiB payload push must stay buffered below 256 KiB cap"
        );

        let mut outputs = Vec::new();
        let mut max_buffered_rows = coalescer.inner.get_buffered_rows();
        for _ in 1..12 {
            assert_eq!(
                coalescer.push_batch(make_batch(64)).unwrap(),
                PushBatchStatus::Continue
            );
            max_buffered_rows =
                max_buffered_rows.max(coalescer.inner.get_buffered_rows());
            while let Some(b) = coalescer.next_completed_batch() {
                outputs.push(b);
            }
        }
        coalescer.finish().unwrap();
        while let Some(b) = coalescer.next_completed_batch() {
            outputs.push(b);
        }

        let total_rows: usize = outputs.iter().map(RecordBatch::num_rows).sum();
        assert_eq!(total_rows, 12 * 64);
        assert!(
            outputs.len() >= 3,
            "expected multiple byte-capped flushes, got {}",
            outputs.len()
        );
        assert!(
            max_buffered_rows < 12 * 64,
            "byte cap should flush before buffering all rows (max buffered={max_buffered_rows})"
        );
    }

    #[test]
    fn test_coalesce_byte_cap_disabled_buffers_to_target_rows() {
        let schema = Arc::new(Schema::new(vec![Field::new(
            "s",
            DataType::Utf8View,
            false,
        )]));
        // Push 20 MiB of string payload (> 16 MiB default cap) across 20 batches
        // while staying well below target_batch_size = 8192. With `None`, zero
        // batches should complete before `finish()`.
        let wide_val = "b".repeat(1024 * 1024);
        let make_batch = || {
            let arr = arrow::array::StringViewArray::from(vec![wide_val.as_str(); 1]);
            RecordBatch::try_new(Arc::clone(&schema), vec![Arc::new(arr)]).unwrap()
        };

        let mut coalescer = LimitedBatchCoalescer::new(Arc::clone(&schema), 8192, None)
            .with_max_batch_bytes(None);
        for _ in 0..20 {
            coalescer.push_batch(make_batch()).unwrap();
            assert!(
                coalescer.next_completed_batch().is_none(),
                "disabled cap must not flush >16 MiB below row target"
            );
        }
        coalescer.finish().unwrap();
        let batch = coalescer.next_completed_batch().unwrap();
        assert_eq!(batch.num_rows(), 20);
        assert!(coalescer.next_completed_batch().is_none());
    }

    #[test]
    fn test_coalesce_wide_schema_preallocated_slots_do_not_trigger_one_row_flushes() {
        // 128 nullable Utf8View columns preallocate ~16.1 MiB of empty views +
        // null bitmaps at target_batch_size = 8192. Empty/inline strings carry
        // zero growing payload and must coalesce without triggering 1-row flushes.
        let view_fields: Vec<Field> = (0..128)
            .map(|i| Field::new(format!("v{i}"), DataType::Utf8View, true))
            .collect();
        let view_schema = Arc::new(Schema::new(view_fields));
        let make_view_batch = |rows: usize| {
            let cols: Vec<ArrayRef> = (0..128)
                .map(|_| {
                    Arc::new(arrow::array::StringViewArray::from(vec!["short"; rows]))
                        as ArrayRef
                })
                .collect();
            RecordBatch::try_new(Arc::clone(&view_schema), cols).unwrap()
        };
        let mut view_coalescer =
            LimitedBatchCoalescer::new(Arc::clone(&view_schema), 8192, None);
        for _ in 0..10 {
            view_coalescer.push_batch(make_view_batch(10)).unwrap();
            assert!(
                view_coalescer.next_completed_batch().is_none(),
                "128-column Utf8View schema must not flush early on preallocated slots"
            );
        }
        view_coalescer.finish().unwrap();
        let out = view_coalescer.next_completed_batch().unwrap();
        assert_eq!(out.num_rows(), 100);
        assert!(view_coalescer.next_completed_batch().is_none());

        // 256 Int64 columns similarly preallocate 16 MiB of fixed slots.
        let int_fields: Vec<Field> = (0..256)
            .map(|i| Field::new(format!("i{i}"), DataType::Int64, true))
            .collect();
        let int_schema = Arc::new(Schema::new(int_fields));
        let make_int_batch = |rows: usize| {
            let cols: Vec<ArrayRef> = (0..256)
                .map(|_| {
                    Arc::new(arrow::array::Int64Array::from_iter_values(0..rows as i64))
                        as ArrayRef
                })
                .collect();
            RecordBatch::try_new(Arc::clone(&int_schema), cols).unwrap()
        };
        let mut int_coalescer =
            LimitedBatchCoalescer::new(Arc::clone(&int_schema), 8192, None);
        for _ in 0..10 {
            int_coalescer.push_batch(make_int_batch(10)).unwrap();
            assert!(
                int_coalescer.next_completed_batch().is_none(),
                "256-column Int64 schema must not flush early on preallocated slots"
            );
        }
        int_coalescer.finish().unwrap();
        let out = int_coalescer.next_completed_batch().unwrap();
        assert_eq!(out.num_rows(), 100);
        assert!(int_coalescer.next_completed_batch().is_none());
    }

    #[test]
    fn test_coalesce_sparse_utf8_slice_compacts_instead_of_pinning_parent() {
        // Simulate RepartitionExec splitting a 20 MiB Utf8 batch (8,192 rows x
        // 2,560 B) into 16 x 512-row slices (~1.25 MiB live each). Each slice
        // must be compacted before buffering so it neither flushes early on a
        // single slice nor pins the 20 MiB parent array downstream.
        let schema = Arc::new(Schema::new(vec![Field::new("s", DataType::Utf8, false)]));
        let row_val = "u".repeat(2560);
        let full_arr = arrow::array::StringArray::from(vec![row_val.as_str(); 8192]);
        let parent_bytes = full_arr.get_array_memory_size();
        assert!(parent_bytes > DEFAULT_MAX_COALESCE_BATCH_BYTES);
        let full_batch =
            RecordBatch::try_new(Arc::clone(&schema), vec![Arc::new(full_arr)]).unwrap();

        let mut coalescer = LimitedBatchCoalescer::new(Arc::clone(&schema), 8192, None);
        // Push 2 slices (2 x 1.25 MiB = 2.5 MiB live << 16 MiB default cap).
        for i in 0..2 {
            coalescer
                .push_batch(full_batch.slice(i * 512, 512))
                .unwrap();
            assert!(
                coalescer.next_completed_batch().is_none(),
                "sparse Utf8 slice {i} should compact and stay buffered below 16 MiB"
            );
        }
        coalescer.finish().unwrap();
        let out = coalescer.next_completed_batch().unwrap();
        assert_eq!(out.num_rows(), 1024);
        assert!(
            out.get_array_memory_size() < 4 * 1024 * 1024,
            "compacted output should drop 20 MiB parent (got {} bytes)",
            out.get_array_memory_size()
        );
    }

    #[test]
    fn test_coalesce_sparse_struct_utf8view_compacts_instead_of_pinning_parent() {
        // Simulate FilterExec selecting 64 rows from an 8,192-row Struct<Utf8View>
        // backed by 20 MiB of string view buffers. Compaction must GC the nested
        // StringViewArray so the batch stays buffered and releases the 20 MiB parent.
        let inner_fields = arrow::datatypes::Fields::from(vec![Field::new(
            "s",
            DataType::Utf8View,
            false,
        )]);
        let schema = Arc::new(Schema::new(vec![Field::new(
            "st",
            DataType::Struct(inner_fields.clone()),
            false,
        )]));
        let row_val = "v".repeat(2560);
        let full_view = arrow::array::StringViewArray::from(vec![row_val.as_str(); 8192]);
        assert!(full_view.get_array_memory_size() > DEFAULT_MAX_COALESCE_BATCH_BYTES);
        let full_struct =
            StructArray::try_new(inner_fields, vec![Arc::new(full_view)], None).unwrap();
        let full_batch =
            RecordBatch::try_new(Arc::clone(&schema), vec![Arc::new(full_struct)])
                .unwrap();

        let mut mask_vals = vec![false; 8192];
        for v in mask_vals.iter_mut().take(64) {
            *v = true;
        }
        let mask = arrow::array::BooleanArray::from(mask_vals);
        let filtered = arrow::compute::filter_record_batch(&full_batch, &mask).unwrap();
        assert!(
            filtered.get_array_memory_size() > DEFAULT_MAX_COALESCE_BATCH_BYTES,
            "filtered Struct<Utf8View> retains parent buffers prior to compaction"
        );

        let mut coalescer = LimitedBatchCoalescer::new(Arc::clone(&schema), 8192, None);
        coalescer.push_batch(filtered).unwrap();
        assert!(
            coalescer.next_completed_batch().is_none(),
            "sparse Struct<Utf8View> must compact instead of flushing on 1 push"
        );
        coalescer.finish().unwrap();
        let out = coalescer.next_completed_batch().unwrap();
        assert_eq!(out.num_rows(), 64);
        assert!(
            out.get_array_memory_size() < 1024 * 1024,
            "compacted Struct<Utf8View> should drop 20 MiB parent (got {} bytes)",
            out.get_array_memory_size()
        );
    }

    #[test]
    fn test_coalesce_target_crossing_push_flushes_over_cap_wide_tail() {
        // Buffer 4,096 tiny rows, then push 8,192 wide LargeUtf8 rows (4 KiB/row
        // = 32 MiB). That single push completes one 8,192-row batch AND leaves a
        // 4,096-row / 16 MiB+ wide tail. Draining completed batches first ensures
        // the wide tail is also flushed immediately without extra input or EOF.
        let schema = Arc::new(Schema::new(vec![Field::new(
            "s",
            DataType::LargeUtf8,
            false,
        )]));
        let small = RecordBatch::try_new(
            Arc::clone(&schema),
            vec![Arc::new(arrow::array::LargeStringArray::from(vec![
                "x";
                4096
            ]))],
        )
        .unwrap();
        let wide_val = "w".repeat(5 * 1024);
        let wide = RecordBatch::try_new(
            Arc::clone(&schema),
            vec![Arc::new(arrow::array::LargeStringArray::from(vec![
                wide_val
                    .as_str(
                    );
                8192
            ]))],
        )
        .unwrap();

        let mut coalescer = LimitedBatchCoalescer::new(Arc::clone(&schema), 8192, None);
        coalescer.push_batch(small).unwrap();
        assert!(coalescer.next_completed_batch().is_none());

        coalescer.push_batch(wide).unwrap();
        let first = coalescer
            .next_completed_batch()
            .expect("target-crossing batch must be ready");
        assert_eq!(first.num_rows(), 8192);
        let tail = coalescer
            .next_completed_batch()
            .expect("over-cap wide tail must be flushed immediately without extra input");
        assert_eq!(tail.num_rows(), 4096);
        assert!(coalescer.next_completed_batch().is_none());
        assert!(coalescer.is_empty());
    }
}
