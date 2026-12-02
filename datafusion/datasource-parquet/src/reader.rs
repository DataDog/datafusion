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

//! [`ParquetFileReaderFactory`] and [`DefaultParquetFileReaderFactory`] for
//! low level control of parquet file readers

use crate::ParquetMetricSet;
use crate::metadata::DFParquetMetadata;
use bytes::Bytes;
use datafusion_common::HashMap;
use datafusion_datasource::PartitionedFile;
use datafusion_execution::cache::cache_manager::FileMetadata;
use datafusion_execution::cache::cache_manager::FileMetadataCache;

use futures::future::BoxFuture;
use futures::{FutureExt, StreamExt, TryFutureExt, TryStreamExt};
use object_store::{ObjectStore, ObjectStoreExt};
use parquet::arrow::arrow_reader::ArrowReaderOptions;
use parquet::arrow::async_reader::AsyncFileReader;
use parquet::errors::ParquetError;
use parquet::file::metadata::ParquetMetaData;
use std::any::Any;
use std::fmt::Debug;
use std::future::Future;
use std::ops::Range;
use std::sync::Arc;

/// Byte-gap threshold for coalescing adjacent range requests, matching
/// `object_store::OBJECT_STORE_COALESCE_DEFAULT`.
pub(crate) const COALESCE_RANGE_THRESHOLD: u64 = 1024 * 1024;

/// Maximum span (in bytes) of a single coalesced range fetch. Ranges whose
/// merged span would exceed this limit are fetched separately instead of
/// chained together across gaps; an oversized single requested range still
/// runs solo as a 1-range fetch.
const MAX_COALESCED_RANGE_BYTES: u64 = 8 * 1024 * 1024;

/// Maximum number of concurrent range fetches per `get_byte_ranges` call,
/// matching `object_store`'s default `ObjectStore::get_ranges` concurrency.
const MAX_CONCURRENT_RANGE_FETCHES: usize = 10;

/// Interface for reading Apache Parquet files.
///
/// The combined implementations of [`ParquetFileReaderFactory`] and
/// [`AsyncFileReader`] can be used to provide custom data access operations
/// such as pre-cached metadata, I/O coalescing, etc.
///
/// See [`DefaultParquetFileReaderFactory`] for a simple implementation.
pub trait ParquetFileReaderFactory: Debug + Send + Sync + 'static {
    /// Provides an `AsyncFileReader` for reading data from a parquet file specified
    ///
    /// # Notes
    ///
    /// If the resulting [`AsyncFileReader`]  returns `ParquetMetaData` without
    /// page index information, the reader will load it on demand. Thus it is important
    /// to ensure that the returned `ParquetMetaData` has the necessary information
    /// if you wish to avoid a subsequent I/O
    ///
    /// # Arguments
    /// * partition_index - Index of the partition (for reporting metrics)
    /// * file - The file to be read
    /// * metadata_size_hint - If specified, the first IO reads this many bytes from the footer
    /// * metrics - Parquet metric handles selected by the opener
    fn create_reader(
        &self,
        partition_index: usize,
        partitioned_file: PartitionedFile,
        metadata_size_hint: Option<usize>,
        metrics: ParquetMetricSet,
    ) -> datafusion_common::Result<Box<dyn AsyncFileReader + Send>>;
}

/// Default implementation of [`ParquetFileReaderFactory`]
///
/// This implementation:
/// 1. Reads parquet directly from an underlying [`ObjectStore`] instance.
/// 2. Reads the footer and page metadata on demand.
/// 3. Does not cache metadata or coalesce I/O operations.
#[derive(Debug)]
pub struct DefaultParquetFileReaderFactory {
    store: Arc<dyn ObjectStore>,
}

impl DefaultParquetFileReaderFactory {
    /// Create a new `DefaultParquetFileReaderFactory`.
    pub fn new(store: Arc<dyn ObjectStore>) -> Self {
        Self { store }
    }
}

impl ParquetFileReaderFactory for DefaultParquetFileReaderFactory {
    fn create_reader(
        &self,
        _partition_index: usize,
        partitioned_file: PartitionedFile,
        metadata_size_hint: Option<usize>,
        metrics: ParquetMetricSet,
    ) -> datafusion_common::Result<Box<dyn AsyncFileReader + Send>> {
        let reader =
            ParquetFileReader::new(metrics, Arc::clone(&self.store), partitioned_file)
                .with_metadata_hint(metadata_size_hint);
        Ok(Box::new(reader))
    }
}

/// Implementation of [`ParquetFileReaderFactory`] supporting the caching of footer and page
/// metadata. Reads and updates the [`FileMetadataCache`] with the [`ParquetMetaData`] data.
///
/// [`ParquetFileReader::get_metadata`] forwards the [`parquet::file::metadata::PageIndexPolicy`] from
/// [`ArrowReaderOptions`] to [`DFParquetMetadata::fetch_metadata`], so callers such as the
/// parquet opener can skip page-index I/O during the initial metadata load.
#[derive(Debug)]
pub struct CachedParquetFileReaderFactory {
    store: Arc<dyn ObjectStore>,
    metadata_cache: Arc<FileMetadataCache>,
}

impl CachedParquetFileReaderFactory {
    pub fn new(
        store: Arc<dyn ObjectStore>,
        metadata_cache: Arc<FileMetadataCache>,
    ) -> Self {
        Self {
            store,
            metadata_cache,
        }
    }

    fn create_reader_with_metrics(
        &self,
        partitioned_file: PartitionedFile,
        metadata_size_hint: Option<usize>,
        metrics: ParquetMetricSet,
    ) -> datafusion_common::Result<Box<dyn AsyncFileReader + Send>> {
        let reader =
            ParquetFileReader::new(metrics, Arc::clone(&self.store), partitioned_file)
                .with_metadata_hint(metadata_size_hint)
                .with_metadata_cache(Some(Arc::clone(&self.metadata_cache)));

        Ok(Box::new(reader))
    }
}

/// Implements [`AsyncFileReader`] for a parquet file in object storage.
///
/// This implementation reads data directly from the underlying [`ObjectStore`]
/// on demand, as required, tracking the number of bytes read.
///
/// When configured via [`Self::with_metadata_cache`], [`Self::get_metadata`]
/// reads footer and page metadata from the cache when available and populates
/// the cache otherwise. Without a cache, metadata is fetched fresh on every call.
///
/// # Notes
///
/// This implementation does not coalesce I/O operations or cache bytes. Such
/// optimizations can be done either at the object store level or by providing
/// a custom implementation of [`ParquetFileReaderFactory`].
pub struct ParquetFileReader {
    file_metrics: ParquetMetricSet,
    store: Arc<dyn ObjectStore>,
    partitioned_file: PartitionedFile,
    metadata_cache: Option<Arc<FileMetadataCache>>,
    metadata_size_hint: Option<usize>,
}

impl ParquetFileReaderFactory for CachedParquetFileReaderFactory {
    fn create_reader(
        &self,
        _partition_index: usize,
        partitioned_file: PartitionedFile,
        metadata_size_hint: Option<usize>,
        metrics: ParquetMetricSet,
    ) -> datafusion_common::Result<Box<dyn AsyncFileReader + Send>> {
        self.create_reader_with_metrics(partitioned_file, metadata_size_hint, metrics)
    }
}

impl ParquetFileReader {
    /// Create a new `ParquetFileReader`.
    ///
    /// By default the reader has no [`FileMetadataCache`] and no metadata
    /// size hint, so metadata is fetched fresh on every call (as
    /// [`DefaultParquetFileReaderFactory`] does). Use
    /// [`Self::with_metadata_cache`] to read and populate a cache (as
    /// [`CachedParquetFileReaderFactory`] does), and
    /// [`Self::with_metadata_hint`] to set the size hint.
    pub(crate) fn new(
        file_metrics: ParquetMetricSet,
        store: Arc<dyn ObjectStore>,
        partitioned_file: PartitionedFile,
    ) -> Self {
        Self {
            file_metrics,
            store,
            partitioned_file,
            metadata_cache: None,
            metadata_size_hint: None,
        }
    }

    /// Returns the metrics tracked while reading this file.
    pub fn file_metrics(&self) -> &ParquetMetricSet {
        &self.file_metrics
    }

    /// Returns the file this reader is reading.
    pub fn partitioned_file(&self) -> &PartitionedFile {
        &self.partitioned_file
    }

    /// Set the [`FileMetadataCache`] for this reader
    pub fn with_metadata_cache(
        mut self,
        metadata_cache: Option<Arc<FileMetadataCache>>,
    ) -> Self {
        self.metadata_cache = metadata_cache;
        self
    }

    /// Set the metadata size hint for this reader.
    ///
    /// See [`DFParquetMetadata::with_metadata_size_hint`] for more details.
    pub fn with_metadata_hint(mut self, metadata_size_hint: Option<usize>) -> Self {
        self.metadata_size_hint = metadata_size_hint;
        self
    }
}

impl AsyncFileReader for ParquetFileReader {
    fn get_bytes(
        &mut self,
        range: Range<u64>,
    ) -> BoxFuture<'_, parquet::errors::Result<Bytes>> {
        let bytes_scanned = range.end - range.start;
        self.file_metrics.add_bytes_scanned(bytes_scanned as usize);
        self.store
            .get_range(&self.partitioned_file.object_meta.location, range)
            .map_err(|e| ParquetError::External(Box::new(e)))
            .boxed()
    }

    fn get_byte_ranges(
        &mut self,
        ranges: Vec<Range<u64>>,
    ) -> BoxFuture<'_, parquet::errors::Result<Vec<Bytes>>>
    where
        Self: Send,
    {
        if let Err(err) = validate_ranges(&ranges) {
            return futures::future::ready(Err(err)).boxed();
        }
        // `bytes_scanned` counts logical requested bytes (matching `get_bytes`),
        // not coalesced over-read gap bytes. Rejecting logical-total `usize`
        // overflow before mutating metrics or issuing fetches prevents wrapping
        // (e.g. `[0..u64::MAX, 0..1]` from a nonzero starting count).
        let Some(total) = ranges.iter().try_fold(0usize, |acc, r| {
            usize::try_from(r.end - r.start)
                .ok()
                .and_then(|n| acc.checked_add(n))
        }) else {
            return futures::future::ready(Err(ParquetError::General(
                "Total requested byte range length overflows usize".to_string(),
            )))
            .boxed();
        };
        self.file_metrics.add_bytes_scanned(total);
        async move {
            let store = &self.store;
            let location = &self.partitioned_file.object_meta.location;
            coalesce_ranges_checked(
                &ranges,
                |range| {
                    store
                        .get_range(location, range)
                        .map_err(|e| ParquetError::External(Box::new(e)))
                },
                COALESCE_RANGE_THRESHOLD,
                MAX_COALESCED_RANGE_BYTES,
            )
            .await
        }
        .boxed()
    }

    fn get_metadata<'a>(
        &'a mut self,
        options: Option<&'a ArrowReaderOptions>,
    ) -> BoxFuture<'a, parquet::errors::Result<Arc<ParquetMetaData>>> {
        let object_meta = self.partitioned_file.object_meta.clone();
        let metadata_cache = self.metadata_cache.clone();

        async move {
            #[cfg(feature = "parquet_encryption")]
            let file_decryption_properties = options
                .and_then(|o| o.file_decryption_properties())
                .map(Arc::clone);

            #[cfg(not(feature = "parquet_encryption"))]
            let file_decryption_properties = None;

            let page_index_policy = options.map(|o| o.column_index_policy());

            DFParquetMetadata::new(&self.store, &object_meta)
                .with_decryption_properties(file_decryption_properties)
                .with_file_metadata_cache(metadata_cache)
                .with_metadata_size_hint(self.metadata_size_hint)
                .with_page_index_policy(page_index_policy)
                .fetch_metadata()
                .await
                .map_err(|e| {
                    ParquetError::General(format!(
                        "Failed to fetch metadata for file {}: {e}",
                        object_meta.location,
                    ))
                })
        }
        .boxed()
    }
}

impl Drop for ParquetFileReader {
    fn drop(&mut self) {
        // Multiple ParquetFileReaders may run, so we set_total to avoid adding the total multiple times
        self.file_metrics
            .scan_efficiency_ratio
            .set_total(self.partitioned_file.object_meta.size as usize);
    }
}

/// Wrapper to implement [`FileMetadata`] for [`ParquetMetaData`].
pub struct CachedParquetMetaData(Arc<ParquetMetaData>);

impl CachedParquetMetaData {
    pub fn new(metadata: Arc<ParquetMetaData>) -> Self {
        Self(metadata)
    }

    pub fn parquet_metadata(&self) -> &Arc<ParquetMetaData> {
        &self.0
    }
}

impl FileMetadata for CachedParquetMetaData {
    fn as_any(&self) -> &dyn Any {
        self
    }

    fn memory_size(&self) -> usize {
        self.0.memory_size()
    }

    fn extra_info(&self) -> HashMap<String, String> {
        let page_index =
            self.0.column_index().is_some() && self.0.offset_index().is_some();
        HashMap::from([("page_index".to_owned(), page_index.to_string())])
    }
}

fn validate_ranges(ranges: &[Range<u64>]) -> parquet::errors::Result<()> {
    for range in ranges {
        if range.start > range.end {
            return Err(ParquetError::General(format!(
                "Invalid byte range: start ({}) > end ({})",
                range.start, range.end
            )));
        }
    }
    Ok(())
}

/// Coalesces nearby byte ranges into merged fetches with bounded span length,
/// bounded concurrency, and explicit bounds checks before slicing.
///
/// Unlike `object_store`'s default `ObjectStore::get_ranges` coalescer (which
/// clamps `end` to `buf.len()` without validating `start`), this helper returns
/// [`ParquetError::EOF`] whenever a coalesced fetch returns fewer bytes than
/// required to slice any requested range. Zero-length ranges (`start == end`)
/// are skipped during fetching and yield [`Bytes::new()`] at their original
/// positions.
async fn coalesce_ranges_checked<F, Fut>(
    ranges: &[Range<u64>],
    fetch: F,
    coalesce: u64,
    max_coalesced_range_bytes: u64,
) -> parquet::errors::Result<Vec<Bytes>>
where
    F: FnMut(Range<u64>) -> Fut,
    Fut: Future<Output = parquet::errors::Result<Bytes>>,
{
    if ranges.is_empty() {
        return Ok(Vec::new());
    }

    validate_ranges(ranges)?;

    let fetch_ranges = merge_ranges(ranges, coalesce, max_coalesced_range_bytes);
    if fetch_ranges.is_empty() {
        return Ok(vec![Bytes::new(); ranges.len()]);
    }

    let fetched: Vec<Bytes> = futures::stream::iter(fetch_ranges.iter().cloned())
        .map(fetch)
        .buffered(MAX_CONCURRENT_RANGE_FETCHES)
        .try_collect()
        .await?;

    ranges
        .iter()
        .map(|range| {
            if range.is_empty() {
                return Ok(Bytes::new());
            }

            let idx = fetch_ranges.partition_point(|v| v.start <= range.start) - 1;
            let fetch_range = &fetch_ranges[idx];
            let buf = &fetched[idx];

            let start =
                usize::try_from(range.start - fetch_range.start).map_err(|_| {
                    ParquetError::EOF(format!(
                        "Coalesced range start {} overflows usize for fetched range {:?}",
                        range.start, fetch_range
                    ))
                })?;
            let end = usize::try_from(range.end - fetch_range.start).map_err(|_| {
                ParquetError::EOF(format!(
                    "Coalesced range end {} overflows usize for fetched range {:?}",
                    range.end, fetch_range
                ))
            })?;
            if start > buf.len() || end > buf.len() {
                return Err(ParquetError::EOF(format!(
                    "Short read for range {range:?} within coalesced fetch \
                     {fetch_range:?}: got {} bytes, needed at least {end}",
                    buf.len()
                )));
            }
            Ok(buf.slice(start..end))
        })
        .collect()
}

/// Returns a sorted list of ranges covering every non-empty range in `ranges`,
/// merging adjacent ranges when they are separated by at most `coalesce` bytes
/// and the merged span stays within `max_coalesced_range_bytes`.
///
/// Zero-length ranges (`start == end`) are omitted. Any range already contained
/// within the current coalesced span is absorbed without growing the span. A
/// single requested range larger than `max_coalesced_range_bytes` is preserved
/// as a solo fetch.
fn merge_ranges(
    ranges: &[Range<u64>],
    coalesce: u64,
    max_coalesced_range_bytes: u64,
) -> Vec<Range<u64>> {
    let mut sorted: Vec<Range<u64>> =
        ranges.iter().filter(|r| !r.is_empty()).cloned().collect();
    if sorted.is_empty() {
        return Vec::new();
    }
    // Sort ascending by start, and descending by end on ties so any range with
    // the same start as an earlier range is wholly contained and absorbed.
    sorted.sort_unstable_by_key(|range| (range.start, std::cmp::Reverse(range.end)));

    let mut merged = Vec::with_capacity(sorted.len());
    let mut cur = sorted[0].clone();

    for next in sorted.into_iter().skip(1) {
        if next.end <= cur.end {
            continue;
        }
        if next.start <= cur.end.saturating_add(coalesce)
            && next.end.saturating_sub(cur.start) <= max_coalesced_range_bytes
        {
            cur.end = next.end;
        } else {
            merged.push(cur);
            cur = next;
        }
    }
    merged.push(cur);

    merged
}

#[cfg(test)]
mod tests {
    use super::*;
    use datafusion_physical_plan::metrics::ExecutionPlanMetricsSet;
    use futures::stream::BoxStream;
    use object_store::memory::InMemory;
    use object_store::path::Path;
    use std::fmt;
    use std::sync::Mutex;

    #[derive(Debug)]
    struct RecordingRangeStore {
        inner: Arc<InMemory>,
        recorded_ranges: Arc<Mutex<Vec<Range<u64>>>>,
    }

    impl RecordingRangeStore {
        fn new(inner: Arc<InMemory>) -> (Self, Arc<Mutex<Vec<Range<u64>>>>) {
            let recorded_ranges = Arc::new(Mutex::new(Vec::new()));
            (
                Self {
                    inner,
                    recorded_ranges: Arc::clone(&recorded_ranges),
                },
                recorded_ranges,
            )
        }
    }

    impl fmt::Display for RecordingRangeStore {
        fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
            fmt::Display::fmt(&self.inner, f)
        }
    }

    #[async_trait::async_trait]
    impl ObjectStore for RecordingRangeStore {
        async fn put_opts(
            &self,
            location: &Path,
            payload: object_store::PutPayload,
            opts: object_store::PutOptions,
        ) -> object_store::Result<object_store::PutResult> {
            self.inner.put_opts(location, payload, opts).await
        }

        async fn put_multipart_opts(
            &self,
            location: &Path,
            opts: object_store::PutMultipartOptions,
        ) -> object_store::Result<Box<dyn object_store::MultipartUpload>> {
            self.inner.put_multipart_opts(location, opts).await
        }

        async fn get_opts(
            &self,
            location: &Path,
            options: object_store::GetOptions,
        ) -> object_store::Result<object_store::GetResult> {
            if let Some(object_store::GetRange::Bounded(ref range)) = options.range {
                self.recorded_ranges.lock().unwrap().push(range.clone());
            }
            self.inner.get_opts(location, options).await
        }

        fn delete_stream(
            &self,
            locations: BoxStream<'static, object_store::Result<Path>>,
        ) -> BoxStream<'static, object_store::Result<Path>> {
            self.inner.delete_stream(locations)
        }

        fn list(
            &self,
            prefix: Option<&Path>,
        ) -> BoxStream<'static, object_store::Result<object_store::ObjectMeta>> {
            self.inner.list(prefix)
        }

        async fn list_with_delimiter(
            &self,
            prefix: Option<&Path>,
        ) -> object_store::Result<object_store::ListResult> {
            self.inner.list_with_delimiter(prefix).await
        }

        async fn copy_opts(
            &self,
            from: &Path,
            to: &Path,
            options: object_store::CopyOptions,
        ) -> object_store::Result<()> {
            self.inner.copy_opts(from, to, options).await
        }
    }

    #[tokio::test]
    async fn test_coalesce_ranges_checked_ordering_duplicates_and_gaps() {
        let data: Vec<u8> = (0..1000).map(|i| (i % 251) as u8).collect();
        let data_bytes = Bytes::from(data);
        let fetched_ranges = Mutex::new(Vec::new());

        // Unsorted, duplicated, overlapping, and separated by a gap > threshold (100).
        let requested = vec![600..650, 10..30, 10..30, 20..50, 620..640];
        let result = coalesce_ranges_checked(
            &requested,
            |range| {
                fetched_ranges.lock().unwrap().push(range.clone());
                let slice =
                    data_bytes.slice((range.start as usize)..(range.end as usize));
                async move { Ok(slice) }
            },
            100,
            MAX_COALESCED_RANGE_BYTES,
        )
        .await
        .unwrap();

        assert_eq!(
            *fetched_ranges.lock().unwrap(),
            vec![10..50, 600..650],
            "ranges within gap threshold should merge while distant ranges stay separate"
        );
        assert_eq!(result.len(), requested.len());
        for (range, bytes) in requested.iter().zip(result.iter()) {
            assert_eq!(
                bytes.as_ref(),
                &data_bytes[(range.start as usize)..(range.end as usize)],
                "output order and contents must match requested range {range:?}"
            );
        }
    }

    #[tokio::test]
    async fn test_coalesce_ranges_checked_empty_duplicate_and_inverted_ranges() {
        let data: Vec<u8> = (0..1000).map(|i| (i % 251) as u8).collect();
        let data_bytes = Bytes::from(data);

        // Mixed empty, non-empty, and duplicate ranges. The empty range 300..300
        // sits between 10..30 and 600..650 and must neither be fetched nor act
        // as a bridge across the 570-byte gap (coalesce = 400).
        let fetched_ranges = Mutex::new(Vec::new());
        let requested = vec![
            0..0,
            600..650,
            300..300,
            10..30,
            10..10,
            10..30,
            u64::MAX..u64::MAX,
            620..640,
            650..650,
        ];
        let result = coalesce_ranges_checked(
            &requested,
            |range| {
                fetched_ranges.lock().unwrap().push(range.clone());
                let slice =
                    data_bytes.slice((range.start as usize)..(range.end as usize));
                async move { Ok(slice) }
            },
            400,
            MAX_COALESCED_RANGE_BYTES,
        )
        .await
        .unwrap();

        assert_eq!(
            *fetched_ranges.lock().unwrap(),
            vec![10..30, 600..650],
            "empty ranges must not trigger fetches or bridge distant non-empty ranges"
        );
        assert_eq!(result.len(), requested.len());
        for (range, bytes) in requested.iter().zip(result.iter()) {
            if range.is_empty() {
                assert!(
                    bytes.is_empty(),
                    "empty range {range:?} must yield Bytes::new()"
                );
            } else {
                assert_eq!(
                    bytes.as_ref(),
                    &data_bytes[(range.start as usize)..(range.end as usize)],
                    "non-empty range {range:?} must match exact backing slice"
                );
            }
        }

        // All-empty input must issue zero backing fetches.
        let empty_fetches = Mutex::new(Vec::new());
        let empty_result = coalesce_ranges_checked(
            &[0..0, 42..42, u64::MAX..u64::MAX],
            |range| {
                empty_fetches.lock().unwrap().push(range);
                async { Ok(Bytes::new()) }
            },
            100,
            MAX_COALESCED_RANGE_BYTES,
        )
        .await
        .unwrap();
        assert!(empty_fetches.lock().unwrap().is_empty());
        assert_eq!(empty_result, vec![Bytes::new(), Bytes::new(), Bytes::new()]);

        // Inverted range mixed with valid/empty ranges must error with zero fetches.
        let inverted_fetches = Mutex::new(Vec::new());
        let inverted = Range { start: 30, end: 10 };
        let err = coalesce_ranges_checked(
            &[0..0, 10..20, inverted],
            |range| {
                inverted_fetches.lock().unwrap().push(range);
                async { Ok(Bytes::new()) }
            },
            100,
            MAX_COALESCED_RANGE_BYTES,
        )
        .await
        .expect_err("inverted range must fail");
        assert!(matches!(err, ParquetError::General(_)));
        assert!(inverted_fetches.lock().unwrap().is_empty());
    }

    #[tokio::test]
    async fn test_coalesce_ranges_checked_bounds_max_span_and_oversized_singletons() {
        // 24 small ranges spaced 950 KiB apart (just under 1 MiB) would chain
        // into a ~22 MiB single read without MAX_COALESCED_RANGE_BYTES.
        let step: u64 = 950 * 1024;
        let range_len: u64 = 64;
        let num_ranges: u64 = 24;
        let file_size = ((num_ranges - 1) * step + range_len) as usize;
        let mut raw = vec![0u8; file_size];
        let mut requested = Vec::with_capacity(num_ranges as usize);
        for i in 0..num_ranges {
            let start = i * step;
            let end = start + range_len;
            for (j, byte) in raw[(start as usize)..(end as usize)].iter_mut().enumerate()
            {
                *byte = ((i as usize + j) % 251) as u8;
            }
            requested.push(start..end);
        }

        let inner = Arc::new(InMemory::new());
        let path = Path::from("spaced_ranges.parquet");
        inner
            .put(&path, Bytes::from(raw.clone()).into())
            .await
            .unwrap();

        let (recording_store, recorded_ranges) = RecordingRangeStore::new(inner);
        let store: Arc<dyn ObjectStore> = Arc::new(recording_store);
        let metrics_set = ExecutionPlanMetricsSet::new();
        let file_metrics =
            ParquetMetricSet::new(0, "spaced_ranges.parquet", &metrics_set);
        let file =
            PartitionedFile::new("spaced_ranges.parquet".to_string(), file_size as u64);
        let mut reader = ParquetFileReader::new(file_metrics, store, file);

        let buffers = reader.get_byte_ranges(requested.clone()).await.unwrap();
        assert_eq!(buffers.len(), requested.len());
        for (range, buf) in requested.iter().zip(buffers.iter()) {
            assert_eq!(
                buf.as_ref(),
                &raw[(range.start as usize)..(range.end as usize)]
            );
        }

        let fetched = recorded_ranges.lock().unwrap().clone();
        assert!(
            fetched.len() > 1,
            "24 closely spaced ranges must split into multiple backing fetches, got {fetched:?}"
        );
        for span in &fetched {
            let len = span.end - span.start;
            assert!(
                len <= MAX_COALESCED_RANGE_BYTES,
                "backing-store get_range span {span:?} ({len} bytes) exceeded MAX_COALESCED_RANGE_BYTES ({MAX_COALESCED_RANGE_BYTES})"
            );
        }

        // Oversized singletons (> max_coalesced_range_bytes) run solo without
        // merging into adjacent ranges, while contained/overlapping ranges stay
        // properly addressable.
        let small_data =
            Bytes::from((0..300).map(|i| (i % 251) as u8).collect::<Vec<_>>());
        let solo_fetches = Mutex::new(Vec::new());
        let req = vec![0..150, 20..50, 155..180, 10..170];
        let out = coalesce_ranges_checked(
            &req,
            |range| {
                solo_fetches.lock().unwrap().push(range.clone());
                let slice =
                    small_data.slice((range.start as usize)..(range.end as usize));
                async move { Ok(slice) }
            },
            20,
            100,
        )
        .await
        .unwrap();
        assert_eq!(
            *solo_fetches.lock().unwrap(),
            vec![0..150, 10..170, 155..180],
            "oversized ranges must not expand by merging neighbors"
        );
        for (range, buf) in req.iter().zip(out.iter()) {
            assert_eq!(
                buf.as_ref(),
                &small_data[(range.start as usize)..(range.end as usize)]
            );
        }
    }

    #[tokio::test]
    async fn test_get_byte_ranges_validates_before_metrics_and_rejects_overflow() {
        let inner = Arc::new(InMemory::new());
        let path = Path::from("metrics_safety.parquet");
        inner
            .put(&path, Bytes::from(vec![7u8; 64]).into())
            .await
            .unwrap();
        let (recording_store, recorded_ranges) = RecordingRangeStore::new(inner);
        let store: Arc<dyn ObjectStore> = Arc::new(recording_store);

        let metrics_set = ExecutionPlanMetricsSet::new();
        let file_metrics =
            ParquetMetricSet::new(0, "metrics_safety.parquet", &metrics_set);
        let file = PartitionedFile::new("metrics_safety.parquet".to_string(), 64);
        let mut reader = ParquetFileReader::new(file_metrics, store, file);

        // Start from a nonzero bytes_scanned count with a valid 1-byte read.
        let first_range = 0..1;
        let initial = reader
            .get_byte_ranges(vec![first_range.clone()])
            .await
            .expect("initial 0..1 read must succeed");
        assert_eq!(initial, vec![Bytes::from_static(&[7u8])]);
        assert_eq!(reader.file_metrics().bytes_scanned.value(), 1);
        assert_eq!(reader.file_metrics().scan_efficiency_ratio.part(), 1);
        assert_eq!(
            recorded_ranges.lock().unwrap().as_slice(),
            std::slice::from_ref(&first_range)
        );

        // Inverted range must return Err without mutating metrics or hitting store.
        let inverted = Range { start: 30, end: 10 };
        let err = reader
            .get_byte_ranges(vec![0..10, inverted])
            .await
            .expect_err("inverted range must return Err");
        assert!(matches!(err, ParquetError::General(_)));
        assert_eq!(
            reader.file_metrics().bytes_scanned.value(),
            1,
            "bytes_scanned must not be updated when range validation fails"
        );
        assert_eq!(reader.file_metrics().scan_efficiency_ratio.part(), 1);
        assert_eq!(
            recorded_ranges.lock().unwrap().as_slice(),
            std::slice::from_ref(&first_range)
        );

        // Overflowing logical sum [0..u64::MAX, 0..1] must return Err cleanly
        // without mutating bytes_scanned (must stay 1, never wrap to 0) or
        // issuing backing store requests.
        let overflow_err = reader
            .get_byte_ranges(vec![0..u64::MAX, 0..1])
            .await
            .expect_err("overflowing logical total must return Err");
        assert!(
            matches!(overflow_err, ParquetError::General(_)),
            "expected ParquetError::General, got: {overflow_err:?}"
        );
        assert_eq!(
            reader.file_metrics().bytes_scanned.value(),
            1,
            "bytes_scanned must remain 1 and never wrap on logical total overflow"
        );
        assert_eq!(reader.file_metrics().scan_efficiency_ratio.part(), 1);
        assert_eq!(
            recorded_ranges.lock().unwrap().as_slice(),
            std::slice::from_ref(&first_range)
        );
    }

    #[tokio::test]
    async fn test_coalesce_ranges_checked_short_read_returns_eof_without_panic() {
        // Object is truncated so the coalesced fetch returns fewer bytes than
        // the start offset of the second range (which panics in object_store's
        // default coalescer when slicing `start..end.min(buf.len())`).
        let store = Arc::new(InMemory::new());
        let path = Path::from("truncated.parquet");
        let truncated_data = Bytes::from(vec![42u8; 50]);
        store.put(&path, truncated_data.into()).await.unwrap();

        let metrics_set = ExecutionPlanMetricsSet::new();
        let file_metrics = ParquetMetricSet::new(0, "truncated.parquet", &metrics_set);
        let file = PartitionedFile::new("truncated.parquet".to_string(), 500);
        let mut reader = ParquetFileReader::new(file_metrics, store, file);

        let err = reader
            .get_byte_ranges(vec![10..30, 100..200])
            .await
            .expect_err("short coalesced read must return EOF instead of panicking");
        assert!(
            matches!(err, ParquetError::EOF(_)),
            "expected ParquetError::EOF, got: {err:?}"
        );

        let invalid_range = Range { start: 30, end: 10 };
        let invalid_err = reader
            .get_byte_ranges(Vec::from([invalid_range]))
            .await
            .expect_err("inverted byte range must return Err");
        assert!(
            matches!(invalid_err, ParquetError::General(_)),
            "expected ParquetError::General, got: {invalid_err:?}"
        );
    }
}
