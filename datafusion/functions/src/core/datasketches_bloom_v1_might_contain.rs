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

//! Apache DataSketches Bloom filter v1 membership for BIGINT keys.

use std::sync::Arc;

use arrow::{
    array::{BooleanArray, Int64Array},
    datatypes::DataType,
};
use datafusion_common::{
    Result, ScalarValue,
    cast::{
        as_binary_array, as_binary_view_array, as_int64_array, as_large_binary_array,
    },
    exec_datafusion_err, exec_err, internal_err, plan_err,
    utils::take_function_args,
};
use datafusion_expr::{
    ColumnarValue, Documentation, ScalarFunctionArgs, ScalarUDFImpl, Signature,
    Volatility,
};
use datafusion_macros::user_doc;
use datasketches::bloom::BloomFilter;

#[user_doc(
    doc_section(label = "Other Functions"),
    description = r#"Tests a signed BIGINT against a serialized [Apache DataSketches Bloom filter](https://docs.rs/datasketches/latest/datasketches/bloom/index.html) with serialization version 1. Returns false when definitely absent and true when possibly present.

Insert signed 64-bit keys using the native long or i64 update API. Store the serialized bytes directly in a binary column, for example with Java's `BloomFilter.toByteArray()` or Rust's `BloomFilter::serialize()`.

NULL inputs return NULL. Invalid non-NULL filters return an error even when the key is NULL. The filter can be Binary, LargeBinary, or BinaryView, including values read from a MAP<STRING, BINARY> column."#,
    syntax_example = "datasketches_bloom_v1_might_contain(filter, key)",
    sql_example = r#"```sql
> select datasketches_bloom_v1_might_contain(decode('030115040600000029230000000000000400000000000000', 'hex'), 42::BIGINT) as present;
+---------+
| present |
+---------+
| false   |
+---------+
```"#,
    argument(
        name = "filter",
        description = "A serialized Apache DataSketches Bloom filter v1."
    ),
    argument(
        name = "key",
        description = "The signed BIGINT to probe, inserted as a signed 64-bit integer by the producer."
    )
)]
#[derive(Debug, PartialEq, Eq, Hash)]
pub struct DatasketchesBloomV1MightContainFunc {
    signature: Signature,
}

impl Default for DatasketchesBloomV1MightContainFunc {
    fn default() -> Self {
        Self::new()
    }
}

impl DatasketchesBloomV1MightContainFunc {
    pub fn new() -> Self {
        Self {
            signature: Signature::user_defined(Volatility::Immutable),
        }
    }
}

impl ScalarUDFImpl for DatasketchesBloomV1MightContainFunc {
    fn name(&self) -> &str {
        "datasketches_bloom_v1_might_contain"
    }

    fn signature(&self) -> &Signature {
        &self.signature
    }

    fn coerce_types(&self, arg_types: &[DataType]) -> Result<Vec<DataType>> {
        let [filter, key] = take_function_args(self.name(), arg_types)?;
        let filter = match filter {
            DataType::Dictionary(_, value) => value.as_ref(),
            other => other,
        };
        let filter = match filter {
            DataType::Null => DataType::Binary,
            DataType::Binary | DataType::LargeBinary | DataType::BinaryView => {
                filter.clone()
            }
            _ => {
                return plan_err!(
                    "datasketches_bloom_v1_might_contain expects a binary filter, got {filter}"
                );
            }
        };
        let key_type = match key {
            DataType::Dictionary(_, value) => value.as_ref(),
            other => other,
        };
        if !matches!(
            key_type,
            DataType::Null
                | DataType::Int8
                | DataType::Int16
                | DataType::Int32
                | DataType::Int64
                | DataType::UInt8
                | DataType::UInt16
                | DataType::UInt32
        ) {
            return plan_err!(
                "datasketches_bloom_v1_might_contain expects a BIGINT key, got {key}"
            );
        }
        Ok(vec![filter, DataType::Int64])
    }

    fn return_type(&self, _arg_types: &[DataType]) -> Result<DataType> {
        Ok(DataType::Boolean)
    }

    fn invoke_with_args(&self, args: ScalarFunctionArgs) -> Result<ColumnarValue> {
        let [filter, key] = take_function_args(self.name(), args.args.as_slice())?;
        let scalar = matches!(
            (filter, key),
            (ColumnarValue::Scalar(_), ColumnarValue::Scalar(_))
        );
        let keys = key.to_array(if scalar { 1 } else { args.number_rows })?;
        let keys = as_int64_array(&keys)?;
        let result = match filter {
            ColumnarValue::Scalar(
                ScalarValue::Binary(bytes)
                | ScalarValue::LargeBinary(bytes)
                | ScalarValue::BinaryView(bytes),
            ) => {
                // Decode a constant filter once for the whole batch.
                let filter = bytes.as_deref().map(parse_filter).transpose()?;
                keys.iter()
                    .map(|key| {
                        filter
                            .as_ref()
                            .zip(key)
                            .map(|(filter, key)| filter.contains(key))
                    })
                    .collect::<BooleanArray>()
            }
            ColumnarValue::Array(filters) => match filters.data_type() {
                DataType::Binary => probe_rows(as_binary_array(filters)?.iter(), keys)?,
                DataType::LargeBinary => {
                    probe_rows(as_large_binary_array(filters)?.iter(), keys)?
                }
                DataType::BinaryView => {
                    probe_rows(as_binary_view_array(filters)?.iter(), keys)?
                }
                _ => {
                    return internal_err!(
                        "datasketches_bloom_v1_might_contain expects binary filters"
                    );
                }
            },
            _ => {
                return internal_err!(
                    "datasketches_bloom_v1_might_contain expects binary filters"
                );
            }
        };
        if scalar {
            Ok(ColumnarValue::Scalar(ScalarValue::try_from_array(
                &result, 0,
            )?))
        } else {
            Ok(ColumnarValue::Array(Arc::new(result)))
        }
    }

    fn documentation(&self) -> Option<&Documentation> {
        self.doc()
    }
}

fn probe_rows<'a>(
    filters: impl Iterator<Item = Option<&'a [u8]>>,
    keys: &Int64Array,
) -> Result<BooleanArray> {
    filters
        .zip(keys.iter())
        .map(|(bytes, key)| {
            let filter = bytes.map(parse_filter).transpose()?;
            Ok(filter.zip(key).map(|(filter, key)| filter.contains(key)))
        })
        .collect()
}

fn parse_filter(bytes: &[u8]) -> Result<BloomFilter> {
    // A compact empty v1 image stores capacity without its zero-filled words.
    // Validate the declared capacity but materialize one word for membership probes.
    let mut empty;
    let bytes = if bytes.get(3).is_some_and(|flags| flags & 4 != 0) {
        empty = <[u8; 24]>::try_from(bytes).map_err(|_| {
            exec_datafusion_err!(
                "datasketches_bloom_v1_might_contain: invalid empty Bloom filter length"
            )
        })?;
        let words = i32::from_le_bytes(empty[16..20].try_into().unwrap());
        if !(1..=i32::MAX - 4).contains(&words) {
            return exec_err!(
                "datasketches_bloom_v1_might_contain: invalid empty Bloom filter capacity"
            );
        }
        empty[16..20].copy_from_slice(&1_i32.to_le_bytes());
        &empty[..]
    } else {
        bytes
    };

    let filter = BloomFilter::deserialize(bytes).map_err(|e| {
        exec_datafusion_err!(
            "datasketches_bloom_v1_might_contain: invalid Bloom filter: {e}"
        )
    })?;
    if bytes.len() != 24 && bytes.len() as u64 != 32 + filter.capacity() / 8 {
        return exec_err!(
            "datasketches_bloom_v1_might_contain: invalid Bloom filter length"
        );
    }
    Ok(filter)
}

#[cfg(test)]
mod tests {
    use super::*;
    use datasketches::bloom::BloomFilterBuilder;

    #[test]
    fn reads_datasketches_writer_output() -> Result<()> {
        let mut filter = BloomFilterBuilder::with_size(256, 6)
            .seed(9001)
            .build()
            .unwrap();
        for key in [i64::MIN, -1, 0, i64::MAX] {
            filter.insert(key);
        }
        let bytes = filter.serialize();
        let decoded = parse_filter(&bytes)?;
        for key in [i64::MIN, -1, 0, i64::MAX] {
            assert!(decoded.contains(key));
        }
        assert!(!decoded.contains(42_i64));
        assert!(parse_filter(&bytes[..bytes.len() - 1]).is_err());
        Ok(())
    }

    #[test]
    fn empty_image_probes_without_allocating_its_declared_capacity() -> Result<()> {
        let filter = BloomFilterBuilder::with_size(256, 6).build().unwrap();
        let mut bytes = filter.serialize();
        bytes[16..20].copy_from_slice(&100_000_000_i32.to_le_bytes());
        let decoded = parse_filter(&bytes)?;
        assert_eq!(decoded.capacity(), 64);
        assert!(!decoded.contains(42_i64));
        Ok(())
    }
}
