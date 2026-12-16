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

//! Spark 4.1 JVM BloomFilter V2 membership for signed BIGINT keys.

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
    exec_err, internal_err, plan_err,
    utils::take_function_args,
};
use datafusion_expr::{
    ColumnarValue, Documentation, ScalarFunctionArgs, ScalarUDFImpl, Signature,
    Volatility,
};
use datafusion_macros::user_doc;

#[user_doc(
    doc_section(label = "Other Functions"),
    description = r#"Tests a signed BIGINT against a complete Spark 4.1 JVM BloomFilter version 2 blob. Returns false when definitely absent and true when possibly present (false positives are possible).

Despite its name, this function does not accept Parquet split-block Bloom filters or Spark V1. The blob contains four big-endian i32 fields (version 2, positive hash count, seed, positive word count), followed by exactly word count big-endian 64-bit words. Spark's public producer cannot emit more hashes than stored bits; such counts are rejected.

NULL inputs return NULL. Malformed non-null blobs and unsupported versions are errors, even when the key is NULL. Supports Binary, LargeBinary and BinaryView, including values extracted from MAP<STRING, BINARY> with `filters['key']`; a missing map key returns NULL.

Producers must insert the same signed BIGINT normalization used for probes. For string identifiers, compute and persist Spark SQL `xxhash64(identifier)` as a BIGINT alongside the data, build the Spark filter from that BIGINT column, and probe with the persisted value. Apply the same string normalization before hashing on all producer paths, and handle source NULLs before hashing according to the application's policy.

A filter built directly with Spark `putString` cannot be probed as a BIGINT."#,
    syntax_example = "sbbf_might_contain(filter, key)",
    sql_example = r#"```sql
> select sbbf_might_contain(decode('000000020000000100000000000000010000000000000000', 'hex'), 42::BIGINT) as present;
+---------+
| present |
+---------+
| false   |
+---------+
```"#,
    argument(
        name = "filter",
        description = "One complete Spark 4.1 JVM BloomFilter V2 binary blob, from BloomFilter.writeTo or bloom_filter_agg."
    ),
    argument(
        name = "key",
        description = "Signed BIGINT, normalized exactly as the keys inserted by the producer."
    )
)]
#[derive(Debug, PartialEq, Eq, Hash)]
pub struct SbbfMightContainFunc {
    signature: Signature,
}

impl Default for SbbfMightContainFunc {
    fn default() -> Self {
        Self::new()
    }
}

impl SbbfMightContainFunc {
    pub fn new() -> Self {
        Self {
            signature: Signature::user_defined(Volatility::Immutable),
        }
    }
}

impl ScalarUDFImpl for SbbfMightContainFunc {
    fn name(&self) -> &str {
        "sbbf_might_contain"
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
                    "sbbf_might_contain expects a binary filter, got {filter}"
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
            return plan_err!("sbbf_might_contain expects a BIGINT key, got {key}");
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
                // Borrow the constant blob and validate it once for the whole batch.
                let filter = bytes.as_deref().map(SparkBloom::parse).transpose()?;
                keys.iter()
                    .map(|key| {
                        filter
                            .as_ref()
                            .zip(key)
                            .map(|(filter, key)| filter.might_contain(key))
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
                _ => return internal_err!("sbbf_might_contain expects binary filters"),
            },
            _ => return internal_err!("sbbf_might_contain expects binary filters"),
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
            let filter = bytes.map(SparkBloom::parse).transpose()?;
            Ok(filter
                .zip(key)
                .map(|(filter, key)| filter.might_contain(key)))
        })
        .collect()
}

struct SparkBloom<'a> {
    words: &'a [u8],
    hashes: i32,
    seed: u32,
    bit_size: i64,
}

impl<'a> SparkBloom<'a> {
    fn parse(bytes: &'a [u8]) -> Result<Self> {
        if bytes.len() < 16 {
            return exec_err!(
                "sbbf_might_contain: invalid header (expected at least 16 bytes)"
            );
        }
        let field =
            |offset| i32::from_be_bytes(bytes[offset..offset + 4].try_into().unwrap());
        if field(0) != 2 {
            return exec_err!(
                "sbbf_might_contain: invalid version (only Spark V2 is supported)"
            );
        }
        let hashes = field(4);
        if hashes <= 0 {
            return exec_err!(
                "sbbf_might_contain: invalid hash count (must be positive)"
            );
        }
        let words = field(12);
        if words <= 0 {
            return exec_err!(
                "sbbf_might_contain: invalid word count (must be positive)"
            );
        }
        let expected = usize::try_from(words)
            .ok()
            .and_then(|words| words.checked_mul(8))
            .and_then(|size| size.checked_add(16));
        if expected != Some(bytes.len()) {
            return exec_err!(
                "sbbf_might_contain: invalid length (must match word count exactly)"
            );
        }
        let bit_size = i64::from(words) * 64;
        // Spark create uses max(1, round(num_bits / expected_items * ln(2))).
        if i64::from(hashes) > bit_size {
            return exec_err!(
                "sbbf_might_contain: invalid hash count (must not exceed bit size)"
            );
        }
        Ok(Self {
            words: &bytes[16..],
            hashes,
            seed: field(8) as u32,
            bit_size,
        })
    }

    fn might_contain(&self, key: i64) -> bool {
        // Spark v4.1.0 BloomFilterBase.hashLongToIntPair and BloomFilterImplV2.
        let h1 = hash_long(key, self.seed);
        let h2 = hash_long(key, h1 as u32);
        let mut combined = i64::from(h1) * i64::from(i32::MAX);
        for _ in 0..self.hashes {
            combined = combined.wrapping_add(i64::from(h2));
            let index = if combined < 0 { !combined } else { combined } % self.bit_size;
            let offset = (index / 64) as usize * 8;
            let word =
                u64::from_be_bytes(self.words[offset..offset + 8].try_into().unwrap());
            if word & (1_u64 << (index % 64)) == 0 {
                return false;
            }
        }
        true
    }
}

// Spark Murmur3_x86_32.hashLong: low word then high word, with Java int wrapping.
fn hash_long(value: i64, seed: u32) -> i32 {
    let mut hash = seed;
    for word in [value as u32, ((value as u64) >> 32) as u32] {
        let mixed = word
            .wrapping_mul(0xcc9e2d51)
            .rotate_left(15)
            .wrapping_mul(0x1b873593);
        hash = (hash ^ mixed)
            .rotate_left(13)
            .wrapping_mul(5)
            .wrapping_add(0xe6546b64);
    }
    hash ^= 8;
    hash ^= hash >> 16;
    hash = hash.wrapping_mul(0x85ebca6b);
    hash ^= hash >> 13;
    hash = hash.wrapping_mul(0xc2b2ae35);
    (hash ^ (hash >> 16)) as i32
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn spark_hash_long_vectors() {
        // Generated with Spark 4.1.0 spark-sketch's Murmur3_x86_32.hashLong.
        for (key, seed, h1, h2) in [
            (0, 0, 1669671676, -879649492),
            (-1, 0, 1651860712, -796661534),
            (i64::MIN, 0, 1366273829, -1000826986),
            (i64::MAX, 0, -2106506049, -1212341294),
            (4294967296, 0, 987256456, 1881553617),
            (42, -123456789_i32, 971178870, -1301091016),
        ] {
            assert_eq!(hash_long(key, seed as u32), h1);
            assert_eq!(hash_long(key, h1 as u32), h2);
        }
    }
}
