<!---
  Licensed to the Apache Software Foundation (ASF) under one
  or more contributor license agreements.  See the NOTICE file
  distributed with this work for additional information
  regarding copyright ownership.  The ASF licenses this file
  to you under the Apache License, Version 2.0 (the
  "License"); you may not use this file except in compliance
  with the License.  You may obtain a copy of the License at

    http://www.apache.org/licenses/LICENSE-2.0

  Unless required by applicable law or agreed to in writing,
  software distributed under the License is distributed on an
  "AS IS" BASIS, WITHOUT WARRANTIES OR CONDITIONS OF ANY
  KIND, either express or implied.  See the License for the
  specific language governing permissions and limitations
  under the License.
-->

# Spark 4.1 V2 Bloom fixtures

Generated using OpenJDK 21.0.13.1 and the unmodified Maven artifact
[`org.apache.spark:spark-sketch_2.13:4.1.0`](https://repo.maven.apache.org/maven2/org/apache/spark/spark-sketch_2.13/4.1.0/).
Jar SHA-256: `17c855ddf70a7010b2b615e164500740c76c0819c102f434a11904184cb04352`.
No Spark runtime is needed to regenerate; CI consumes the hex in
`test_files/sbbf_might_contain.slt` without Java or network access.

```sh
curl -fLO https://repo.maven.apache.org/maven2/org/apache/spark/spark-sketch_2.13/4.1.0/spark-sketch_2.13-4.1.0.jar
java --class-path spark-sketch_2.13-4.1.0.jar SparkBloomFixture.java
```

The generator uses public `BloomFilter.create(Version.V2, 20L, 256L, seed)`,
`putLong`, `writeTo`, `readFrom` and `mightContainLong`. Seeds are 0 and
-123456789. Each complete 48-byte blob has version 2, nine hashes, the seed,
four words, and big-endian bit words. The generator asserts all seven
inserted values are present after a serialization roundtrip and all four
selected absent probes are false (Bloom filters can otherwise have false positives).
Inserted values: 0, 1, -1, 42, -9223372036854775808, 9223372036854775807, 4294967296. Absent probes: 2, -2, 43, 123456789012345.

Primary implementation: [Spark V2](https://github.com/apache/spark/blob/v4.1.0/common/sketch/src/main/java/org/apache/spark/util/sketch/BloomFilterImplV2.java),
[hashLong](https://github.com/apache/spark/blob/v4.1.0/common/sketch/src/main/java/org/apache/spark/util/sketch/Murmur3_x86_32.java).
The SQL tests exercise stored Binary columns and native MAP lookup, both
seeds, all scalar/array combinations, binary representations, nulls and
invalid version/header/count/length errors. V1 and Parquet are unsupported.

## String identifiers

The membership key is a signed BIGINT, not string bytes. Spark 4.1 SQL
[`xxhash64`](https://spark.apache.org/docs/4.1.0/api/sql/index.html#xxhash64)
returns a 64-bit hash with seed 42. A practical producer route is:

```sql
-- Spark SQL: choose and consistently apply any required string normalization first.
CREATE TABLE normalized_identifiers AS
SELECT identifier, xxhash64(identifier) AS identifier_key FROM source_identifiers;
```

Persist `identifier_key` with the data, build the Spark Bloom filter from that
BIGINT column, and send those same signed values to DataFusion. For example,
Spark Scala can call `normalized.stat.bloomFilter("identifier_key", 1000000L, 0.01)`
and serialize the result with `writeTo`. Treat source NULLs according to the
application's policy before hashing; Spark hashing and SQL NULL propagation
are separate concerns.

DataFusion 45 provides `md5`, `sha256` and `digest` when crypto expressions are
enabled, but no Spark-compatible `xxhash64` SQL builtin. Their outputs are not
a shared BIGINT normalization expression. This change adds only membership;
it does not claim that independently chosen cross-engine hashes match. Filters
built with `putString` require string probes and are outside this function's
BIGINT contract.
