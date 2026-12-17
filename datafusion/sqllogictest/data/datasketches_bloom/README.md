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

# Apache DataSketches Bloom filter v1

The binary column holds the output of the DataSketches Bloom filter serializer.
Use signed 64-bit keys across writers and probes. The same bytes can be stored in
an Iceberg `binary` column.

## Java

The fixture generator uses `org.apache.datasketches:datasketches-java:6.2.0`.
Put that artifact and its `datasketches-memory` dependency on the classpath.

```java
var filter = BloomFilterBuilder.createByAccuracy(1_000, 0.01);
for (long key : keys) {
    filter.update(key);
}
byte[] filterBytes = filter.toByteArray();
```

## Rust

Enable the `bloom` feature of the `datasketches` crate.

```rust
let mut filter = datasketches::bloom::BloomFilterBuilder::with_accuracy(1_000, 0.01)
    .build()?;
for key in keys {
    filter.insert(key); // key: i64
}
let filter_bytes = filter.serialize();
```

## Python

Install the native `duckdb==2.0.1` wheel. Query.Farm's signed DataSketches
extension produces the same v1 representation as a BLOB returned to Python
as `bytes`.

```python
import duckdb

con = duckdb.connect()
con.execute("CREATE EXTENSION REPOSITORY IF NOT EXISTS query.farm")
con.execute("INSTALL AND LOAD datasketches FROM query.farm")
(filter_bytes,) = con.execute(
    """SELECT datasketch_bloom_filter(20, 0.01, k)::BLOB
       FROM unnest(?::BIGINT[]) AS t(k)""",
    [keys],
).fetchone()
```

The first two SQL statements set up the extension. Later sessions can use
`LOAD datasketches FROM query.farm` after registering the repository. Size the
filter for the expected distinct key count. The query returns the payload
directly in memory.

## Test fixtures

Run the Java generator with the Maven artifacts on the classpath. The SQL logic
test embeds its first two non-empty v1 images. The third is the compact empty
image used in the SQL documentation.

```sh
java --class-path 'lib/*' DataSketchesBloomFixture.java
```
