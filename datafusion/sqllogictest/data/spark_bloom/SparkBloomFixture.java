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

import java.io.ByteArrayOutputStream;
import java.util.HexFormat;
import org.apache.spark.util.sketch.BloomFilter;

public class SparkBloomFixture {
  public static void main(String[] args) throws Exception {
    long[] inserted = {0L, 1L, -1L, 42L, Long.MIN_VALUE, Long.MAX_VALUE, 4294967296L};
    long[] absent = {2L, -2L, 43L, 123456789012345L};
    for (int seed : new int[]{0, -123456789}) {
      BloomFilter filter = BloomFilter.create(BloomFilter.Version.V2, 20L, 256L, seed);
      for (long value : inserted) filter.putLong(value);
      ByteArrayOutputStream out = new ByteArrayOutputStream();
      filter.writeTo(out);
      BloomFilter roundtrip = BloomFilter.readFrom(out.toByteArray());
      for (long value : inserted) {
        if (!roundtrip.mightContainLong(value)) throw new AssertionError(value);
      }
      for (long value : absent) {
        if (roundtrip.mightContainLong(value)) throw new AssertionError(value);
      }
      System.out.println(seed + " " + HexFormat.of().formatHex(out.toByteArray()));
      System.out.println("inserted=true absent=false, verified with public JVM API");
    }
  }
}
