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

import java.util.HexFormat;
import org.apache.datasketches.filters.bloomfilter.BloomFilterBuilder;

public class DataSketchesBloomFixture {
    private static void write(int bits, long seed, long... keys) {
        var filter = BloomFilterBuilder.createBySize(bits, 6, seed);
        for (long key : keys) {
            filter.update(key);
        }
        System.out.println(HexFormat.of().formatHex(filter.toByteArray()));
    }

    public static void main(String[] args) {
        long[] keys = {0, 1, -1, 42, Long.MIN_VALUE, Long.MAX_VALUE, 4294967296L};
        write(256, 9001, keys);
        write(512, -123456789, keys);
        write(256, 9001);
    }
}
