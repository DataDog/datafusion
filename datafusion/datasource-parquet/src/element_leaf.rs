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

//! Arrow↔Parquet nested element leaf resolution for `List` and `Map`
//! Bloom-filter pruning.

use arrow::datatypes::{DataType, Field, Schema};
use datafusion_common::pruning::{ElementRole, ElementTarget};
use parquet::basic::{ConvertedType, LogicalType, Repetition, Type};
use parquet::schema::types::{ColumnDescriptor, SchemaDescriptor, Type as ParquetType};

/// Validated Parquet physical/logical encoding for a nested element leaf
/// (`List` item or `Map` key/value) supported by SBBF element pruning.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum ElementLeafEncoding {
    /// UTF-8 string leaf stored as Parquet `BYTE_ARRAY`.
    Utf8,
    /// Signed 32-bit integer stored as Parquet `INT32`.
    Int32,
    /// Signed 64-bit integer stored as Parquet `INT64`.
    Int64,
    /// Unsigned 32-bit integer stored as Parquet `INT32`.
    UInt32,
    /// Unsigned 64-bit integer stored as Parquet `INT64`.
    UInt64,
}

/// Resolves an [`ElementTarget`] (`List` item, `Map` key, or `Map` value) to
/// its Parquet primitive leaf column index and validated SBBF probe encoding.
///
/// Fails open by returning `None` if:
/// * `target.column` is missing or ambiguous (duplicate field names) in either
///   schema,
/// * the Arrow type or Parquet schema structure does not match `target.role`
///   (e.g. `List<List<_>>`, `List<Struct<_>>`, or non-primitive `Map` value), or
/// * the leaf's Arrow/Parquet physical+logical type pair is not in the
///   validated SBBF encoding set.
pub(crate) fn resolve_element_leaf(
    parquet_schema: &SchemaDescriptor,
    arrow_schema: &Schema,
    target: &ElementTarget,
) -> Option<(usize, ElementLeafEncoding)> {
    let arrow_field = find_unique_arrow_field(arrow_schema, target.column.name())?;
    let arrow_leaf_type =
        extract_arrow_element_leaf_type(arrow_field.data_type(), target.role)?;

    let (parquet_root_idx, parquet_root) =
        find_unique_parquet_root(parquet_schema, target.column.name())?;
    let leaf_idx = match target.role {
        ElementRole::ListItem => {
            resolve_parquet_list_leaf(parquet_schema, parquet_root_idx, parquet_root)?
        }
        ElementRole::MapKey | ElementRole::MapValue => resolve_parquet_map_leaf(
            parquet_schema,
            parquet_root_idx,
            parquet_root,
            target.role,
        )?,
    };

    let col_desc = parquet_schema.column(leaf_idx);
    let encoding = resolve_element_leaf_encoding(arrow_leaf_type, &col_desc)?;
    Some((leaf_idx, encoding))
}

fn find_unique_arrow_field<'a>(schema: &'a Schema, name: &str) -> Option<&'a Field> {
    let mut matches = schema.fields().iter().filter(|f| f.name() == name);
    let field = matches.next()?;
    matches.next().is_none().then_some(field.as_ref())
}

fn find_unique_parquet_root<'a>(
    parquet_schema: &'a SchemaDescriptor,
    name: &str,
) -> Option<(usize, &'a ParquetType)> {
    let mut matches = parquet_schema
        .root_schema()
        .get_fields()
        .iter()
        .enumerate()
        .filter(|(_, f)| f.name() == name);
    let (idx, field) = matches.next()?;
    matches.next().is_none().then_some((idx, field.as_ref()))
}

fn unwrap_dictionary_type(mut dt: &DataType) -> &DataType {
    while let DataType::Dictionary(_, value_type) = dt {
        dt = value_type.as_ref();
    }
    dt
}

fn extract_arrow_element_leaf_type(
    data_type: &DataType,
    role: ElementRole,
) -> Option<&DataType> {
    let leaf = match (role, data_type) {
        (
            ElementRole::ListItem,
            DataType::List(field)
            | DataType::LargeList(field)
            | DataType::FixedSizeList(field, _)
            | DataType::ListView(field)
            | DataType::LargeListView(field),
        ) => field.data_type(),
        (
            ElementRole::MapKey | ElementRole::MapValue,
            DataType::Map(entries_field, _),
        ) => {
            let DataType::Struct(fields) = entries_field.data_type() else {
                return None;
            };
            let [key, value] = fields.as_ref() else {
                return None;
            };
            if matches!(role, ElementRole::MapKey) {
                key.data_type()
            } else {
                value.data_type()
            }
        }
        _ => return None,
    };

    Some(unwrap_dictionary_type(leaf))
}

fn is_parquet_list(ty: &ParquetType) -> bool {
    let info = ty.get_basic_info();
    matches!(info.logical_type_ref(), Some(LogicalType::List))
        || info.converted_type() == ConvertedType::LIST
}

fn is_parquet_map(ty: &ParquetType) -> bool {
    let info = ty.get_basic_info();
    matches!(info.logical_type_ref(), Some(LogicalType::Map))
        || matches!(
            info.converted_type(),
            ConvertedType::MAP | ConvertedType::MAP_KEY_VALUE
        )
}

fn root_leaf_indices(
    parquet_schema: &SchemaDescriptor,
    parquet_root_idx: usize,
) -> Vec<usize> {
    (0..parquet_schema.num_columns())
        .filter(|&col_idx| {
            parquet_schema.get_column_root_idx(col_idx) == parquet_root_idx
        })
        .collect()
}

fn resolve_parquet_list_leaf(
    parquet_schema: &SchemaDescriptor,
    parquet_root_idx: usize,
    parquet_root: &ParquetType,
) -> Option<usize> {
    let leaf_indices = root_leaf_indices(parquet_schema, parquet_root_idx);
    let [leaf_idx] = leaf_indices[..] else {
        return None;
    };

    if parquet_root.is_primitive() {
        // 1-level bare repeated primitive column.
        if parquet_root.get_basic_info().repetition() != Repetition::REPEATED {
            return None;
        }
    } else {
        if !is_parquet_list(parquet_root)
            || parquet_root.get_basic_info().repetition() == Repetition::REPEATED
        {
            return None;
        }
        let [repeated_field] = parquet_root.get_fields() else {
            return None;
        };
        if repeated_field.get_basic_info().repetition() != Repetition::REPEATED {
            return None;
        }
        if !repeated_field.is_primitive() {
            // Standard 3-level list: repeated group -> single non-repeated primitive element.
            // Reject legacy 2-level single-field struct backward-compat names (`array` or
            // `<list_name>_tuple`), which represent `List<Struct<T>>` rather than `List<T>`.
            if repeated_field.name() == "array"
                || repeated_field.name() == format!("{}_tuple", parquet_root.name())
            {
                return None;
            }
            let [elem_field] = repeated_field.get_fields() else {
                return None;
            };
            if !elem_field.is_primitive()
                || elem_field.get_basic_info().repetition() == Repetition::REPEATED
            {
                return None;
            }
        }
    }

    (parquet_schema.column(leaf_idx).max_rep_level() == 1).then_some(leaf_idx)
}

fn resolve_parquet_map_leaf(
    parquet_schema: &SchemaDescriptor,
    parquet_root_idx: usize,
    parquet_root: &ParquetType,
    role: ElementRole,
) -> Option<usize> {
    if !parquet_root.is_group()
        || !is_parquet_map(parquet_root)
        || parquet_root.get_basic_info().repetition() == Repetition::REPEATED
    {
        return None;
    }
    let [entry_group] = parquet_root.get_fields() else {
        return None;
    };
    if !entry_group.is_group()
        || entry_group.get_basic_info().repetition() != Repetition::REPEATED
    {
        return None;
    }
    let [map_key, map_value] = entry_group.get_fields() else {
        return None;
    };
    if map_key.get_basic_info().repetition() == Repetition::REPEATED
        || map_value.get_basic_info().repetition() == Repetition::REPEATED
    {
        return None;
    }

    let is_key = matches!(role, ElementRole::MapKey);
    let target_child = if is_key { map_key } else { map_value };
    if !target_child.is_primitive() {
        return None;
    }

    let leaf_indices = root_leaf_indices(parquet_schema, parquet_root_idx);
    // `entry_group` has exactly `[map_key, map_value]`: a primitive key is always
    // the first leaf under the root, and a primitive value is always the last.
    let leaf_idx = if is_key {
        *leaf_indices.first()?
    } else {
        *leaf_indices.last()?
    };

    let desc = parquet_schema.column(leaf_idx);
    let expected_path = [parquet_root.name(), entry_group.name(), target_child.name()];
    (desc.max_rep_level() == 1 && desc.path().parts() == expected_path)
        .then_some(leaf_idx)
}

fn resolve_element_leaf_encoding(
    arrow_leaf_type: &DataType,
    col_desc: &ColumnDescriptor,
) -> Option<ElementLeafEncoding> {
    let physical = col_desc.physical_type();
    let logical = col_desc.logical_type_ref();
    let converted = col_desc.converted_type();

    // Narrow integer types (`Int8`, `Int16`, `UInt8`, `UInt16`) intentionally
    // fail open: Parquet stores them as physical `INT32` and the Arrow reader
    // narrows them with unchecked `as` casts, so an out-of-range physical value
    // (e.g. `255i32` decoded as `-1i8`) would hash differently in the SBBF than
    // the widened Arrow literal and risk a false negative.
    let (encoding, expected_physical, bit_width, is_signed, expected_converted) =
        match arrow_leaf_type {
            DataType::Utf8 | DataType::LargeUtf8 | DataType::Utf8View => {
                let is_utf8 = physical == Type::BYTE_ARRAY
                    && (matches!(logical, Some(LogicalType::String))
                        || (logical.is_none()
                            && matches!(
                                converted,
                                ConvertedType::NONE | ConvertedType::UTF8
                            )));
                return is_utf8.then_some(ElementLeafEncoding::Utf8);
            }
            DataType::Int32 => (
                ElementLeafEncoding::Int32,
                Type::INT32,
                32,
                true,
                ConvertedType::INT_32,
            ),
            DataType::Int64 => (
                ElementLeafEncoding::Int64,
                Type::INT64,
                64,
                true,
                ConvertedType::INT_64,
            ),
            DataType::UInt32 => (
                ElementLeafEncoding::UInt32,
                Type::INT32,
                32,
                false,
                ConvertedType::UINT_32,
            ),
            DataType::UInt64 => (
                ElementLeafEncoding::UInt64,
                Type::INT64,
                64,
                false,
                ConvertedType::UINT_64,
            ),
            _ => return None,
        };

    let matches_int = physical == expected_physical
        && match logical {
            Some(LogicalType::Integer(int_ty)) => {
                int_ty.bit_width == bit_width && int_ty.is_signed == is_signed
            }
            Some(_) => false,
            None => {
                // Unannotated Parquet INT32/INT64 are signed; unsigned requires explicit annotation.
                converted == expected_converted
                    || (is_signed && converted == ConvertedType::NONE)
            }
        };
    matches_int.then_some(encoding)
}

#[cfg(test)]
mod tests {
    use super::*;

    use std::sync::Arc;

    use arrow::datatypes::{Fields, TimeUnit};
    use datafusion_common::Column;
    use parquet::arrow::ArrowSchemaConverter;
    use parquet::schema::parser::parse_message_type;

    fn target(name: &str, role: ElementRole) -> ElementTarget {
        ElementTarget::new(Column::from_name(name), role)
    }

    fn parse_pq(msg: &str) -> SchemaDescriptor {
        SchemaDescriptor::new(Arc::new(parse_message_type(msg).unwrap()))
    }

    fn list_schema(name: &str, item_type: DataType) -> Schema {
        Schema::new(vec![Field::new(
            name,
            DataType::List(Arc::new(Field::new("item", item_type, true))),
            true,
        )])
    }

    fn resolve_list_of(item_type: DataType) -> Option<(usize, ElementLeafEncoding)> {
        let schema = list_schema("c", item_type);
        let pq = ArrowSchemaConverter::new().convert(&schema).unwrap();
        resolve_element_leaf(&pq, &schema, &target("c", ElementRole::ListItem))
    }

    #[test]
    fn test_resolve_element_leaf_list_naming_variants() {
        let item_schema = Schema::new(vec![
            Field::new("id", DataType::Int32, false),
            Field::new(
                "tags",
                DataType::List(Arc::new(Field::new("item", DataType::Utf8, true))),
                true,
            ),
        ]);
        for (coerce, leaf_name) in [(false, "item"), (true, "element")] {
            let pq = ArrowSchemaConverter::new()
                .with_coerce_types(coerce)
                .convert(&item_schema)
                .unwrap();
            let (idx, enc) = resolve_element_leaf(
                &pq,
                &item_schema,
                &target("tags", ElementRole::ListItem),
            )
            .unwrap();
            assert_eq!(idx, 1);
            assert_eq!(pq.column(idx).path().parts(), &["tags", "list", leaf_name]);
            assert_eq!(enc, ElementLeafEncoding::Utf8);
        }

        // 2-level Parquet LIST and 1-level bare repeated primitive
        let pq_2level = parse_pq(
            "message s { OPTIONAL GROUP tags (LIST) { REPEATED BINARY element (STRING); } }",
        );
        assert_eq!(
            resolve_element_leaf(
                &pq_2level,
                &list_schema("tags", DataType::Utf8),
                &target("tags", ElementRole::ListItem),
            ),
            Some((0, ElementLeafEncoding::Utf8))
        );
        let pq_1level = parse_pq("message s { REPEATED INT32 nums; }");
        assert_eq!(
            resolve_element_leaf(
                &pq_1level,
                &list_schema("nums", DataType::Int32),
                &target("nums", ElementRole::ListItem),
            ),
            Some((0, ElementLeafEncoding::Int32))
        );

        // Legacy 2-level 1-field struct backward-compat names must fail open
        let arrow_i32 = list_schema("tags", DataType::Int32);
        for legacy in ["array", "tags_tuple"] {
            let pq = parse_pq(&format!(
                "message s {{ OPTIONAL GROUP tags (LIST) {{ REPEATED GROUP {legacy} {{ OPTIONAL INT32 x; }} }} }}"
            ));
            assert!(
                resolve_element_leaf(
                    &pq,
                    &arrow_i32,
                    &target("tags", ElementRole::ListItem)
                )
                .is_none()
            );
        }

        // LargeList, FixedSizeList, ListView, LargeListView resolve; List<List> & List<Struct> fail open
        let utf8_item = Arc::new(Field::new("item", DataType::Utf8, true));
        for dt in [
            DataType::LargeList(Arc::clone(&utf8_item)),
            DataType::FixedSizeList(Arc::clone(&utf8_item), 3),
            DataType::ListView(Arc::clone(&utf8_item)),
            DataType::LargeListView(Arc::clone(&utf8_item)),
        ] {
            let s = Schema::new(vec![Field::new("c", dt, true)]);
            let pq = ArrowSchemaConverter::new().convert(&s).unwrap();
            assert_eq!(
                resolve_element_leaf(&pq, &s, &target("c", ElementRole::ListItem)),
                Some((0, ElementLeafEncoding::Utf8))
            );
        }
        assert!(resolve_list_of(DataType::List(utf8_item)).is_none());
        assert!(
            resolve_list_of(DataType::Struct(Fields::from(vec![Field::new(
                "a",
                DataType::Int32,
                true,
            )])))
            .is_none()
        );
    }

    #[test]
    fn test_resolve_element_leaf_map_naming_and_nested_values() {
        let map_type = |val_dt: DataType| {
            DataType::Map(
                Arc::new(Field::new(
                    "entries",
                    DataType::Struct(Fields::from(vec![
                        Field::new("key", DataType::Utf8, false),
                        Field::new("value", val_dt, true),
                    ])),
                    false,
                )),
                false,
            )
        };
        let schema = Schema::new(vec![
            Field::new("id", DataType::Int32, false),
            Field::new("attrs", map_type(DataType::Int64), true),
        ]);

        for (coerce, entry_name) in [(false, "entries"), (true, "key_value")] {
            let pq = ArrowSchemaConverter::new()
                .with_coerce_types(coerce)
                .convert(&schema)
                .unwrap();
            let (k_idx, k_enc) =
                resolve_element_leaf(&pq, &schema, &target("attrs", ElementRole::MapKey))
                    .unwrap();
            let (v_idx, v_enc) = resolve_element_leaf(
                &pq,
                &schema,
                &target("attrs", ElementRole::MapValue),
            )
            .unwrap();
            assert_eq!((k_idx, k_enc), (1, ElementLeafEncoding::Utf8));
            assert_eq!((v_idx, v_enc), (2, ElementLeafEncoding::Int64));
            assert_eq!(
                pq.column(k_idx).path().parts(),
                &["attrs", entry_name, "key"]
            );
            assert_eq!(
                pq.column(v_idx).path().parts(),
                &["attrs", entry_name, "value"]
            );
        }

        // Map<Utf8, Struct>: MapKey resolves cleanly, MapValue fails open
        let nested_val = DataType::Struct(Fields::from(vec![
            Field::new("a", DataType::Int32, true),
            Field::new("b", DataType::Utf8, true),
        ]));
        let nested_schema =
            Schema::new(vec![Field::new("m", map_type(nested_val), true)]);
        let pq_nested = ArrowSchemaConverter::new().convert(&nested_schema).unwrap();
        assert_eq!(
            resolve_element_leaf(
                &pq_nested,
                &nested_schema,
                &target("m", ElementRole::MapKey)
            ),
            Some((0, ElementLeafEncoding::Utf8))
        );
        assert!(
            resolve_element_leaf(
                &pq_nested,
                &nested_schema,
                &target("m", ElementRole::MapValue)
            )
            .is_none()
        );

        // Role mismatches, missing column, and duplicate field names fail open
        let pq = ArrowSchemaConverter::new().convert(&schema).unwrap();
        for (name, role) in [
            ("attrs", ElementRole::ListItem),
            ("id", ElementRole::ListItem),
            ("missing", ElementRole::ListItem),
        ] {
            assert!(resolve_element_leaf(&pq, &schema, &target(name, role)).is_none());
        }
        let dup_field = Field::new(
            "dup",
            DataType::List(Arc::new(Field::new("item", DataType::Utf8, true))),
            true,
        );
        let dup_schema = Schema::new(vec![dup_field.clone(), dup_field]);
        let pq_dup = ArrowSchemaConverter::new().convert(&dup_schema).unwrap();
        assert!(
            resolve_element_leaf(
                &pq_dup,
                &dup_schema,
                &target("dup", ElementRole::ListItem)
            )
            .is_none()
        );
    }

    #[test]
    fn test_resolve_element_leaf_encoding_gate() {
        let dict =
            |v: DataType| DataType::Dictionary(Box::new(DataType::Int32), Box::new(v));
        for (dt, expected) in [
            (DataType::Utf8, ElementLeafEncoding::Utf8),
            (DataType::LargeUtf8, ElementLeafEncoding::Utf8),
            (DataType::Utf8View, ElementLeafEncoding::Utf8),
            (dict(DataType::Utf8), ElementLeafEncoding::Utf8),
            (DataType::Int32, ElementLeafEncoding::Int32),
            (DataType::Int64, ElementLeafEncoding::Int64),
            (DataType::UInt32, ElementLeafEncoding::UInt32),
            (DataType::UInt64, ElementLeafEncoding::UInt64),
            (dict(DataType::Int32), ElementLeafEncoding::Int32),
        ] {
            assert_eq!(
                resolve_list_of(dt.clone()).map(|(_, e)| e),
                Some(expected),
                "{dt:?}"
            );
        }

        for dt in [
            DataType::Int8,
            DataType::Int16,
            DataType::UInt8,
            DataType::UInt16,
            dict(DataType::Int8),
            DataType::Float16,
            DataType::Float32,
            DataType::Float64,
            DataType::Decimal128(10, 2),
            DataType::Boolean,
            DataType::Binary,
            DataType::FixedSizeBinary(4),
            DataType::Date32,
            DataType::Timestamp(TimeUnit::Microsecond, None),
        ] {
            assert!(resolve_list_of(dt.clone()).is_none(), "{dt:?}");
        }

        // Physical/logical mismatch (`DATE` on `INT32`) fails open; v1 `UINT_32` resolves
        let pq_date = parse_pq(
            "message s { OPTIONAL GROUP c (LIST) { REPEATED GROUP list { OPTIONAL INT32 item (DATE); } } }",
        );
        assert!(
            resolve_element_leaf(
                &pq_date,
                &list_schema("c", DataType::Int32),
                &target("c", ElementRole::ListItem)
            )
            .is_none()
        );
        let pq_u32 = parse_pq(
            "message s { OPTIONAL GROUP c (LIST) { REPEATED GROUP list { OPTIONAL INT32 item (UINT_32); } } }",
        );
        assert_eq!(
            resolve_element_leaf(
                &pq_u32,
                &list_schema("c", DataType::UInt32),
                &target("c", ElementRole::ListItem)
            ),
            Some((0, ElementLeafEncoding::UInt32))
        );
    }
}
