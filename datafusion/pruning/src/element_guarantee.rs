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

//! [`ElementGuarantee`] predicate analysis for nested `List` and `Map`
//! element-containment pruning.

use std::collections::HashSet;
use std::fmt::{self, Display, Formatter};
use std::sync::Arc;

use arrow::array::ArrayRef;
use arrow::datatypes::{DataType, Field, Schema, SchemaRef};
use datafusion_common::pruning::{ElementRole, ElementTarget};
use datafusion_common::{Column, ScalarValue};
use datafusion_expr::ElementPruningSemantics;
use datafusion_expr_common::operator::Operator;
use datafusion_physical_expr::utils::{split_conjunction, split_disjunction};
use datafusion_physical_expr::{
    PhysicalExpr, ScalarFunctionExpr, expressions as phys_expr,
};

/// Represents an existential element-containment guarantee that must hold for
/// a boolean predicate to evaluate to `true` on a row.
///
/// For the predicate to evaluate to `true`, the nested element leaf identified
/// by [`Self::target`] must contain **at least one** of the non-null scalar
/// literal values in [`Self::literals`].
///
/// # Soundness Invariants
///
/// Unlike [`LiteralGuarantee`], which models single-valued scalar columns and
/// can intersect `AND` clauses or negate `!=` / `NOT IN` clauses, nested list
/// and map columns are multi-valued per row:
///
/// 1. **Always positive ("contains any of"):** An element guarantee is never
///    negated. Absence of a value can rule out a container, whereas presence of
///    a value cannot rule out a container under `NOT`.
/// 2. **Never intersected on `AND`:** Conjunctions emit separate requirements.
///    For example, `(array_has(a, 'x') OR array_has(a, 'y')) AND
///    (array_has(a, 'y') OR array_has(a, 'z'))` produces two separate
///    guarantees (`{'x', 'y'}` and `{'y', 'z'}`). Intersecting them to `{'y'}`
///    would be unsound because a row with `a = ['x', 'z']` satisfies the
///    predicate without containing `'y'`.
/// 3. **Always non-empty, non-null, and scalar:** [`Self::literals`] is
///    enforced by construction to be non-empty, to contain no `NULL`
///    [`ScalarValue`]s, and to contain only scalar leaf values compatible with
///    the target column's element type in the schema.
///
/// [`LiteralGuarantee`]: datafusion_physical_expr::utils::LiteralGuarantee
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ElementGuarantee {
    target: ElementTarget,
    literals: HashSet<ScalarValue>,
}

impl ElementGuarantee {
    /// Analyze `expr` against `schema` and return all [`ElementGuarantee`]s
    /// that must hold for `expr` to evaluate to `true`.
    ///
    /// If multiple guarantees are returned, **all** of them must hold for a
    /// container to possibly have matching rows. If any guarantee is proven
    /// unsatisfied for a container, the container may be pruned.
    pub fn analyze(
        expr: &Arc<dyn PhysicalExpr>,
        schema: &SchemaRef,
    ) -> Vec<ElementGuarantee> {
        analyze_expr(expr, schema.as_ref())
    }

    /// The nested column and element role that must contain an element from
    /// [`Self::literals`].
    pub fn target(&self) -> &ElementTarget {
        &self.target
    }

    /// Non-empty set of non-null scalar literal values, at least one of which
    /// must appear in [`Self::target`] for the analyzed predicate to evaluate
    /// to `true`.
    #[allow(clippy::allow_attributes, clippy::mutable_key_type)] // ScalarValue has interior mutability but is intentionally used as hash key
    pub fn literals(&self) -> &HashSet<ScalarValue> {
        &self.literals
    }

    fn single(target: ElementTarget, literal: ScalarValue) -> Self {
        Self::from_validated(target, vec![literal])
    }

    fn from_validated(target: ElementTarget, literals: Vec<ScalarValue>) -> Self {
        debug_assert!(
            !literals.is_empty()
                && literals.iter().all(
                    |v| !v.is_null() && is_supported_scalar_leaf_type(&v.data_type())
                )
        );
        Self {
            target,
            literals: literals.into_iter().collect(),
        }
    }
}

impl Display for ElementGuarantee {
    fn fmt(&self, f: &mut Formatter<'_>) -> fmt::Result {
        let mut sorted_literals: Vec<_> =
            self.literals.iter().map(ToString::to_string).collect();
        sorted_literals.sort();
        write!(
            f,
            "{} contains any ({})",
            self.target,
            sorted_literals.join(", ")
        )
    }
}

fn analyze_expr(expr: &Arc<dyn PhysicalExpr>, schema: &Schema) -> Vec<ElementGuarantee> {
    let expr = strip_truth_wrappers(expr);

    // Conjunction (`AND`): collect guarantees from every conjunct without
    // intersecting sets, deduplicating singleton guarantees in O(1) time.
    let conjuncts = split_conjunction(expr);
    if conjuncts.len() > 1 {
        let mut guarantees = Vec::new();
        #[allow(clippy::allow_attributes, clippy::mutable_key_type)]
        let mut seen_singletons: HashSet<(ElementTarget, ScalarValue)> = HashSet::new();
        for conjunct in conjuncts {
            for guarantee in analyze_expr(conjunct, schema) {
                if guarantee.literals.len() == 1
                    && let Some(lit) = guarantee.literals.iter().next()
                    && !seen_singletons.insert((guarantee.target.clone(), lit.clone()))
                {
                    continue;
                }
                guarantees.push(guarantee);
            }
        }
        return guarantees;
    }

    // Disjunction (`OR`): combine only when every disjunct yields a single
    // guarantee on the exact same `ElementTarget`, taking the union of their
    // literal sets.
    let disjuncts = split_disjunction(expr);
    if disjuncts.len() > 1 {
        return analyze_disjunction(&disjuncts, schema)
            .into_iter()
            .collect();
    }

    analyze_scalar_function(expr, schema).unwrap_or_default()
}

fn analyze_disjunction(
    disjuncts: &[&Arc<dyn PhysicalExpr>],
    schema: &Schema,
) -> Option<ElementGuarantee> {
    let mut combined: Option<ElementGuarantee> = None;

    for disjunct in disjuncts {
        let mut guarantees = analyze_expr(disjunct, schema);
        if guarantees.len() != 1 {
            return None;
        }
        let guarantee = guarantees.pop()?;
        match &mut combined {
            None => combined = Some(guarantee),
            Some(c) if c.target == guarantee.target => {
                c.literals.extend(guarantee.literals);
            }
            Some(_) => return None,
        }
    }

    combined
}

fn analyze_scalar_function(
    expr: &Arc<dyn PhysicalExpr>,
    schema: &Schema,
) -> Option<Vec<ElementGuarantee>> {
    let func = expr.downcast_ref::<ScalarFunctionExpr>()?;
    let [lhs, rhs] = func.args() else {
        return None;
    };

    match func.fun().element_pruning_semantics()? {
        ElementPruningSemantics::ArrayHas => {
            let (target, leaf_type) = extract_target(lhs, schema)?;
            let lit = extract_non_null_literal(rhs)?;
            is_compatible_leaf_type(leaf_type, &lit.data_type())
                .then(|| vec![ElementGuarantee::single(target, lit)])
        }
        ElementPruningSemantics::ArrayHasAny => {
            // `array_has_any` is symmetric: `array_has_any(col, list_lit)` and
            // `array_has_any(list_lit, col)` have identical semantics.
            let (target, lits) = extract_target_and_literals(lhs, rhs, schema)
                .or_else(|| extract_target_and_literals(rhs, lhs, schema))?;
            Some(vec![ElementGuarantee::from_validated(target, lits)])
        }
        ElementPruningSemantics::ArrayHasAll => {
            let (target, lits) = extract_target_and_literals(lhs, rhs, schema)?;
            #[allow(clippy::allow_attributes, clippy::mutable_key_type)]
            let mut seen = HashSet::with_capacity(lits.len());
            let mut guarantees = Vec::with_capacity(lits.len());
            for lit in lits {
                if seen.insert(lit.clone()) {
                    guarantees.push(ElementGuarantee::single(target.clone(), lit));
                }
            }
            Some(guarantees)
        }
        _ => None,
    }
}

fn extract_target_and_literals(
    haystack: &Arc<dyn PhysicalExpr>,
    needles: &Arc<dyn PhysicalExpr>,
    schema: &Schema,
) -> Option<(ElementTarget, Vec<ScalarValue>)> {
    let (target, leaf_type) = extract_target(haystack, schema)?;
    let lits = extract_list_literals(needles)?;
    lits.iter()
        .all(|lit| is_compatible_leaf_type(leaf_type, &lit.data_type()))
        .then_some((target, lits))
}

/// Unwraps redundant positive truth-test wrappers (`expr = true`, `true = expr`,
/// `expr IS NOT DISTINCT FROM true`, `true IS NOT DISTINCT FROM expr`), each of
/// which evaluates to `true` if and only if `expr` evaluates to `true`.
fn strip_truth_wrappers(mut expr: &Arc<dyn PhysicalExpr>) -> &Arc<dyn PhysicalExpr> {
    while let Some(binary) = expr.downcast_ref::<phys_expr::BinaryExpr>() {
        if !matches!(binary.op(), Operator::Eq | Operator::IsNotDistinctFrom) {
            break;
        }
        if is_literal_true(binary.right()) {
            expr = binary.left();
        } else if is_literal_true(binary.left()) {
            expr = binary.right();
        } else {
            break;
        }
    }
    expr
}

fn is_literal_true(expr: &Arc<dyn PhysicalExpr>) -> bool {
    expr.downcast_ref::<phys_expr::Literal>()
        .is_some_and(|lit| matches!(lit.value(), ScalarValue::Boolean(Some(true))))
}

/// Extracts an [`ElementTarget`] and its logical leaf [`DataType`] from a
/// haystack expression, validating the physical column binding and schema type.
///
/// Recognizes:
/// * bare `Column` -> [`ElementRole::ListItem`]
/// * `map_keys(Column)` -> [`ElementRole::MapKey`]
/// * `map_values(Column)` -> [`ElementRole::MapValue`]
///
/// Intentionally does **not** unwrap `CastExpr`, `TryCastExpr`, or other
/// wrapper expressions so literal types match the underlying column element
/// type.
fn extract_target<'a>(
    expr: &Arc<dyn PhysicalExpr>,
    schema: &'a Schema,
) -> Option<(ElementTarget, &'a DataType)> {
    let (role, col) = if let Some(col) = expr.downcast_ref::<phys_expr::Column>() {
        (ElementRole::ListItem, col)
    } else {
        let func = expr.downcast_ref::<ScalarFunctionExpr>()?;
        let [arg] = func.args() else {
            return None;
        };
        let role = match func.fun().element_pruning_semantics()? {
            ElementPruningSemantics::MapKeys => ElementRole::MapKey,
            ElementPruningSemantics::MapValues => ElementRole::MapValue,
            _ => return None,
        };
        (role, arg.downcast_ref::<phys_expr::Column>()?)
    };

    let field = bind_unique_schema_field(col, schema)?;
    let leaf_type = resolve_leaf_type(field.data_type(), role)?;
    is_supported_scalar_leaf_type(leaf_type).then(|| {
        (
            ElementTarget::new(Column::from_name(field.name()), role),
            leaf_type,
        )
    })
}

fn bind_unique_schema_field<'a>(
    col: &phys_expr::Column,
    schema: &'a Schema,
) -> Option<&'a Field> {
    let field = schema.fields().get(col.index())?;
    if field.name() != col.name() {
        return None;
    }
    // Reject schemas with duplicate field names so name-keyed ElementTarget
    // lookups cannot alias a different physical column.
    let matches = schema
        .fields()
        .iter()
        .filter(|f| f.name() == col.name())
        .count();
    (matches == 1).then_some(field.as_ref())
}

fn resolve_leaf_type(data_type: &DataType, role: ElementRole) -> Option<&DataType> {
    match (role, data_type) {
        (
            ElementRole::ListItem,
            DataType::List(field)
            | DataType::LargeList(field)
            | DataType::FixedSizeList(field, _)
            | DataType::ListView(field)
            | DataType::LargeListView(field),
        ) => Some(field.data_type()),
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
            let leaf = if matches!(role, ElementRole::MapKey) {
                key
            } else {
                value
            };
            Some(leaf.data_type())
        }
        _ => None,
    }
}

fn unwrap_dictionary_type(mut dt: &DataType) -> &DataType {
    while let DataType::Dictionary(_, value_type) = dt {
        dt = value_type.as_ref();
    }
    dt
}

fn is_supported_scalar_leaf_type(dt: &DataType) -> bool {
    let inner = unwrap_dictionary_type(dt);
    !inner.is_nested() && !matches!(inner, DataType::Null)
}

fn is_string_type(dt: &DataType) -> bool {
    matches!(
        dt,
        DataType::Utf8 | DataType::LargeUtf8 | DataType::Utf8View
    )
}

fn is_compatible_leaf_type(schema_leaf: &DataType, literal_type: &DataType) -> bool {
    debug_assert!(is_supported_scalar_leaf_type(schema_leaf));
    debug_assert!(is_supported_scalar_leaf_type(literal_type));
    let schema_leaf = unwrap_dictionary_type(schema_leaf);
    let literal_type = unwrap_dictionary_type(literal_type);
    schema_leaf == literal_type
        || (is_string_type(schema_leaf) && is_string_type(literal_type))
}

fn extract_non_null_literal(expr: &Arc<dyn PhysicalExpr>) -> Option<ScalarValue> {
    let value = expr.downcast_ref::<phys_expr::Literal>()?.value();
    (!value.is_null() && is_supported_scalar_leaf_type(&value.data_type()))
        .then(|| value.clone())
}

/// Extracts a non-empty list of non-null scalar literal [`ScalarValue`]s from
/// either a folded list [`phys_expr::Literal`] (`List`, `LargeList`,
/// `FixedSizeList`, `ListView`, `LargeListView`) or an unfolded
/// `make_array(lit1, lit2, ...)` call.
///
/// Returns `None` if the list is null, empty, contains any `NULL` element,
/// contains any nested/non-scalar element, or contains any non-literal element.
fn extract_list_literals(expr: &Arc<dyn PhysicalExpr>) -> Option<Vec<ScalarValue>> {
    let values: Vec<ScalarValue> =
        if let Some(lit) = expr.downcast_ref::<phys_expr::Literal>() {
            let array = extract_list_scalar_values(lit.value())?;
            (0..array.len())
                .map(|i| {
                    let v = ScalarValue::try_from_array(&array, i).ok()?;
                    (!v.is_null() && is_supported_scalar_leaf_type(&v.data_type()))
                        .then_some(v)
                })
                .collect::<Option<_>>()?
        } else {
            let func = expr.downcast_ref::<ScalarFunctionExpr>()?;
            if func.fun().element_pruning_semantics()
                != Some(ElementPruningSemantics::MakeArray)
            {
                return None;
            }
            func.args()
                .iter()
                .map(extract_non_null_literal)
                .collect::<Option<_>>()?
        };

    (!values.is_empty()).then_some(values)
}

fn extract_list_scalar_values(scalar: &ScalarValue) -> Option<ArrayRef> {
    if scalar.is_null() {
        return None;
    }
    match scalar {
        ScalarValue::List(arr) => Some(arr.value(0)),
        ScalarValue::LargeList(arr) => Some(arr.value(0)),
        ScalarValue::FixedSizeList(arr) => Some(arr.value(0)),
        ScalarValue::ListView(arr) => Some(arr.value(0)),
        ScalarValue::LargeListView(arr) => Some(arr.value(0)),
        _ => None,
    }
}

#[cfg(test)]
#[allow(clippy::allow_attributes, clippy::mutable_key_type)] // ScalarValue has interior mutability but is intentionally used as hash key
mod tests {
    use std::ops::Not;
    use std::sync::LazyLock;

    use super::*;
    use arrow::array::{
        FixedSizeListArray, Int32Array, LargeListArray, LargeListViewArray, ListArray,
        ListViewArray, StringArray, StructArray,
    };
    use arrow::buffer::{NullBuffer, OffsetBuffer, ScalarBuffer};
    use arrow::datatypes::Fields;
    use datafusion_common::config::ConfigOptions;
    use datafusion_expr::{
        ColumnarValue, Expr, ScalarFunctionArgs, ScalarUDF, ScalarUDFImpl, Signature,
        Volatility, binary_expr, cast, col, lit, try_cast,
    };
    use datafusion_functions_nested::array_has::{array_has_any_udf, array_has_udf};
    use datafusion_functions_nested::expr_fn::{
        array_distinct, array_has, array_has_all, array_has_any, make_array, map_entries,
        map_keys, map_values,
    };
    use datafusion_functions_nested::make_array::make_array_udf;
    use datafusion_functions_nested::map_keys::map_keys_udf;
    use datafusion_physical_expr::planner::logical2physical;

    fn list_dt(inner: DataType) -> DataType {
        DataType::List(Arc::new(Field::new("item", inner, true)))
    }

    fn map_dt(key: DataType, value: DataType) -> DataType {
        DataType::Map(
            Arc::new(Field::new(
                "entries",
                DataType::Struct(
                    vec![
                        Field::new("key", key, false),
                        Field::new("value", value, true),
                    ]
                    .into(),
                ),
                false,
            )),
            false,
        )
    }

    static SCHEMA: LazyLock<SchemaRef> = LazyLock::new(|| {
        let dict = |dt| DataType::Dictionary(Box::new(DataType::Int32), Box::new(dt));
        let struct_dt =
            DataType::Struct(Fields::from(vec![Field::new("v", DataType::Int32, true)]));
        Arc::new(Schema::new(vec![
            Field::new("a", list_dt(DataType::Utf8), true),
            Field::new("b", list_dt(DataType::Utf8), true),
            Field::new("nums", list_dt(DataType::Int32), true),
            Field::new(
                "la",
                DataType::LargeList(Arc::new(Field::new("item", DataType::Utf8, true))),
                true,
            ),
            Field::new("m", map_dt(DataType::Utf8, DataType::Utf8), true),
            Field::new("s", DataType::Utf8, true),
            Field::new("i", DataType::Int32, true),
            Field::new("dict_str", list_dt(dict(DataType::Utf8)), true),
            Field::new("dict_i32", list_dt(dict(DataType::Int32)), true),
            Field::new("structs", list_dt(struct_dt), true),
            Field::new("nested_lists", list_dt(list_dt(DataType::Utf8)), true),
        ]))
    });

    fn to_physical(expr: Expr) -> Arc<dyn PhysicalExpr> {
        logical2physical(&expr, SCHEMA.as_ref())
    }

    fn analyze(expr: Expr) -> Vec<ElementGuarantee> {
        ElementGuarantee::analyze(&to_physical(expr), &SCHEMA)
    }

    fn guarantee<I, S>(col_name: &str, role: ElementRole, literals: I) -> ElementGuarantee
    where
        I: IntoIterator<Item = S>,
        S: Into<ScalarValue>,
    {
        ElementGuarantee::from_validated(
            ElementTarget::new(Column::from_name(col_name), role),
            literals.into_iter().map(Into::into).collect(),
        )
    }

    fn phys_col(name: &str, index: usize) -> Arc<dyn PhysicalExpr> {
        Arc::new(phys_expr::Column::new(name, index))
    }

    fn phys_lit(val: impl Into<ScalarValue>) -> Arc<dyn PhysicalExpr> {
        Arc::new(phys_expr::Literal::new(val.into()))
    }

    fn utf8_list_lit(items: &[Option<&str>]) -> Expr {
        let field = Arc::new(Field::new("item", DataType::Utf8, true));
        let values = Arc::new(StringArray::from(items.to_vec())) as ArrayRef;
        let list = ListArray::new(
            field,
            OffsetBuffer::from_lengths([items.len()]),
            values,
            None,
        );
        Expr::Literal(ScalarValue::List(Arc::new(list)), None)
    }

    /// Build all five Arrow list scalar variants (`List`, `LargeList`,
    /// `FixedSizeList`, `ListView`, `LargeListView`) from one element array.
    fn list_variant_scalars(
        field: &Arc<Field>,
        values: &ArrayRef,
    ) -> Vec<(&'static str, ScalarValue)> {
        let (f, v, n) = (field, values, values.len());
        let (n32, n64) = (i32::try_from(n).unwrap(), i64::try_from(n).unwrap());
        vec![
            (
                "List",
                ScalarValue::List(Arc::new(ListArray::new(
                    Arc::clone(f),
                    OffsetBuffer::from_lengths([n]),
                    Arc::clone(v),
                    None,
                ))),
            ),
            (
                "LargeList",
                ScalarValue::LargeList(Arc::new(LargeListArray::new(
                    Arc::clone(f),
                    OffsetBuffer::from_lengths([n]),
                    Arc::clone(v),
                    None,
                ))),
            ),
            (
                "FixedSizeList",
                ScalarValue::FixedSizeList(Arc::new(FixedSizeListArray::new(
                    f.clone(),
                    n32,
                    v.clone(),
                    None,
                ))),
            ),
            (
                "ListView",
                ScalarValue::ListView(Arc::new(ListViewArray::new(
                    f.clone(),
                    ScalarBuffer::from(vec![0i32]),
                    ScalarBuffer::from(vec![n32]),
                    v.clone(),
                    None,
                ))),
            ),
            (
                "LargeListView",
                ScalarValue::LargeListView(Arc::new(LargeListViewArray::new(
                    f.clone(),
                    ScalarBuffer::from(vec![0i64]),
                    ScalarBuffer::from(vec![n64]),
                    v.clone(),
                    None,
                ))),
            ),
        ]
    }

    #[derive(Debug, PartialEq, Eq, Hash)]
    struct SpoofedUdf {
        name: &'static str,
        return_type: DataType,
        signature: Signature,
    }

    impl SpoofedUdf {
        fn into_udf(name: &'static str, return_type: DataType) -> Arc<ScalarUDF> {
            Arc::new(ScalarUDF::from(Self {
                name,
                return_type,
                signature: Signature::variadic_any(Volatility::Immutable),
            }))
        }
    }

    impl ScalarUDFImpl for SpoofedUdf {
        fn name(&self) -> &str {
            self.name
        }
        fn signature(&self) -> &Signature {
            &self.signature
        }
        fn return_type(&self, _: &[DataType]) -> datafusion_common::Result<DataType> {
            Ok(self.return_type.clone())
        }
        fn invoke_with_args(
            &self,
            _: ScalarFunctionArgs,
        ) -> datafusion_common::Result<ColumnarValue> {
            Ok(ColumnarValue::Scalar(ScalarValue::Boolean(Some(true))))
        }
    }

    fn phys_udf(
        udf: Arc<ScalarUDF>,
        args: Vec<Arc<dyn PhysicalExpr>>,
        return_type: DataType,
    ) -> Arc<dyn PhysicalExpr> {
        let name = udf.name().to_string();
        Arc::new(ScalarFunctionExpr::new(
            &name,
            udf,
            args,
            Arc::new(Field::new(&name, return_type, true)),
            Arc::new(ConfigOptions::default()),
        ))
    }

    fn phys_has(
        lhs: Arc<dyn PhysicalExpr>,
        rhs: Arc<dyn PhysicalExpr>,
    ) -> Arc<dyn PhysicalExpr> {
        phys_udf(array_has_udf(), vec![lhs, rhs], DataType::Boolean)
    }

    fn phys_any(
        lhs: Arc<dyn PhysicalExpr>,
        rhs: Arc<dyn PhysicalExpr>,
    ) -> Arc<dyn PhysicalExpr> {
        phys_udf(array_has_any_udf(), vec![lhs, rhs], DataType::Boolean)
    }

    #[test]
    fn test_positive_and_boolean_algebra() {
        use ElementRole::{ListItem, MapKey, MapValue};
        use std::slice::from_ref;

        let xy = utf8_list_lit(&[Some("x"), Some("y")]);
        let xy_make = make_array(vec![lit("x"), lit("y")]);
        let yz = utf8_list_lit(&[Some("y"), Some("z")]);
        let ax = array_has(col("a"), lit("x"));
        let ay = array_has(col("a"), lit("y"));
        let az = array_has(col("a"), lit("z"));
        let mk = |k: &str| array_has(map_keys(col("m")), lit(k));
        let mv = |v: &str| array_has(map_values(col("m")), lit(v));

        // array_has / array_has_any / array_has_all across ListItem, MapKey, MapValue
        for (h, name, role) in [
            (col("a"), "a", ListItem),
            (map_keys(col("m")), "m", MapKey),
            (map_values(col("m")), "m", MapValue),
        ] {
            let (gx, gy, gxy) = (
                guarantee(name, role, ["x"]),
                guarantee(name, role, ["y"]),
                guarantee(name, role, ["x", "y"]),
            );
            assert_eq!(analyze(array_has(h.clone(), lit("x"))), from_ref(&gx));
            assert_eq!(
                analyze(array_has_any(h.clone(), xy.clone())),
                from_ref(&gxy)
            );
            assert_eq!(
                analyze(array_has_any(h.clone(), xy_make.clone())),
                from_ref(&gxy)
            );
            assert_eq!(
                analyze(array_has_any(xy.clone(), h.clone())),
                from_ref(&gxy)
            );
            assert_eq!(
                analyze(array_has_all(h.clone(), xy.clone())),
                [gx.clone(), gy.clone()]
            );
            let dup = make_array(vec![lit("x"), lit("y"), lit("x")]);
            assert_eq!(analyze(array_has_all(h, dup)), [gx, gy]);
        }

        let gx = guarantee("a", ListItem, ["x"]);
        let gy = guarantee("a", ListItem, ["y"]);
        let gxy = guarantee("a", ListItem, ["x", "y"]);
        let gyz = guarantee("a", ListItem, ["y", "z"]);
        let gxyz = guarantee("a", ListItem, ["x", "y", "z"]);
        let gmk = guarantee("m", MapKey, ["k"]);

        // Types, symmetric make_array, truth wrappers
        assert_eq!(
            analyze(array_has(col("nums"), lit(42i32))),
            [guarantee("nums", ListItem, [42i32])]
        );
        assert_eq!(
            analyze(array_has(col("la"), lit("x"))),
            [guarantee("la", ListItem, ["x"])]
        );
        assert_eq!(analyze(array_has_any(xy_make, col("a"))), from_ref(&gxy));
        assert_eq!(analyze(mk("k").is_true()), from_ref(&gmk));
        assert_eq!(
            analyze(binary_expr(
                lit(true),
                Operator::IsNotDistinctFrom,
                ax.clone()
            )),
            from_ref(&gx)
        );
        assert_eq!(analyze(ax.clone().eq(lit(true))), from_ref(&gx));
        assert_eq!(analyze(lit(true).eq(ax.clone())), from_ref(&gx));
        assert_eq!(
            analyze(ax.clone().and(mk("k").is_true()).eq(lit(true)).is_true()),
            [gx.clone(), gmk.clone()]
        );

        // AND (never intersects) & (a OR b) AND (b OR c) counterexample
        assert_eq!(analyze(ax.clone().and(ay.clone())), [gx.clone(), gy]);
        assert_eq!(
            analyze(ax.clone().or(ay.clone()).and(ay.clone().or(az.clone()))),
            [gxy.clone(), gyz.clone()]
        );
        assert_eq!(
            analyze(array_has_any(col("a"), xy).and(array_has_any(col("a"), yz))),
            [gxy.clone(), gyz]
        );
        assert_eq!(
            analyze(ax.clone().and(col("i").gt(lit(10i32)))),
            from_ref(&gx)
        );
        assert_eq!(
            analyze(mk("k").and(mv("v"))),
            [gmk, guarantee("m", MapValue, ["v"])]
        );
        assert_eq!(analyze(ax.clone().and(ax.clone())), from_ref(&gx));

        // OR same-target union
        assert_eq!(analyze(ax.clone().or(ay.clone()).or(az)), from_ref(&gxyz));
        assert_eq!(
            analyze(ax.clone().or(array_has_any(
                col("a"),
                make_array(vec![lit("y"), lit("z")])
            ))),
            from_ref(&gxyz)
        );
        assert_eq!(
            analyze(mk("k1").is_true().or(mk("k2").eq(lit(true)))),
            [guarantee("m", MapKey, ["k1", "k2"])]
        );
        assert_eq!(
            analyze(
                ax.and(col("i").eq(lit(1i32)))
                    .or(ay.and(col("i").eq(lit(2i32))))
            ),
            from_ref(&gxy)
        );

        let sample = guarantee("m", MapKey, ["k2", "k1"]);
        assert_eq!(
            sample.target(),
            &ElementTarget::new(Column::from_name("m"), MapKey)
        );
        assert_eq!(sample.literals().len(), 2);
        assert_eq!(sample.to_string(), "m[map_key] contains any (k1, k2)");
    }

    #[test]
    fn test_rejections_table_logical() {
        let ax = array_has(col("a"), lit("x"));
        let null_s = Expr::Literal(ScalarValue::Utf8(None), None);
        let null_i = Expr::Literal(ScalarValue::Int32(None), None);
        let null_list = {
            let f = Arc::new(Field::new("item", DataType::Utf8, true));
            let empty = Arc::new(StringArray::from(Vec::<Option<&str>>::new()));
            let arr = ListArray::new(
                f,
                OffsetBuffer::from_lengths([0]),
                empty,
                Some(NullBuffer::new_null(1)),
            );
            Expr::Literal(ScalarValue::List(Arc::new(arr)), None)
        };
        let large_k = Expr::Literal(ScalarValue::LargeUtf8(Some("k".into())), None);
        let map_large = map_dt(DataType::LargeUtf8, DataType::LargeUtf8);
        let list_i64 = list_dt(DataType::Int64);
        let list_lu = list_dt(DataType::LargeUtf8);
        let mk = map_keys(col("m"));

        let cases: Vec<(&str, Expr)> = vec![
            // Reversed & unsupported
            (
                "rev all",
                array_has_all(utf8_list_lit(&[Some("x"), Some("y")]), col("a")),
            ),
            (
                "rev has",
                array_has(make_array(vec![lit("x"), lit("y")]), col("s")),
            ),
            ("unsup fn", array_has(array_distinct(col("a")), lit("x"))),
            (
                "map_entries",
                array_has_any(map_entries(col("m")), map_entries(col("m"))),
            ),
            // Disjunction rejections
            ("OR x-col", ax.clone().or(array_has(col("b"), lit("y")))),
            (
                "OR x-role",
                array_has(mk.clone(), lit("k"))
                    .or(array_has(map_values(col("m")), lit("v"))),
            ),
            ("OR other", ax.clone().or(col("i").eq(lit(1i32)))),
            (
                "OR null",
                ax.clone().or(array_has(col("a"), null_s.clone())),
            ),
            ("OR not", ax.clone().or(array_has(col("a"), lit("y")).not())),
            (
                "OR multi",
                ax.clone().or(array_has_all(
                    col("a"),
                    make_array(vec![lit("y"), lit("z")]),
                )),
            ),
            // Nulls & empty lists
            ("null utf8", array_has(col("a"), null_s.clone())),
            ("null i32", array_has(col("nums"), null_i)),
            ("null map_keys", array_has(mk.clone(), null_s.clone())),
            (
                "null folded any",
                array_has_any(col("a"), utf8_list_lit(&[None, Some("x")])),
            ),
            (
                "null folded all",
                array_has_all(col("a"), utf8_list_lit(&[Some("x"), None])),
            ),
            (
                "null make any",
                array_has_any(col("a"), make_array(vec![null_s.clone(), lit("x")])),
            ),
            (
                "null make all",
                array_has_all(col("a"), make_array(vec![lit("x"), null_s])),
            ),
            ("null list", array_has_any(col("a"), null_list)),
            ("empty folded", array_has_any(col("a"), utf8_list_lit(&[]))),
            ("empty make", array_has_all(col("a"), make_array(vec![]))),
            // Negations & false/null comparisons
            ("NOT", ax.clone().not()),
            ("= false", ax.clone().eq(lit(false))),
            ("!= true", ax.clone().not_eq(lit(true))),
            ("IS FALSE", ax.clone().is_false()),
            ("IS NOT TRUE", ax.clone().is_not_true()),
            ("IS NULL", ax.clone().is_null()),
            (
                "IS DISTINCT",
                binary_expr(ax.clone(), Operator::IsDistinctFrom, lit(true)),
            ),
            ("NOT AND", ax.and(array_has(col("b"), lit("y"))).not()),
            (
                "NOT IS TRUE",
                array_has(mk.clone(), lit("k")).is_true().not(),
            ),
            // Casts & non-literal needles
            (
                "CAST list",
                array_has(cast(col("nums"), list_i64.clone()), lit(5i64)),
            ),
            (
                "TRY_CAST list",
                array_has(try_cast(col("nums"), list_i64), lit(5i64)),
            ),
            (
                "CAST map_keys",
                array_has(cast(mk, list_lu), large_k.clone()),
            ),
            (
                "CAST in map",
                array_has(map_keys(cast(col("m"), map_large)), large_k),
            ),
            ("col needle", array_has(col("a"), col("s"))),
            (
                "col in make",
                array_has_any(col("a"), make_array(vec![lit("x"), col("s")])),
            ),
            ("col list", array_has_any(col("a"), col("b"))),
        ];
        for (label, expr) in cases {
            assert!(analyze(expr).is_empty(), "expected empty for `{label}`");
        }
    }

    #[test]
    fn test_physical_binding_types_spoofed_udfs_and_nested_nulls() {
        use ElementRole::ListItem;

        let (c, h, a) = (phys_col, phys_has, phys_any);
        let lx = phys_lit("x");
        let lxy = to_physical(utf8_list_lit(&[Some("x"), Some("y")]));
        let list_u = list_dt(DataType::Utf8);

        // Duplicate column names in schema reject both physical indices.
        let dup = Arc::new(Schema::new(vec![
            Field::new("tags", list_u.clone(), true),
            Field::new("tags", list_u.clone(), true),
        ]));
        for idx in [0, 1] {
            assert!(
                ElementGuarantee::analyze(&h(c("tags", idx), Arc::clone(&lx)), &dup)
                    .is_empty()
            );
        }

        // Struct `{v: NULL}` & nested list `[[NULL]]` (outer slot valid, inner value null)
        let vf = Arc::new(Field::new("v", DataType::Int32, true));
        let s_arr = StructArray::new(
            Fields::from(vec![Arc::clone(&vf)]),
            vec![Arc::new(Int32Array::from(vec![None])) as ArrayRef],
            None,
        );
        let s_sc = ScalarValue::Struct(Arc::new(s_arr.clone()));
        assert!(!s_sc.is_null());
        let s_item = Arc::new(Field::new(
            "item",
            DataType::Struct(Fields::from(vec![vf])),
            true,
        ));
        let s_list = list_variant_scalars(&s_item, &(Arc::new(s_arr) as ArrayRef))
            .remove(0)
            .1;

        let in_f = Arc::new(Field::new("item", DataType::Utf8, true));
        let in_l = ListArray::new(
            Arc::clone(&in_f),
            OffsetBuffer::from_lengths([1]),
            Arc::new(StringArray::from(vec![None::<&str>])) as ArrayRef,
            None,
        );
        let in_sc = ScalarValue::List(Arc::new(in_l.clone()));
        assert!(!in_sc.is_null());
        let out_item = Arc::new(Field::new("item", DataType::List(in_f), true));
        let nested_variants =
            list_variant_scalars(&out_item, &(Arc::new(in_l) as ArrayRef));

        let dict = |v| ScalarValue::Dictionary(Box::new(DataType::Int32), Box::new(v));
        let spoof =
            |n, dt, args| phys_udf(SpoofedUdf::into_udf(n, dt), args, DataType::Boolean);
        let spoof_l = |n, args| {
            phys_udf(
                SpoofedUdf::into_udf(n, list_u.clone()),
                args,
                list_u.clone(),
            )
        };
        let bad_mk = phys_udf(map_keys_udf(), vec![c("a", 0)], list_u.clone());
        let ma_s = phys_udf(
            make_array_udf(),
            vec![phys_lit(s_sc.clone())],
            DataType::List(s_item),
        );
        let ma_n = phys_udf(
            make_array_udf(),
            vec![phys_lit(in_sc)],
            DataType::List(out_item),
        );

        let mut rejects: Vec<(&str, Arc<dyn PhysicalExpr>)> = vec![
            // Column binding
            ("wrong index", h(c("a", 1), Arc::clone(&lx))),
            ("wrong name", h(c("wrong", 0), Arc::clone(&lx))),
            ("oob index", h(c("a", 99), Arc::clone(&lx))),
            // Role & type mismatches
            ("scalar col", h(c("s", 5), Arc::clone(&lx))),
            ("map as list", h(c("m", 4), Arc::clone(&lx))),
            ("list as map", h(bad_mk, Arc::clone(&lx))),
            ("i32 vs i64", h(c("nums", 2), phys_lit(5i64))),
            ("i32 vs utf8", h(c("nums", 2), Arc::clone(&lx))),
            ("dict i32 vs i64", h(c("dict_i32", 8), phys_lit(5i64))),
            (
                "dict null",
                h(c("dict_str", 7), phys_lit(dict(ScalarValue::Utf8(None)))),
            ),
            // Spoofed UDFs
            (
                "spoof array_has",
                spoof(
                    "array_has",
                    DataType::Boolean,
                    vec![c("a", 0), Arc::clone(&lx)],
                ),
            ),
            (
                "spoof array_has_any",
                spoof(
                    "array_has_any",
                    DataType::Boolean,
                    vec![c("a", 0), Arc::clone(&lxy)],
                ),
            ),
            (
                "spoof array_has_all",
                spoof("array_has_all", DataType::Boolean, vec![c("a", 0), lxy]),
            ),
            (
                "spoof map_keys",
                h(spoof_l("map_keys", vec![c("m", 4)]), Arc::clone(&lx)),
            ),
            (
                "spoof map_values",
                h(spoof_l("map_values", vec![c("m", 4)]), Arc::clone(&lx)),
            ),
            (
                "spoof make_array",
                a(c("a", 0), spoof_l("make_array", vec![Arc::clone(&lx)])),
            ),
            // Nested / inner-null literals
            (
                "struct {v: NULL}",
                h(c("structs", 9), phys_lit(s_sc.clone())),
            ),
            ("struct list", a(c("structs", 9), phys_lit(s_list))),
            ("struct make", a(c("structs", 9), ma_s)),
            ("dict struct", h(c("structs", 9), phys_lit(dict(s_sc)))),
            ("nested [[NULL]] make", a(c("nested_lists", 10), ma_n)),
        ];
        for (variant, scalar) in nested_variants {
            rejects.push((variant, a(c("nested_lists", 10), phys_lit(scalar))));
        }
        for (label, expr) in rejects {
            assert!(
                ElementGuarantee::analyze(&expr, &SCHEMA).is_empty(),
                "case `{label}`"
            );
        }

        // Accepted string-family, Dictionary leaf compatibility, and aliased built-in
        let large_x = ScalarValue::LargeUtf8(Some("x".into()));
        let view_x = ScalarValue::Utf8View(Some("x".into()));
        let dict_x = dict(ScalarValue::Utf8(Some("x".into())));
        let aliased = Arc::new((*array_has_udf()).clone().with_aliases(["custom_has"]));
        assert_eq!(
            ElementGuarantee::analyze(&h(c("a", 0), phys_lit(large_x.clone())), &SCHEMA),
            [guarantee("a", ListItem, [large_x])]
        );
        assert_eq!(
            ElementGuarantee::analyze(&h(c("a", 0), phys_lit(view_x.clone())), &SCHEMA),
            [guarantee("a", ListItem, [view_x])]
        );
        assert_eq!(
            ElementGuarantee::analyze(&h(c("dict_str", 7), Arc::clone(&lx)), &SCHEMA),
            [guarantee("dict_str", ListItem, ["x"])]
        );
        assert_eq!(
            ElementGuarantee::analyze(
                &h(c("dict_str", 7), phys_lit(dict_x.clone())),
                &SCHEMA
            ),
            [guarantee("dict_str", ListItem, [dict_x])]
        );
        assert_eq!(
            ElementGuarantee::analyze(
                &phys_udf(aliased, vec![c("a", 0), lx], DataType::Boolean),
                &SCHEMA
            ),
            [guarantee("a", ListItem, ["x"])]
        );
    }

    #[test]
    fn test_all_list_scalar_variants() {
        let item_field = Arc::new(Field::new("item", DataType::Utf8, true));
        let values = Arc::new(StringArray::from(vec!["x", "y"])) as ArrayRef;
        let expected_vals = vec![ScalarValue::from("x"), ScalarValue::from("y")];

        for (variant, scalar) in list_variant_scalars(&item_field, &values) {
            assert_eq!(
                extract_list_literals(&phys_lit(scalar.clone())),
                Some(expected_vals.clone()),
                "{variant}"
            );
            let expr = phys_any(phys_col("a", 0), phys_lit(scalar));
            assert_eq!(
                ElementGuarantee::analyze(&expr, &SCHEMA),
                vec![guarantee("a", ElementRole::ListItem, ["x", "y"])],
                "{variant}"
            );
        }
    }

    #[test]
    fn test_array_has_all_large_needle_list_and_conjunction() {
        const DISTINCT: i32 = 10_000;
        const DUPLICATES: i32 = 1_000;

        let field = Arc::new(Field::new("item", DataType::Int32, true));
        let values: Vec<i32> = (0..DISTINCT).chain(0..DUPLICATES).collect();
        let list = ListArray::new(
            field,
            OffsetBuffer::from_lengths([values.len()]),
            Arc::new(Int32Array::from(values)) as ArrayRef,
            None,
        );
        let list_lit = Expr::Literal(ScalarValue::List(Arc::new(list)), None);

        let expr = array_has_all(col("nums"), list_lit.clone())
            .and(array_has_all(col("nums"), list_lit))
            .and(array_has(col("nums"), lit(DISTINCT)));

        let guarantees = analyze(expr);
        assert_eq!(guarantees.len(), (DISTINCT + 1) as usize);
        assert_eq!(
            guarantees.first(),
            Some(&guarantee("nums", ElementRole::ListItem, [0i32]))
        );
        assert_eq!(
            guarantees.last(),
            Some(&guarantee("nums", ElementRole::ListItem, [DISTINCT]))
        );
    }
}
