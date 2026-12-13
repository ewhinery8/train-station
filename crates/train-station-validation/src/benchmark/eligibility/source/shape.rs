//! Existing validated/timed shape classes, extracted without policy changes.

use super::str_of;
use crate::{Fixture, report::JsonValue};

/// Same classes as `WorkItem::shape_class`: `strided`, `empty`,
/// `contiguous-mm{a}x{b}`, `contiguous-same`, or `contiguous-mixed`.
pub(super) fn shape_class(operation: &str, inputs: Option<&[JsonValue]>) -> String {
    let mut shapes = Vec::new();
    for input in inputs.unwrap_or_default() {
        let Some(input) = input.as_object() else {
            return "strided".to_string();
        };
        let shape = integers(input.get("shape"));
        let strides = integers(input.get("byte_strides"));
        let width = crate::fixture::width_of_name(str_of(input, "dtype")) as i64;
        let offset = input.get("byte_offset").and_then(JsonValue::as_number);
        if shape.contains(&0) {
            return "empty".to_string();
        }
        if strides != row_major(&shape, width)
            || offset.and_then(|item| item.as_integer()) != Some(0)
        {
            return "strided".to_string();
        }
        shapes.push(shape);
    }
    contiguous_class(operation, shapes.iter().map(Vec::as_slice))
}

pub(in crate::benchmark) fn fixture_shape_class(operation: &str, fixture: &Fixture) -> String {
    for tensor in fixture.tensors() {
        let shape = tensor.shape();
        if shape.contains(&0) {
            return "empty".to_string();
        }
        let Some(base) = fixture
            .bases()
            .iter()
            .find(|base| base.id() == tensor.base_id())
        else {
            return "unbound".to_string();
        };
        let mut stride = crate::fixture::width_of_name(base.dtype());
        if tensor.byte_offset() != 0 {
            return "strided".to_string();
        }
        for (&size, &actual) in shape.iter().zip(tensor.byte_strides()).rev() {
            if usize::try_from(actual).ok() != Some(stride) {
                return "strided".to_string();
            }
            stride = stride.saturating_mul(size);
        }
    }
    contiguous_class(
        operation,
        fixture.tensors().iter().map(|tensor| tensor.shape()),
    )
}

fn contiguous_class<'a, T: PartialEq + 'a>(
    operation: &str,
    mut shapes: impl ExactSizeIterator<Item = &'a [T]>,
) -> String {
    let count = shapes.len();
    let Some(first) = shapes.next() else {
        return "contiguous-mixed".to_string();
    };
    if count == 2 && matches!(operation, "matmul" | "matmul_f64") {
        let right = shapes.next().expect("two inputs");
        format!("contiguous-mm{}x{}", first.len(), right.len())
    } else if shapes.all(|shape| shape == first) {
        "contiguous-same".to_string()
    } else {
        "contiguous-mixed".to_string()
    }
}

fn integers(value: Option<&JsonValue>) -> Vec<i64> {
    value
        .and_then(JsonValue::as_array)
        .unwrap_or_default()
        .iter()
        .filter_map(|item| item.as_number().and_then(|number| number.as_integer()))
        .collect()
}

fn row_major(shape: &[i64], width: i64) -> Vec<i64> {
    let mut strides = vec![0; shape.len()];
    let mut acc = width;
    for axis in (0..shape.len()).rev() {
        strides[axis] = acc;
        acc *= shape[axis];
    }
    strides
}
