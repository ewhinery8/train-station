use std::fmt::Debug;

use crate::dtype::{Bf16, Bool, C64, C128, Element, F16};
use crate::error::ErrorKind;
use crate::execution::Value;
use crate::ops::index::IndexSpec;
use crate::ops::index::tests::{full, range, stepped};
use crate::tensor::Tensor;

pub(in super::super) fn assert_elements<T: Element, K: Debug + Eq>(
    tensor: &Tensor,
    expected: &[T],
    bits: fn(T) -> K,
) {
    assert_eq!(tensor.dtype(), T::descriptor());
    assert_eq!(
        tensor
            .to_vec::<T>()
            .unwrap()
            .into_iter()
            .map(bits)
            .collect::<Vec<_>>(),
        expected.iter().copied().map(bits).collect::<Vec<_>>()
    );
}

fn check_dtype<T: Element, K: Debug + Eq>(values: [T; 6], bits: fn(T) -> K) {
    let base = Tensor::from_iter(values, &[2, 3]).unwrap();
    let transposed = base.transpose(0, 1).unwrap();

    let view = transposed
        .index(&[range(1, 3), stepped(-1), IndexSpec::NewAxis])
        .unwrap();

    assert_eq!(view.shape(), &[2, 2, 1]);
    assert_elements(&view, &[values[4], values[1], values[5], values[2]], bits);
    assert_eq!(
        Value::realize(base.value()).unwrap().as_ptr(),
        Value::realize(view.value()).unwrap().as_ptr()
    );

    let picked = base
        .index(&[IndexSpec::Index(-1), IndexSpec::Index(0)])
        .unwrap();
    assert_eq!(picked.shape(), &[] as &[usize]);
    assert_elements(&picked, &[values[3]], bits);
    assert_elements(
        &picked.index(&[IndexSpec::Ellipsis]).unwrap(),
        &[values[3]],
        bits,
    );

    let empty = base.index(&[full(), range(1, 1)]).unwrap();
    assert_eq!(empty.shape(), &[2, 0]);
    assert_elements::<T, K>(&empty, &[], bits);

    // Both operands have offsets and non-unit or negative strides. The previous
    // transposed handle must retain its bytes after the target rebinds.
    let mut target = transposed.clone();
    let value = base.index(&[IndexSpec::Index(1), stepped(-1)]).unwrap();

    target
        .set_index_(&[full(), IndexSpec::Index(1)], &value)
        .unwrap();

    assert_elements(
        &target,
        &[
            values[0], values[5], values[1], values[4], values[2], values[3],
        ],
        bits,
    );
    assert_elements(
        &transposed,
        &[
            values[0], values[3], values[1], values[4], values[2], values[5],
        ],
        bits,
    );

    let row = Tensor::from_iter([values[4], values[5]], &[1, 1, 2]).unwrap();
    let mut target = base.clone();
    target.set_index_(&[full(), range(1, 3)], &row).unwrap();

    assert_elements(
        &target,
        &[
            values[0], values[4], values[5], values[3], values[4], values[5],
        ],
        bits,
    );

    target
        .set_index_(&[full(), range(1, 1)], &Tensor::scalar(values[0]).unwrap())
        .unwrap();

    assert_elements(
        &target,
        &[
            values[0], values[4], values[5], values[3], values[4], values[5],
        ],
        bits,
    );

    // Full coverage skips the base copy; an aliased RHS still reads the snapshot.
    let mut target = base.clone();
    let reversed = target.index(&[stepped(-1), stepped(-1)]).unwrap();

    target
        .set_index_(&[IndexSpec::Ellipsis], &reversed)
        .unwrap();

    assert_elements(&target, &values.into_iter().rev().collect::<Vec<_>>(), bits);

    let mut scalar = Tensor::scalar(values[0]).unwrap();
    scalar
        .set_index_(&[], &Tensor::from_iter([values[5]], &[1, 1]).unwrap())
        .unwrap();
    assert_elements(&scalar, &[values[5]], bits);

    let mut empty = Tensor::from_iter(std::iter::empty::<T>(), &[0, 3]).unwrap();
    empty
        .set_index_(&[full()], &Tensor::scalar(values[0]).unwrap())
        .unwrap();
    assert_elements::<T, K>(&empty, &[], bits);

    let invalid = target.set_index_(&[IndexSpec::Index(2)], &row).unwrap_err();
    assert_eq!(invalid.kind(), ErrorKind::Index);
    assert_elements(&target, &values.into_iter().rev().collect::<Vec<_>>(), bits);
}

#[test]
fn integer_and_bool_indexing_and_assignment_preserve_bits() {
    check_dtype(
        [Bool(0), Bool(1), Bool(1), Bool(0), Bool(1), Bool(0)],
        |value| value.0,
    );
    check_dtype([i8::MIN, 1, -2, 3, -4, i8::MAX], |value| value);
    check_dtype([u8::MIN, 1, 2, 3, 4, u8::MAX], |value| value);
    check_dtype([i16::MIN, 1, -2, 3, -4, i16::MAX], |value| value);
    check_dtype([u16::MIN, 1, 2, 3, 4, u16::MAX], |value| value);
    check_dtype([i32::MIN, 1, -2, 3, -4, i32::MAX], |value| value);
    check_dtype([u32::MIN, 1, 2, 3, 4, u32::MAX], |value| value);
    check_dtype([i64::MIN, 1, -2, 3, -4, i64::MAX], |value| value);
    check_dtype([u64::MIN, 1, 2, 3, 4, u64::MAX], |value| value);
    check_dtype([i128::MIN, 1, -2, 3, -4, i128::MAX], |value| value);
    check_dtype([u128::MIN, 1, 2, 3, 4, u128::MAX], |value| value);
}

#[test]
fn real_indexing_and_assignment_preserve_special_value_bits() {
    check_dtype(
        [
            f32::from_bits(0x7fc0_1234),
            -0.0,
            f32::from_bits(1),
            f32::INFINITY,
            f32::NEG_INFINITY,
            f32::MAX,
        ],
        f32::to_bits,
    );
    check_dtype(
        [
            f64::from_bits(0x7ff8_0000_0000_1234),
            -0.0,
            f64::from_bits(1),
            f64::INFINITY,
            f64::NEG_INFINITY,
            1.0 + f64::EPSILON,
        ],
        f64::to_bits,
    );
    check_dtype(
        [
            F16(0x7e35),
            F16(0x8000),
            F16(1),
            F16(0x7c00),
            F16(0xfc00),
            F16(0x7bff),
        ],
        |value| value.0,
    );
    check_dtype(
        [
            Bf16(0x7fd5),
            Bf16(0x8000),
            Bf16(1),
            Bf16(0x7f80),
            Bf16(0xff80),
            Bf16(0x7f7f),
        ],
        |value| value.0,
    );
}

#[test]
fn complex_indexing_and_assignment_preserve_component_bits() {
    check_dtype(
        [
            C64::new(f32::from_bits(0x7fc0_1234), -0.0),
            C64::new(-0.0, 0.0),
            C64::new(f32::from_bits(1), -f32::from_bits(1)),
            C64::new(f32::INFINITY, 2.0),
            C64::new(3.0, f32::NEG_INFINITY),
            C64::new(4.0, -5.0),
        ],
        |value| (value.re.to_bits(), value.im.to_bits()),
    );
    check_dtype(
        [
            C128::new(f64::from_bits(0x7ff8_0000_0000_1234), -0.0),
            C128::new(-0.0, 0.0),
            C128::new(f64::from_bits(1), -f64::from_bits(1)),
            C128::new(f64::INFINITY, 2.0),
            C128::new(3.0, f64::NEG_INFINITY),
            C128::new(1.0 + f64::EPSILON, -5.0),
        ],
        |value| (value.re.to_bits(), value.im.to_bits()),
    );
}

#[test]
fn assignment_dtype_error_preserves_the_target() {
    let mut target = Tensor::from_iter([1.0f64, 2.0, 3.0], &[3]).unwrap();
    let value = Tensor::from_iter([4.0f32], &[1]).unwrap();
    assert_eq!(
        target
            .set_index_(&[range(0, 1)], &value)
            .unwrap_err()
            .kind(),
        ErrorKind::Dtype
    );
    assert_eq!(target.to_vec::<f64>().unwrap(), [1.0, 2.0, 3.0]);
}
