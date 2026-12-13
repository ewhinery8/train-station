//! Exact byte permutations and seeded adjoints for joins and materializers.

use crate::dtype::{Bf16, C64, C128, Element, F16, F64_DTYPE, NumericKind};
use crate::execution::Value;
use crate::{BackwardOptions, SliceRange, Tensor};

fn bytes(tensor: &Tensor) -> Vec<u8> {
    assert!(tensor.layout().is_contiguous());
    let lease = Value::realize(tensor.value()).unwrap();
    let length = tensor.numel() * tensor.dtype().element_stride();
    if length == 0 {
        return Vec::new();
    }

    // SAFETY: realization initialized the contiguous logical span, including any view offset.
    unsafe {
        std::slice::from_raw_parts(lease.as_ptr().add(tensor.layout().byte_offset()), length)
            .to_vec()
    }
}

fn assert_values<T: Element>(actual: &Tensor, expected: &[T]) {
    let expected = Tensor::from_slice(expected).unwrap();
    assert_eq!(actual.dtype().identity(), T::descriptor().identity());
    assert_eq!(bytes(actual), bytes(&expected));
}

fn exercise_encodings<T: Element>(values: [T; 5]) {
    let base = Tensor::from_slice(&values).unwrap();
    let source = base.slice(0, SliceRange::new(1, 5)).unwrap();
    let expanded = source.expand(&[2, 4]).unwrap();
    let transposed = expanded.transpose(0, 1).unwrap();
    let logical: Vec<T> = values[1..].iter().flat_map(|value| [*value; 2]).collect();
    assert_values(&transposed.contiguous().unwrap(), &logical);
    let compact = transposed.compact().unwrap();
    assert_values(&compact, &logical);
    let lease = Value::realize(compact.value()).unwrap();
    assert_eq!(lease.capacity(), logical.len() * size_of::<T>());

    let empty = Tensor::zeros_for(&[4, 0], T::descriptor()).unwrap();
    let joined = Tensor::concatenate(&[&transposed, &empty, &transposed], -1).unwrap();
    assert_eq!(joined.shape(), &[4, 4]);
    let expected: Vec<T> = values[1..].iter().flat_map(|value| [*value; 4]).collect();
    assert_values(&joined, &expected);
    let stacked = Tensor::stack(&[&transposed, &transposed], -1).unwrap();
    assert_eq!(stacked.shape(), &[4, 2, 2]);
    assert_values(&stacked, &expected);

    let scalar = Tensor::from_slice(&values[..1])
        .unwrap()
        .reshape(&[])
        .unwrap();
    assert_values(
        &Tensor::stack(&[&scalar, &scalar], -1).unwrap(),
        &[values[0]; 2],
    );

    for count in [0, 1, 3, 15, 16, 17, 33, 65] {
        let elements: Vec<T> = (0..2 * count).map(|index| values[index % 5]).collect();
        let matrix = Tensor::from_iter(elements.iter().copied(), &[2, count]).unwrap();
        let view = matrix.transpose(0, 1).unwrap();
        let expected: Vec<T> = (0..count)
            .flat_map(|index| [elements[index], elements[count + index]])
            .collect();

        assert_values(&view.contiguous().unwrap(), &expected);
        assert_values(&view.compact().unwrap(), &expected);
        assert_values(
            &Tensor::concatenate(&[&view, &view], 0).unwrap(),
            &expected.repeat(2),
        );
        assert_values(
            &Tensor::stack(&[&view, &view], 0).unwrap(),
            &expected.repeat(2),
        );
    }
}

#[test]
fn new_dtypes_preserve_signed_zero_subnormal_nan_and_infinity_bits() {
    exercise_encodings([F16(0), F16(0x8000), F16(1), F16(0x7d01), F16(0x7c00)]);
    exercise_encodings([Bf16(0), Bf16(0x8000), Bf16(1), Bf16(0x7f81), Bf16(0x7f80)]);
    exercise_encodings(
        [0, 1 << 63, 1, 0x7ff0_0000_0000_1234, 0x7ff0_0000_0000_0000].map(f64::from_bits),
    );
    exercise_encodings(
        [0, 1 << 31, 1, 0x7f80_1234, 0x7f80_0000]
            .map(|word| C64::new(f32::from_bits(word), f32::from_bits(word ^ (1 << 31)))),
    );
    exercise_encodings(
        [0, 1 << 63, 1, 0x7ff0_0000_0000_1234, 0x7ff0_0000_0000_0000]
            .map(|word| C128::new(f64::from_bits(word), f64::from_bits(word ^ (1 << 63)))),
    );
}

#[test]
fn joins_and_materializers_keep_all_seventeen_same_dtype_cells() {
    for kind in NumericKind::ALL {
        let source = Tensor::from_slice(&[0u8, 1, 1, 0])
            .unwrap()
            .cast(kind.dtype())
            .unwrap();
        let empty = Tensor::zeros_for(&[0], kind.dtype()).unwrap();
        let joined = Tensor::concatenate(&[&empty, &source, &source], -1).unwrap();

        assert_eq!(joined.dtype().identity(), kind.dtype().identity());
        assert_eq!(bytes(&joined), bytes(&source).repeat(2));
        let stack = Tensor::stack(&[&source, &source], 0).unwrap();
        assert_eq!(bytes(&stack), bytes(&source).repeat(2));
        let packed = source.compact().unwrap();
        assert_eq!(bytes(&packed), bytes(&source));
        assert_ne!(
            Value::realize(source.value()).unwrap().as_ptr(),
            Value::realize(packed.value()).unwrap().as_ptr()
        );
    }
}

#[test]
fn mixed_joins_promote_bool_half_real_complex_and_integer_inputs() {
    for (left, right, expected) in [
        (NumericKind::Bool, NumericKind::I8, NumericKind::I8),
        (NumericKind::I8, NumericKind::U8, NumericKind::I16),
        (NumericKind::I64, NumericKind::F16, NumericKind::F16),
        (NumericKind::F16, NumericKind::Bf16, NumericKind::F32),
        (NumericKind::F32, NumericKind::F64, NumericKind::F64),
        (NumericKind::F64, NumericKind::C64, NumericKind::C128),
        (NumericKind::F16, NumericKind::C64, NumericKind::C64),
        (NumericKind::C64, NumericKind::C128, NumericKind::C128),
    ] {
        for (left, right) in [(left, right), (right, left)] {
            let left = Tensor::from_slice(&[0u8, 1])
                .unwrap()
                .cast(left.dtype())
                .unwrap();
            let right = Tensor::from_slice(&[1u8, 0])
                .unwrap()
                .cast(right.dtype())
                .unwrap();

            let joined = Tensor::concatenate(&[&left, &right], -1).unwrap();
            assert_eq!(joined.dtype().identity(), expected.dtype().identity());
            let expected_join = Tensor::from_slice(&[0u8, 1, 1, 0])
                .unwrap()
                .cast(expected.dtype())
                .unwrap();
            assert_eq!(bytes(&joined), bytes(&expected_join));

            let stacked = Tensor::stack(&[&left, &right], -1).unwrap();
            assert_eq!(stacked.dtype().identity(), expected.dtype().identity());
            let expected_stack = Tensor::from_slice(&[0u8, 1, 1, 0])
                .unwrap()
                .cast(expected.dtype())
                .unwrap();
            assert_eq!(bytes(&stacked), bytes(&expected_stack));
        }
    }

    let half = Tensor::from_slice(&[F16(0x3c00)]).unwrap();
    let empty = Tensor::zeros_for(&[0], &F64_DTYPE).unwrap();
    let joined = Tensor::concatenate(&[&empty, &half], 0).unwrap();
    assert_eq!(joined.dtype().identity(), F64_DTYPE.identity());
    assert_values(&joined, &[1.0f64]);
}

fn seed(values: &[f64], shape: &[usize], kind: NumericKind) -> Tensor {
    if kind.dtype().caps().complex {
        Tensor::from_iter(
            values.iter().map(|&value| C128::new(value, -value * 0.5)),
            shape,
        )
        .unwrap()
        .cast(kind.dtype())
        .unwrap()
    } else {
        Tensor::from_iter(values.iter().copied(), shape)
            .unwrap()
            .cast(kind.dtype())
            .unwrap()
    }
}

#[test]
fn seeded_joins_return_only_requested_parts_in_each_primal_dtype() {
    for kind in [
        NumericKind::F32,
        NumericKind::F64,
        NumericKind::F16,
        NumericKind::Bf16,
        NumericKind::C64,
        NumericKind::C128,
    ] {
        let left = seed(&[1.0, 2.0], &[2], kind).requires_grad(true).unwrap();
        let gap = Tensor::from_slice(&[3.0f64]).unwrap();
        let right = seed(&[4.0], &[1], kind).requires_grad(true).unwrap();
        let output = Tensor::concatenate(&[&left, &gap, &right], -1).unwrap();
        let output_kind = NumericKind::from_identity(output.dtype().identity()).unwrap();

        output
            .backward_with(BackwardOptions {
                seed: Some(seed(&[0.5, -2.0, 7.0, 1.25], &[4], output_kind)),
                ..BackwardOptions::default()
            })
            .unwrap();

        assert_eq!(
            bytes(&left.grad().unwrap().contiguous().unwrap()),
            bytes(&seed(&[0.5, -2.0], &[2], kind))
        );
        assert_eq!(
            bytes(&right.grad().unwrap().contiguous().unwrap()),
            bytes(&seed(&[1.25], &[1], kind))
        );

        let left = seed(&[1.0, 2.0], &[2], kind).requires_grad(true).unwrap();
        let gap = Tensor::from_slice(&[3.0f64, 4.0]).unwrap();
        let right = seed(&[5.0, 6.0], &[2], kind).requires_grad(true).unwrap();
        let output = Tensor::stack(&[&left, &gap, &right], -1).unwrap();
        let output_kind = NumericKind::from_identity(output.dtype().identity()).unwrap();

        output
            .backward_with(BackwardOptions {
                seed: Some(seed(
                    &[0.5, 7.0, -2.0, 1.25, 8.0, -0.5],
                    &[2, 3],
                    output_kind,
                )),
                ..BackwardOptions::default()
            })
            .unwrap();

        assert_eq!(
            bytes(&left.grad().unwrap().contiguous().unwrap()),
            bytes(&seed(&[0.5, 1.25], &[2], kind))
        );
        assert_eq!(
            bytes(&right.grad().unwrap().contiguous().unwrap()),
            bytes(&seed(&[-2.0, -0.5], &[2], kind))
        );
    }
}

#[test]
fn materializers_keep_seeded_gradients_on_noncontiguous_leaves() {
    for kind in [
        NumericKind::F64,
        NumericKind::F16,
        NumericKind::Bf16,
        NumericKind::C64,
        NumericKind::C128,
    ] {
        for compact in [false, true] {
            let input = seed(&[1.0, 2.0, 3.0, 4.0, 5.0, 6.0], &[2, 3], kind)
                .transpose(0, 1)
                .unwrap()
                .requires_grad(true)
                .unwrap();

            let output = if compact {
                input.compact()
            } else {
                input.contiguous()
            }
            .unwrap();

            let cotangent = seed(&[0.5, -2.0, 1.25, 7.0, -0.5, 8.0], &[3, 2], kind);
            output
                .backward_with(BackwardOptions {
                    seed: Some(cotangent.clone()),
                    ..BackwardOptions::default()
                })
                .unwrap();

            assert_eq!(
                bytes(&input.grad().unwrap().contiguous().unwrap()),
                bytes(&cotangent)
            );
        }
    }
}

#[test]
fn promoted_half_gradients_round_once_and_drop_complex_imaginary_parts() {
    for (kind, expected) in [
        (NumericKind::F16, vec![0x00, 0x3c, 0x02, 0x3c]),
        (NumericKind::Bf16, vec![0x80, 0x3f, 0x82, 0x3f]),
    ] {
        let left = Tensor::from_slice(&[1.0f32, 2.0])
            .unwrap()
            .cast(kind.dtype())
            .unwrap()
            .requires_grad(true)
            .unwrap();
        let right = Tensor::from_slice(&[C128::new(1.0, 2.0)]).unwrap();
        let output = Tensor::concatenate(&[&left, &right], 0).unwrap();

        let spacing = if kind == NumericKind::F16 {
            1.0 / 1024.0
        } else {
            1.0 / 128.0
        };
        let cotangent = Tensor::from_slice(&[
            C128::new(1.0 + spacing * 0.5, 9.0),
            C128::new(1.0 + spacing * 1.5, -9.0),
            C128::new(0.0, 0.0),
        ])
        .unwrap();

        output
            .backward_with(BackwardOptions {
                seed: Some(cotangent),
                ..BackwardOptions::default()
            })
            .unwrap();

        assert_eq!(bytes(&left.grad().unwrap().contiguous().unwrap()), expected);
    }
}

#[test]
fn fused_promotion_reads_strides_and_keeps_wide_integer_bits() {
    let half = Tensor::from_iter(
        [F16(0x3c01), F16(0x4001), F16(0x4201), F16(0x4401)],
        &[2, 2],
    )
    .unwrap()
    .transpose(0, 1)
    .unwrap();
    let double = Tensor::from_iter([5.0f64, 6.0, 7.0, 8.0], &[2, 2]).unwrap();
    let expected = [
        1.0009765625f64,
        3.001953125,
        5.0,
        6.0,
        2.001953125,
        4.00390625,
        7.0,
        8.0,
    ];

    let joined = Tensor::concatenate(&[&half, &double], -1).unwrap();
    assert_eq!(joined.shape(), &[2, 4]);
    assert_values(&joined, &expected);
    let stacked = Tensor::stack(&[&half, &double], 1).unwrap();
    assert_eq!(stacked.shape(), &[2, 2, 2]);
    assert_values(&stacked, &expected);

    let signed = Tensor::from_slice(&[i64::MIN + 7]).unwrap();
    let unsigned = Tensor::from_slice(&[u64::MAX]).unwrap();
    let joined = Tensor::concatenate(&[&signed, &unsigned], 0).unwrap();
    assert_values(&joined, &[i128::from(i64::MIN + 7), i128::from(u64::MAX)]);
}
