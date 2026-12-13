//! Exact movement, index validation and seeded VJP matrix, shared by both reads.

use crate::dtype::{Bf16, Bool, C64, C128, Element, F16};
use crate::execution::Value;
use crate::gradtrack::{Differentiation, RequestedInputs, RequestedVjp, SaveKind, SavedOrigin};
use crate::ops::gather::Gather;
use crate::ops::shared::tests::test_support::{forced, teams};
use crate::{BackwardOptions, ErrorKind, IndexSpec, Tensor};

#[derive(Clone, Copy, Debug, Eq, PartialEq, Hash)]
pub(in crate::ops) enum Selection {
    Gather,
    IndexSelect,
}

impl Selection {
    fn apply(self, source: &Tensor, index: &Tensor) -> Tensor {
        match self {
            Self::Gather => source.gather(-1, index),
            Self::IndexSelect => source.index_select(-1, index),
        }
        .unwrap()
    }

    fn index<I: Element + From<u8>>(self, picks: &[u8], rows: usize) -> Tensor {
        let values: Vec<I> = picks.iter().copied().map(I::from).collect();
        let vector = Tensor::from_slice(&values).unwrap();
        match self {
            Self::Gather => vector
                .unsqueeze(0)
                .unwrap()
                .expand(&[rows, picks.len()])
                .unwrap(),
            Self::IndexSelect => vector,
        }
    }
}

fn bytes(tensor: &Tensor) -> Vec<u8> {
    assert!(tensor.layout().is_contiguous());
    let length = tensor.numel() * tensor.dtype().element_stride();

    if length == 0 {
        return Vec::new();
    }

    let lease = Value::realize(tensor.value()).unwrap();
    // SAFETY: these packed tensors contain initialized built-in encodings, without padding.
    unsafe {
        std::slice::from_raw_parts(lease.as_ptr().add(tensor.layout().byte_offset()), length)
            .to_vec()
    }
}

fn forward<E: Element>(operation: Selection, values: [E; 6]) {
    let source = Tensor::from_iter(values, &[2, 3]).unwrap();
    let expected = Tensor::from_slice(&[
        values[2], values[2], values[0], values[5], values[5], values[3],
    ])
    .unwrap();

    for index in [
        operation.index::<i32>(&[2, 2, 0], 2),
        operation.index::<i64>(&[2, 2, 0], 2),
    ] {
        let output = operation.apply(&source, &index);
        assert_eq!(output.shape(), &[2, 3]);
        assert_eq!(output.dtype().identity(), source.dtype().identity());
        assert_eq!(bytes(&output), bytes(&expected));

        // Negative source and index strides, then a non-packed source transpose.
        let reversed = source
            .index(&[
                IndexSpec::Ellipsis,
                IndexSpec::Slice {
                    start: None,
                    end: None,
                    step: -1,
                },
            ])
            .unwrap();
        let output = operation.apply(&reversed, &index);
        let expected = Tensor::from_slice(&[
            values[0], values[0], values[2], values[3], values[3], values[5],
        ])
        .unwrap();

        assert_eq!(bytes(&output), bytes(&expected));
    }

    for index in [
        operation.index::<i32>(&[], 2),
        operation.index::<i64>(&[], 2),
    ] {
        assert!(
            operation
                .apply(&source, &index)
                .to_vec::<E>()
                .unwrap()
                .is_empty()
        );
    }

    for vector in [
        Tensor::from_slice(&[-1i32, 3]).unwrap(),
        Tensor::from_slice(&[-1i64, 3]).unwrap(),
    ] {
        let index = if operation == Selection::Gather {
            vector.unsqueeze(0).unwrap()
        } else {
            vector
        };

        let output = operation.apply(&source, &index);
        let error = output.to_vec::<E>().err().unwrap();

        assert_eq!(error.kind(), ErrorKind::Index);
        assert!(error.to_string().contains("index -1"));
        assert!(!output.value().is_ready());
    }

    if !source.dtype().caps().is_differentiable() {
        assert_eq!(
            source
                .clone()
                .requires_grad(true)
                .map(|_| ())
                .unwrap_err()
                .kind(),
            ErrorKind::Dtype
        );
    }

    strided_and_scalar(operation, &source, values);
}

fn strided_and_scalar<E: Element>(operation: Selection, source: &Tensor, values: [E; 6]) {
    let transposed = source.transpose(0, 1).unwrap();
    let expected = Tensor::from_slice(&[
        values[3], values[3], values[0], values[4], values[4], values[1], values[5], values[5],
        values[2],
    ])
    .unwrap();

    for vector in [
        Tensor::from_slice(&[0i32, 1, 1]).unwrap(),
        Tensor::from_slice(&[0i64, 1, 1]).unwrap(),
    ] {
        let vector = vector
            .index(&[IndexSpec::Slice {
                start: None,
                end: None,
                step: -1,
            }])
            .unwrap();

        let index = if operation == Selection::Gather {
            vector.unsqueeze(0).unwrap().expand(&[3, 3]).unwrap()
        } else {
            vector
        };

        assert_eq!(
            bytes(&operation.apply(&transposed, &index)),
            bytes(&expected)
        );
    }

    let scalar = Tensor::from_iter([values[0]], &[]).unwrap();

    for index in [
        Tensor::from_iter([0i32], &[]).unwrap(),
        Tensor::from_iter([0i64], &[]).unwrap(),
    ] {
        assert_eq!(bytes(&operation.apply(&scalar, &index)), bytes(&scalar));
    }
}

pub(in crate::ops) fn all_values(operation: Selection) {
    forward(
        operation,
        [Bool(0), Bool(1), Bool(0), Bool(1), Bool(1), Bool(0)],
    );

    macro_rules! integers {
        ($($element:ty),+ $(,)?) => {$(
            forward(operation, [<$element>::MIN, <$element>::MAX, 0, 1, 2, 3]);
        )+};
    }
    integers!(i8, u8, i16, u16, i32, u32, i64, u64, i128, u128);

    forward(
        operation,
        [
            f32::NAN,
            -0.0,
            f32::from_bits(1),
            f32::INFINITY,
            f32::NEG_INFINITY,
            f32::MAX,
        ],
    );
    forward(
        operation,
        [
            f64::from_bits(0x7ff8_0000_0000_0042),
            -0.0,
            f64::from_bits(1),
            f64::INFINITY,
            f64::NEG_INFINITY,
            f64::MAX,
        ],
    );
    forward(
        operation,
        [
            F16(0x7e42),
            F16(0x8000),
            F16(1),
            F16(0x7c00),
            F16(0xfc00),
            F16(0x7bff),
        ],
    );
    forward(
        operation,
        [
            Bf16(0x7fc2),
            Bf16(0x8000),
            Bf16(1),
            Bf16(0x7f80),
            Bf16(0xff80),
            Bf16(0x7f7f),
        ],
    );
    forward(
        operation,
        [
            C64::new(-0.0, 1.0),
            C64::new(f32::NAN, f32::INFINITY),
            C64::new(1.0, -2.0),
            C64::new(2.0, 3.0),
            C64::new(f32::from_bits(1), -0.0),
            C64::new(f32::NEG_INFINITY, f32::MAX),
        ],
    );
    forward(
        operation,
        [
            C128::new(-0.0, 1.0),
            C128::new(f64::NAN, f64::INFINITY),
            C128::new(1.0, -2.0),
            C128::new(2.0, 3.0),
            C128::new(f64::from_bits(1), -0.0),
            C128::new(f64::NEG_INFINITY, f64::MAX),
        ],
    );
}

fn gradient<E: Element>(operation: Selection, (seed, expected): ([E; 6], [E; 6])) {
    let rows = 16_384;
    let shape = [rows, 3];

    for index in [
        operation.index::<i32>(&[2, 2, 0], rows),
        operation.index::<i64>(&[2, 2, 0], rows),
    ] {
        let source = Tensor::from_iter(seed.into_iter().cycle().take(rows * 3), &shape)
            .unwrap()
            .requires_grad(true)
            .unwrap();

        let output = operation.apply(&source, &index);
        assert!(!output.value().is_ready());

        output
            .backward_with(BackwardOptions {
                seed: Some(
                    Tensor::from_iter(seed.into_iter().cycle().take(rows * 3), &shape).unwrap(),
                ),
                retain: false,
            })
            .unwrap();

        let actual = source.grad().unwrap();
        assert_eq!(actual.dtype().identity(), source.dtype().identity());
        assert_eq!(
            bytes(&actual),
            bytes(&Tensor::from_iter(expected.into_iter().cycle().take(rows * 3), &shape).unwrap())
        );
    }
}

pub(in crate::ops) fn gradients(operation: Selection) {
    for (schedule, workers) in teams() {
        // The same scalar-cleanup schedule applies to the forward and the column adjoint.
        let name = if operation == Selection::Gather {
            "gather_cpu"
        } else {
            "index_select_cpu"
        };

        forced(name, schedule, workers).enter(|| {
            let seed = [1.0f32, 0.25, 2.0, 3.0, -0.5, 5.0];
            let expected = [2.0f32, 0.0, 1.25, 5.0, 0.0, 2.5];

            gradient(operation, (seed, expected));
            gradient(operation, (seed.map(f64::from), expected.map(f64::from)));

            let wide_seed = [
                1.0,
                f64::EPSILON,
                1.0e-300,
                1.0e300,
                -1.0e300,
                f64::from_bits(1),
            ];
            let wide_expected = [
                1.0e-300,
                0.0,
                1.0 + f64::EPSILON,
                f64::from_bits(1),
                0.0,
                0.0,
            ];

            gradient(operation, (wide_seed, wide_expected));
            gradient(
                operation,
                (
                    wide_seed.map(|value| C128::new(value, value)),
                    wide_expected.map(|value| C128::new(value, value)),
                ),
            );
            gradient(
                operation,
                (seed.map(F16::from_f32), expected.map(F16::from_f32)),
            );
            gradient(
                operation,
                (seed.map(Bf16::from_f32), expected.map(Bf16::from_f32)),
            );

            let imaginary_seed = [-1.0, 0.5, 2.0, 0.0, 1.0, -2.0];
            let imaginary_expected = [2.0, 0.0, -0.5, -2.0, 0.0, 1.0];

            gradient(
                operation,
                (
                    std::array::from_fn(|i| C64::new(seed[i], imaginary_seed[i])),
                    std::array::from_fn(|i| C64::new(expected[i], imaginary_expected[i])),
                ),
            );
            gradient(
                operation,
                (
                    std::array::from_fn(|i| {
                        C128::new(f64::from(seed[i]), f64::from(imaginary_seed[i]))
                    }),
                    std::array::from_fn(|i| {
                        C128::new(f64::from(expected[i]), f64::from(imaginary_expected[i]))
                    }),
                ),
            );
        });
    }
}

pub(in crate::ops) fn rejected_indices(operation: Selection) {
    let source = Tensor::from_iter([1.0f32; 6], &[2, 3]).unwrap();

    for index in [
        Tensor::from_bool_slice(&[true]).unwrap(),
        Tensor::from_slice(&[0u8]).unwrap(),
        Tensor::from_slice::<Bool>(&[]).unwrap(),
        Tensor::from_slice::<u8>(&[]).unwrap(),
    ] {
        let result = match operation {
            Selection::Gather => source.gather(0, &index),
            Selection::IndexSelect => source.index_select(0, &index),
        };

        if operation == Selection::Gather && index.numel() == 0 {
            assert!(result.unwrap().to_vec::<f32>().unwrap().is_empty());
            continue;
        }

        assert_eq!(result.map(|_| ()).unwrap_err().kind(), ErrorKind::Dtype);
    }
}

fn half_round_once<E: Element + From<f32>>(operation: Selection, magnitude: f32) {
    for index in [
        operation.index::<i32>(&[2, 2, 2], 2),
        operation.index::<i64>(&[2, 2, 2], 2),
    ] {
        let source = Tensor::from_iter([E::from(0.0); 6], &[2, 3])
            .unwrap()
            .requires_grad(true)
            .unwrap();

        let output = operation.apply(&source, &index);
        let seed = [magnitude, 1.0, -magnitude, magnitude, 1.0, -magnitude].map(E::from);

        output
            .backward_with(BackwardOptions {
                seed: Some(Tensor::from_iter(seed, &[2, 3]).unwrap()),
                retain: false,
            })
            .unwrap();

        assert_eq!(
            bytes(&source.grad().unwrap()),
            bytes(&Tensor::from_slice(&[0.0, 0.0, 1.0, 0.0, 0.0, 1.0].map(E::from)).unwrap())
        );
    }
}

pub(in crate::ops) fn half_and_empty_gradients(operation: Selection) {
    half_round_once::<F16>(operation, 2048.0);
    half_round_once::<Bf16>(operation, 256.0);

    for index in [
        operation.index::<i32>(&[], 2),
        operation.index::<i64>(&[], 2),
    ] {
        let source = Tensor::from_slice(&[1.0f64; 6])
            .unwrap()
            .reshape(&[2, 3])
            .unwrap()
            .requires_grad(true)
            .unwrap();

        let output = operation.apply(&source, &index);
        let seed = Tensor::from_iter(std::iter::empty::<f64>(), output.shape()).unwrap();

        output
            .backward_with(BackwardOptions {
                seed: Some(seed),
                retain: false,
            })
            .unwrap();

        assert_eq!(source.grad().unwrap().to_vec::<f64>().unwrap(), [0.0; 6]);
    }
}

#[test]
fn all_value_dtypes_preserve_encodings_with_both_index_widths() {
    all_values(Selection::Gather);
}

#[test]
fn all_floating_vjps_keep_primal_precision_and_column_order() {
    gradients(Selection::Gather);
}

#[test]
fn nonempty_masks_are_rejected_and_empty_masks_follow_aten() {
    rejected_indices(Selection::Gather);
}

#[test]
fn half_vjps_round_once_and_empty_indices_produce_zero_gradients() {
    half_and_empty_gradients(Selection::Gather);
}

#[test]
fn backward_reports_the_first_row_major_failure_with_i32_indices() {
    let source = Tensor::from_iter([0.0f64; 6], &[2, 3])
        .unwrap()
        .requires_grad(true)
        .unwrap();
    let index = Tensor::from_iter([0i32, 0, -1, 2, 0, 0], &[2, 3]).unwrap();

    let output = source.gather(0, &index).unwrap();
    let seed = Tensor::from_iter([1.0f64; 6], &[2, 3]).unwrap();

    let error = output
        .backward_with(BackwardOptions {
            seed: Some(seed),
            retain: false,
        })
        .unwrap_err();

    assert_eq!(error.kind(), ErrorKind::Index);
    assert!(error.to_string().contains("index -1"));
    assert!(source.grad().is_none());
}

#[test]
fn requested_save_plan_keeps_index_data_and_only_demanded_source_metadata() {
    let requested = Gather::REQUESTED.unwrap();
    let demand = RequestedInputs::from_ordinals(&[0]);

    assert_eq!(
        (requested.save)(&0, demand, SavedOrigin::input(0)),
        SaveKind::Layout
    );
    assert_eq!(
        (requested.save)(&0, demand, SavedOrigin::input(1)),
        SaveKind::Tensor
    );

    let empty = RequestedVjp::new(RequestedInputs::from_ordinals(&[]), &[], &[]);
    assert!((requested.vjp)(&0, empty).unwrap().is_empty());
}
