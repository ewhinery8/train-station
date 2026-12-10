//! Bit-preserving movement and adjoints across every built-in storage representation.

use crate::dtype::{Bf16, Bool, C64, C128, Element, F16};
use crate::execution::Value;
use crate::ops::shared::tests::test_support::{args, forced, teams};
use crate::{BackwardOptions, IndexSpec, Tensor};

pub(in crate::ops) fn bytes(tensor: &Tensor) -> Vec<u8> {
    let length = tensor.numel() * tensor.dtype().width();
    if length == 0 {
        return Vec::new();
    }
    let lease = Value::realize(tensor.value()).unwrap();
    // SAFETY: all callers supply packed initialized tensors with padding-free encodings.
    unsafe {
        std::slice::from_raw_parts(lease.as_ptr().add(tensor.layout().byte_offset()), length)
            .to_vec()
    }
}

fn forward<E: Element>(values: [E; 5]) {
    forward_indexed(values, [2i64, 2, 0, 2, 0]);
    forward_indexed(values, [2i32, 2, 0, 2, 0]);
}

fn forward_indexed<E: Element, I: Element>(values: [E; 5], picks: [I; 5]) {
    let base = Tensor::from_slice(&values).unwrap();
    let index = Tensor::from_slice(&picks).unwrap();
    let source = Tensor::from_slice(&values).unwrap();
    let expected =
        Tensor::from_slice(&[values[4], values[1], values[3], values[3], values[4]]).unwrap();

    assert_eq!(
        bytes(&base.scatter(args(0, &index, &source)).unwrap()),
        bytes(&expected)
    );

    let empty = Tensor::from_slice::<I>(&[]).unwrap();
    assert_eq!(
        bytes(&base.scatter(args(0, &empty, &source)).unwrap()),
        bytes(&base)
    );

    let scalar = Tensor::from_iter([values[0]], &[]).unwrap();
    let scalar_index = Tensor::from_iter([picks[2]], &[]).unwrap();
    assert_eq!(
        bytes(&scalar.scatter(args(0, &scalar_index, &scalar)).unwrap()),
        bytes(&scalar)
    );

    let reversed = source
        .index(&[IndexSpec::Slice {
            start: None,
            end: None,
            step: -1,
        }])
        .unwrap();
    let expected =
        Tensor::from_slice(&[values[0], values[1], values[1], values[3], values[4]]).unwrap();
    assert_eq!(
        bytes(&base.scatter(args(-1, &index, &reversed)).unwrap()),
        bytes(&expected)
    );

    if !base.dtype().caps().is_differentiable() {
        assert!(base.requires_grad(true).is_err());
    }
}

#[test]
fn all_storage_dtypes_copy_exactly_with_duplicates_empty_scalar_and_reverse() {
    forward([Bool(0), Bool(1), Bool(0), Bool(1), Bool(0)]);
    macro_rules! integers {
        ($($element:ty),+ $(,)?) => {$(forward([<$element>::MIN, <$element>::MAX, 0, 1, 2]);)+};
    }
    integers!(i8, u8, i16, u16, i32, u32, i64, u64, i128, u128);
    forward([
        -0.0f32,
        f32::from_bits(1),
        f32::INFINITY,
        f32::NEG_INFINITY,
        f32::from_bits(0x7fc00042),
    ]);
    forward([
        -0.0f64,
        f64::from_bits(1),
        f64::INFINITY,
        f64::NEG_INFINITY,
        f64::from_bits(0x7ff8000000000042),
    ]);
    forward([
        F16::from_bits(0x8000),
        F16::from_bits(1),
        F16::from_bits(0x7c00),
        F16::from_bits(0xfc00),
        F16::from_bits(0x7e42),
    ]);
    forward([
        Bf16::from_bits(0x8000),
        Bf16::from_bits(1),
        Bf16::from_bits(0x7f80),
        Bf16::from_bits(0xff80),
        Bf16::from_bits(0x7fc2),
    ]);
    forward([
        C64::new(-0.0, 0.0),
        C64::new(f32::from_bits(1), -0.0),
        C64::new(f32::INFINITY, 1.0),
        C64::new(f32::NEG_INFINITY, 2.0),
        C64::new(f32::NAN, 3.0),
    ]);
    forward([
        C128::new(-0.0, 0.0),
        C128::new(f64::from_bits(1), -0.0),
        C128::new(f64::INFINITY, 1.0),
        C128::new(f64::NEG_INFINITY, 2.0),
        C128::new(f64::NAN, 3.0),
    ]);
}

fn gradient<E: Element>(add: bool, values: [E; 3], zero: E) {
    for index in [
        Tensor::from_slice(&[0i64, 0, 2]).unwrap(),
        Tensor::from_slice(&[0i32, 0, 2]).unwrap(),
    ] {
        gradient_indexed((add, zero), values, &index);
    }
}

fn gradient_indexed<E: Element>((add, zero): (bool, E), values: [E; 3], index: &Tensor) {
    for target_only in [false, true] {
        let base = Tensor::from_slice(&values)
            .unwrap()
            .requires_grad(true)
            .unwrap();
        let source = Tensor::from_iter(values.into_iter().chain([values[0]]), &[4])
            .unwrap()
            .requires_grad(!target_only)
            .unwrap();
        let output = if add {
            base.scatter_add(args(0, index, &source))
        } else {
            base.scatter(args(0, index, &source))
        }
        .unwrap();
        let seed = Tensor::from_slice(&values).unwrap();

        output
            .backward_with(BackwardOptions {
                seed: Some(seed),
                retain: false,
            })
            .unwrap();

        assert!(index.grad().is_none());
        let expected_base = if add { values } else { [zero, values[1], zero] };
        assert_eq!(
            bytes(&base.grad().unwrap()),
            bytes(&Tensor::from_slice(&expected_base).unwrap())
        );

        if !target_only {
            let expected = [
                if add { values[0] } else { zero },
                values[0],
                values[2],
                zero,
            ];
            assert_eq!(
                bytes(&source.grad().unwrap()),
                bytes(&Tensor::from_slice(&expected).unwrap())
            );
            assert_eq!(
                source.grad().unwrap().dtype().identity(),
                source.dtype().identity()
            );
        } else {
            assert!(source.grad().is_none());
        }
    }
}

pub(in crate::ops) fn all_gradients(add: bool) {
    gradient(add, [-0.0f32, 1.25, -2.5], 0.0);
    gradient(add, [-0.0f64, 1.25 + 2.0f64.powi(-40), -2.5], 0.0);
    gradient(
        add,
        [-0.0, 1.25, -2.5].map(F16::from_f32),
        F16::from_bits(0),
    );
    gradient(
        add,
        [-0.0, 1.25, -2.5].map(Bf16::from_f32),
        Bf16::from_bits(0),
    );
    gradient(
        add,
        [
            C64::new(-0.0, -0.0),
            C64::new(1.25, -2.0),
            C64::new(-2.5, 3.0),
        ],
        C64::new(0.0, 0.0),
    );
    gradient(
        add,
        [
            C128::new(-0.0, -0.0),
            C128::new(1.25, -2.0),
            C128::new(-2.5, 3.0),
        ],
        C128::new(0.0, 0.0),
    );
}

#[test]
fn seeded_gradients_preserve_dtype_signed_zero_and_last_writer_routing() {
    all_gradients(false);
}

#[test]
fn byte_width_adjoint_columns_are_disjoint_for_every_team() {
    for (schedule, workers) in teams() {
        let runtime = forced("scatter_cpu", schedule, workers);
        runtime.enter(|| {
            let base = Tensor::from_iter(std::iter::repeat_n(0.0f64, 16384 * 3), &[16384, 3])
                .unwrap()
                .requires_grad(true)
                .unwrap();
            let source = Tensor::from_iter(std::iter::repeat_n(1.25f64, 16384 * 3), &[16384, 3])
                .unwrap()
                .requires_grad(true)
                .unwrap();
            let index = Tensor::from_slice(&[0i64, 0, 2])
                .unwrap()
                .unsqueeze(0)
                .unwrap()
                .expand(&[16384, 3])
                .unwrap();

            let output = base.scatter(args(1, &index, &source)).unwrap();
            output
                .backward_with(BackwardOptions {
                    seed: Some(source.detach()),
                    retain: false,
                })
                .unwrap();

            let gradient = source.grad().unwrap().to_vec::<f64>().unwrap();
            assert!(
                gradient
                    .as_chunks::<3>()
                    .0
                    .iter()
                    .all(|row| *row == [0.0, 1.25, 1.25])
            );
        });
    }
}
