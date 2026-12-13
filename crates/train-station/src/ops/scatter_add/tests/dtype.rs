//! Ordered numeric accumulation, half publication precision and seeded typed adjoints.

use crate::Tensor;
use crate::dtype::{Bf16, Bool, C64, C128, Element, F16};
use crate::ops::scatter::tests::dtype::{all_gradients, bytes};
use crate::ops::shared::tests::test_support::{args, forced, teams};

fn forward<E: Element>(base: E, source: [E; 3], expected: E) {
    forward_indexed((base, expected), source, [0i64; 3]);
    forward_indexed((base, expected), source, [0i32; 3]);
}

fn forward_indexed<E: Element, I: Element>(
    (base, expected): (E, E),
    source: [E; 3],
    picks: [I; 3],
) {
    let target = Tensor::from_slice(&[base, base]).unwrap();
    let source = Tensor::from_slice(&source).unwrap();
    let index = Tensor::from_slice(&picks).unwrap();

    let output = target.scatter_add(args(0, &index, &source)).unwrap();
    assert_eq!(
        bytes(&output),
        bytes(&Tensor::from_slice(&[expected, base]).unwrap())
    );

    let empty = Tensor::from_slice::<I>(&[]).unwrap();
    assert_eq!(
        bytes(&target.scatter_add(args(0, &empty, &source)).unwrap()),
        bytes(&target)
    );
}

#[test]
fn every_integer_dtype_wraps_on_overflow_including_128_bits() {
    macro_rules! integers {
        ($($element:ty),+ $(,)?) => {$(
            forward(<$element>::MAX, [1 as $element, 2, 3], <$element>::MAX.wrapping_add(6));
        )+};
    }
    integers!(i8, u8, i16, u16, i32, u32, i64, u64, i128, u128);
}

#[test]
fn bool_addition_is_logical_or_over_duplicate_slots() {
    forward(Bool(0), [Bool(0), Bool(1), Bool(1)], Bool(1));
    forward(Bool(1), [Bool(1), Bool(1), Bool(1)], Bool(1));
    forward(Bool(0), [Bool(0); 3], Bool(0));
}

#[test]
fn real_and_complex_duplicate_chains_keep_source_order() {
    forward(0.0f32, [1.0e20, 1.0, -1.0e20], 0.0);
    forward(0.0f64, [1.0e100, 1.0, -1.0e100], 0.0);
    forward(
        C64::new(0.0, 0.0),
        [
            C64::new(1.0e20, -1.0e20),
            C64::new(1.0, 2.0),
            C64::new(-1.0e20, 1.0e20),
        ],
        C64::new(0.0, 0.0),
    );
    forward(
        C128::new(0.0, 0.0),
        [
            C128::new(1.0e100, -1.0e100),
            C128::new(1.0, 2.0),
            C128::new(-1.0e100, 1.0e100),
        ],
        C128::new(0.0, 0.0),
    );
    forward(-0.0f64, [-0.0; 3], -0.0);
    forward(
        F16::from_bits(0x8000),
        [F16::from_bits(0x8000); 3],
        F16::from_bits(0x8000),
    );
    forward(
        Bf16::from_bits(0x8000),
        [Bf16::from_bits(0x8000); 3],
        Bf16::from_bits(0x8000),
    );
}

#[test]
fn half_duplicate_chains_widen_once_and_round_only_at_publication() {
    forward(
        F16::from_f32(2048.0),
        [1.0, 1.0, -2048.0].map(F16::from_f32),
        F16::from_f32(2.0),
    );
    forward(
        Bf16::from_f32(256.0),
        [1.0, 1.0, -256.0].map(Bf16::from_f32),
        Bf16::from_f32(2.0),
    );
    forward(F16::from_bits(1), [F16::from_bits(1); 3], F16::from_bits(4));
    forward(
        Bf16::from_bits(1),
        [Bf16::from_bits(1); 3],
        Bf16::from_bits(4),
    );
}

#[test]
fn every_differentiable_dtype_routes_all_duplicate_cotangents() {
    all_gradients(true);
}

#[test]
fn nonfinite_values_and_bounds_failures_are_not_hidden_by_widening() {
    let index = Tensor::from_slice(&[0i64, 0]).unwrap();
    let base = Tensor::from_slice(&[F16::from_f32(f32::INFINITY)]).unwrap();
    let source =
        Tensor::from_slice(&[F16::from_f32(f32::NEG_INFINITY), F16::from_f32(1.0)]).unwrap();

    let output = base.scatter_add(args(0, &index, &source)).unwrap();
    assert!(output.to_vec::<F16>().unwrap()[0].to_f32().is_nan());

    let bad = Tensor::from_slice(&[0i64, -1]).unwrap();
    let output = base.scatter_add(args(0, &bad, &source)).unwrap();
    assert_eq!(
        output.to_vec::<F16>().unwrap_err().kind(),
        crate::ErrorKind::Index
    );
    assert!(!output.value().is_ready());
}

#[test]
fn widened_columns_handle_transpose_and_every_team() {
    for (schedule, workers) in teams() {
        let runtime = forced("scatter_add_cpu", schedule, workers);
        runtime.enter(|| {
            let base = Tensor::from_iter(
                std::iter::repeat_n(F16::from_f32(2048.0), 16384 * 3),
                &[16384, 3],
            )
            .unwrap();
            let source = Tensor::from_iter(
                [1.0, 1.0, -2048.0]
                    .map(F16::from_f32)
                    .into_iter()
                    .cycle()
                    .take(16384 * 3),
                &[16384, 3],
            )
            .unwrap();
            let index = Tensor::from_slice(&[0i64, 0, 0])
                .unwrap()
                .unsqueeze(0)
                .unwrap()
                .expand(&[16384, 3])
                .unwrap();

            for transposed in [false, true] {
                let (target, source, index, dim) = if transposed {
                    (
                        base.transpose(0, 1).unwrap(),
                        source.transpose(0, 1).unwrap(),
                        index.transpose(0, 1).unwrap(),
                        0,
                    )
                } else {
                    (base.clone(), source.clone(), index.clone(), 1)
                };

                let result = target.scatter_add(args(dim, &index, &source)).unwrap();
                let result = if transposed {
                    result.transpose(0, 1).unwrap().contiguous().unwrap()
                } else {
                    result
                };

                assert!(
                    result
                        .to_vec::<F16>()
                        .unwrap()
                        .as_chunks::<3>()
                        .0
                        .iter()
                        .all(|row| *row
                            == [
                                F16::from_f32(2.0),
                                F16::from_f32(2048.0),
                                F16::from_f32(2048.0)
                            ])
                );
            }
        });
    }
}
