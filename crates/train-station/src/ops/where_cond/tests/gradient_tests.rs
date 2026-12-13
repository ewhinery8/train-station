//! Independent masked-seed expectations, requested saves and dtype boundaries.

use crate::dtype::{C128, NumericKind};
use crate::gradtrack::{RequestedInputs, SaveKind, SavedOrigin};
use crate::ops::shared::simd::Isa;
use crate::ops::where_cond::backward::gradient;
use crate::ops::where_cond::kernels::packed::{GradientBlend, blend_gradients};
use crate::ops::where_cond::tests::dtype::bytes;
use crate::{BackwardOptions, ErrorKind, SliceRange, Tensor};

const DIFFERENTIABLE: [NumericKind; 6] = [
    NumericKind::F32,
    NumericKind::F64,
    NumericKind::F16,
    NumericKind::Bf16,
    NumericKind::C64,
    NumericKind::C128,
];

fn typed(values: &[f64], shape: &[usize], kind: NumericKind) -> Tensor {
    let tensor = if kind.dtype().caps().complex {
        Tensor::from_iter(
            values.iter().map(|&value| C128::new(value, -value * 0.5)),
            shape,
        )
        .unwrap()
    } else {
        Tensor::from_iter(values.iter().copied(), shape).unwrap()
    };
    tensor.cast(kind.dtype()).unwrap()
}

#[test]
fn nonuniform_seed_reduces_only_requested_branches_in_primal_dtype() {
    for kind in DIFFERENTIABLE {
        for (track_taken, track_other) in [(true, false), (false, true), (true, true)] {
            let taken = typed(&[1.0, 2.0, 3.0], &[1, 3], kind)
                .requires_grad(track_taken)
                .unwrap();
            let other = typed(&[4.0, 5.0], &[2, 1], kind)
                .requires_grad(track_other)
                .unwrap();
            let condition = Tensor::from_bool_slice(&[true, false, true, false, true, false])
                .unwrap()
                .reshape(&[2, 3])
                .unwrap();

            taken
                .where_cond(&condition, &other)
                .unwrap()
                .backward_with(BackwardOptions {
                    seed: Some(typed(&[0.5, -2.0, 1.25, 3.0, -0.75, 4.0], &[2, 3], kind)),
                    ..BackwardOptions::default()
                })
                .unwrap();

            if track_taken {
                let actual = taken.grad().unwrap();
                assert_eq!(actual.dtype().identity(), kind.dtype().identity());
                assert_eq!(
                    bytes(&actual.contiguous().unwrap()),
                    bytes(&typed(&[0.5, -0.75, 1.25], &[1, 3], kind))
                );
            } else {
                assert!(taken.grad().is_none());
            }

            if track_other {
                let actual = other.grad().unwrap();
                assert_eq!(actual.dtype().identity(), kind.dtype().identity());
                assert_eq!(
                    bytes(&actual.contiguous().unwrap()),
                    bytes(&typed(&[-2.0, 7.0], &[2, 1], kind))
                );
            } else {
                assert!(other.grad().is_none());
            }
        }
    }
}

#[test]
fn seed_views_and_nonfinite_values_route_without_multiplying_by_zero() {
    for kind in DIFFERENTIABLE {
        let taken = typed(&[1.0; 4], &[2, 2], kind).requires_grad(true).unwrap();
        let other = typed(&[2.0; 4], &[2, 2], kind).requires_grad(true).unwrap();
        let condition = Tensor::from_bool_slice(&[true, false, true, false])
            .unwrap()
            .reshape(&[2, 2])
            .unwrap();
        let seed = typed(&[-0.0, f64::NAN, f64::INFINITY, 1.25], &[2, 2], kind)
            .transpose(0, 1)
            .unwrap();

        taken
            .where_cond(&condition, &other)
            .unwrap()
            .backward_with(BackwardOptions {
                seed: Some(seed),
                ..BackwardOptions::default()
            })
            .unwrap();

        // The transposed seed is [-0, +inf; NaN, 1.25]. Inactive complex seeds
        // have two positive-zero components, independent of the typed fixture's sign.
        let expected_taken = typed(&[-0.0, 0.0, f64::NAN, 0.0], &[2, 2], kind);
        let expected_other = typed(&[0.0, f64::INFINITY, 0.0, 1.25], &[2, 2], kind);
        let width = kind.dtype().width();
        let mut left = bytes(&expected_taken);
        let mut right = bytes(&expected_other);
        for index in [1, 3] {
            left[index * width..(index + 1) * width].fill(0);
        }
        for index in [0, 2] {
            right[index * width..(index + 1) * width].fill(0);
        }

        assert_eq!(bytes(&taken.grad().unwrap().contiguous().unwrap()), left);
        assert_eq!(bytes(&other.grad().unwrap().contiguous().unwrap()), right);
    }
}

#[test]
fn empty_and_scalar_broadcast_vjps_keep_primal_shapes() {
    for kind in DIFFERENTIABLE {
        let taken = typed(&[], &[0, 2], kind).requires_grad(true).unwrap();
        let other = typed(&[2.0], &[], kind).requires_grad(true).unwrap();
        let condition = Tensor::from_iter([crate::Bool(1)], &[1, 1]).unwrap();

        taken
            .where_cond(&condition, &other)
            .unwrap()
            .backward_with(BackwardOptions {
                seed: Some(typed(&[], &[0, 2], kind)),
                ..BackwardOptions::default()
            })
            .unwrap();

        assert_eq!(taken.grad().unwrap().shape(), &[0, 2]);
        let gradient = other.grad().unwrap();
        assert_eq!(gradient.shape(), &[]);
        assert_eq!(bytes(&gradient), vec![0; kind.dtype().width()]);
    }
}

#[test]
fn half_broadcast_vjp_accumulates_in_f32_before_one_output_rounding() {
    for kind in [NumericKind::F16, NumericKind::Bf16] {
        let taken = typed(&[2.0], &[], kind).requires_grad(true).unwrap();
        let other = typed(&[3.0], &[], kind);
        let condition = Tensor::from_bool_slice(&[true; 3]).unwrap();

        taken
            .where_cond(&condition, &other)
            .unwrap()
            .backward_with(BackwardOptions {
                seed: Some(typed(&[2048.0, 1.0, -2048.0], &[3], kind)),
                ..BackwardOptions::default()
            })
            .unwrap();

        assert_eq!(
            bytes(&taken.grad().unwrap()),
            bytes(&typed(&[1.0], &[], kind))
        );
    }
}

#[test]
fn mixed_value_branches_return_real_and_complex_primal_cotangents() {
    let taken = Tensor::from_slice(&[1.0f32, 2.0])
        .unwrap()
        .requires_grad(true)
        .unwrap();
    let other = Tensor::from_iter([C128::new(3.0, 4.0)], &[])
        .unwrap()
        .requires_grad(true)
        .unwrap();
    let condition = Tensor::from_bool_slice(&[true, false]).unwrap();

    let output = taken.where_cond(&condition, &other).unwrap();
    assert_eq!(
        output.dtype().identity(),
        NumericKind::C64.dtype().identity()
    );

    output
        .backward_with(BackwardOptions {
            seed: Some(
                Tensor::from_slice(&[crate::C64::new(0.5, 2.0), crate::C64::new(3.0, -4.0)])
                    .unwrap(),
            ),
            ..BackwardOptions::default()
        })
        .unwrap();

    assert_eq!(taken.grad().unwrap().to_vec::<f32>().unwrap(), [0.5, 0.0]);
    assert_eq!(
        other.grad().unwrap().to_vec::<C128>().unwrap(),
        [C128::new(3.0, -4.0)]
    );
}

#[test]
fn requested_saves_keep_only_the_condition_data_and_demanded_metadata() {
    for ordinals in [&[0][..], &[2][..], &[0, 2][..]] {
        let demand = RequestedInputs::from_ordinals(ordinals);
        assert_eq!(
            gradient::save(&(), demand, SavedOrigin::input(1)),
            SaveKind::Tensor
        );

        for ordinal in [0, 2] {
            assert_eq!(
                gradient::save(&(), demand, SavedOrigin::input(ordinal)),
                if demand.contains(ordinal) {
                    SaveKind::Layout
                } else {
                    SaveKind::None
                }
            );
        }

        assert_eq!(
            gradient::save(&(), demand, SavedOrigin::output(0)),
            SaveKind::None
        );
    }
}

#[test]
fn packed_offset_seed_blends_both_branches_without_arithmetic() {
    let len = 67;
    let values: Vec<f64> = (0..len)
        .map(|index| match index % 7 {
            0 => -0.0,
            1 => f64::NAN,
            2 => f64::INFINITY,
            3 => f64::NEG_INFINITY,
            _ => index as f64 * 0.25,
        })
        .collect();
    let flags: Vec<bool> = (0..len).map(|index| index % 3 != 1).collect();

    for kind in DIFFERENTIABLE {
        for (track_taken, track_other) in [(true, true), (true, false), (false, true)] {
            let taken = typed(&values, &[len], kind)
                .requires_grad(track_taken)
                .unwrap();
            let other = typed(&values, &[len], kind)
                .requires_grad(track_other)
                .unwrap();

            let mut condition_bytes = vec![false, true];
            condition_bytes.extend(flags.iter().copied());
            condition_bytes.push(false);
            let condition = Tensor::from_bool_slice(&condition_bytes)
                .unwrap()
                .slice(0, SliceRange::new(2, len + 2))
                .unwrap();

            let mut seed_values = vec![0.0];
            seed_values.extend(values.iter().copied());
            seed_values.push(1.0);
            let seed = typed(&seed_values, &[len + 2], kind)
                .slice(0, SliceRange::new(1, len + 1))
                .unwrap();

            let width = kind.dtype().width();
            let seed_bytes = bytes(&seed.contiguous().unwrap());
            let mut taken_expected = vec![0u8; len * width];
            let mut other_expected = vec![0u8; len * width];
            for (index, &keep) in flags.iter().enumerate() {
                let slot = index * width..(index + 1) * width;
                if keep {
                    taken_expected[slot.clone()].copy_from_slice(&seed_bytes[slot]);
                } else {
                    other_expected[slot.clone()].copy_from_slice(&seed_bytes[slot]);
                }
            }

            taken
                .where_cond(&condition, &other)
                .unwrap()
                .backward_with(BackwardOptions {
                    seed: Some(seed),
                    ..BackwardOptions::default()
                })
                .unwrap();

            if track_taken {
                assert_eq!(bytes(&taken.grad().unwrap()), taken_expected.as_slice());
            }
            if track_other {
                assert_eq!(bytes(&other.grad().unwrap()), other_expected.as_slice());
            }
        }
    }
}

#[test]
fn mismatched_seed_dtype_or_shape_fails_at_the_gradient_boundary() {
    for (seed, expected) in [
        (
            Tensor::from_slice(&[1.0f32, 2.0]).unwrap(),
            ErrorKind::Dtype,
        ),
        (Tensor::from_slice(&[1.0f64]).unwrap(), ErrorKind::Shape),
    ] {
        let taken = Tensor::from_slice(&[1.0f64, 2.0])
            .unwrap()
            .requires_grad(true)
            .unwrap();
        let other = Tensor::from_slice(&[3.0f64, 4.0]).unwrap();
        let condition = Tensor::from_bool_slice(&[true, false]).unwrap();

        let error = taken
            .where_cond(&condition, &other)
            .unwrap()
            .backward_with(BackwardOptions {
                seed: Some(seed),
                ..BackwardOptions::default()
            })
            .unwrap_err();

        assert_eq!(error.kind(), expected);
        assert!(taken.grad().is_none());
    }
}

#[test]
fn packed_blend_matches_bitwise_select_on_scalar_and_vector_lanes() {
    let mut lanes = vec![None];

    if Isa::Sse.host_available() {
        lanes.push(Some(Isa::Sse));
    }
    if Isa::Avx2.host_available() {
        lanes.push(Some(Isa::Avx2));
    }
    if Isa::Avx512.host_available() {
        lanes.push(Some(Isa::Avx512));
    }

    for width in [1usize, 2, 4, 8, 16] {
        for isa in lanes.iter().copied() {
            assert_packed_blend(isa, width);
        }
    }
}

fn assert_packed_blend(isa: Option<Isa>, width: usize) {
    let len = 67usize;
    let seed: Vec<u8> = (0..len * width)
        .map(|index| {
            if index % 11 == 1 {
                0x80
            } else {
                (index * 17 + 3) as u8
            }
        })
        .collect();
    let condition: Vec<u8> = (0..len)
        .map(|index| if index % 3 == 1 { 0 } else { 2 })
        .collect();
    let range = (5usize, 61usize);
    let mut taken = vec![0xa5u8; len * width];
    let mut other = vec![0xa5u8; len * width];
    let both = GradientBlend {
        seed: seed.as_ptr(),
        condition: condition.as_ptr(),
        taken: taken.as_mut_ptr(),
        other: other.as_mut_ptr(),
    };

    // SAFETY: the vectors cover `len` elements and the two outputs are disjoint.
    unsafe { blend_gradients((isa, width), both, range) };

    assert_eq!(
        taken,
        branch_bytes((&seed, &condition, width), range, true),
        "{isa:?} {width}"
    );
    assert_eq!(
        other,
        branch_bytes((&seed, &condition, width), range, false),
        "{isa:?} {width}"
    );

    let mut only = vec![0xa5u8; len * width];
    let kept = GradientBlend {
        taken: only.as_mut_ptr(),
        other: std::ptr::null_mut(),
        ..both
    };

    // SAFETY: `taken` covers the range; the null branch is not stored.
    unsafe { blend_gradients((isa, width), kept, range) };

    assert_eq!(
        only,
        branch_bytes((&seed, &condition, width), range, true),
        "{isa:?} {width}"
    );
}

fn branch_bytes(inputs: (&[u8], &[u8], usize), range: (usize, usize), keep_true: bool) -> Vec<u8> {
    let (seed, condition, width) = inputs;
    let mut out = vec![0xa5u8; seed.len()];
    for (index, &keep) in condition.iter().enumerate().take(range.1).skip(range.0) {
        let slot = index * width..(index + 1) * width;
        if (keep != 0) == keep_true {
            out[slot.clone()].copy_from_slice(&seed[slot]);
        } else {
            out[slot].fill(0);
        }
    }

    out
}
