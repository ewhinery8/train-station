//! Mixed power result types, cast edges and snapshot updates.

use crate::dtype::{BF16_DTYPE, Bf16, F16, F32_DTYPE, F64_DTYPE};
use crate::{BackwardOptions, C128, ErrorKind, Tensor};

#[test]
fn mixed_forward_binds_original_buffers_and_replays_the_original_signature() {
    let base = Tensor::from_slice(&[2.0f32, 4.0]).unwrap();
    let exponent = Tensor::from_slice(&[3.0f64, 2.0]).unwrap();
    let output = base.apply_inputs(super::super::Pow, &[&exponent]).unwrap();
    let mut dependencies = Vec::new();
    assert!(output.value().defer_inputs(&mut dependencies, 2));
    assert_eq!(dependencies.len(), 2);
    assert!(std::rc::Rc::ptr_eq(&dependencies[0], base.value()));
    assert!(std::rc::Rc::ptr_eq(&dependencies[1], exponent.value()));

    let executable = output.executable().unwrap();
    assert_eq!(executable.plan().operation_count(), 1);
    assert_eq!(executable.plan().inputs()[0].dtype, F32_DTYPE.identity());
    assert_eq!(executable.plan().inputs()[1].dtype, F64_DTYPE.identity());
    let fresh_base = Tensor::from_slice(&[3.0f32, 5.0])
        .unwrap()
        .requires_grad(true)
        .unwrap();
    let fresh_exponent = Tensor::from_slice(&[2.0f64, 3.0]).unwrap();
    let replay = executable
        .run(base.value().runtime(), &[&fresh_base, &fresh_exponent])
        .unwrap()
        .remove(0);
    assert_eq!(replay.to_vec::<f64>().unwrap(), [9.0, 125.0]);
    replay
        .backward_with(BackwardOptions {
            seed: Some(Tensor::from_slice(&[0.5f64, -2.0]).unwrap()),
            ..Default::default()
        })
        .unwrap();
    assert_eq!(
        fresh_base.grad().unwrap().to_vec::<f32>().unwrap(),
        [3.0, -150.0]
    );
}

#[test]
fn mixed_inference_matches_the_catalog_for_every_builtin_pair_and_rank_class() {
    use crate::dtype::NumericKind;
    use crate::operation::{Promotion, TensorSpec};
    use crate::runtime::{BuiltinCpuProvider, Runtime};

    let runtime = Runtime::builder()
        .install(BuiltinCpuProvider)
        .unwrap()
        .build()
        .unwrap();
    for left in NumericKind::ALL {
        for right in NumericKind::ALL {
            for ranks in [[false, false], [true, false], [false, true], [true, true]] {
                let left_dtype = left.dtype();
                let right_dtype = right.dtype();
                let left_layout = crate::tensor::Layout::from_shape(
                    if ranks[0] { &[] } else { &[1] },
                    left_dtype.element_stride(),
                )
                .unwrap();
                let right_layout = crate::tensor::Layout::from_shape(
                    if ranks[1] { &[] } else { &[1] },
                    right_dtype.element_stride(),
                )
                .unwrap();
                let specs = [
                    TensorSpec::new(
                        left_dtype.identity(),
                        &left_layout,
                        crate::runtime::CPU_DEVICE,
                    ),
                    TensorSpec::new(
                        right_dtype.identity(),
                        &right_layout,
                        crate::runtime::CPU_DEVICE,
                    ),
                ];

                let expected = runtime
                    .catalog()
                    .result_dtype(
                        Promotion::Pairwise,
                        [
                            (left_dtype.identity(), ranks[0]),
                            (right_dtype.identity(), ranks[1]),
                        ],
                    )
                    .filter(|&dtype| dtype != crate::BOOL_DTYPE.identity());

                assert_eq!(
                    super::super::mixed::result_kind([&specs[0], &specs[1]])
                        .map(|kind| kind.dtype().identity()),
                    expected,
                    "{left:?} {right:?} {ranks:?}"
                );
            }
        }
    }
}

#[test]
fn mixed_real_pairs_use_the_common_dtype_in_both_orders() {
    let single = Tensor::from_slice(&[2.0f32, 4.0]).unwrap();
    let integer = Tensor::from_slice(&[3i64, 2]).unwrap();
    let narrow = Tensor::from_slice(&[3i32, 2]).unwrap();
    let double = Tensor::from_slice(&[3.0f64, 2.0]).unwrap();

    for exponent in [&integer, &narrow] {
        let output = single.pow(exponent).unwrap();
        assert_eq!(output.dtype().identity(), F32_DTYPE.identity());
        assert_eq!(output.to_vec::<f32>().unwrap(), [8.0, 16.0]);
        let output = exponent.pow(&single).unwrap();
        assert_eq!(output.dtype().identity(), F32_DTYPE.identity());
        assert_eq!(output.to_vec::<f32>().unwrap(), [9.0, 16.0]);
    }

    let output = single.pow(&double).unwrap();
    assert_eq!(output.dtype().identity(), F64_DTYPE.identity());
    assert_eq!(output.to_vec::<f64>().unwrap(), [8.0, 16.0]);
    let output = double.pow(&single).unwrap();
    assert_eq!(output.dtype().identity(), F64_DTYPE.identity());
    assert_eq!(output.to_vec::<f64>().unwrap(), [9.0, 16.0]);
}

#[test]
fn rank_zero_exponents_follow_result_type_and_keep_integer_parity() {
    let base = Tensor::from_slice(&[2.0f32, 4.0]).unwrap();
    let exponent = Tensor::from_iter([3.0f64], &[]).unwrap();
    let output = base.pow(&exponent).unwrap();
    assert_eq!(output.dtype().identity(), F32_DTYPE.identity());
    assert_eq!(output.to_vec::<f32>().unwrap(), [8.0, 64.0]);

    let base = Tensor::from_slice(&[-1i8, -1, 2]).unwrap();
    // The rank-zero integer wraps into I8: 255 becomes the odd exponent -1.
    let exponent = Tensor::from_iter([255i64], &[]).unwrap();
    assert_eq!(
        base.pow(&exponent).unwrap().to_vec::<i8>().unwrap(),
        [-1, -1, 0]
    );
}

#[test]
fn mixed_integer_power_wraps_and_truncates_negative_tensor_exponents() {
    let base = Tensor::from_slice(&[1i32, -1, -1, 2, 0, 2]).unwrap();
    let exponent = Tensor::from_slice(&[-3i64, -3, -2, -1, 0, 63]).unwrap();
    let output = base.pow(&exponent).unwrap();
    assert_eq!(output.to_vec::<i64>().unwrap(), [1, -1, 1, 0, 1, i64::MIN]);
}

#[test]
fn mixed_half_pairs_promote_and_empty_broadcasts_keep_the_output_width() {
    let base = Tensor::from_slice(&[F16::from_f32(2.0), F16::from_f32(4.0)]).unwrap();
    let exponent = Tensor::from_slice(&[Bf16::from_f32(3.0), Bf16::from_f32(2.0)]).unwrap();
    let output = base.pow(&exponent).unwrap();
    assert_eq!(output.dtype().identity(), F32_DTYPE.identity());
    assert_eq!(output.to_vec::<f32>().unwrap(), [8.0, 16.0]);

    let integer = Tensor::from_slice(&[3i64, 2]).unwrap();
    let output = exponent.pow(&integer).unwrap();
    assert_eq!(output.dtype().identity(), BF16_DTYPE.identity());
    assert_eq!(
        output.to_vec::<Bf16>().unwrap(),
        [Bf16::from_f32(27.0), Bf16::from_f32(4.0)]
    );

    let empty = Tensor::from_iter([0.0f32; 0], &[0, 3]).unwrap();
    let exponent = Tensor::from_iter([2.0f64; 3], &[1, 3]).unwrap();
    let output = empty.pow(&exponent).unwrap();
    assert_eq!(output.shape(), &[0, 3]);
    assert_eq!(output.dtype().identity(), F64_DTYPE.identity());
    assert!(output.to_vec::<f64>().unwrap().is_empty());
}

#[test]
fn mixed_power_reads_offset_transposed_operands_in_logical_order() {
    let base = Tensor::from_slice(&[99.0f32, 2.0, 3.0, 4.0, 5.0])
        .unwrap()
        .slice(0, crate::SliceRange::new(1, 5))
        .unwrap()
        .reshape(&[2, 2])
        .unwrap()
        .transpose(0, 1)
        .unwrap();
    let exponent = Tensor::from_iter([2.0f64, 3.0], &[1, 2]).unwrap();
    let output = base.pow(&exponent).unwrap();
    assert_eq!(output.shape(), &[2, 2]);
    assert_eq!(output.to_vec::<f64>().unwrap(), [4.0, 64.0, 9.0, 125.0]);
}

#[test]
fn promoted_broadcast_vjp_returns_each_operand_dtype_for_every_demand() {
    for demand in [[true, true], [true, false], [false, true]] {
        let base = Tensor::from_iter([2.0f32, 4.0], &[2, 1])
            .unwrap()
            .requires_grad(demand[0])
            .unwrap();
        let exponent = Tensor::from_iter([2.0f64, 3.0], &[1, 2])
            .unwrap()
            .requires_grad(demand[1])
            .unwrap();
        let output = base.pow(&exponent).unwrap();
        assert_eq!(output.dtype().identity(), F64_DTYPE.identity());
        output
            .backward_with(BackwardOptions {
                seed: Some(Tensor::from_iter([0.5f64, -2.0, 1.5, -0.25], &[2, 2]).unwrap()),
                ..Default::default()
            })
            .unwrap();

        assert_eq!(base.grad().is_some(), demand[0]);
        assert_eq!(exponent.grad().is_some(), demand[1]);
        if demand[0] {
            let gradient = base.grad().unwrap();
            assert_eq!(gradient.shape(), &[2, 1]);
            assert_eq!(gradient.dtype().identity(), F32_DTYPE.identity());
            assert_eq!(gradient.to_vec::<f32>().unwrap(), [-22.0, 0.0]);
        }
        if demand[1] {
            let gradient = exponent.grad().unwrap();
            assert_eq!(gradient.shape(), &[1, 2]);
            assert_eq!(gradient.dtype().identity(), F64_DTYPE.identity());
            for (actual, expected) in gradient.to_vec::<f64>().unwrap().into_iter().zip([
                50.0 * std::f64::consts::LN_2,
                -48.0 * std::f64::consts::LN_2,
            ]) {
                assert!((actual - expected).abs() <= 2.0 * f64::EPSILON * expected.abs());
            }
        }
    }
}

#[test]
fn integer_base_with_float_exponent_tracks_only_the_exponent() {
    let base = Tensor::from_slice(&[2i32, 4]).unwrap();
    let exponent = Tensor::from_slice(&[3.0f64, 2.0])
        .unwrap()
        .requires_grad(true)
        .unwrap();
    base.pow(&exponent)
        .unwrap()
        .backward_with(BackwardOptions {
            seed: Some(Tensor::from_slice(&[0.5f64, -2.0]).unwrap()),
            ..Default::default()
        })
        .unwrap();
    assert!(base.grad().is_none());

    for (actual, expected) in exponent
        .grad()
        .unwrap()
        .to_vec::<f64>()
        .unwrap()
        .into_iter()
        .zip([4.0 * std::f64::consts::LN_2, -64.0 * std::f64::consts::LN_2])
    {
        assert!((actual - expected).abs() <= 2.0 * f64::EPSILON * expected.abs());
    }
}

#[test]
fn real_to_complex_cast_vjp_projects_the_promoted_gradient() {
    let base = Tensor::from_slice(&[2.0f32])
        .unwrap()
        .requires_grad(true)
        .unwrap();
    let exponent = Tensor::from_slice(&[C128::new(3.0, 0.0)]).unwrap();
    let output = base.pow(&exponent).unwrap();
    let value = output.to_vec::<C128>().unwrap()[0];
    assert!((value.re - 8.0).abs() < 1.0e-14);
    assert_eq!(value.im, 0.0);

    output
        .backward_with(BackwardOptions {
            seed: Some(Tensor::from_slice(&[C128::new(0.5, 2.0)]).unwrap()),
            ..Default::default()
        })
        .unwrap();
    assert_eq!(base.grad().unwrap().to_vec::<f32>().unwrap(), [6.0]);
}

#[test]
fn mixed_inplace_power_casts_within_category_and_refuses_category_changes() {
    let mut target = Tensor::from_slice(&[2.0f32, 4.0]).unwrap();
    let exponent = Tensor::from_slice(&[3.0f64, 2.0]).unwrap();
    target.pow_(&exponent).unwrap();
    assert_eq!(target.to_vec::<f32>().unwrap(), [8.0, 16.0]);

    let mut integer = Tensor::from_slice(&[2i32, 3]).unwrap();
    integer
        .pow_(&Tensor::from_slice(&[3i64, 2]).unwrap())
        .unwrap();
    assert_eq!(integer.to_vec::<i32>().unwrap(), [8, 9]);
    assert_eq!(
        integer.pow_(&exponent).unwrap_err().kind(),
        ErrorKind::Dtype
    );
    assert_eq!(integer.to_vec::<i32>().unwrap(), [8, 9]);
    let complex = Tensor::from_slice(&[C128::new(2.0, 0.0)]).unwrap();
    assert_eq!(target.pow_(&complex).unwrap_err().kind(), ErrorKind::Dtype);
    assert_eq!(target.to_vec::<f32>().unwrap(), [8.0, 16.0]);
}
