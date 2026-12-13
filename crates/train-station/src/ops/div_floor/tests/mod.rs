//! Floor-division values, shape/layout boundaries, snapshot failures and zero-gradient state.

use crate::dtype::{F16_DTYPE, F32_DTYPE, F64_DTYPE};
use crate::ops::DivFloor;
use crate::{BackwardOptions, ErrorKind, Tensor};

macro_rules! floor_tests {
    ($module:ident, $float:ty) => {
        mod $module {
            use super::*;
            type Float = $float;

            fn tensor(values: &[f64], shape: &[usize]) -> Tensor {
                Tensor::from_iter(values.iter().map(|&value| value as Float), shape).unwrap()
            }

            fn assert_values(output: &Tensor, values: &[f64]) {
                let actual = output.to_vec::<Float>().unwrap();
                assert_eq!(actual.len(), values.len());
                for (actual, &expected) in actual.iter().zip(values) {
                    let expected = expected as Float;
                    if expected.is_nan() {
                        assert!(actual.is_nan());
                    } else {
                        assert_eq!(actual.to_bits(), expected.to_bits());
                    }
                }
            }

            #[test]
            fn sign_ieee_and_rounded_remainder_contract() {
                let (inf, nan) = (f64::INFINITY, f64::NAN);
                let dividend = [
                    7.5, -7.5, 7.5, -7.5, 0.0, -0.0, 0.0, -0.0, 6.0, 1.0, -1.0, 0.0, inf, 1.0,
                    -1.0, nan,
                ];
                let divisor = [
                    3.0, 3.0, -3.0, -3.0, 3.0, 3.0, -3.0, -3.0, 0.3, 0.0, -0.0, 0.0, 3.0, inf, inf,
                    2.0,
                ];
                let mut expected = [
                    2.0, -3.0, -3.0, 2.0, 0.0, -0.0, -0.0, 0.0, 19.0, inf, inf, nan, nan, 0.0,
                    -1.0, nan,
                ];
                expected[8] = if std::mem::size_of::<Float>() == 8 {
                    20.0
                } else {
                    19.0
                };

                let result = tensor(&dividend, &[16])
                    .div_floor(&tensor(&divisor, &[16]))
                    .unwrap();
                assert_values(&result, &expected);

                assert_values(
                    &tensor(&[-7.5], &[1])
                        .div_trunc(&tensor(&[3.0], &[1]))
                        .unwrap(),
                    &[-2.0],
                );
                assert_values(
                    &tensor(&[-7.5], &[1]).fmod(&tensor(&[3.0], &[1])).unwrap(),
                    &[-1.5],
                );
                assert_values(
                    &tensor(&[-7.5], &[1])
                        .remainder(&tensor(&[3.0], &[1]))
                        .unwrap(),
                    &[1.5],
                );
            }

            #[test]
            fn tails_scalars_broadcasts_views_and_empty() {
                for length in 0..=33 {
                    let data: Vec<f64> = (0..length).map(|index| index as f64 - 16.5).collect();
                    let expected: Vec<f64> =
                        data.iter().map(|value| (value / 2.0).floor()).collect();
                    let input = tensor(&data, &[length]);
                    let out = input.div_floor(&tensor(&[2.0], &[])).unwrap();
                    assert_values(&out, &expected);
                }

                assert_values(
                    &tensor(&[-7.5], &[])
                        .div_floor(&tensor(&[3.0], &[]))
                        .unwrap(),
                    &[-3.0],
                );

                let base = tensor(&[99.0, 7.5, -7.5, 9.5, -9.5, 99.0], &[6]);
                let view = base
                    .slice(0, crate::SliceRange::new(1, 5))
                    .unwrap()
                    .reshape(&[2, 2])
                    .unwrap()
                    .transpose(0, 1)
                    .unwrap();
                let out = view.div_floor(&tensor(&[2.0, -2.0], &[2])).unwrap();
                assert_values(&out, &[3.0, -5.0, -4.0, 4.0]);
                let empty = tensor(&[], &[0, 3])
                    .div_floor(&tensor(&[2.0, 3.0, 4.0], &[1, 3]))
                    .unwrap();
                assert_eq!(empty.shape(), &[0, 3]);
                assert_values(&empty, &[]);
            }

            #[test]
            fn each_available_isa_has_the_same_bits_and_a_truthful_scalar_configuration() {
                use crate::kernel::DispatchMode;
                use crate::ops::shared::simd::Isa;
                use crate::{BuiltinCpuProvider, Runtime};
                let double = std::mem::size_of::<Float>() == 8;
                let names = if double {
                    [
                        "div_floor_f64_cpu_scalar",
                        "div_floor_f64_cpu_sse",
                        "div_floor_f64_cpu_avx2",
                        "div_floor_f64_cpu_avx512",
                    ]
                } else {
                    [
                        "div_floor_cpu_scalar",
                        "div_floor_cpu_sse",
                        "div_floor_cpu_avx2",
                        "div_floor_cpu_avx512",
                    ]
                };
                let count = crate::kernel::ELEMENTWISE_GRAIN * 4 + 3;
                let values: Vec<Float> = (0..count)
                    .map(|index| (index % 17) as Float - 8.5)
                    .collect();
                let divisors: Vec<Float> = (0..count)
                    .map(|index| if index == count - 1 { -0.0 } else { -2.0 })
                    .collect();
                let expected: Vec<Float> = values
                    .iter()
                    .zip(&divisors)
                    .map(|(&dividend, &divisor)| {
                        if divisor == 0.0 {
                            dividend / divisor
                        } else {
                            (dividend / divisor).floor()
                        }
                    })
                    .collect();

                for (kernel, isa) in names.into_iter().zip([
                    None,
                    Some(Isa::Sse),
                    Some(Isa::Avx2),
                    Some(Isa::Avx512),
                ]) {
                    if isa.is_some_and(|isa| !isa.host_available()) {
                        continue;
                    }
                    for workers in 1..=if cfg!(feature = "parallel") { 2 } else { 1 } {
                        let schedule = if workers == 1 {
                            "serial-scalar-cleanup"
                        } else {
                            "team2-scalar-cleanup"
                        };

                        let runtime = Runtime::builder()
                            .cpu_features(crate::runtime::CpuFeatures::ALL)
                            .dispatch_trace_limit(4)
                            .dispatch_mode(DispatchMode::force_schedule(
                                (kernel, "1.0.0"),
                                (schedule, workers),
                            ))
                            .install(BuiltinCpuProvider)
                            .unwrap()
                            .build()
                            .unwrap();

                        let actual = runtime.enter(|| {
                            Tensor::from_slice(&values)
                                .unwrap()
                                .div_floor(&Tensor::from_slice(&divisors).unwrap())
                                .unwrap()
                                .to_vec::<Float>()
                                .unwrap()
                        });

                        for (dividend, divisor) in actual.iter().zip(&expected) {
                            assert_eq!(dividend.to_bits(), divisor.to_bits());
                        }

                        let path = runtime.selected_paths()[0];
                        assert_eq!(path.name, kernel);
                        assert_eq!(path.workers(), workers);
                        assert_eq!(path.isa(), crate::kernel::IsaLane::Scalar);
                        assert_eq!(path.configuration().name(), schedule);
                    }
                }
            }

            #[test]
            fn empty_and_scalar_gradients_keep_the_original_shapes() {
                for shape in [&[][..], &[0, 3][..]] {
                    let count = shape.iter().product();
                    let left = tensor(&vec![7.5; count], shape)
                        .requires_grad(true)
                        .unwrap();
                    let right = tensor(&[2.0], &[]).requires_grad(true).unwrap();
                    let output = left.div_floor(&right).unwrap();
                    output
                        .backward_with(BackwardOptions {
                            seed: Some(tensor(&vec![-2.5; count], shape)),
                            ..Default::default()
                        })
                        .unwrap();

                    assert_eq!(left.grad().unwrap().shape(), shape);
                    assert_eq!(right.grad().unwrap().shape(), &[]);
                    assert_values(&left.grad().unwrap(), &vec![0.0; count]);
                    assert_values(&right.grad().unwrap(), &[0.0]);
                }
            }

            #[test]
            fn snapshot_updates_preserve_aliases_and_fail_atomically() {
                let base = tensor(&[7.5, -7.5, 9.5, -9.5], &[2, 2]);
                let mut target = base.transpose(0, 1).unwrap();
                target.div_floor_(&tensor(&[2.0], &[])).unwrap();
                assert_values(&target, &[3.0, 4.0, -4.0, -5.0]);
                assert_values(&base, &[7.5, -7.5, 9.5, -9.5]);

                let alias = target.clone();
                assert_eq!(
                    target
                        .div_floor_(&tensor(&[2.0; 3], &[3]))
                        .unwrap_err()
                        .kind(),
                    ErrorKind::Shape
                );
                assert_values(&target, &[3.0, 4.0, -4.0, -5.0]);
                assert_values(&alias, &[3.0, 4.0, -4.0, -5.0]);

                let mut scalar = tensor(&[7.5], &[]);
                assert_eq!(
                    scalar
                        .div_floor_(&tensor(&[2.0, 3.0], &[2]))
                        .unwrap_err()
                        .kind(),
                    ErrorKind::Shape
                );
                assert_values(&scalar, &[7.5]);

                target.div_floor_(&tensor(&[0.0], &[])).unwrap();
                assert_values(
                    &target,
                    &[
                        f64::INFINITY,
                        f64::INFINITY,
                        f64::NEG_INFINITY,
                        f64::NEG_INFINITY,
                    ],
                );
            }

            #[test]
            fn every_requested_gradient_is_present_positive_zero_even_for_nonfinite_seeds() {
                for demand in 1..=3 {
                    let left = tensor(&[7.5, -7.5, 0.0, f64::INFINITY], &[2, 2])
                        .requires_grad(demand & 1 != 0)
                        .unwrap();
                    let right = tensor(&[2.0, 0.0], &[2])
                        .requires_grad(demand & 2 != 0)
                        .unwrap();
                    let output = left.div_floor(&right).unwrap();
                    let options = BackwardOptions {
                        seed: Some(tensor(&[f64::NAN, f64::INFINITY, -0.0, -2.5], &[2, 2])),
                        retain: true,
                    };

                    output.backward_with(options.clone()).unwrap();
                    output.backward_with(options).unwrap();

                    for (ordinal, input) in [left, right].iter().enumerate() {
                        if demand & (1 << ordinal) != 0 {
                            let gradient = input.grad().expect("present zero");
                            assert_eq!(gradient.shape(), input.shape());
                            assert_eq!(gradient.dtype().identity(), input.dtype().identity());
                            assert_values(&gradient, &vec![0.0; input.numel()]);
                        } else {
                            assert!(input.grad().is_none());
                        }
                    }
                }
            }

            #[test]
            fn detached_and_no_grad_have_no_edge_and_failed_leaf_update_preserves_gradient() {
                let mut left = tensor(&[7.5, -7.5], &[2]).requires_grad(true).unwrap();
                let right = tensor(&[2.0], &[]);
                let detached = left.detach().div_floor(&right).unwrap();
                assert!(detached.backward().is_err());
                {
                    let _guard = crate::no_grad();
                    assert!(left.div_floor(&right).unwrap().backward().is_err());
                }

                left.div_floor(&right)
                    .unwrap()
                    .backward_with(BackwardOptions {
                        seed: Some(tensor(&[1.0, -1.0], &[2])),
                        ..Default::default()
                    })
                    .unwrap();

                assert_eq!(
                    left.div_floor_(&right).unwrap_err().kind(),
                    ErrorKind::Gradient
                );
                assert_values(&left, &[7.5, -7.5]);
                assert_values(&left.grad().unwrap(), &[0.0, 0.0]);
            }
        }
    };
}

floor_tests!(f32_values, f32);
floor_tests!(f64_values, f64);

#[test]
fn mixed_floats_use_rank_zero_promotion_and_restore_gradient_dtype() {
    for (left_zero, right_zero) in [(false, false), (false, true), (true, false), (true, true)] {
        let left = Tensor::from_iter([6.0f32], if left_zero { &[] } else { &[1] })
            .unwrap()
            .requires_grad(true)
            .unwrap();
        let right = Tensor::from_iter([0.3f64], if right_zero { &[] } else { &[1] })
            .unwrap()
            .requires_grad(true)
            .unwrap();

        let result = left.div_floor(&right).unwrap();
        let double = left_zero || !right_zero;
        assert_eq!(
            result.dtype().identity(),
            if double {
                F64_DTYPE.identity()
            } else {
                F32_DTYPE.identity()
            }
        );

        let seed = if double {
            Tensor::from_iter([f64::NAN], result.shape()).unwrap()
        } else {
            Tensor::from_iter([f32::NAN], result.shape()).unwrap()
        };

        result
            .backward_with(BackwardOptions {
                seed: Some(seed),
                ..Default::default()
            })
            .unwrap();

        assert_eq!(left.grad().unwrap().to_vec::<f32>().unwrap(), [0.0]);
        assert_eq!(right.grad().unwrap().to_vec::<f64>().unwrap(), [0.0]);
        assert_eq!(left.grad().unwrap().shape(), left.shape());
        assert_eq!(right.grad().unwrap().shape(), right.shape());
    }
}

#[test]
fn typed_operation_promotes_a_mixed_float_pair_to_the_wider_dtype() {
    let left = Tensor::from_slice(&[6.0f32]).unwrap();
    assert_eq!(
        left.apply_inputs(DivFloor, &[&Tensor::from_slice(&[0.3f32]).unwrap()])
            .unwrap()
            .to_vec::<f32>()
            .unwrap(),
        [19.0]
    );

    let wide = left
        .apply_inputs(DivFloor, &[&Tensor::from_slice(&[0.3f64]).unwrap()])
        .unwrap();
    assert_eq!(wide.dtype().identity(), F64_DTYPE.identity());
}

#[test]
fn complex_operands_are_refused_before_promotion_or_snapshot_update() {
    let float = Tensor::from_slice(&[7.5f32]).unwrap();
    let complex = Tensor::from_slice(&[crate::C64::new(1.0, 2.0)]).unwrap();
    let half = float.cast(&F16_DTYPE).unwrap();

    for other in [&complex, &float, &half] {
        for (left, right) in [(&complex, other), (other, &complex)] {
            assert_eq!(
                left.div_floor(right).err().unwrap().kind(),
                ErrorKind::Dtype
            );
            assert_eq!(
                left.apply_inputs(DivFloor, &[right]).err().unwrap().kind(),
                ErrorKind::Dtype
            );
        }
    }

    let mut target = float.clone();
    assert_eq!(
        target.div_floor_(&complex).unwrap_err().kind(),
        ErrorKind::Dtype
    );
    assert_eq!(target.to_vec::<f32>().unwrap(), [7.5]);
}

#[test]
fn a_custom_catalog_without_float_promotion_returns_a_dtype_error() {
    let mut builder = crate::Runtime::builder();
    builder.register_dtype(F32_DTYPE).unwrap();
    builder.register_dtype(F64_DTYPE).unwrap();
    builder.register_device(crate::runtime::CPU_DEVICE).unwrap();
    super::install_div_floor(&mut builder).unwrap();
    let runtime = builder.build().unwrap();

    runtime.enter(|| {
        let left = Tensor::from_slice(&[7.5f32]).unwrap();
        let right = Tensor::from_slice(&[2.0f64]).unwrap();
        assert_eq!(
            left.div_floor(&right).err().unwrap().kind(),
            ErrorKind::Dtype
        );
    });
}

#[test]
fn a_dispatch_failure_preserves_the_snapshot_and_mixed_runtime_operands_are_refused() {
    let outside = Tensor::from_slice(&[7.5f32]).unwrap();
    let runtime = crate::Runtime::builder()
        .dispatch_mode(crate::kernel::DispatchMode::force(
            "missing_div_floor_kernel",
            "1.0.0",
        ))
        .install(crate::BuiltinCpuProvider)
        .unwrap()
        .build()
        .unwrap();
    runtime.enter(|| {
        let mut target = Tensor::from_slice(&[7.5f32]).unwrap();
        let alias = target.clone();
        let divisor = Tensor::from_slice(&[2.0f32]).unwrap();

        assert_eq!(
            target.div_floor_(&divisor).unwrap_err().kind(),
            ErrorKind::Catalog
        );
        assert_eq!(target.to_vec::<f32>().unwrap(), [7.5]);
        assert_eq!(alias.to_vec::<f32>().unwrap(), [7.5]);

        let double = Tensor::from_slice(&[2.0f64]).unwrap();
        assert_eq!(
            outside.div_floor(&double).err().unwrap().kind(),
            ErrorKind::Execution
        );
    });
}

mod integer;

mod mixed;
