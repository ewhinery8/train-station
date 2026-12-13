//! Explicit complex computation dtypes retain real outputs and primal-width gradients.

use crate::dtype::{C64, C128, Complex, Dtype};
use crate::gradtrack::{Differentiation, RequestedInputs, RequestedVjp, SaveKind, SavedOrigin};
use crate::operation::{Operation, TensorSpec};
use crate::ops::norm::{Norm, NormOptions};
use crate::runtime::CPU_DEVICE;
use crate::tensor::Layout;
use crate::{BackwardOptions, ErrorKind, Tensor};

fn close(actual: f64, expected: f64, tolerance: f64) -> bool {
    (actual - expected).abs() <= tolerance * (1.0 + expected.abs())
}

#[test]
fn norm_with_dtype_complex_pairs_match_oracle_and_seeded_vjp() {
    check_pair::<C64>(&crate::C64_DTYPE);
    check_pair::<C64>(&crate::C128_DTYPE);
    check_pair::<C128>(&crate::C128_DTYPE);
}

fn check_pair<C: Complex>(dtype: &Dtype) {
    let tolerance = if C::descriptor() == &crate::C64_DTYPE {
        2.0e-6
    } else {
        2.0e-12
    };

    let values = [(3.0, 4.0), (0.0, 0.0), (-5.0, 12.0), (8.0, -15.0)];
    let expected = [5.0, 458.0f64.sqrt()];

    for operation in [false, true] {
        for keepdim in [false, true] {
            let input = Tensor::from_iter(
                values.map(|(real, imag)| C::from_parts(real, imag)),
                &[2, 2],
            )
            .unwrap()
            .requires_grad(true)
            .unwrap();
            let options = NormOptions::new(2.0, Some(Box::new([-1])), keepdim).with_dtype(dtype);
            let output = if operation {
                input.apply(Norm::new(options)).unwrap()
            } else {
                input.norm_dims(&options).unwrap()
            };

            let real_dtype = if dtype == &crate::C64_DTYPE {
                &crate::F32_DTYPE
            } else {
                &crate::F64_DTYPE
            };
            let shape: &[usize] = if keepdim { &[2, 1] } else { &[2] };

            assert_eq!(output.dtype(), real_dtype);
            assert_eq!(output.shape(), shape);
            assert_eq!(output.device().identity(), CPU_DEVICE);

            for (actual, expected) in output
                .cast(&crate::F64_DTYPE)
                .unwrap()
                .to_vec::<f64>()
                .unwrap()
                .into_iter()
                .zip(expected)
            {
                assert!(close(actual, expected, tolerance));
            }

            let seeds = [1.25, -2.5];
            let seed = Tensor::from_iter(seeds, shape)
                .unwrap()
                .cast(real_dtype)
                .unwrap();
            output
                .backward_with(BackwardOptions {
                    seed: Some(seed),
                    retain: false,
                })
                .unwrap();

            let gradient = input.grad().unwrap();
            assert_eq!(gradient.dtype(), input.dtype());
            assert_eq!(gradient.shape(), input.shape());
            assert_eq!(gradient.device(), input.device());

            for (index, actual) in gradient.to_vec::<C>().unwrap().into_iter().enumerate() {
                let (real, imag) = values[index];
                let scale = seeds[index / 2] / expected[index / 2];
                let (actual_real, actual_imag) = actual.parts();
                assert!(close(actual_real, real * scale, tolerance));
                assert!(close(actual_imag, imag * scale, tolerance));
            }
        }
    }
}

#[test]
fn norm_with_dtype_complex_empty_singleton_and_broadcast_edges() {
    check_edges::<C64>(&crate::C64_DTYPE);
    check_edges::<C64>(&crate::C128_DTYPE);
    check_edges::<C128>(&crate::C128_DTYPE);
}

fn check_edges<C: Complex>(dtype: &Dtype) {
    let options = NormOptions::new(2.0, Some(Box::new([-1])), false).with_dtype(dtype);

    for extent in [0, 1, 3] {
        let input = Tensor::from_iter([C::from_parts(3.0, 4.0)], &[1, 1])
            .unwrap()
            .expand(&[2, extent])
            .unwrap()
            .requires_grad(true)
            .unwrap();

        let output = input.norm_dims(&options).unwrap();
        let expected = (25.0 * extent as f64).sqrt();
        assert_eq!(output.shape(), &[2]);

        for actual in output
            .cast(&crate::F64_DTYPE)
            .unwrap()
            .to_vec::<f64>()
            .unwrap()
        {
            assert!(close(actual, expected, 2.0e-6));
        }

        let seed = Tensor::from_slice(&[1.25f64, -2.5])
            .unwrap()
            .cast(output.dtype())
            .unwrap();
        output
            .backward_with(BackwardOptions {
                seed: Some(seed),
                retain: false,
            })
            .unwrap();

        let gradient = input.grad().unwrap();
        assert_eq!(gradient.dtype(), input.dtype());
        assert_eq!(gradient.shape(), input.shape());
        let values = gradient.to_vec::<C>().unwrap();
        assert_eq!(values.len(), 2 * extent);

        for (index, value) in values.into_iter().enumerate() {
            let seed = if index < extent { 1.25 } else { -2.5 };
            let (real, imag) = value.parts();
            assert!(close(real, seed * 3.0 / expected, 2.0e-6));
            assert!(close(imag, seed * 4.0 / expected, 2.0e-6));
        }
    }

    let empty = Tensor::from_iter(std::iter::empty::<C>(), &[2, 0]).unwrap();
    for order in [-1.0, f32::INFINITY, f32::NEG_INFINITY] {
        assert_eq!(
            empty
                .norm_dims(&NormOptions::new(order, Some(Box::new([1])), false).with_dtype(dtype))
                .err()
                .unwrap()
                .kind(),
            ErrorKind::Execution
        );
    }
}

#[test]
fn norm_with_dtype_complex_orders_use_moduli() {
    check_orders::<C64>(&crate::C64_DTYPE);
    check_orders::<C64>(&crate::C128_DTYPE);
    check_orders::<C128>(&crate::C128_DTYPE);
}

fn check_orders<C: Complex>(dtype: &Dtype) {
    let input =
        Tensor::from_iter([C::from_parts(3.0, 4.0), C::from_parts(-4.0, 3.0)], &[2]).unwrap();

    for order in [
        0.0,
        0.5,
        1.0,
        2.0,
        3.0,
        -1.0,
        f32::INFINITY,
        f32::NEG_INFINITY,
    ] {
        let expected = if order == 0.0 {
            2.0
        } else if order.is_infinite() {
            5.0
        } else {
            5.0 * 2.0f64.powf(1.0 / f64::from(order))
        };

        let actual = input
            .norm_dims(&NormOptions::new(order, None, false).with_dtype(dtype))
            .unwrap()
            .cast(&crate::F64_DTYPE)
            .unwrap()
            .to_vec::<f64>()
            .unwrap()[0];

        assert!(close(actual, expected, 2.0e-6));
    }
}

#[test]
fn norm_with_dtype_refuses_real_complex_class_changes_and_complex_narrowing() {
    for (source, targets) in [
        (
            &crate::C64_DTYPE,
            &[&crate::F32_DTYPE, &crate::F64_DTYPE, &crate::I64_DTYPE][..],
        ),
        (
            &crate::C128_DTYPE,
            &[&crate::F64_DTYPE, &crate::C64_DTYPE][..],
        ),
        (
            &crate::F32_DTYPE,
            &[&crate::C64_DTYPE, &crate::C128_DTYPE][..],
        ),
    ] {
        let input = Tensor::from_slice(&[1.0f32, 2.0])
            .unwrap()
            .cast(source)
            .unwrap();

        for &target in targets {
            let options = NormOptions::new(2.0, None, false).with_dtype(target);
            assert_eq!(
                input.norm_dims(&options).err().unwrap().kind(),
                ErrorKind::Dtype
            );
            assert_eq!(
                input.apply(Norm::new(options)).err().unwrap().kind(),
                ErrorKind::Dtype
            );
        }
    }
}

#[test]
fn norm_with_dtype_checks_device_and_skips_unrequested_saves() {
    let options = NormOptions::new(2.0, None, false).with_dtype(&crate::C128_DTYPE);
    let layout = Layout::from_shape(&[2], crate::C64_DTYPE.element_stride()).unwrap();
    let foreign = (CPU_DEVICE).with_context("foreign");

    assert_eq!(
        Norm::infer(
            &options,
            &[TensorSpec::new(
                crate::C64_DTYPE.identity(),
                &layout,
                foreign
            )]
        )
        .err()
        .unwrap()
        .kind(),
        ErrorKind::Device
    );

    let requested = Norm::REQUESTED.unwrap();

    for origin in [SavedOrigin::input(0), SavedOrigin::output(0)] {
        assert_eq!(
            (requested.save)(&options, RequestedInputs::from_ordinals(&[]), origin),
            SaveKind::None
        );
    }

    assert!(
        (requested.vjp)(
            &options,
            RequestedVjp::new(RequestedInputs::from_ordinals(&[]), &[], &[])
        )
        .unwrap()
        .is_empty()
    );
}

#[test]
fn norm_with_dtype_oracle_rejects_a_dropped_imaginary_component() {
    assert!(close(5.0, 5.0, 2.0e-6));
    assert!(!close(3.0, 5.0, 2.0e-6));
    assert!(!close(0.0, 1.0, 2.0e-6));
    assert!(!close(f64::NAN, 5.0, 2.0e-6));
}

#[test]
fn norm_with_dtype_complex_offsets_and_tails_keep_bits_across_features_and_teams() {
    use crate::runtime::{CpuExecutionOptions, CpuFeatures};
    use crate::{BuiltinCpuProvider, Runtime};

    let host = CpuFeatures::detect();
    let mut features = vec![CpuFeatures::none()];

    if host.sse2() {
        features.push(CpuFeatures::none().with_sse2(true));
    }

    if host.avx2() && host.fma() {
        features.push(
            CpuFeatures::none()
                .with_sse2(true)
                .with_avx2(true)
                .with_fma(true),
        );
    }

    let mut expected = None;

    for feature in features {
        for workers in [1, 2, 4] {
            let runtime = Runtime::builder()
                .install(BuiltinCpuProvider)
                .unwrap()
                .cpu_features(feature)
                .cpu_execution(CpuExecutionOptions::new().with_max_workers(workers))
                .build()
                .unwrap();

            let actual = runtime.enter(|| {
                let mut bits = Vec::new();
                for dtype in [&crate::C64_DTYPE, &crate::C128_DTYPE] {
                    bits.extend(offset_bits::<C64>(dtype));
                }
                bits.extend(offset_bits::<C128>(&crate::C128_DTYPE));
                bits
            });

            if let Some(expected) = &expected {
                assert_eq!(&actual, expected);
            } else {
                expected = Some(actual);
            }
        }
    }
}

fn offset_bits<C: Complex>(dtype: &Dtype) -> Vec<u64> {
    let values =
        (0..135).map(|index| C::from_parts((index % 13) as f64 * 0.25, (index % 7) as f64 * -0.5));
    let input = Tensor::from_iter(values, &[135])
        .unwrap()
        .slice(0, crate::SliceRange::new(1, 135))
        .unwrap()
        .reshape(&[2, 67])
        .unwrap()
        .requires_grad(true)
        .unwrap();

    let output = input
        .norm_dims(&NormOptions::new(2.0, Some(Box::new([-1])), false).with_dtype(dtype))
        .unwrap();
    let mut bits: Vec<_> = output
        .cast(&crate::F64_DTYPE)
        .unwrap()
        .to_vec::<f64>()
        .unwrap()
        .into_iter()
        .map(f64::to_bits)
        .collect();

    output
        .backward_with(BackwardOptions {
            seed: Some(
                Tensor::from_slice(&[1.25f64, -2.5])
                    .unwrap()
                    .cast(output.dtype())
                    .unwrap(),
            ),
            retain: false,
        })
        .unwrap();

    bits.extend(
        input
            .grad()
            .unwrap()
            .to_vec::<C>()
            .unwrap()
            .into_iter()
            .flat_map(|value| {
                let (real, imag) = value.parts();
                [real.to_bits(), imag.to_bits()]
            }),
    );

    bits
}

#[test]
fn empty_reduced_axes_refuse_identityless_orders_even_with_empty_outputs() {
    for dtype in [
        &crate::F32_DTYPE,
        &crate::F64_DTYPE,
        &crate::F16_DTYPE,
        &crate::BF16_DTYPE,
        &crate::C64_DTYPE,
        &crate::C128_DTYPE,
    ] {
        for shape in [&[0, 0][..], &[0, 2, 0]] {
            let input = Tensor::zeros(shape).unwrap().cast(dtype).unwrap();

            for order in [f32::INFINITY, f32::NEG_INFINITY, -1.0] {
                for keepdim in [false, true] {
                    let options = NormOptions::new(order, Some(Box::new([0])), keepdim);
                    for options in [options.clone(), options.with_dtype(dtype)] {
                        assert_eq!(
                            input.norm_dims(&options).err().unwrap().kind(),
                            ErrorKind::Execution
                        );
                        assert_eq!(
                            input.apply(Norm::new(options)).err().unwrap().kind(),
                            ErrorKind::Execution
                        );
                    }
                }
            }
        }

        let input = Tensor::zeros(&[0, 2, 0]).unwrap().cast(dtype).unwrap();
        for order in [f32::INFINITY, f32::NEG_INFINITY, -1.0, 2.0] {
            let options = NormOptions::new(order, Some(Box::new([1])), false);
            for options in [options.clone(), options.with_dtype(dtype)] {
                let output = input.norm_dims(&options).unwrap();
                assert_eq!(output.shape(), &[0, 0]);
                assert!(
                    output
                        .cast(&crate::F64_DTYPE)
                        .unwrap()
                        .to_vec::<f64>()
                        .unwrap()
                        .is_empty()
                );
            }
        }
    }
}
