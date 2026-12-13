pub(super) mod bits;
pub(super) mod complex_tests;
pub(super) mod dtype;
pub(super) mod int_tests;
pub(super) mod promotion;
pub(super) mod selected_chain;
#[cfg(feature = "parallel")]
pub(super) mod team;

use crate::error::ErrorKind;
use crate::kernel::DispatchMode;
use crate::{BackwardOptions, BuiltinCpuProvider, Runtime, Tensor};

#[test]
fn pow_broadcasts_and_zero_to_the_zero_is_one() {
    let base = Tensor::from_iter([2.0f32, 0.0, 3.0, 0.0], &[2, 2]).unwrap();
    let exponent = Tensor::from_slice(&[3.0f32, 0.0]).unwrap();
    let out = base.pow(&exponent).unwrap();
    assert_eq!(out.shape(), &[2, 2]);
    assert_eq!(out.to_vec::<f32>().unwrap(), vec![8.0, 1.0, 27.0, 1.0]);
}

#[test]
fn pow_scalar_and_negative_noninteger_is_nan() {
    let base = Tensor::from_slice(&[2.0f32, -4.0, 0.0]).unwrap();
    let out = base.pow_scalar(2.0).unwrap().to_vec::<f32>().unwrap();
    assert_eq!(out, vec![4.0, 16.0, 0.0]);

    let nan = base.pow_scalar(0.5).unwrap().to_vec::<f32>().unwrap();
    let sqrt2 = 2.0_f32.sqrt();
    assert_eq!(nan[0].to_bits(), sqrt2.to_bits());
    assert!(nan[1].is_nan());
    assert_eq!(nan[2], 0.0);
}

#[test]
fn pow_empty_axis_broadcasts_to_zero() {
    let left = Tensor::zeros(&[0, 3]).unwrap();
    let right = Tensor::ones(&[1, 3]).unwrap();
    let out = left.pow(&right).unwrap();
    assert_eq!(out.shape(), &[0, 3]);
    assert!(out.to_vec::<f32>().unwrap().is_empty());
}

#[test]
fn pow_inplace_does_not_expand() {
    let mut target = Tensor::from_slice(&[2.0f32, 3.0]).unwrap();
    let exponent = Tensor::from_slice(&[2.0f32]).unwrap();
    target.pow_(&exponent).unwrap();
    assert_eq!(target.to_vec::<f32>().unwrap(), vec![4.0, 9.0]);

    let mut small = Tensor::from_slice(&[2.0f32]).unwrap();
    let wide = Tensor::from_slice(&[2.0f32, 3.0]).unwrap();
    let error = match small.pow_(&wide) {
        Err(error) => error,
        Ok(()) => panic!("expected a shape error"),
    };
    assert_eq!(error.kind(), ErrorKind::Shape);
}

#[test]
fn pow_vjp_skips_undefined_zero_and_negative_log() {
    let base = Tensor::from_slice(&[2.0f32, 0.0, -2.0])
        .unwrap()
        .requires_grad(true)
        .unwrap();
    let exponent = Tensor::from_slice(&[3.0f32, 0.0, 0.5])
        .unwrap()
        .requires_grad(true)
        .unwrap();

    base.pow(&exponent)
        .unwrap()
        .sum()
        .unwrap()
        .backward()
        .unwrap();

    let base_grad = base.grad().unwrap().to_vec::<f32>().unwrap();
    let exponent_grad = exponent.grad().unwrap().to_vec::<f32>().unwrap();
    assert_eq!(base_grad[0], 12.0);
    assert_eq!(base_grad[1], 0.0);
    assert!(base_grad[2].is_nan());
    assert!((exponent_grad[0] - 8.0 * 2.0f32.ln()).abs() < 1e-5);
    assert_eq!(exponent_grad[1], 0.0);
    assert!(exponent_grad[2].is_nan());
}

#[test]
fn pow_scalar_vjp_zero_exponent_is_zeros() {
    let base = Tensor::from_slice(&[2.0f32, 0.0, -3.0])
        .unwrap()
        .requires_grad(true)
        .unwrap();
    base.pow_scalar(0.0)
        .unwrap()
        .sum()
        .unwrap()
        .backward()
        .unwrap();
    assert_eq!(
        base.grad().unwrap().to_vec::<f32>().unwrap(),
        vec![0.0, 0.0, 0.0]
    );
}

#[test]
fn broadcast_vjp_preserves_infinite_cotangents() {
    let base = Tensor::from_slice(&[2.0f32])
        .unwrap()
        .requires_grad(true)
        .unwrap();
    let exponent = Tensor::from_slice(&[2.0f32, 3.0]).unwrap();
    base.pow(&exponent)
        .unwrap()
        .backward_with(BackwardOptions {
            seed: Some(Tensor::from_slice(&[f32::INFINITY, 1.0]).unwrap()),
            ..Default::default()
        })
        .unwrap();

    assert_eq!(
        base.grad().unwrap().to_vec::<f32>().unwrap(),
        [f32::INFINITY]
    );

    for seed in [f32::INFINITY, f32::NAN] {
        let base = Tensor::scalar(2.0f32).unwrap().requires_grad(true).unwrap();
        base.pow_scalar(0.0)
            .unwrap()
            .backward_with(BackwardOptions {
                seed: Some(Tensor::scalar(seed).unwrap()),
                ..Default::default()
            })
            .unwrap();
        assert_eq!(base.grad().unwrap().to_vec::<f32>().unwrap(), [0.0]);
    }
}

#[test]
fn vjp_preserves_derivative_order_and_zero_exponent_gradient() {
    for operation in 0..3 {
        let base = Tensor::scalar(2.0e38f32)
            .unwrap()
            .requires_grad(true)
            .unwrap();

        let result = match operation {
            0 => base.square().unwrap(),
            1 => base.pow_scalar(2.0).unwrap(),
            _ => base.pow(&Tensor::scalar(2.0f32).unwrap()).unwrap(),
        };

        result
            .backward_with(BackwardOptions {
                seed: Some(Tensor::scalar(0.5f32).unwrap()),
                ..Default::default()
            })
            .unwrap();
        assert_eq!(
            base.grad().unwrap().to_vec::<f32>().unwrap(),
            [f32::INFINITY]
        );
    }

    // Zero base, nonnegative exponent: `seed * 0` as in ATen's `pow_backward_exponent`, so a
    // finite negative seed is -0 and an infinite or NaN seed is NaN.
    for seed in [-1.0f32, f32::INFINITY, f32::NAN] {
        let exponent = Tensor::scalar(2.0f32).unwrap().requires_grad(true).unwrap();
        Tensor::scalar(0.0f32)
            .unwrap()
            .pow(&exponent)
            .unwrap()
            .backward_with(BackwardOptions {
                seed: Some(Tensor::scalar(seed).unwrap()),
                ..Default::default()
            })
            .unwrap();

        let actual = exponent.grad().unwrap().to_vec::<f32>().unwrap()[0];
        if seed < 0.0 {
            assert_eq!(actual.to_bits(), (-0.0f32).to_bits(), "{seed:?}");
        } else {
            assert!(actual.is_nan(), "{seed:?}: {actual:?}");
        }
    }
}

#[test]
fn exponent_vjp_preserves_zero_base_result_sign_and_nan() {
    // LibTorch pow_backward_exponent uses result * log(base) outside its
    // zero-base/nonnegative-exponent branch, including -0 and NaN exponents.
    for (base, power, expected) in [
        (-0.0f32, -3.0f32, f32::INFINITY),
        (0.0, -3.0, f32::NEG_INFINITY),
        (-0.0, f32::NAN, f32::NAN),
    ] {
        let exponent = Tensor::scalar(power).unwrap().requires_grad(true).unwrap();

        Tensor::scalar(base)
            .unwrap()
            .pow(&exponent)
            .unwrap()
            .backward()
            .unwrap();

        let actual = exponent.grad().unwrap().to_vec::<f32>().unwrap()[0];
        if expected.is_nan() {
            assert!(actual.is_nan());
        } else {
            assert_eq!(actual.to_bits(), expected.to_bits());
        }
    }
}

#[test]
fn offset_broadcast_vjp_reads_views() {
    let storage = Tensor::from_slice(&[9.0f32, 2.0, 0.0, 7.0]).unwrap();
    let base = storage
        .slice(0, crate::SliceRange::new(1, 3))
        .unwrap()
        .requires_grad(true)
        .unwrap();
    let exponent = Tensor::from_slice(&[3.0f32, 0.0])
        .unwrap()
        .requires_grad(true)
        .unwrap();
    let wide = Tensor::from_slice(&[1.0f32]).unwrap();

    base.pow(&exponent)
        .unwrap()
        .mul(&wide)
        .unwrap()
        .sum()
        .unwrap()
        .backward()
        .unwrap();

    let base_grad = base.grad().unwrap().to_vec::<f32>().unwrap();
    assert_eq!(base_grad[0].to_bits(), (3.0f32 * 4.0).to_bits());
    assert_eq!(base_grad[1].to_bits(), 0.0f32.to_bits());
    let exponent_grad = exponent.grad().unwrap().to_vec::<f32>().unwrap();
    let expected = 8.0f32 * 2.0f32.ln();
    assert!((exponent_grad[0] - expected).abs() < 1e-5);
    assert_eq!(exponent_grad[1].to_bits(), 0.0f32.to_bits());
}

#[test]
fn available_power_isa_paths_run_vector_bodies() {
    use crate::ops::shared::simd::Isa;

    if !Isa::Avx2.host_available() || !Isa::Sse.host_available() {
        return;
    }

    let values = [1.0f32, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0, 9.0];
    for kernel in [
        "pow_cpu_avx2",
        "pow_cpu_sse",
        "pow_scalar_cpu_avx2",
        "pow_scalar_cpu_sse",
    ] {
        let version = "1.0.0";

        let runtime = Runtime::builder()
            .dispatch_trace_limit(2)
            .dispatch_mode(DispatchMode::force(kernel, version))
            .install(BuiltinCpuProvider)
            .unwrap()
            .build()
            .unwrap();

        runtime.enter(|| {
            let base = Tensor::from_slice(&values).unwrap();
            let out = if kernel.starts_with("pow_scalar") {
                base.pow_scalar(2.0).unwrap()
            } else {
                base.pow(&Tensor::from_slice(&[2.0f32; 9]).unwrap())
                    .unwrap()
            };

            assert_eq!(out.to_vec::<f32>().unwrap()[8], 81.0);
        });

        let path = runtime.selected_paths()[0];
        assert_eq!(path.name, kernel);
    }
}

#[test]
fn vector_pow_accepts_masked_edge_tails() {
    if !crate::ops::shared::simd::Isa::Avx2.host_available() {
        return;
    }

    let runtime = Runtime::builder()
        .install(BuiltinCpuProvider)
        .unwrap()
        .dispatch_mode(DispatchMode::force_schedule(
            ("pow_cpu_avx2", "1.0.0"),
            ("serial-masked-edge", 1),
        ))
        .build()
        .unwrap();

    runtime.enter(|| {
        let base = Tensor::from_slice(&[2.0f32; 9]).unwrap();
        let other = Tensor::from_slice(&[3.0f32; 9]).unwrap();
        assert_eq!(
            base.pow(&other).unwrap().to_vec::<f32>().unwrap(),
            vec![8.0; 9]
        );
    });
}

/// C99 Annex F `pow` specials plus step-26 domain rules, on every body lane and tail.
#[test]
fn pow_specials_match_annex_f_on_every_isa() {
    use crate::ops::shared::simd::Isa;
    const INF: f32 = f32::INFINITY;
    const NAN: f32 = f32::NAN;
    #[rustfmt::skip]
    let cases: &[(f32, f32, f32)] = &[
        (NAN, 0.0, 1.0), (NAN, -0.0, 1.0), (INF, 0.0, 1.0), (-0.0, -0.0, 1.0),
        (1.0, NAN, 1.0), (1.0, INF, 1.0), (1.0, -INF, 1.0), (-1.0, INF, 1.0), (-1.0, -INF, 1.0),
        (-1.0, 3.0e9, 1.0),
        (0.0, -3.0, INF), (-0.0, -3.0, -INF), (-0.0, -1.0, -INF), (-0.0, -2.0, INF),
        (-0.0, -0.5, INF), (0.0, -0.5, INF), (0.0, -INF, INF), (-0.0, -INF, INF),
        (-0.0, 5.0, -0.0), (-0.0, 3.0, -0.0), (-0.0, 2.0, 0.0), (-0.0, 0.5, 0.0),
        (-0.0, 1.5, 0.0), (-0.0, INF, 0.0), (0.0, INF, 0.0),
        (0.5, INF, 0.0), (-0.5, INF, 0.0), (0.5, -INF, INF), (-0.5, -INF, INF),
        (2.0, INF, INF), (-2.0, INF, INF), (2.0, -INF, 0.0), (-2.0, -INF, 0.0),
        (-2.0, 3.0e9, INF), (-2.0, -3.0e9, 0.0), (-2.0, 3.0, -8.0), (-2.0, 5.0, -32.0),
        (-2.0, -1.0, -0.5),
        (-INF, -3.0, -0.0), (-INF, -1.0, -0.0), (-INF, -0.3, 0.0), (-INF, -0.5, 0.0),
        (-INF, 3.0, -INF), (-INF, 0.3, INF), (-INF, 0.5, INF), (-INF, 1.5, INF),
        (-INF, 2.0, INF), (-INF, INF, INF), (-INF, -INF, 0.0),
        (INF, -0.5, 0.0), (INF, 1.5, INF), (INF, -INF, 0.0),
        (-8.0, 1.0 / 3.0, NAN), (-1.0, 0.5, NAN), (-1.0, NAN, NAN), (NAN, 1.0, NAN),
        (2.0, NAN, NAN), (2.0, 0.5, core::f32::consts::SQRT_2),
    ];
    let len = 19;
    let check = |label: &str, base: f32, exponent: f32, want: f32, got: &[f32]| {
        for (lane, value) in got.iter().enumerate() {
            let ok = if want.is_nan() {
                value.is_nan()
            } else {
                value.to_bits() == want.to_bits()
            };
            assert!(
                ok,
                "{label} pow({base:?}, {exponent:?}) lane {lane}: {value:?} != {want:?}"
            );
        }
    };

    for (isa, suffix) in [
        (None, "scalar"),
        (Some(Isa::Sse), "sse"),
        (Some(Isa::Avx2), "avx2"),
        (Some(Isa::Avx512), "avx512"),
    ] {
        if isa.is_some_and(|isa| !isa.host_available()) {
            continue;
        }
        for (kernel, scalar_exponent) in [
            (format!("pow_cpu_{suffix}"), false),
            (format!("pow_scalar_cpu_{suffix}"), true),
        ] {
            let version = "1.0.0";
            for mode in [
                DispatchMode::force(kernel.as_str(), version),
                DispatchMode::force_schedule(
                    (kernel.as_str(), version),
                    ("serial-scalar-cleanup", 1),
                ),
            ] {
                let runtime = Runtime::builder()
                    .cpu_features(crate::runtime::CpuFeatures::ALL)
                    .dispatch_trace_limit(1)
                    .dispatch_mode(mode)
                    .install(BuiltinCpuProvider)
                    .unwrap()
                    .build()
                    .unwrap();

                runtime.enter(|| {
                    for &(base, exponent, want) in cases {
                        #[rustfmt::skip]
                        let want = if !scalar_exponent { want }
                            else if base.to_bits() == (-0.0f32).to_bits() && exponent == 0.5 { -0.0 }
                            else if base.to_bits() == (-0.0f32).to_bits() && exponent == -0.5 { f32::NEG_INFINITY }
                            else if base == f32::NEG_INFINITY && (exponent == 0.5 || exponent == -0.5) { f32::NAN }
                            else { want };

                        let input = Tensor::from_slice(&vec![base; len]).unwrap();
                        let out = if scalar_exponent {
                            input.pow_scalar(exponent).unwrap()
                        } else {
                            input
                                .pow(&Tensor::from_slice(&vec![exponent; len]).unwrap())
                                .unwrap()
                        };

                        check(&kernel, base, exponent, want, &out.to_vec::<f32>().unwrap());
                    }
                });

                assert_eq!(runtime.selected_paths()[0].name, kernel.as_str());
            }
        }
    }
}
