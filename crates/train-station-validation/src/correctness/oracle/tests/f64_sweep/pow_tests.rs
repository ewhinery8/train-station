use std::io::Write;

#[cfg(feature = "parallel")]
use train_station::runtime::{CpuExecutionOptions, CpuFeatures};
use train_station::{BackwardOptions, SliceRange, Tensor};
#[cfg(feature = "parallel")]
use train_station::{BuiltinCpuProvider, Runtime};

use super::{boundary_values, log_spaced_values, score_enclosure};
use crate::correctness::oracle::f64_score::score_targets;
use crate::correctness::oracle::f64_targets::WideOperand;
use crate::correctness::oracle::f64_targets::pow::enclosure;
use crate::correctness::oracle::f64_vjp::vjp_targets_with;
use crate::correctness::oracle::pow_base_model::real_pow_enclosure;
use crate::correctness::oracle::tests::test_support::{Threading, isas};
use crate::correctness::oracle::types::OracleStatus;

#[test]
fn pow_f64_every_binade_obeys_math_bounds_and_certified_scalar_shortcuts() {
    let mut inputs = log_spaced_values(4);
    inputs.extend(boundary_values());

    for exponent in [0.0f64, 1.0, 2.0, 3.0, -2.0, -1.0, 0.5, -0.5, 1.25] {
        for scalar in [false, true] {
            let expected = inputs
                .iter()
                .map(|&base| {
                    if scalar && exponent == -2.0 {
                        real_pow_enclosure(base, exponent)
                    } else {
                        enclosure(base, exponent, scalar)
                    }
                })
                .collect::<Vec<_>>();
            let mut baseline = None;

            for (isa, runtime) in isas(Threading::CallerOnly) {
                let output = runtime.enter(|| {
                    let base = Tensor::from_slice(&inputs).unwrap();
                    let output = if scalar {
                        base.pow_scalar(exponent).unwrap()
                    } else {
                        base.pow(&Tensor::from_slice(&[exponent]).unwrap()).unwrap()
                    };

                    output.to_vec::<f64>().unwrap()
                });

                assert_eq!(output.len(), expected.len());

                let mut shortcut_count = 0;
                let mut maximum_ulp = 0;

                for ((&base, &actual), &endpoints) in inputs.iter().zip(&output).zip(&expected) {
                    if scalar
                        && exponent == -2.0
                        && base.is_finite()
                        && base.abs() >= 2.0f64.powi(512)
                    {
                        // pow-f64-proof-inventory-v1.json proves this exact staged exception.
                        // Keep its mathematical discrepancy visible; zero is not a 2-ULP
                        // mathematical-power result throughout this domain.
                        assert_eq!(actual.to_bits(), 0, "{isa} base={base:e}");
                        shortcut_count += 1;
                        continue;
                    }

                    let score = score_enclosure(actual, endpoints, 2);
                    maximum_ulp = maximum_ulp.max(score.1);
                    assert!(
                        score.0,
                        "{isa} scalar={scalar} base={base:e} exponent={exponent} actual={actual:e} endpoints={endpoints:?}"
                    );
                }

                writeln!(std::io::stderr(),
                    "pow F64 {isa} scalar={scalar} exponent={exponent}: samples={} max_ulp={maximum_ulp} certified_shortcuts={shortcut_count}",
                    inputs.len()
                ).unwrap();

                let bits = output
                    .iter()
                    .map(|value| value.to_bits())
                    .collect::<Vec<_>>();

                if let Some(baseline) = &baseline {
                    assert_eq!(&bits, baseline, "scalar={scalar} exponent={exponent} {isa}");
                } else {
                    baseline = Some(bits);
                }
            }
        }
    }
}

#[test]
fn pow_f64_reciprocal_square_overflow_has_an_exact_declared_exception() {
    let base = f64::from_bits(0x5ff0_0000_0000_0000); // 2^512
    let mathematical = f64::from_bits(0x0004_0000_0000_0000); // 2^-1024

    assert_eq!(
        real_pow_enclosure(base, -2.0).map(f64::to_bits),
        [mathematical.to_bits(); 2]
    );
    assert!(!score_enclosure(0.0, [mathematical; 2], 2).0);

    for (isa, runtime) in isas(Threading::CallerOnly) {
        let actual = runtime.enter(|| {
            Tensor::from_slice(&[base])
                .unwrap()
                .pow_scalar(-2.0)
                .unwrap()
                .to_vec::<f64>()
                .unwrap()
        });
        assert_eq!(actual[0].to_bits(), 0, "{isa}");
    }
}

#[test]
fn pow_f64_seeded_adjoints_satisfy_independent_targets_on_every_isa() {
    let inputs = [0.5, 0.75, 1.0, 1.25, 1.5, 2.0, 4.0, 8.0, 16.0];
    let exponents = [-1.0, -0.5, 0.0, 0.5, 1.0, 1.25, 2.0, 3.0, 0.25];
    let seeds = [0.25, -0.5, 1.5, -2.0, 0.125, 3.0, -0.25, 0.75, -1.0];

    for scalar in [false, true] {
        let family = if scalar { "pow_scalar_f64" } else { "pow_f64" };
        let attributes = 1.25f64.to_le_bytes();
        let mut operands = vec![WideOperand {
            shape: vec![inputs.len()],
            values: inputs.to_vec(),
            wide: true,
        }];

        if !scalar {
            operands.push(WideOperand {
                shape: vec![inputs.len()],
                values: exponents.to_vec(),
                wide: true,
            });
        }

        let expected = vjp_targets_with(family, &operands, &seeds, &attributes).unwrap();

        for (isa, runtime) in isas(Threading::CallerOnly) {
            let actual = runtime.enter(|| {
                // The operand view is the leaf: this checks offset pow/VJP loads without
                // invoking the separate, currently F32-only slice-adjoint capability.
                let base =
                    Tensor::from_iter([1234.0; 3].into_iter().chain(inputs), &[inputs.len() + 3])
                        .unwrap()
                        .slice(0, SliceRange::new(3, inputs.len() + 3))
                        .unwrap()
                        .requires_grad(true)
                        .unwrap();
                let exponent = Tensor::from_iter(
                    [1234.0].into_iter().chain(exponents),
                    &[exponents.len() + 1],
                )
                .unwrap()
                .slice(0, SliceRange::new(1, exponents.len() + 1))
                .unwrap()
                .requires_grad(true)
                .unwrap();
                let output = if scalar {
                    base.pow_scalar(1.25).unwrap()
                } else {
                    base.pow(&exponent).unwrap()
                };

                output
                    .backward_with(
                        BackwardOptions::new().with_seed(Tensor::from_slice(&seeds).unwrap()),
                    )
                    .unwrap();

                let mut gradients = vec![base.grad().unwrap().to_vec::<f64>().unwrap()];

                if !scalar {
                    gradients.push(exponent.grad().unwrap().to_vec::<f64>().unwrap());
                }

                gradients
            });

            for (slot, actual) in expected.iter().zip(&actual) {
                let bytes = actual
                    .iter()
                    .flat_map(|value| value.to_le_bytes())
                    .collect::<Vec<_>>();
                let score = score_targets(&slot.targets, &bytes, false);

                assert_eq!(
                    score.status,
                    OracleStatus::Pass,
                    "{family} {isa}: {:?}",
                    score.reason
                );

                let mut fault = actual.clone();
                fault[0] += 0.125;
                let bytes = fault
                    .iter()
                    .flat_map(|value| value.to_le_bytes())
                    .collect::<Vec<_>>();

                assert_eq!(
                    score_targets(&slot.targets, &bytes, false).status,
                    OracleStatus::Fail
                );
            }
        }
    }
}

#[test]
fn pow_f64_checker_rejects_value_class_and_zero_sign_faults() {
    assert!(!score_enclosure(1.5, enclosure(2.0, 0.5, false), 2).0);
    assert!(!score_enclosure(0.0, enclosure(-2.0, 0.5, false), 2).0);
    assert!(!score_enclosure(f64::NEG_INFINITY, enclosure(0.0, -1.0, false), 2).0);
    assert!(!score_enclosure(0.0, enclosure(-0.0, 3.0, false), 2).0);
    assert!(!score_enclosure(-0.0, enclosure(-0.0, 0.5, false), 2).0);

    let lower = 1.0f64;
    assert!(!score_enclosure(lower, [lower, lower.next_up()], 0).0);
}

#[test]
fn pow_f64_signaling_nan_identities_are_one_in_vector_slots_and_tails() {
    let signaling = f64::from_bits(0x7ff0_0000_0000_0001);

    for (base, exponent) in [(signaling, 0.0), (1.0, signaling)] {
        for count in [1, 17] {
            for (isa, runtime) in isas(Threading::CallerOnly) {
                let actual = runtime.enter(|| {
                    Tensor::from_slice(&vec![base; count])
                        .unwrap()
                        .pow(&Tensor::from_slice(&vec![exponent; count]).unwrap())
                        .unwrap()
                        .to_vec::<f64>()
                        .unwrap()
                });

                // Exact algebraic identities are the independent expectation for this
                // documented LibTorch scalar/vector class conflict, not a parity waiver.
                assert!(
                    actual
                        .iter()
                        .all(|value| value.to_bits() == 1.0f64.to_bits()),
                    "{isa}"
                );
            }
        }
    }
}

#[test]
fn pow_scalar_f64_signaling_nan_retains_the_scalar_invalid_class_on_every_slot() {
    let signaling = f64::from_bits(0x7ff0_0000_0000_0001);

    assert!(enclosure(1.0, signaling, true).into_iter().all(f64::is_nan));
    assert_eq!(enclosure(1.0, f64::NAN, true), [1.0; 2]);

    for count in [1, 17] {
        for (isa, runtime) in isas(Threading::CallerOnly) {
            let actual = runtime.enter(|| {
                Tensor::from_slice(&vec![1.0f64; count])
                    .unwrap()
                    .pow_scalar(signaling)
                    .unwrap()
                    .to_vec::<f64>()
                    .unwrap()
            });

            assert!(
                actual
                    .iter()
                    .all(|value| value.to_bits() == f64::NAN.to_bits()),
                "{isa}"
            );
        }
    }
}

#[test]
fn pow_f64_signaling_nan_adjoints_follow_the_declared_primal_class() {
    let signaling = f64::from_bits(0x7ff0_0000_0000_0001);

    for (base, exponent) in [(signaling, 0.0), (1.0, signaling)] {
        for (isa, runtime) in isas(Threading::CallerOnly) {
            runtime.enter(|| {
                let base_tensor = Tensor::from_slice(&[base; 17])
                    .unwrap()
                    .requires_grad(true)
                    .unwrap();
                let exponent_tensor = Tensor::from_slice(&[exponent; 17])
                    .unwrap()
                    .requires_grad(true)
                    .unwrap();
                let seeds = (0..17)
                    .map(|index| if index % 2 == 0 { -2.0f64 } else { 0.5 })
                    .collect::<Vec<_>>();

                base_tensor
                    .pow(&exponent_tensor)
                    .unwrap()
                    .backward_with(
                        BackwardOptions::new().with_seed(Tensor::from_slice(&seeds).unwrap()),
                    )
                    .unwrap();

                for actual in base_tensor.grad().unwrap().to_vec::<f64>().unwrap() {
                    assert!(
                        if exponent == 0.0 {
                            actual.to_bits() == 0
                        } else {
                            actual.is_nan()
                        },
                        "{isa}"
                    );
                }

                for (actual, seed) in exponent_tensor
                    .grad()
                    .unwrap()
                    .to_vec::<f64>()
                    .unwrap()
                    .into_iter()
                    .zip(seeds)
                {
                    assert!(
                        if base == 1.0 {
                            actual.to_bits() == 0.0f64.copysign(seed).to_bits()
                        } else {
                            actual.is_nan()
                        },
                        "{isa}"
                    );
                }
            });
        }
    }
}

#[cfg(feature = "parallel")]
#[test]
fn pow_f64_forward_and_requested_adjoints_are_invariant_across_worker_ceilings() {
    let host = CpuFeatures::detect();
    let features = [
        CpuFeatures::none(),
        CpuFeatures::none().with_sse2(host.sse2()),
        CpuFeatures::none()
            .with_sse2(host.sse2())
            .with_avx2(host.avx2())
            .with_fma(host.fma()),
    ];

    for scalar in [false, true] {
        let mut baseline = None;

        for features in features {
            for workers in [1, 2, 4] {
                let runtime = Runtime::builder()
                    .cpu_features(features)
                    .cpu_execution(CpuExecutionOptions::new().with_max_workers(workers))
                    .install(BuiltinCpuProvider)
                    .unwrap()
                    .build()
                    .unwrap();
                let actual = runtime.enter(|| {
                    let values = (0..131_075)
                        .map(|index| 0.5 + (index % 13) as f64 / 8.0)
                        .collect::<Vec<_>>();
                    let seeds = (0..values.len())
                        .map(|index| (index % 7) as f64 / 4.0 - 0.75)
                        .collect::<Vec<_>>();
                    let base = Tensor::from_slice(&values)
                        .unwrap()
                        .requires_grad(true)
                        .unwrap();
                    let exponent = Tensor::from_slice(&vec![1.25f64; values.len()])
                        .unwrap()
                        .requires_grad(true)
                        .unwrap();

                    let output = if scalar {
                        base.pow_scalar(1.25).unwrap()
                    } else {
                        base.pow(&exponent).unwrap()
                    };
                    let mut actual = output
                        .to_vec::<f64>()
                        .unwrap()
                        .into_iter()
                        .map(f64::to_bits)
                        .collect::<Vec<_>>();

                    output
                        .backward_with(
                            BackwardOptions::new().with_seed(Tensor::from_slice(&seeds).unwrap()),
                        )
                        .unwrap();

                    actual.extend(
                        base.grad()
                            .unwrap()
                            .to_vec::<f64>()
                            .unwrap()
                            .into_iter()
                            .map(f64::to_bits),
                    );

                    if !scalar {
                        actual.extend(
                            exponent
                                .grad()
                                .unwrap()
                                .to_vec::<f64>()
                                .unwrap()
                                .into_iter()
                                .map(f64::to_bits),
                        );
                    }

                    actual
                });

                if let Some(baseline) = &baseline {
                    assert_eq!(&actual, baseline, "scalar={scalar} workers={workers}");
                } else {
                    baseline = Some(actual);
                }
            }
        }
    }
}
