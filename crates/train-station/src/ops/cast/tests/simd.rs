//! SIMD table parity, including signaling NaNs, subnormals, range failures, unaligned
//! pointers, worker boundaries and strided input. Existing cast tests own the F32/F64 control.

use super::super::mode::CastPlan;
use crate::dtype::{F16, F32_DTYPE, F64_DTYPE, I32_DTYPE, NumericKind};
use crate::kernel::DispatchMode;
use crate::ops::{
    shared::simd::Isa,
    shared::tests::test_support::{forced, teams},
};
use crate::runtime::CpuFeatures;
use crate::{
    BackwardOptions, BuiltinCpuProvider, ErrorKind, Runtime, SliceRange, Tensor, TensorError,
};
use {
    super::super::CastMode, super::super::CastOptions, crate::ops::cast::kernels::numeric_simd,
    crate::ops::cast::kernels::table,
};

fn available() -> Vec<(u8, &'static str)> {
    [
        (1, Isa::Sse, "cast_cpu_sse"),
        (2, Isa::Avx2, "cast_cpu_avx2"),
    ]
    .into_iter()
    .filter(|(_, isa, _)| isa.host_available())
    .map(|(tag, _, name)| (tag, name))
    .collect()
}

fn modes() -> [CastMode; 3] {
    [CastMode::Exact, CastMode::Truncate, CastMode::Saturate]
}

// Shared executor admission can temporarily withhold a forced team from concurrent tests.
fn scheduled<T>(
    kernel: &str,
    (schedule, workers): (&str, u32),
    body: impl Fn() -> Result<T, TensorError>,
) -> Result<T, TensorError> {
    let runtime = forced(kernel, schedule, workers);
    let mut outcome = runtime.enter(&body);
    for _ in 0..200 {
        if !outcome
            .as_ref()
            .is_err_and(|error| error.to_string().contains("ineligible"))
        {
            break;
        }
        std::thread::sleep(std::time::Duration::from_millis(50));
        outcome = runtime.enter(&body);
    }
    outcome
}

fn compare((source, plan): (NumericKind, CastPlan), isa: u8, bytes: &[u8]) -> bool {
    let Some(vector) = numeric_simd::entry(source, plan, isa) else {
        return false;
    };

    let scalar = table::entry(source, plan).unwrap();
    let count = bytes.len() / source.dtype().element_stride();
    let output_bytes = count * plan.target.dtype().element_stride();

    // Both pointers are deliberately misaligned. Sentinel bytes detect tail overwrites.
    let mut input = vec![0xa5];
    input.extend_from_slice(bytes);
    input.push(0xa5);
    let mut expected = vec![0xa5; output_bytes + 2];
    let mut actual = expected.clone();
    // SAFETY: both bodies were feature-gated; byte slices cover exactly count initialized
    // input elements and count disjoint exclusive output slots, with unaligned access allowed.

    let (want_flag, got_flag) = unsafe {
        (
            (scalar.block)(input.as_ptr().add(1), expected.as_mut_ptr().add(1), count),
            (vector.block)(input.as_ptr().add(1), actual.as_mut_ptr().add(1), count),
        )
    };

    assert_eq!(
        got_flag, want_flag,
        "{source:?} {plan:?} isa={isa} count={count}"
    );
    assert_eq!(actual[0], 0xa5);
    assert_eq!(actual[output_bytes + 1], 0xa5);

    if !want_flag {
        assert_eq!(
            actual, expected,
            "{source:?} {plan:?} isa={isa} count={count}"
        );
    } else {
        // SAFETY: the locator reads the same initialized source span.
        let (want, got) = unsafe {
            (
                scalar.locate.unwrap()(input.as_ptr().add(1), count),
                vector.locate.unwrap()(input.as_ptr().add(1), count),
            )
        };
        assert_eq!(got, want);
    }

    true
}

#[test]
fn every_simd_cell_matches_the_scalar_table_at_unaligned_tails_in_every_mode() {
    let mut executed = 0;
    for (isa, _) in available() {
        for source in NumericKind::ALL {
            for target in NumericKind::ALL {
                for mode in modes() {
                    for count in 0..=33 {
                        let width = source.dtype().element_stride();
                        let bytes: Vec<u8> = (0..count * width)
                            .map(|index| {
                                if source == NumericKind::Bool {
                                    (index & 1) as u8
                                } else {
                                    index.wrapping_mul(73).wrapping_add(129) as u8
                                }
                            })
                            .collect();
                        executed +=
                            usize::from(compare((source, CastPlan { target, mode }), isa, &bytes));
                    }
                }
            }
        }
    }

    if !available().is_empty() {
        assert!(executed > 0);
    }
}

#[test]
fn every_half_encoding_widens_with_the_scalar_nan_payload_and_subnormal_bits() {
    if !Isa::Avx2.host_available() {
        return;
    }

    let bytes: Vec<u8> = (0..=u16::MAX).flat_map(u16::to_ne_bytes).collect();
    for source in [NumericKind::F16, NumericKind::Bf16] {
        let plan = CastPlan {
            target: NumericKind::F32,
            mode: CastMode::Exact,
        };
        let checked = compare((source, plan), 2, &bytes);
        if source == NumericKind::Bf16 {
            assert!(checked);
        }
    }
}

#[test]
fn float_to_half_covers_ties_overflow_signed_nan_payloads_and_subnormals() {
    if !Isa::Avx2.host_available() {
        return;
    }

    let mut bytes = Vec::new();
    for sign in [0, 0x8000_0000] {
        for exponent in 0..=255u32 {
            for fraction in [
                0, 1, 0xfff, 0x1000, 0x1001, 0x7fff, 0x8000, 0xffff, 0x7f_ffff,
            ] {
                bytes.extend_from_slice(&(sign | exponent << 23 | fraction).to_ne_bytes());
            }
        }
    }

    for target in [NumericKind::F16, NumericKind::Bf16] {
        for mode in modes() {
            compare((NumericKind::F32, CastPlan { target, mode }), 2, &bytes);
        }
    }
}

#[test]
fn float_to_integer_checks_fraction_nan_and_exact_power_of_two_boundaries() {
    if !Isa::Avx2.host_available() {
        return;
    }

    let values = [
        -0.0,
        0.0,
        f32::from_bits(1),
        -f32::from_bits(1),
        0.5,
        -0.5,
        2147483520.0,
        2147483648.0,
        -2147483648.0,
        -2147483904.0,
        f32::NAN,
        f32::INFINITY,
        f32::NEG_INFINITY,
    ];

    for mode in modes() {
        for rotation in 0..values.len() {
            let bytes: Vec<u8> = values
                .iter()
                .cycle()
                .skip(rotation)
                .take(33)
                .flat_map(|value| value.to_ne_bytes())
                .collect();
            assert!(compare(
                (
                    NumericKind::F32,
                    CastPlan {
                        target: NumericKind::I32,
                        mode
                    }
                ),
                2,
                &bytes
            ));
        }

        let bytes: Vec<u8> = [
            -2147483648.0f32,
            2147483520.0,
            0.0,
            -0.0,
            123.0,
            -123.0,
            2.0,
            1.0,
            0.0,
        ]
        .into_iter()
        .flat_map(f32::to_ne_bytes)
        .collect();
        assert!(compare(
            (
                NumericKind::F32,
                CastPlan {
                    target: NumericKind::I32,
                    mode
                }
            ),
            2,
            &bytes
        ));
    }
}

#[test]
fn forced_simd_casts_convert_strided_inputs_and_worker_tails() {
    for (_, kernel) in available() {
        for (schedule, workers) in teams() {
            scheduled(kernel, (schedule, workers), || {
                let values: Vec<i32> = (0..65539).map(|index| index * 13 - 20000).collect();
                let tensor = Tensor::from_slice(&values)?;
                assert_eq!(
                    tensor.cast(&F32_DTYPE)?.to_vec::<f32>()?,
                    values.iter().map(|&value| value as f32).collect::<Vec<_>>()
                );
                let view = tensor.slice(0, SliceRange::new(1, 65538))?;
                assert_eq!(
                    view.cast(&F64_DTYPE)?.to_vec::<f64>()?,
                    values[1..65538]
                        .iter()
                        .map(|&value| f64::from(value))
                        .collect::<Vec<_>>()
                );

                Ok(())
            })
            .unwrap();
        }

        forced(kernel, "strided-direct-serial", 1).enter(|| {
            let values: Vec<i32> = (0..33).map(|index| index * 13 - 200).collect();
            let tensor = Tensor::from_iter(values.iter().copied(), &[3, 11]).unwrap();
            let view = tensor.transpose(0, 1).unwrap();
            let expected: Vec<f64> = (0..11)
                .flat_map(|column| {
                    let values = &values;
                    (0..3).map(move |row| f64::from(values[row * 11 + column]))
                })
                .collect();

            assert_eq!(
                view.cast(&F64_DTYPE).unwrap().to_vec::<f64>().unwrap(),
                expected
            );
        });
    }
}

#[test]
fn simd_failure_reports_the_first_logical_index_across_blocks_and_workers() {
    if !Isa::Avx2.host_available() {
        return;
    }
    for (schedule, workers) in teams() {
        for (mode, index) in [(CastMode::Exact, 1025), (CastMode::Truncate, 32769)] {
            let error = scheduled("cast_cpu_avx2", (schedule, workers), || {
                let mut values = vec![1.0f32; 65539];
                values[1025] = 0.5;
                values[32769] = f32::INFINITY;
                Tensor::from_slice(&values)?
                    .cast_with(&I32_DTYPE, CastOptions { mode })?
                    .to_vec::<i32>()
            })
            .unwrap_err();

            assert_eq!(error.kind(), ErrorKind::Execution);
            assert!(
                error.to_string().contains(&format!("index {index}")),
                "{error}"
            );
        }
    }
}

#[test]
fn forced_half_simd_cast_vjp_rounds_nonuniform_seeds_at_lane_and_worker_boundaries() {
    if !Isa::Avx2.host_available() {
        return;
    }

    #[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
    if !std::is_x86_feature_detected!("f16c") {
        return;
    }
    for (schedule, workers) in teams() {
        scheduled("cast_cpu_avx2", (schedule, workers), || {
            let count = 65539;
            let source =
                Tensor::from_slice(&vec![F16::from_bits(0x3c00); count])?.requires_grad(true)?;
            let output = source.cast(&F32_DTYPE)?;

            let seed: Vec<f32> = (0..count)
                .map(|index| (index % 31) as f32 * 0.125 - 2.0)
                .collect();

            output.backward_with(BackwardOptions {
                seed: Some(Tensor::from_slice(&seed)?),
                retain: false,
            })?;

            let actual = source.grad().unwrap().to_vec::<F16>()?;
            assert_eq!(
                actual,
                seed.into_iter().map(F16::from_f32).collect::<Vec<_>>()
            );

            Ok(())
        })
        .unwrap();
    }
}

#[test]
fn half_simd_cast_is_eligible_only_for_its_independent_f16c_feature() {
    let plan = CastPlan {
        target: NumericKind::F32,
        mode: CastMode::Exact,
    };

    #[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
    assert_eq!(
        numeric_simd::entry(NumericKind::F16, plan, 2).is_some(),
        std::is_x86_feature_detected!("f16c")
    );
    assert!(numeric_simd::entry(NumericKind::F16, plan, 1).is_none());

    // The scalar control retains the signaling NaN; SIMD widening must do the same.
    assert_eq!(F16::from_bits(0x7c01).to_f32().to_bits(), 0x7f80_2000);
}

#[test]
fn disabled_features_refuse_forced_numeric_simd_kernels() {
    for kernel in ["cast_cpu_sse", "cast_cpu_avx2"] {
        let runtime = Runtime::builder()
            .install(BuiltinCpuProvider)
            .unwrap()
            .cpu_features(CpuFeatures::NONE)
            .dispatch_mode(DispatchMode::force(kernel, "1.0.0"))
            .build()
            .unwrap();
        runtime.enter(|| {
            let source = Tensor::from_slice(&[1i32; 33]).unwrap();
            let error = source
                .cast(&F32_DTYPE)
                .unwrap()
                .to_vec::<f32>()
                .unwrap_err();

            assert_eq!(error.kind(), ErrorKind::Catalog, "{kernel}: {error}");
        });
    }
}
