//! C64/C128 add/sub/mul consumers and configuration invariance.
//! Updates follow LibTorch 2.14's `canCast`: every source except Bool `sub_` is accepted;
//! promotion precedes the final cast. Functional calls follow the category rule. Failed calls
//! preserve aliases and gradient state; VJP controls live in `complex_add_sub_mul_vjp.rs`.
#![allow(clippy::min_ident_chars)]
mod complex_support;

use train_station::{
    BF16_DTYPE, BOOL_DTYPE, BackwardOptions, C64_DTYPE, C128_DTYPE, ErrorKind, F16_DTYPE,
    F32_DTYPE, F64_DTYPE, I64_DTYPE, TensorError, no_grad,
};

use complex_support::{
    OTHERS, Pair, TARGETS, Update, complex, is_bool, is_narrow, pairs, real_source, source,
    source_pairs,
};

/// The 2 complex targets by 12 sources by 2 ranks by 3 updates matrix of the probe: every source
/// is accepted and the target keeps its dtype, except that `sub_` refuses a Bool source; the
/// value is the update computed over the target and the source widened to complex.
#[test]
fn the_in_place_permission_matrix_matches_libtorch_for_complex_targets() {
    for target_dtype in TARGETS {
        for source_dtype in OTHERS {
            for is_rank_zero in [false, true] {
                for update in Update::ALL {
                    let target_values = [(1.0, 2.0), (-3.0, 0.5), (0.25, -1.0), (2.0, 2.0)];
                    let mut target = complex(&target_values, &[2, 2], target_dtype);

                    let source_values = if is_bool(source_dtype) {
                        vec![1.0, 0.0]
                    } else {
                        vec![2.0, 3.0]
                    };
                    let source = if is_rank_zero {
                        source(&source_values[..1], &[], source_dtype)
                    } else {
                        source(&source_values, &[2], source_dtype)
                    };

                    let label = format!(
                        "{update:?} target {} source {} rank zero {is_rank_zero}",
                        target_dtype.name(),
                        source_dtype.name()
                    );

                    let source_pairs = source_pairs(&source);
                    let outcome = update.in_place(&mut target, &source);

                    assert_eq!(
                        target.dtype().identity(),
                        target_dtype.identity(),
                        "{label}"
                    );
                    if matches!(update, Update::Sub) && is_bool(source_dtype) {
                        assert_eq!(
                            outcome.expect_err(&label).kind(),
                            ErrorKind::Dtype,
                            "{label}"
                        );
                        assert_eq!(pairs(&target), target_values, "{label}: target unchanged");
                        continue;
                    }

                    outcome.expect(&label);
                    let wanted: Vec<Pair> = target_values
                        .iter()
                        .enumerate()
                        .map(|(index, &value)| {
                            let other = source_pairs[if is_rank_zero { 0 } else { index % 2 }];
                            update.expected(value, other)
                        })
                        .collect();

                    assert_eq!(pairs(&target), wanted, "{label}");
                }
            }
        }
    }
}

/// A complex source into a real or integer or Bool target is refused with the target unchanged.
#[test]
fn a_complex_source_is_refused_by_every_real_target() {
    for target_dtype in [
        &F32_DTYPE,
        &F64_DTYPE,
        &F16_DTYPE,
        &BF16_DTYPE,
        &I64_DTYPE,
        &BOOL_DTYPE,
    ] {
        for source_dtype in TARGETS {
            for update in Update::ALL {
                let mut target = real_source(&[1.0, 0.0, 1.0], &[3], target_dtype);
                let before = target.cast(&F64_DTYPE).unwrap().to_vec::<f64>().unwrap();
                let source = complex(&[(1.0, 1.0); 3], &[3], source_dtype);

                let error = update.in_place(&mut target, &source).unwrap_err();

                assert_eq!(error.kind(), ErrorKind::Dtype);
                assert_eq!(
                    target.cast(&F64_DTYPE).unwrap().to_vec::<f64>().unwrap(),
                    before
                );
            }
        }
    }
}

/// The out-of-place result dtype of a complex operand beside every other dtype, dimensioned and
/// rank zero, follows the category rule of the probe: complex wins, and a dimensioned operand
/// outranks a rank-zero one of the same category, so a rank-zero complex beside a dimensioned
/// float takes the float's width. `sub` refuses a Bool operand.
#[test]
fn the_out_of_place_result_dtype_follows_the_category_rule() {
    for left_dtype in TARGETS {
        for other_dtype in OTHERS {
            for is_rank_zero in [false, true] {
                for update in Update::ALL {
                    let left = complex(&[(1.0, 1.0); 3], &[3], left_dtype);
                    let other = if is_rank_zero {
                        source(&[1.0], &[], other_dtype)
                    } else {
                        source(&[1.0, 1.0, 1.0], &[3], other_dtype)
                    };

                    let label = format!(
                        "{update:?} {} x {} rank zero {is_rank_zero}",
                        left_dtype.name(),
                        other_dtype.name()
                    );

                    let result = update.out_of_place(&left, &other);
                    if matches!(update, Update::Sub) && is_bool(other_dtype) {
                        assert_eq!(
                            result.expect_err(&label).kind(),
                            ErrorKind::Dtype,
                            "{label}"
                        );
                        continue;
                    }

                    // Complex of the wider component width when the other operand is dimensioned
                    // and complex or F64; a rank-zero operand never widens a dimensioned complex.
                    let wider = !is_rank_zero
                        && (other_dtype.identity() == C128_DTYPE.identity()
                            || other_dtype.identity() == F64_DTYPE.identity());
                    let wanted = if wider || !is_narrow(left_dtype) {
                        &C128_DTYPE
                    } else {
                        &C64_DTYPE
                    };
                    assert_eq!(
                        result.expect(&label).dtype().identity(),
                        wanted.identity(),
                        "{label}"
                    );
                }
            }
        }
    }

    // A rank-zero complex beside a dimensioned float: the dimensioned dtype picks the width.
    for (real, rank_zero, wanted) in [
        (&F32_DTYPE, &C64_DTYPE, &C64_DTYPE),
        (&F32_DTYPE, &C128_DTYPE, &C64_DTYPE),
        (&F64_DTYPE, &C64_DTYPE, &C128_DTYPE),
        (&F64_DTYPE, &C128_DTYPE, &C128_DTYPE),
    ] {
        let dimensioned = real_source(&[1.0, 2.0, 3.0], &[3], real);
        let scalar = complex(&[(1.0, 1.0)], &[], rank_zero);

        for update in Update::ALL {
            let result = update.out_of_place(&dimensioned, &scalar).unwrap();
            assert_eq!(result.dtype().identity(), wanted.identity());
        }
    }
}

/// An invalid broadcast is a shape error for every update and dtype, an in-place call never
/// expands its target, and a failed call keeps the handle, its alias and the gradient state of a
/// tracked graph the handle belongs to.
#[test]
fn a_failed_call_keeps_the_handle_aliases_and_gradients() -> Result<(), TensorError> {
    for dtype in TARGETS {
        let values = [(1.0, -2.0), (0.5, 3.0), (-4.0, 0.25)];
        let mut target = complex(&values, &[3], dtype);
        let alias = target.clone();
        let wrong = complex(&[(1.0, 1.0), (2.0, 2.0)], &[2], dtype);
        let wide = complex(&[(1.0, 1.0); 6], &[2, 3], dtype);

        for update in Update::ALL {
            let label = format!("{update:?}/{}", dtype.name());

            assert_eq!(
                update
                    .out_of_place(&target, &wrong)
                    .expect_err("shape error")
                    .kind(),
                ErrorKind::Shape,
                "{label}"
            );
            assert_eq!(
                update.in_place(&mut target, &wrong).unwrap_err().kind(),
                ErrorKind::Shape,
                "{label}"
            );
            assert_eq!(
                update.in_place(&mut target, &wide).unwrap_err().kind(),
                ErrorKind::Shape,
                "{label}"
            );
            assert_eq!(pairs(&target), values, "{label}");
            assert_eq!(pairs(&alias), values, "{label}");
        }

        let leaf = complex(&[(1.0, 1.0), (2.0, -1.0)], &[2], dtype).requires_grad(true)?;
        let mut tracked = leaf.mul(&complex(&[(0.0, 1.0)], &[], dtype))?;
        assert_eq!(tracked.mul_(&wide).unwrap_err().kind(), ErrorKind::Shape);
        assert_eq!(
            tracked
                .sub_(&real_source(&[1.0, 0.0], &[2], &BOOL_DTYPE))
                .unwrap_err()
                .kind(),
            ErrorKind::Dtype
        );
        let ones = complex(&[(1.0, 0.0); 2], &[2], dtype);
        tracked.backward_with(BackwardOptions::new().with_seed(ones))?;

        // d(leaf * i)/d(leaf) under the seed 1 is 1 * conj(i) = -i, untouched by the failures.
        assert_eq!(
            pairs(&leaf.grad().expect("leaf gradient")),
            [(0.0, -1.0); 2]
        );
    }
    Ok(())
}

/// A tracked complex leaf refuses the update while gradients record and accepts it under
/// `no_grad`; the refused call changes nothing; a value another operation saved keeps the
/// generation from before an update of its source handle.
#[test]
fn a_tracked_leaf_and_a_saved_generation_follow_the_in_place_state_rules() -> Result<(), TensorError>
{
    for dtype in TARGETS {
        for update in Update::ALL {
            let mut leaf = complex(&[(1.0, 2.0), (3.0, -1.0)], &[2], dtype).requires_grad(true)?;
            let other = complex(&[(0.5, 1.0), (-2.0, 0.0)], &[2], dtype);
            assert_eq!(
                update.in_place(&mut leaf, &other).unwrap_err().kind(),
                ErrorKind::Gradient
            );
            assert_eq!(pairs(&leaf), [(1.0, 2.0), (3.0, -1.0)]);

            {
                let _guard = no_grad();
                update.in_place(&mut leaf, &other)?;
            }

            let wanted = [
                update.expected((1.0, 2.0), (0.5, 1.0)),
                update.expected((3.0, -1.0), (-2.0, 0.0)),
            ];
            assert_eq!(pairs(&leaf), wanted, "{update:?}/{}", dtype.name());
        }

        let leaf = complex(&[(2.0, 1.0), (5.0, -3.0)], &[2], dtype).requires_grad(true)?;
        let mut live = leaf.mul(&complex(&[(1.0, 0.0)], &[], dtype))?;
        let factor = complex(&[(7.0, 1.0), (-1.0, 2.0)], &[2], dtype).requires_grad(true)?;
        let product = live.mul(&factor)?;
        live.add_(&complex(&[(100.0, 100.0); 2], &[2], dtype))?;

        product.backward_with(BackwardOptions::new().with_seed(complex(
            &[(1.0, 0.0); 2],
            &[2],
            dtype,
        )))?;

        // The product saw the value before the update: d/d(factor) = conj(old live).
        assert_eq!(
            pairs(&factor.grad().expect("factor")),
            [(2.0, -1.0), (5.0, 3.0)]
        );
        assert_eq!(
            pairs(&leaf.grad().expect("leaf")),
            [(7.0, -1.0), (-1.0, -2.0)]
        );
    }
    Ok(())
}

/// Alpha's zero terms remain observable at every SIMD position, tail and worker partition.
#[test]
fn complex_alpha_is_invariant_across_scalar_vector_offsets_tails_and_workers() {
    use train_station::SliceRange;
    use train_station::runtime::CpuFeatures;

    let pattern = [
        (1.0, 2.0),
        (5.0, f64::INFINITY),
        (f64::INFINITY, 3.0),
        (-0.0, -0.0),
        (0.0, -0.0),
        (f64::NAN, 1.0),
        (f64::NEG_INFINITY, -0.0),
    ];
    for dtype in TARGETS {
        for update in [Update::Add, Update::Sub] {
            let family = if matches!(update, Update::Add) {
                "add"
            } else {
                "sub"
            };

            for count in [0, 1, 2, 3, 4, 5, 7, 8, 9, 17, 131_077] {
                let left: Vec<_> = (0..count)
                    .map(|index| pattern[index % pattern.len()])
                    .collect();
                let right: Vec<_> = (0..count)
                    .map(|index| pattern[(index * 3 + 1) % pattern.len()])
                    .collect();

                let mut baseline = None;
                for workers in [1, 4] {
                    for vector in [false, true] {
                        if vector && !CpuFeatures::detect().avx2() {
                            continue;
                        }

                        let kernel =
                            format!("{family}_complex_{}", if vector { "avx2" } else { "cpu" });
                        let (runtime, forced_workers) =
                            forced_complex_runtime(&kernel, workers, count);
                        runtime.enter(|| {
                            for offset in [false, true] {
                                let input = |values: &[(f64, f64)]| {
                                    if offset {
                                        let mut padded = vec![(9.0, 3.0)];
                                        padded.extend_from_slice(values);
                                        complex(&padded, &[count + 1], dtype)
                                            .slice(0, SliceRange::new(1, count + 1))
                                            .unwrap()
                                    } else {
                                        complex(values, &[count], dtype)
                                    }
                                };

                                let first = input(&left);
                                let second = input(&right);
                                let output = update.out_of_place(&first, &second).unwrap();
                                let actual = complex_bits(&output);

                                if let Some(expected) = &baseline {
                                    assert_eq!(
                                        &actual, expected,
                                        "{kernel}/{workers}/{count}/{offset}"
                                    );
                                } else {
                                    baseline = Some(actual.clone());
                                }

                                let operator = if matches!(update, Update::Add) {
                                    &first + &second
                                } else {
                                    &first - &second
                                };
                                assert_eq!(complex_bits(&operator), actual);

                                let mut target = first.clone();
                                update.in_place(&mut target, &second).unwrap();
                                assert_eq!(complex_bits(&target), actual);
                                assert_eq!(complex_bits(&first), complex_bits(&input(&left)));

                                if count != 0 {
                                    let paths = runtime.selected_paths();
                                    let path = paths.last().unwrap();
                                    assert_eq!(path.name, kernel);
                                    assert_eq!(path.workers(), forced_workers);
                                }
                            }
                        });
                    }
                }
            }
        }
    }
}

/// Multiplication retains separately rounded component arithmetic at every position.
#[test]
fn complex_mul_is_invariant_at_overflow_subnormal_and_signed_zero_boundaries() {
    use train_station::SliceRange;
    use train_station::runtime::CpuFeatures;
    for dtype in TARGETS {
        let max = if is_narrow(dtype) {
            f64::from(f32::MAX)
        } else {
            f64::MAX
        };
        let minimum = if is_narrow(dtype) {
            f64::from(f32::MIN_POSITIVE)
        } else {
            f64::MIN_POSITIVE
        };

        let pattern = [
            ((1.5, -2.0), (-max, max)),
            ((max, max), (max, max)),
            ((max, max), (1.0, 1.0)),
            ((max, -max), (2.0, 2.0)),
            ((-max, max), (max, max)),
            ((max, 0.0), (max, max)),
            ((-minimum, -minimum), (minimum, minimum)),
            ((-0.0, -0.0), (-0.0, 0.0)),
        ];

        for count in [0, 1, 2, 3, 4, 5, 7, 8, 9, 17, 131_077] {
            let left: Vec<_> = (0..count)
                .map(|index| pattern[index % pattern.len()].0)
                .collect();
            let right: Vec<_> = (0..count)
                .map(|index| pattern[index % pattern.len()].1)
                .collect();

            let mut baseline = None;
            for workers in [1, 4] {
                for vector in [false, true] {
                    if vector && !CpuFeatures::detect().avx2() {
                        continue;
                    }

                    let kernel = if vector {
                        "mul_complex_avx2"
                    } else {
                        "mul_complex_cpu"
                    };
                    let (runtime, forced_workers) = forced_complex_runtime(kernel, workers, count);
                    runtime.enter(|| {
                        for offset in [false, true] {
                            let input = |values: &[(f64, f64)]| {
                                if offset {
                                    let mut padded = vec![(9.0, 3.0)];
                                    padded.extend_from_slice(values);
                                    complex(&padded, &[count + 1], dtype)
                                        .slice(0, SliceRange::new(1, count + 1))
                                        .unwrap()
                                } else {
                                    complex(values, &[count], dtype)
                                }
                            };

                            let first = input(&left);
                            let second = input(&right);
                            let actual = complex_bits(&first.mul(&second).unwrap());

                            if let Some(expected) = &baseline {
                                assert_eq!(
                                    &actual, expected,
                                    "{kernel}/{workers}/{count}/{offset}"
                                );
                            } else {
                                baseline = Some(actual.clone());
                            }

                            assert_eq!(complex_bits(&(&first * &second)), actual);
                            let mut target = first.clone();
                            target.mul_(&second).unwrap();
                            assert_eq!(complex_bits(&target), actual);
                            assert_eq!(complex_bits(&first), complex_bits(&input(&left)));

                            if count != 0 {
                                let paths = runtime.selected_paths();
                                let path = paths.last().unwrap();
                                assert_eq!(path.name, kernel);
                                assert_eq!(path.workers(), forced_workers);
                            }
                        }
                    });
                }
            }
        }
    }
}

fn forced_complex_runtime(
    kernel: &str,
    workers: u32,
    count: usize,
) -> (train_station::Runtime, u32) {
    use train_station::kernel::DispatchMode;
    use train_station::runtime::CpuExecutionOptions;
    use train_station::{BuiltinCpuProvider, Runtime};

    // A host with fewer CPUs (a three-core macOS runner) grants no team of four: run serially.
    let probe = Runtime::builder()
        .cpu_execution(CpuExecutionOptions::new().with_max_workers(workers))
        .install(BuiltinCpuProvider)
        .unwrap()
        .build()
        .unwrap();
    let granted = probe.cpu_executor().client_worker_limit(probe.cpu_client()) as u32;
    let forced_workers = if count == 131_077 && cfg!(feature = "parallel") && workers <= granted {
        workers
    } else {
        1
    };
    let schedule = if forced_workers == 4 {
        "team4-scalar-cleanup"
    } else {
        "serial-scalar-cleanup"
    };

    let runtime = Runtime::builder()
        .cpu_execution(CpuExecutionOptions::new().with_max_workers(workers))
        .dispatch_mode(DispatchMode::force_schedule(
            (kernel, "1.0.0"),
            (schedule, forced_workers),
        ))
        .dispatch_trace_limit(8)
        .install(BuiltinCpuProvider)
        .unwrap()
        .build()
        .unwrap();

    (runtime, forced_workers)
}

fn complex_bits(tensor: &train_station::Tensor) -> Vec<u64> {
    if is_narrow(tensor.dtype()) {
        tensor
            .to_vec::<train_station::C64>()
            .unwrap()
            .iter()
            .flat_map(|value| [u64::from(value.re.to_bits()), u64::from(value.im.to_bits())])
            .collect()
    } else {
        tensor
            .to_vec::<train_station::C128>()
            .unwrap()
            .iter()
            .flat_map(|value| [value.re.to_bits(), value.im.to_bits()])
            .collect()
    }
}
