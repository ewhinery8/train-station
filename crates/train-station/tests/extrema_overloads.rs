//! The extrema method surface through the public API: integer and Bool extrema, the
//! optional `argmin`/`argmax` axis, the paired `min_dim`/`max_dim` and the full `min`/`max`.
//! Expectations are written from the definitions (first winner, tie sharing), not read from the
//! library's reduction plan.

use train_station::{Bool, ErrorKind, ReduceOptions, Tensor, TensorError};

fn matrix(values: &[i32], shape: &[usize]) -> Result<Tensor, TensorError> {
    Tensor::from_slice(values)?.reshape(shape)
}

#[test]
fn integer_extrema_keep_the_dtype_and_the_first_winner() -> Result<(), TensorError> {
    // Rows [3, -7, 5, -7] and [9, 9, -2, 9].
    let input = matrix(&[3, -7, 5, -7, 9, 9, -2, 9], &[2, 4])?;
    let columns = ReduceOptions::new([1isize], false);

    assert_eq!(input.min_dims(&columns)?.to_vec::<i32>()?, [-7, -2]);
    assert_eq!(input.max_dims(&columns)?.to_vec::<i32>()?, [5, 9]);
    assert_eq!(input.argmin(Some(1), false)?.to_vec::<i64>()?, [1, 2]);
    assert_eq!(input.argmax(Some(1), false)?.to_vec::<i64>()?, [2, 0]);
    assert_eq!(
        input.min_dims(&ReduceOptions::all())?.to_vec::<i32>()?,
        [-7]
    );

    Ok(())
}

#[test]
fn a_missing_axis_flattens_and_keepdim_keeps_every_reduced_axis() -> Result<(), TensorError> {
    let input = matrix(&[4, 8, 8, 1, 1, 8], &[2, 3])?;

    assert_eq!(input.argmax(None, false)?.to_vec::<i64>()?, [1]);
    assert_eq!(input.argmin(None, false)?.to_vec::<i64>()?, [3]);

    let kept = input.argmax(None, true)?;
    assert_eq!(kept.shape(), [1, 1]);
    assert_eq!(kept.to_vec::<i64>()?, [1]);
    assert_eq!(input.argmin(Some(1), false)?.to_vec::<i64>()?, [0, 0]);

    Ok(())
}

#[test]
fn bool_extrema_are_exact_and_empty_domains_fail() -> Result<(), TensorError> {
    let flags = Tensor::from_slice(&[Bool(1), Bool(0), Bool(1), Bool(0)])?;

    assert_eq!(flags.min()?.to_vec::<Bool>()?, [Bool(0)]);
    assert_eq!(flags.max()?.to_vec::<Bool>()?, [Bool(1)]);
    assert_eq!(flags.argmax(None, false)?.to_vec::<i64>()?, [0]);
    assert_eq!(flags.argmin(None, false)?.to_vec::<i64>()?, [1]);

    let empty = Tensor::from_slice::<i32>(&[])?;
    for result in [empty.min(), empty.max(), empty.argmin(None, false)] {
        let Err(error) = result else {
            panic!("an empty extremum has no identity");
        };
        assert_eq!(error.kind(), ErrorKind::Execution);
    }

    Ok(())
}

#[test]
fn paired_extrema_publish_values_then_detached_first_indices() -> Result<(), TensorError> {
    let input = matrix(&[2, 1, 1, 7, 7, 0], &[2, 3])?;

    let (values, indices) = input.min_dim(1, false)?;
    assert_eq!(values.to_vec::<i32>()?, [1, 0]);
    assert_eq!(indices.to_vec::<i64>()?, [1, 2]);

    let (values, indices) = input.max_dim(1, true)?;
    assert_eq!(values.shape(), [2, 1]);
    assert_eq!(values.to_vec::<i32>()?, [2, 7]);
    assert_eq!(indices.to_vec::<i64>()?, [0, 0]);

    Ok(())
}

#[test]
fn dimension_extrema_scatter_where_the_others_split_ties() -> Result<(), TensorError> {
    let values = [1.0f32, -2.0, -2.0, 5.0];
    let leaf = || Tensor::from_slice(&values)?.requires_grad(true);

    // `amin` and `min` share the seed over the equal values (they differ only for NaN and
    // nonfinite seeds); `min_dim` scatters it to the first winner.
    let amin = leaf()?;
    amin.min_dims(&ReduceOptions::all())?.backward()?;
    assert_eq!(amin.grad().unwrap().to_vec::<f32>()?, [0.0, 0.5, 0.5, 0.0]);

    let scattered = leaf()?;
    let (winner, _) = scattered.min_dim(0, false)?;
    winner.backward()?;
    assert_eq!(
        scattered.grad().unwrap().to_vec::<f32>()?,
        [0.0, 1.0, 0.0, 0.0]
    );

    let shared = leaf()?;
    shared.min()?.backward()?;
    assert_eq!(
        shared.grad().unwrap().to_vec::<f32>()?,
        [0.0, 0.5, 0.5, 0.0]
    );

    Ok(())
}

#[test]
fn paired_integer_candidates_publish_first_indices_under_forced_teams() {
    use train_station::kernel::DispatchMode;
    use train_station::runtime::{CpuExecutionOptions, CpuFeatures};
    use train_station::{BuiltinCpuProvider, Runtime};

    let probe = Runtime::builder()
        .install(BuiltinCpuProvider)
        .unwrap()
        .build()
        .unwrap();

    let limit = probe.cpu_executor().client_worker_limit(probe.cpu_client());
    let cores = probe
        .cpu_executor()
        .hardware()
        .physical_core_count()
        .map_or(limit, |count| count as usize);
    let host = CpuFeatures::detect();

    for minimum in [true, false] {
        for (suffix, available) in [
            ("scalar", true),
            ("sse", host.sse2()),
            ("avx2", host.avx2() && host.fma()),
        ] {
            if !available || (suffix != "scalar" && !cfg!(target_arch = "x86_64")) {
                continue;
            }
            for workers in [1, 2, 4] {
                if workers as usize > limit.min(cores) {
                    continue;
                }

                let prefix = if minimum { "min_dim" } else { "max_dim" };
                let name = if suffix == "scalar" {
                    format!("{prefix}_cpu_scalar")
                } else {
                    format!("{prefix}_int_cpu_{suffix}")
                };
                let schedule = match workers {
                    1 => "serial-reduction-tree",
                    2 => "team2-reduction-tree",
                    _ => "team4-reduction-tree",
                };

                let runtime = Runtime::builder()
                    .install(BuiltinCpuProvider)
                    .unwrap()
                    .fusion(false)
                    .cpu_execution(CpuExecutionOptions::new().with_max_workers(workers))
                    .dispatch_mode(DispatchMode::force_schedule(
                        (name, "1.0.0"),
                        (schedule, workers),
                    ))
                    .build()
                    .unwrap();

                runtime.enter(|| {
                    macro_rules! check {
                        ($($element:ty),*) => {$(
                            let extent = 65_537;
                            let values: Vec<$element> = (0..4 * extent).map(|index| {
                                match index % extent {
                                    1 | 65_536 => <$element>::MIN,
                                    2 | 65_535 => <$element>::MAX,
                                    _ => 1,
                                }
                            }).collect();
                            let input = Tensor::from_iter(values, &[4, extent]).unwrap();
                            let (values, indices) = if minimum { input.min_dim(1, true) }
                                else { input.max_dim(1, true) }.unwrap();
                            assert_eq!(values.shape(), &[4, 1]);
                            assert_eq!(values.to_vec::<$element>().unwrap(),
                                [if minimum { <$element>::MIN } else { <$element>::MAX }; 4]);
                            assert_eq!(indices.to_vec::<i64>().unwrap(), [if minimum { 1 } else { 2 }; 4]);
                        )*};
                    }
                    check!(i8, u8, i16, u16, i32, u32, i64, u64);
                });
            }
        }
    }
}

#[test]
fn full_integer_candidates_preserve_unsigned_high_bits_and_bool_encodings() {
    use train_station::kernel::DispatchMode;
    use train_station::runtime::CpuFeatures;
    use train_station::{BuiltinCpuProvider, Runtime};

    let host = CpuFeatures::detect();

    for minimum in [true, false] {
        for (suffix, available) in [("sse", host.sse2()), ("avx2", host.avx2() && host.fma())] {
            if !available || !cfg!(target_arch = "x86_64") {
                continue;
            }

            let operation = if minimum { "min_all" } else { "max_all" };

            let runtime = Runtime::builder()
                .install(BuiltinCpuProvider)
                .unwrap()
                .fusion(false)
                .dispatch_mode(DispatchMode::force_schedule(
                    (format!("{operation}_int_cpu_{suffix}"), "1.0.0"),
                    ("serial-reduction-tree", 1),
                ))
                .build()
                .unwrap();

            runtime.enter(|| {
                let input =
                    Tensor::from_iter([u64::MAX, u64::MAX - 1].into_iter().cycle().take(65), &[65])
                        .unwrap();
                let result = if minimum { input.min() } else { input.max() }.unwrap();
                assert_eq!(
                    result.to_vec::<u64>().unwrap(),
                    [if minimum { u64::MAX - 1 } else { u64::MAX }]
                );

                let input =
                    Tensor::from_iter([Bool(1), Bool(0)].into_iter().cycle().take(65), &[65])
                        .unwrap();
                let result = if minimum { input.min() } else { input.max() }.unwrap();
                assert_eq!(result.to_vec::<Bool>().unwrap(), [Bool(u8::from(!minimum))]);
            });
        }
    }
}

fn ordered_dtypes() -> [&'static train_station::Dtype; 15] {
    use train_station::{
        BF16_DTYPE, BOOL_DTYPE, F16_DTYPE, F32_DTYPE, F64_DTYPE, I8_DTYPE, I16_DTYPE, I32_DTYPE,
        I64_DTYPE, I128_DTYPE, U8_DTYPE, U16_DTYPE, U32_DTYPE, U64_DTYPE, U128_DTYPE,
    };

    [
        &F32_DTYPE,
        &F64_DTYPE,
        &F16_DTYPE,
        &BF16_DTYPE,
        &BOOL_DTYPE,
        &I8_DTYPE,
        &U8_DTYPE,
        &I16_DTYPE,
        &U16_DTYPE,
        &I32_DTYPE,
        &U32_DTYPE,
        &I64_DTYPE,
        &U64_DTYPE,
        &I128_DTYPE,
        &U128_DTYPE,
    ]
}

fn widened(tensor: &Tensor) -> Vec<f64> {
    tensor
        .cast(&train_station::F64_DTYPE)
        .unwrap()
        .to_vec::<f64>()
        .unwrap()
}

#[test]
fn every_ordered_dtype_preserves_extrema_overloads_through_heap_rank() {
    for dtype in ordered_dtypes() {
        let scalar = Tensor::scalar(1.0f64).unwrap().cast(dtype).unwrap();

        for output in [scalar.min(), scalar.max()] {
            let output = output.unwrap();
            assert_eq!(output.shape(), &[]);
            assert_eq!(output.dtype().identity(), dtype.identity());
            assert_eq!(widened(&output), [1.0]);
        }

        for output in [scalar.min_dim(0, false), scalar.max_dim(-1, false)] {
            let (value, index) = output.unwrap();
            assert_eq!(value.shape(), &[]);
            assert_eq!(widened(&value), [1.0]);
            assert_eq!(index.to_vec::<i64>().unwrap(), [0]);
        }

        for shape in [&[2][..], &[2, 2], &[2, 1, 1, 1, 1, 1, 1, 1, 2]] {
            let count: usize = shape.iter().product();
            let input = Tensor::from_iter((0..count).map(|index| (index % 2) as f64), shape)
                .unwrap()
                .cast(dtype)
                .unwrap();
            let rows = count / 2;

            for minimum in [true, false] {
                for keepdim in [false, true] {
                    let options = ReduceOptions::new([-1isize], keepdim);
                    let output = if minimum {
                        input.min_dims(&options)
                    } else {
                        input.max_dims(&options)
                    }
                    .unwrap();

                    let (paired, indices) = if minimum {
                        input.min_dim(-1, keepdim)
                    } else {
                        input.max_dim(-1, keepdim)
                    }
                    .unwrap();

                    let mut expected_shape = shape.to_vec();
                    if keepdim {
                        *expected_shape.last_mut().unwrap() = 1;
                    } else {
                        expected_shape.pop();
                    }

                    for output in [output, paired] {
                        assert_eq!(output.shape(), expected_shape);
                        assert_eq!(output.dtype().identity(), dtype.identity());
                        assert_eq!(widened(&output), vec![f64::from(u8::from(!minimum)); rows]);
                    }

                    assert_eq!(indices.shape(), expected_shape);
                    assert_eq!(
                        indices.to_vec::<i64>().unwrap(),
                        vec![i64::from(u8::from(!minimum)); rows]
                    );
                }

                let output = if minimum { input.min() } else { input.max() }.unwrap();
                assert_eq!(output.shape(), &[]);
                assert_eq!(output.dtype().identity(), dtype.identity());
                assert_eq!(widened(&output), [f64::from(u8::from(!minimum))]);

                let indices = if minimum {
                    input.argmin(None, false)
                } else {
                    input.argmax(None, false)
                }
                .unwrap();
                assert_eq!(
                    indices.to_vec::<i64>().unwrap(),
                    [i64::from(u8::from(!minimum))]
                );
            }
        }
    }
}

#[test]
fn heap_rank_float_extrema_scatter_nonuniform_seeds_and_share_full_ties() {
    use train_station::{BF16_DTYPE, BackwardOptions, F16_DTYPE, F32_DTYPE, F64_DTYPE};

    let shape = [2, 1, 1, 1, 1, 1, 1, 1, 2];

    for dtype in [&F32_DTYPE, &F64_DTYPE, &F16_DTYPE, &BF16_DTYPE] {
        for mode in 0..6 {
            let input = Tensor::from_iter([1.0f64, 0.0, 0.0, 1.0], &shape)
                .unwrap()
                .cast(dtype)
                .unwrap()
                .requires_grad(true)
                .unwrap();
            let options = ReduceOptions::new([-1isize], false);

            let output = match mode {
                0 => input.min_dims(&options).unwrap(),
                1 => input.max_dims(&options).unwrap(),
                2 => input.min_dim(-1, false).unwrap().0,
                3 => input.max_dim(-1, false).unwrap().0,
                4 => input.min().unwrap(),
                _ => input.max().unwrap(),
            };
            let seed = if mode < 4 {
                &[1.5f64, -2.0][..]
            } else {
                &[1.5][..]
            };

            output
                .backward_with(
                    BackwardOptions::new()
                        .with_seed(
                            Tensor::from_iter(seed.iter().copied(), output.shape())
                                .unwrap()
                                .cast(dtype)
                                .unwrap(),
                        )
                        .with_retain(false),
                )
                .unwrap();

            let expected = match mode {
                0 | 2 => [0.0, 1.5, -2.0, 0.0],
                1 | 3 => [1.5, 0.0, 0.0, -2.0],
                4 => [0.0, 0.75, 0.75, 0.0],
                _ => [0.75, 0.0, 0.0, 0.75],
            };

            let gradient = input.grad().unwrap();
            assert_eq!(gradient.shape(), shape);
            assert_eq!(gradient.dtype().identity(), dtype.identity());
            assert_eq!(widened(&gradient), expected, "{mode}/{}", dtype.name());
        }
    }
}

#[test]
fn every_numeric_dtype_reduces_heap_rank_truth_and_huge_empty_extents() {
    use train_station::{C64_DTYPE, C128_DTYPE, TensorOptions};

    let mut dtypes = ordered_dtypes().to_vec();
    dtypes.extend([&C64_DTYPE, &C128_DTYPE]);

    for dtype in dtypes {
        let input = Tensor::from_iter([1.0f64, 0.0, 0.0, 1.0], &[2, 1, 1, 1, 1, 1, 1, 1, 2])
            .unwrap()
            .cast(dtype)
            .unwrap();

        for keepdim in [false, true] {
            let all = input.all_dim(-1, keepdim).unwrap();
            let any = input.any_dim(-1, keepdim).unwrap();

            let mut shape = vec![2, 1, 1, 1, 1, 1, 1, 1];
            if keepdim {
                shape.push(1);
            }

            assert_eq!(all.shape(), shape);
            assert_eq!(any.shape(), shape);

            let output_dtype = if dtype.identity() == train_station::U8_DTYPE.identity() {
                &train_station::U8_DTYPE
            } else {
                &train_station::BOOL_DTYPE
            };

            assert_eq!(all.dtype().identity(), output_dtype.identity());
            assert_eq!(any.dtype().identity(), output_dtype.identity());
            assert_eq!(
                all.cast(&train_station::BOOL_DTYPE)
                    .unwrap()
                    .to_vec::<Bool>()
                    .unwrap(),
                [Bool(0); 2]
            );
            assert_eq!(
                any.cast(&train_station::BOOL_DTYPE)
                    .unwrap()
                    .to_vec::<Bool>()
                    .unwrap(),
                [Bool(1); 2]
            );

            let options = ReduceOptions::new(
                (0..input.shape().len())
                    .map(|axis| axis as isize)
                    .collect::<Vec<_>>(),
                keepdim,
            );
            assert_eq!(widened(&input.all_dims(&options).unwrap()), [0.0]);
            assert_eq!(widened(&input.any_dims(&options).unwrap()), [1.0]);
        }

        if usize::BITS >= 64 {
            let huge = 1usize.checked_shl(32).unwrap();
            let empty = Tensor::zeros_with(&[huge, huge, 0], TensorOptions::new(dtype)).unwrap();

            assert_eq!(widened(&empty.all().unwrap()), [1.0]);
            assert_eq!(widened(&empty.any().unwrap()), [0.0]);
            assert_eq!(empty.all_dim(0, false).unwrap().shape(), &[huge, 0]);
            assert_eq!(empty.any_dim(0, false).unwrap().shape(), &[huge, 0]);
            assert!(widened(&empty.all_dim(0, false).unwrap()).is_empty());
            assert!(widened(&empty.any_dim(0, false).unwrap()).is_empty());
        }
    }
}

#[test]
fn huge_empty_extrema_publish_no_values_or_indices_for_every_ordered_dtype() {
    if usize::BITS < 64 {
        return;
    }

    let huge = 1usize.checked_shl(32).unwrap();

    for dtype in ordered_dtypes() {
        let input =
            Tensor::zeros_with(&[huge, huge, 0], train_station::TensorOptions::new(dtype)).unwrap();

        for minimum in [true, false] {
            let options = ReduceOptions::new([0isize], false);
            let output = if minimum {
                input.min_dims(&options)
            } else {
                input.max_dims(&options)
            }
            .unwrap();

            assert_eq!(output.shape(), &[huge, 0]);
            assert!(widened(&output).is_empty());

            let (values, indices) = if minimum {
                input.min_dim(0, false)
            } else {
                input.max_dim(0, false)
            }
            .unwrap();

            assert_eq!(values.shape(), &[huge, 0]);
            assert_eq!(indices.shape(), &[huge, 0]);
            assert!(widened(&values).is_empty());
            assert!(indices.to_vec::<i64>().unwrap().is_empty());
        }
    }
}
