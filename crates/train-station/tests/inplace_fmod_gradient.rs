//! The gradient, generation and forced-kernel contracts of in-place `fmod_` on
//! a real float target (F32, F64, F16 and BF16) beside `inplace_fmod_destination.rs`: a failed
//! update keeps the graph, a widening update keeps each gradient in its own dtype, saved values
//! keep their generation, and every demand and seed (signed, special, saturating) differentiates
//! as the functional `fmod` rounded once into the target, bit-identically across the forced
//! kernel tiers and requested worker limits of one and four (serial without helpers).
#![allow(clippy::min_ident_chars)]
use train_station::kernel::DispatchMode;
use train_station::runtime::{CpuExecutionOptions, CpuFeatures};
use train_station::{
    BF16_DTYPE, BackwardOptions, BuiltinCpuProvider, C64_DTYPE, Dtype, ErrorKind, F16_DTYPE,
    F32_DTYPE, F64_DTYPE, Runtime, Tensor, TensorError,
};

const TARGETS: [&Dtype; 4] = [&F32_DTYPE, &F64_DTYPE, &F16_DTYPE, &BF16_DTYPE];
const HALVES: [&Dtype; 2] = [&F16_DTYPE, &BF16_DTYPE];

fn converted(values: &[f64], shape: &[usize], dtype: &Dtype) -> Tensor {
    Tensor::from_iter(values.iter().copied(), shape)
        .unwrap()
        .cast(dtype)
        .unwrap()
}

fn read(tensor: &Tensor) -> Vec<f64> {
    tensor.cast(&F64_DTYPE).unwrap().to_vec::<f64>().unwrap()
}

/// The bits of `tensor` read as `f64`, every NaN canonical.
fn bits(tensor: &Tensor) -> Vec<u64> {
    read(tensor)
        .iter()
        .map(|value| {
            if value.is_nan() {
                f64::NAN.to_bits()
            } else {
                value.to_bits()
            }
        })
        .collect()
}

fn same(actual: &[f64], wanted: &[f64]) -> bool {
    actual.len() == wanted.len()
        && actual.iter().zip(wanted).all(|(left, right)| {
            left.to_bits() == right.to_bits() || (left.is_nan() && right.is_nan())
        })
}

/// A refused dtype or a failed shape leaves the gradient state of a tracked non-leaf and its leaf
/// as it was: the later backward pass sees the original graph.
#[test]
fn a_failed_update_leaves_the_gradient_state_unchanged() -> Result<(), TensorError> {
    let leaf = Tensor::from_slice(&[1.0_f32, 2.0])?.requires_grad(true)?;
    let mut tracked = leaf.mul(&Tensor::scalar(3.0_f32)?)?;
    let complex = converted(&[1.0, 1.0], &[2], &C64_DTYPE);
    let wide = Tensor::from_slice(&[1.0_f64, 1.0, 1.0, 1.0, 1.0, 1.0])?.reshape(&[3, 2])?;

    assert_eq!(
        tracked.fmod_(&complex).expect_err("complex").kind(),
        ErrorKind::Dtype
    );
    assert_eq!(
        tracked.fmod_(&wide).expect_err("expansion").kind(),
        ErrorKind::Shape
    );

    tracked.sum()?.backward()?;

    assert_eq!(
        leaf.grad().expect("leaf gradient").to_vec::<f32>()?,
        [3.0, 3.0]
    );
    Ok(())
}

/// A widening in-place `fmod_` of a tracked F32 value sends the dividend the seed in the
/// target's dtype and the divisor `-seed * trunc(a / b)` in its own F64 dtype.
#[test]
fn a_widening_update_keeps_each_gradient_in_its_own_dtype() -> Result<(), TensorError> {
    let leaf = Tensor::from_slice(&[7.0_f32, -9.0])?.requires_grad(true)?;
    let wide = Tensor::from_slice(&[4.0_f64, 5.0])?.requires_grad(true)?;
    let mut tracked = leaf.mul(&Tensor::scalar(2.0_f32)?)?;
    tracked.fmod_(&wide)?;
    assert_eq!(tracked.dtype().identity(), F32_DTYPE.identity());
    assert_eq!(tracked.to_vec::<f32>()?, [2.0, -3.0]);
    tracked.sum()?.backward()?;

    let leaf_grad = leaf.grad().expect("leaf gradient");
    let wide_grad = wide.grad().expect("wide gradient");
    assert_eq!(leaf_grad.dtype().identity(), F32_DTYPE.identity());
    assert_eq!(wide_grad.dtype().identity(), F64_DTYPE.identity());
    // The dividend passes the seed through (times the factor 2); the divisor receives
    // `-trunc(14 / 4) = -3` and `-trunc(-18 / 5) = 3`.
    assert_eq!(leaf_grad.to_vec::<f32>()?, [2.0, 2.0]);
    assert_eq!(wide_grad.to_vec::<f64>()?, [-3.0, 3.0]);
    Ok(())
}

/// The value another operation saved is the one from before the in-place update: the handle
/// rebinds, so `y = w * c` still differentiates against the old `w`.
#[test]
fn a_saved_value_keeps_its_generation_across_an_update() -> Result<(), TensorError> {
    let leaf = Tensor::from_slice(&[2.0_f32, 5.0])?.requires_grad(true)?;
    let mut live = leaf.mul(&Tensor::scalar(1.0_f32)?)?;
    let factor = Tensor::from_slice(&[7.0_f32, 11.0])?.requires_grad(true)?;
    let product = live.mul(&factor)?;

    live.fmod_(&Tensor::from_slice(&[3.0_f64, 3.0])?)?;
    assert_eq!(live.to_vec::<f32>()?, [2.0, 2.0]);
    product.sum()?.backward()?;

    assert_eq!(
        factor.grad().expect("factor gradient").to_vec::<f32>()?,
        [2.0, 5.0]
    );
    assert_eq!(
        leaf.grad().expect("leaf gradient").to_vec::<f32>()?,
        [7.0, 11.0]
    );
    Ok(())
}

/// A leaf that is both the dividend's history and the divisor, and a divisor shared by two
/// updates, accumulate once per use.
#[test]
fn shared_and_repeated_leaves_accumulate_once_per_use() -> Result<(), TensorError> {
    let leaf = Tensor::from_slice(&[7.5_f32, -7.5])?.requires_grad(true)?;
    let divisor = Tensor::from_slice(&[2.0_f64, 2.0])?.requires_grad(true)?;
    let mut first = leaf.mul(&Tensor::scalar(1.0_f32)?)?;
    let mut second = leaf.mul(&Tensor::scalar(1.0_f32)?)?;

    first.fmod_(&divisor)?;
    second.fmod_(&divisor)?;
    first.add(&second)?.sum()?.backward()?;
    assert_eq!(leaf.grad().expect("leaf").to_vec::<f32>()?, [2.0, 2.0]);

    // Each use sends `-trunc(a / 2)`: `-3 - 3` for 7.5 and `3 + 3` for -7.5.
    assert_eq!(
        divisor.grad().expect("divisor").to_vec::<f64>()?,
        [-6.0, 6.0]
    );

    let alone = Tensor::from_slice(&[7.5_f32, 7.5])?.requires_grad(true)?;
    let mut live = alone.mul(&Tensor::scalar(1.0_f32)?)?;
    live.fmod_(&divisor)?;
    divisor.zero_grad()?;
    live.sum()?.backward()?;

    assert_eq!(
        divisor.grad().expect("divisor").to_vec::<f64>()?,
        [-3.0, -3.0]
    );
    Ok(())
}

/// The seeded gradient of the in-place update is the gradient of the out-of-place `fmod` rounded
/// once into the target, at every pair of real float dtypes, every demand (dividend, divisor,
/// both), vector, broadcast and rank-zero divisors, and signed, special and saturating seeds.
/// The saturating seeds overflow the narrower divisor or dividend gradient to an infinity.
#[test]
fn seeded_gradients_match_the_functional_composition_at_every_demand() {
    let dividends = [7.5, -7.5, 9.0, -9.0];
    let divisors = [2.0, 2.0, -4.0, 3.0];

    for target_dtype in TARGETS {
        for source_dtype in TARGETS {
            let largest = match target_dtype.name() {
                "f16" => 60_000.0,
                "f64" => 1.0e308,
                _ => 3.0e38,
            };

            let seeds: [[f64; 4]; 3] = [
                [1.0, -2.0, 3.0, 0.5],
                [f64::INFINITY, f64::NAN, -0.0, f64::NEG_INFINITY],
                [largest, -largest, largest, largest],
            ];

            for divisor_shape in [&[4_usize][..], &[1], &[]] {
                let divisor_values: Vec<f64> = if divisor_shape == [4] {
                    divisors.to_vec()
                } else {
                    vec![2.0]
                };

                for demand in 1..=3_u32 {
                    for seed in &seeds {
                        let cell = Cell {
                            target: target_dtype,
                            source: source_dtype,
                            demand,
                            divisor: (divisor_shape, &divisor_values),
                        };
                        let (candidate, composed) = gradients(&cell, (&dividends, seed));
                        let label = format!(
                            "{} by {} {divisor_shape:?} demand {demand} seed {seed:?}",
                            target_dtype.name(),
                            source_dtype.name()
                        );

                        assert_eq!(candidate.0, composed.0, "{label}: value");
                        assert_eq!(candidate.1, composed.1, "{label}: dividend gradient");
                        assert_eq!(candidate.2, composed.2, "{label}: divisor gradient");
                        assert_eq!(candidate.3, composed.3, "{label}: gradient dtypes");
                    }
                }
            }
        }
    }

    // The saturating seed really overflows: -60000 * trunc(7.5 / 2) is beyond F16.
    let cell = Cell {
        target: &F16_DTYPE,
        source: &F16_DTYPE,
        demand: 2,
        divisor: (&[4], &divisors),
    };

    let ((_, _, divisor, _), _) = gradients(&cell, (&dividends, &[60_000.0; 4]));
    assert!(f64::from_bits(divisor[0]).is_infinite());
}

/// One dtype pair, requested-gradient demand (bit 0 the dividend, bit 1 the divisor) and divisor
/// shape and values.
struct Cell<'a> {
    target: &'a Dtype,
    source: &'a Dtype,
    demand: u32,
    divisor: (&'a [usize], &'a [f64]),
}

type Observed = (Vec<u64>, Vec<u64>, Vec<u64>, [bool; 2]);

/// The in-place update and the functional composition, each differentiated with `seed`:
/// `(value, dividend gradient, divisor gradient, gradient dtypes match the inputs)`.
fn gradients(cell: &Cell, (dividends, seed): (&[f64], &[f64])) -> (Observed, Observed) {
    let Cell {
        target: target_dtype,
        source: source_dtype,
        demand,
        divisor: (divisor_shape, divisor_values),
    } = *cell;

    let run = |in_place: bool| -> Observed {
        let leaf = converted(dividends, &[4], target_dtype);
        let leaf = if demand & 1 != 0 {
            leaf.requires_grad(true).unwrap()
        } else {
            leaf
        };
        let divisor = converted(divisor_values, divisor_shape, source_dtype);
        let divisor = if demand & 2 != 0 {
            divisor.requires_grad(true).unwrap()
        } else {
            divisor
        };

        let result = if in_place {
            let one = converted(&[1.0], &[], target_dtype);
            let mut live = if demand & 1 != 0 {
                leaf.mul(&one).unwrap()
            } else {
                leaf.clone()
            };
            live.fmod_(&divisor).unwrap();
            live
        } else {
            leaf.fmod(&divisor).unwrap().cast(target_dtype).unwrap()
        };
        assert_eq!(result.dtype().identity(), target_dtype.identity());
        result
            .backward_with(
                BackwardOptions::new()
                    .with_seed(converted(seed, &[4], target_dtype))
                    .with_retain(false),
            )
            .unwrap();

        let slot = |tensor: &Tensor, dtype: &Dtype, demanded: bool| -> (Vec<u64>, bool) {
            match tensor.grad() {
                Some(gradient) => (
                    bits(&gradient),
                    gradient.dtype().identity() == dtype.identity(),
                ),
                None => {
                    assert!(!demanded);
                    (Vec::new(), true)
                }
            }
        };

        let (first, first_dtype) = slot(&leaf, target_dtype, demand & 1 != 0);
        let (second, second_dtype) = slot(&divisor, source_dtype, demand & 2 != 0);

        (bits(&result), first, second, [first_dtype, second_dtype])
    };

    (run(true), run(false))
}

/// A half target with an original (rank-zero) wider scalar divisor keeps computing in the half,
/// as before the correction; the same divisor given a dimension computes in the wider dtype.
/// Both agree with the functional `fmod` of the same operands.
#[test]
fn half_targets_keep_original_wider_scalar_divisors() {
    for dtype in HALVES {
        for wide in [&F32_DTYPE, &F64_DTYPE] {
            let values = [102.375, -102.375, 7.0, 1.0];
            for shape in [&[][..], &[1]] {
                let mut target = converted(&values, &[4], dtype);
                let divisor = converted(&[0.7], shape, wide);
                let functional = target.fmod(&divisor).unwrap().cast(dtype).unwrap();
                target.fmod_(&divisor).unwrap();

                assert_eq!(
                    bits(&target),
                    bits(&functional),
                    "{} by {} {shape:?}",
                    dtype.name(),
                    wide.name()
                );
                assert_eq!(target.dtype().identity(), dtype.identity());
            }
        }
    }
}

/// Every available forced kernel tier computes the same bits at requested worker limits of one
/// and four for a widening update, with the gradients of both operands. The observed `fmod`
/// kernel is the forced one in the promoted dtype, using a team only with compiled helpers.
#[test]
fn forced_kernel_tiers_are_observed_with_identical_bits_at_one_and_four_workers() {
    let features = CpuFeatures::detect();
    let mut tiers = vec!["scalar"];
    if features.sse2() {
        tiers.push("sse");
    }
    if features.avx2() && features.fma() {
        tiers.push("avx2");
    }
    if features.avx512f() && features.fma() {
        tiers.push("avx512");
    }

    // (target, divisor, promoted dtype is F64).
    let cells: [(&Dtype, &Dtype, bool); 5] = [
        (&F32_DTYPE, &F32_DTYPE, false),
        (&F32_DTYPE, &F64_DTYPE, true),
        (&F64_DTYPE, &F32_DTYPE, true),
        (&F16_DTYPE, &F32_DTYPE, false),
        (&BF16_DTYPE, &F64_DTYPE, true),
    ];

    let count = 1_048_593_usize;
    let left: Vec<f64> = (0..count).map(|index| (index % 31) as f64 - 15.5).collect();
    let right: Vec<f64> = (0..count)
        .map(|index| [2.0, -2.0, 4.0][index % 3])
        .collect();

    for (target_dtype, source_dtype, is_f64) in cells {
        let mut baseline: Option<Vec<u64>> = None;
        for tier in &tiers {
            let kernel = if is_f64 {
                format!("fmod_f64_cpu_{tier}")
            } else {
                format!("fmod_cpu_{tier}")
            };
            let version = "1.0.0";

            // A three-core host (a macOS ARM64 runner) grants no team of four.
            let granted = {
                let probe = Runtime::builder()
                    .cpu_execution(CpuExecutionOptions::new().with_max_workers(4))
                    .install(BuiltinCpuProvider)
                    .unwrap()
                    .build()
                    .unwrap();
                probe.cpu_executor().client_worker_limit(probe.cpu_client()) as u32
            };
            for requested_workers in [1, 4]
                .into_iter()
                .filter(|&workers| !cfg!(feature = "parallel") || workers <= granted)
            {
                let admitted_workers = if cfg!(feature = "parallel") {
                    requested_workers
                } else {
                    1
                };

                let runtime = Runtime::builder()
                    .cpu_features(train_station::runtime::CpuFeatures::ALL)
                    .cpu_execution(CpuExecutionOptions::new().with_max_workers(requested_workers))
                    .dispatch_trace_limit(64)
                    .dispatch_mode(DispatchMode::force(&kernel, version))
                    .install(BuiltinCpuProvider)
                    .unwrap()
                    .build()
                    .unwrap();

                assert_eq!(
                    runtime
                        .cpu_executor()
                        .client_worker_limit(runtime.cpu_client()),
                    admitted_workers as usize
                );

                runtime.enter(|| {
                    let dividend = converted(&left, &[count], target_dtype)
                        .requires_grad(true)
                        .unwrap();
                    let divisor = converted(&right, &[count], source_dtype)
                        .requires_grad(true)
                        .unwrap();
                    let mut live = dividend.mul(&converted(&[1.0], &[], target_dtype)).unwrap();
                    live.fmod_(&divisor).unwrap();

                    let wanted: Vec<f64> = (0..count)
                        .map(|index| rounded_vec(left[index] % right[index], target_dtype))
                        .collect();
                    assert!(same(&read(&live), &wanted), "{kernel} {requested_workers}");

                    let family = if is_f64 { "fmod_f64_cpu_" } else { "fmod_cpu_" };
                    let paths: Vec<_> = runtime
                        .selected_paths()
                        .into_iter()
                        .filter(|path| path.name.starts_with(family))
                        .collect();

                    assert_eq!(paths.len(), 1, "{paths:?}");
                    assert_eq!(paths[0].name, kernel);
                    assert_eq!(paths[0].version, version);
                    assert_eq!(paths[0].workers(), admitted_workers, "{kernel}");
                    assert_eq!(paths[0].parameters().workers(), admitted_workers);

                    let mut observed = bits(&live);
                    live.backward_with(
                        BackwardOptions::new()
                            .with_seed(converted(&vec![0.5; count], &[count], target_dtype))
                            .with_retain(false),
                    )
                    .unwrap();
                    observed.extend(bits(&dividend.grad().unwrap()));
                    observed.extend(bits(&divisor.grad().unwrap()));

                    match &baseline {
                        Some(baseline) => {
                            assert_eq!(&observed, baseline, "{kernel} {requested_workers}");
                        }
                        None => baseline = Some(observed),
                    }
                });
            }
        }
    }
}

/// `value` rounded to `dtype` on the host, without building a tensor per element.
fn rounded_vec(value: f64, dtype: &Dtype) -> f64 {
    match dtype.name() {
        "f32" => f64::from(value as f32),
        "f64" => value,
        "f16" => f64::from(train_station::F16::from_f32(value as f32).to_f32()),
        _ => f64::from(train_station::Bf16::from_f32(value as f32).to_f32()),
    }
}
