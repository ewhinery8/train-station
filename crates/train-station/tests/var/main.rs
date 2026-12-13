//! `var` correction, domain, axes, IEEE and error contract on the public API; gradients are in
//! `gradient`, IEEE lane classes, invariance and layouts in `ieee_and_layouts`.
use std::collections::BTreeSet;

mod gradient;
mod ieee_and_layouts;

use train_station::kernel::DispatchMode;
use train_station::runtime::{CpuExecutionOptions, CpuFeatures};
use train_station::{BuiltinCpuProvider, ErrorKind, Runtime, Tensor, VarOptions};

/// Kernel names with the host feature each needs, scalar first.
fn forced_kernels(host: CpuFeatures) -> Vec<&'static str> {
    let mut kernels = vec!["var_cpu_scalar"];

    for (name, available) in [
        ("var_cpu_sse", host.sse2()),
        ("var_cpu_avx2", host.avx2() && host.fma()),
        ("var_cpu_avx512", host.avx512f()),
    ] {
        if available {
            kernels.push(name);
        }
    }

    kernels
}

/// One runtime per forced kernel and worker count, plus the automatic choice.
fn runtimes() -> Vec<Runtime> {
    let host = CpuFeatures::detect();
    let mut dispatches = vec![DispatchMode::automatic()];
    dispatches.extend(
        forced_kernels(host)
            .into_iter()
            .map(|name| DispatchMode::force(name, "1.0.0")),
    );

    let mut runtimes = Vec::new();
    for dispatch in dispatches {
        for workers in [1, 4] {
            runtimes.push(
                Runtime::builder()
                    .fusion(false)
                    .cpu_features(host)
                    .dispatch_mode(dispatch.clone())
                    .cpu_execution(CpuExecutionOptions::new().with_max_workers(workers))
                    .dispatch_trace_limit(64)
                    .install(BuiltinCpuProvider)
                    .unwrap()
                    .build()
                    .unwrap(),
            );
        }
    }

    runtimes
}

fn float_tensor(values: &[f32], shape: &[usize]) -> Tensor {
    Tensor::from_iter(values.iter().copied(), shape).unwrap()
}

fn options(dims: &[isize], keepdim: bool, correction: usize) -> VarOptions {
    VarOptions::new(dims.to_vec(), keepdim, correction)
}

/// Quarter steps in `[-1.5, 1.5]`. With a power-of-two reduced extent of at most 16 the mean, every
/// squared deviation and every partial sum is exact in F32, so the canonical tree order cannot
/// change the sum and the result can be compared bit for bit.
fn dyadic(count: usize) -> Vec<f32> {
    (0..count)
        .map(|index| ((index * 5 + 3) % 13) as f32 * 0.25 - 1.5)
        .collect()
}

/// Output shape and the reduced axes of `shape` under `dims`, written from the definition: empty
/// `dims` reduces every axis, negative axes wrap once and `keepdim` leaves size-one axes.
fn plan(shape: &[usize], dims: &[isize], keepdim: bool) -> (Vec<usize>, Vec<bool>) {
    let rank = shape.len() as isize;
    let mut reduced = vec![dims.is_empty(); shape.len()];

    for &dim in dims {
        if rank > 0 {
            reduced[(if dim < 0 { dim + rank } else { dim }) as usize] = true;
        }
    }

    let out = shape
        .iter()
        .zip(&reduced)
        .filter_map(|(&size, &gone)| match (gone, keepdim) {
            (false, _) => Some(size),
            (true, true) => Some(1),
            (true, false) => None,
        })
        .collect();

    (out, reduced)
}

/// The output slot of every element, and the reduced extent.
fn slots(shape: &[usize], reduced: &[bool]) -> (Vec<usize>, usize, usize) {
    let outputs: usize = shape
        .iter()
        .zip(reduced)
        .filter_map(|(&size, &gone)| (!gone).then_some(size))
        .product();
    let extent: usize = shape
        .iter()
        .zip(reduced)
        .filter_map(|(&size, &gone)| gone.then_some(size))
        .product();

    let slot_of = (0..shape.iter().product::<usize>())
        .map(|flat| {
            let mut rest = flat;
            let mut slot = 0;
            let mut stride = 1;
            for axis in (0..shape.len()).rev() {
                let coordinate = rest % shape[axis];
                rest /= shape[axis];
                if !reduced[axis] {
                    slot += coordinate * stride;
                    stride *= shape[axis];
                }
            }
            slot
        })
        .collect();

    (slot_of, outputs, extent)
}

/// The variance of every output element from the definition: the F64 mean of its reduced elements
/// rounded to F32, the F64 sum of squared F32 deviations, divided by `max(0, n - correction)` in
/// F64 and rounded once. A zero divisor is IEEE division: `+Inf` for a positive sum, NaN for zero.
/// An empty reduced domain is NaN.
fn expected_variance(
    values: &[f32],
    shape: &[usize],
    (dims, keepdim, correction): (&[isize], bool, usize),
) -> (Vec<usize>, Vec<f64>) {
    let (out_shape, reduced) = plan(shape, dims, keepdim);
    let (slot_of, outputs, extent) = slots(shape, &reduced);

    let mut sums = vec![0.0f64; outputs];
    for (&slot, &value) in slot_of.iter().zip(values) {
        sums[slot] += f64::from(value);
    }

    let means: Vec<f32> = sums
        .iter()
        .map(|sum| (sum / extent as f64) as f32)
        .collect();

    let mut squares = vec![0.0f64; outputs];
    for (&slot, &value) in slot_of.iter().zip(values) {
        let delta = f64::from(value - means[slot]);
        squares[slot] += delta * delta;
    }

    let divisor = extent.saturating_sub(correction) as f64;
    let variances = squares
        .into_iter()
        .map(|sum| {
            if extent == 0 {
                f64::NAN
            } else {
                f64::from((sum / divisor) as f32)
            }
        })
        .collect();

    (out_shape, variances)
}

/// Agreement class: NaN with NaN, infinity with the same infinity, else within `ulps` F32 units
/// of the F64 reference (zero ulps is bitwise).
fn assert_close(actual: &Tensor, expected: &(Vec<usize>, Vec<f64>), ulps: f64) {
    assert_eq!(actual.shape(), expected.0.as_slice());
    let actual = actual.to_vec::<f32>().unwrap();
    assert_eq!(actual.len(), expected.1.len());

    for (index, (&got, &want)) in actual.iter().zip(&expected.1).enumerate() {
        if want.is_nan() {
            assert!(got.is_nan(), "element {index}: got {got}, expected NaN");
        } else if want.is_infinite() {
            assert_eq!(f64::from(got), want, "element {index}");
        } else {
            let bound = ulps * f64::from(f32::EPSILON) * want.abs() + 1.0e-30;
            assert!(
                (f64::from(got) - want).abs() <= bound,
                "element {index}: got {got}, expected {want}"
            );
        }
    }
}

fn assert_exact(input: &Tensor, values: &[f32], axes: (&[isize], bool, usize)) {
    let expected = expected_variance(values, input.shape(), axes);
    let output = input.var_dims(&options(axes.0, axes.1, axes.2)).unwrap();
    assert_close(&output, &expected, 0.0);
}

#[test]
fn exact_rows_match_the_definition_bitwise_for_every_axes_correction_and_shape_class() {
    // Reduced extents are powers of two up to 16 here, so the arithmetic is exact.
    let cases: [(&[usize], &[&[isize]]); 8] = [
        (&[], &[&[], &[0], &[-1]]),
        (&[1], &[&[], &[0], &[-1]]),
        (&[8], &[&[], &[0], &[-1]]),
        (&[2, 4], &[&[], &[0], &[1], &[-1], &[-2], &[0, 1], &[1, 0]]),
        (
            &[2, 2, 4],
            &[
                &[],
                &[0],
                &[1],
                &[2],
                &[-3],
                &[0, 2],
                &[2, 0],
                &[1, 2],
                &[0, 1, 2],
            ],
        ),
        (&[4, 1, 2], &[&[1], &[0, 1], &[-2, 2], &[]]),
        (&[16, 1], &[&[0], &[]]),
        // Rank 9 exceeds the inline metadata rank of 8.
        (
            &[2, 1, 2, 1, 2, 1, 2, 1, 1],
            &[&[1, 4, 8], &[0, 2, 4, 6], &[-1], &[]],
        ),
    ];

    for runtime in runtimes() {
        runtime.enter(|| {
            for (shape, axes_list) in cases {
                let count: usize = shape.iter().product();
                let values = dyadic(count);
                let input = float_tensor(&values, shape);
                for dims in axes_list {
                    for keepdim in [false, true] {
                        // Corrections 0 and 1 are ordinary or boundary; 2 and 5 reach n <= correction.
                        for correction in [0, 1, 2, 5] {
                            assert_exact(&input, &values, (dims, keepdim, correction));
                        }
                    }
                }
            }
        });
    }
}

#[test]
fn vector_lengths_across_the_simd_tails_stay_within_the_accumulation_bound() {
    let lengths: BTreeSet<usize> = (1..=40)
        .chain([
            63, 64, 65, 127, 128, 129, 255, 256, 257, 1023, 1024, 1025, 4095, 4096, 4097, 4099,
        ])
        .collect();

    for runtime in runtimes() {
        runtime.enter(|| {
            for &length in &lengths {
                let values: Vec<f32> = (0..length)
                    .map(|index| (index as f32 * 0.37).sin() * 3.0)
                    .collect();
                let input = float_tensor(&values, &[length]);

                // Count minus one, the count and one more reach and cross the correction boundary.
                for correction in [0, 1, length.saturating_sub(1), length, length + 1] {
                    let expected = expected_variance(&values, &[length], (&[], false, correction));
                    let output = input.var_dims(&options(&[], false, correction)).unwrap();

                    // The canonical tree over n squares: a few ulps per tree level.
                    let ulps = 4.0 + 2.0 * (length as f64).log2();
                    assert_close(&output, &expected, ulps);
                }
            }
        });
    }
}

#[test]
fn the_correction_boundary_divides_by_zero_instead_of_forcing_nan() {
    let inf = f32::INFINITY;
    let reference_maximum = i64::MAX as usize;

    for runtime in runtimes() {
        runtime.enter(|| {
            let spread = float_tensor(&[1.0, 2.0, 4.0], &[3]);
            let constant = float_tensor(&[2.0, 2.0, 2.0], &[3]);

            // Count three: the sum of squared deviations is 14 / 3.
            for (correction, expected) in [(1, 7.0f64 / 3.0), (2, 14.0 / 3.0)] {
                let value = spread.var_dims(&options(&[], false, correction)).unwrap();
                let value = f64::from(value.to_vec::<f32>().unwrap()[0]);
                assert!((value - expected).abs() <= 4.0 * f64::from(f32::EPSILON) * expected);
                let zero = constant.var_dims(&options(&[], false, correction)).unwrap();
                assert_eq!(zero.to_vec::<f32>().unwrap()[0].to_bits(), 0);
            }

            // From count three up the divisor is zero: +Inf for the spread row, NaN for 0 / 0.
            for correction in [3, 4, 100, reference_maximum, usize::MAX] {
                let value = spread.var_dims(&options(&[], false, correction)).unwrap();
                assert_eq!(
                    value.to_vec::<f32>().unwrap()[0],
                    inf,
                    "correction {correction}"
                );
                let value = constant.var_dims(&options(&[], false, correction)).unwrap();
                assert!(
                    value.to_vec::<f32>().unwrap()[0].is_nan(),
                    "correction {correction}"
                );
            }

            // The same rule per output element: a row of count two with correction two or more.
            let rows = float_tensor(&[1.0, 2.0, 5.0, 5.0], &[2, 2]);
            let columns = rows
                .var_dims(&options(&[1], false, 2))
                .unwrap()
                .to_vec::<f32>()
                .unwrap();
            assert_eq!(columns[0], inf);
            assert!(columns[1].is_nan());
            let wide = rows
                .var_dims(&options(&[1], false, 7))
                .unwrap()
                .to_vec::<f32>()
                .unwrap();
            assert_eq!(wide[0], inf);
            assert!(wide[1].is_nan());
        });
    }
}

#[test]
fn a_singleton_reduces_to_zero_or_nan_by_correction() {
    for runtime in runtimes() {
        runtime.enter(|| {
            for input in [
                Tensor::scalar(3.0f32).unwrap(),
                float_tensor(&[3.0], &[1]),
                float_tensor(&[3.0, 4.0], &[2, 1]),
            ] {
                let dims: &[isize] = if input.shape().len() == 2 { &[1] } else { &[] };
                let zero = input
                    .var_dims(&options(dims, false, 0))
                    .unwrap()
                    .to_vec::<f32>()
                    .unwrap();
                assert!(zero.iter().all(|value| value.to_bits() == 0));

                for correction in [1, 2, 9] {
                    let output = input
                        .var_dims(&options(dims, false, correction))
                        .unwrap()
                        .to_vec::<f32>()
                        .unwrap();
                    assert!(
                        output.iter().all(|value| value.is_nan()),
                        "correction {correction}"
                    );
                }
            }

            // A rank-zero input accepts the axes 0 and -1 and nothing else.
            for dims in [&[0isize][..], &[-1]] {
                let scalar = Tensor::scalar(7.5f32).unwrap();
                let output = scalar.var_dims(&options(dims, true, 0)).unwrap();
                assert_eq!(output.shape(), &[] as &[usize]);
                assert_eq!(output.to_vec::<f32>().unwrap()[0].to_bits(), 0);
            }
        });
    }
}

#[test]
fn constant_and_large_offset_rows_are_exact() {
    for runtime in runtimes() {
        runtime.enter(|| {
            // A constant row has zero variance for every length, including past a lane width.
            for length in [2usize, 3, 7, 33, 4099] {
                let constant = float_tensor(&vec![0.5; length], &[length]);
                let output = constant.var_dims(&options(&[], false, 1)).unwrap();
                assert_eq!(output.to_vec::<f32>().unwrap()[0].to_bits(), 0);
            }

            // [1e6, 1e6 + 1, 1e6 + 2] has an exact mean, so the variance is 2/3 rounded once.
            let rows = float_tensor(&[1.0e6, 1_000_001.0, 1_000_002.0], &[3]);
            let population = rows
                .var_dims(&options(&[], false, 0))
                .unwrap()
                .to_vec::<f32>()
                .unwrap();
            assert_eq!(population[0].to_bits(), ((2.0f64 / 3.0) as f32).to_bits());
            let sample = rows
                .var_dims(&options(&[0], false, 1))
                .unwrap()
                .to_vec::<f32>()
                .unwrap();
            assert_eq!(sample[0].to_bits(), 1.0f32.to_bits());
        });
    }
}

#[test]
fn an_empty_reduced_domain_is_nan_and_an_empty_output_publishes_nothing() {
    for runtime in runtimes() {
        runtime.enter(|| {
            for correction in [0, 1, 3] {
                // Every output element has an empty reduced domain.
                let empty = Tensor::zeros(&[0, 3]).unwrap();
                let reduced = empty
                    .var_dims(&options(&[0], false, correction))
                    .unwrap()
                    .to_vec::<f32>()
                    .unwrap();
                assert_eq!(reduced.len(), 3);
                assert!(reduced.iter().all(|value| value.is_nan()));

                let everything = empty.var_dims(&options(&[], true, correction)).unwrap();
                assert_eq!(everything.shape(), &[1, 1]);
                assert!(everything.to_vec::<f32>().unwrap()[0].is_nan());

                // The reduced domain is not empty but there are no output elements.
                let none = Tensor::zeros(&[2, 0]).unwrap();
                let output = none.var_dims(&options(&[0], false, correction)).unwrap();
                assert_eq!(output.shape(), &[0]);
                assert_eq!(output.numel(), 0);

                let kept = Tensor::zeros(&[0, 3]).unwrap();
                assert_eq!(
                    kept.var_dims(&options(&[1], true, correction))
                        .unwrap()
                        .shape(),
                    &[0, 1]
                );
            }
        });
    }
}

#[test]
fn misuse_is_refused_by_kind_before_any_kernel_runs() {
    let kind = |input: &Tensor, dims: &[isize]| {
        input
            .var_dims(&options(dims, false, 1))
            .map(|_| ())
            .unwrap_err()
            .kind()
    };

    let matrix = Tensor::zeros(&[2, 3]).unwrap();
    // Out-of-range axes, in both directions and at the boundary.
    assert_eq!(kind(&matrix, &[2]), ErrorKind::Index);
    assert_eq!(kind(&matrix, &[-3]), ErrorKind::Index);
    assert_eq!(kind(&matrix, &[0, 5]), ErrorKind::Index);

    // A duplicate axis, including one that wraps onto the other.
    assert_eq!(kind(&matrix, &[1, 1]), ErrorKind::Shape);
    assert_eq!(kind(&matrix, &[0, -2]), ErrorKind::Shape);

    // A rank-zero input and an empty input are checked the same way.
    let scalar = Tensor::scalar(1.0f32).unwrap();
    assert_eq!(kind(&scalar, &[1]), ErrorKind::Index);
    assert_eq!(kind(&scalar, &[0, -1]), ErrorKind::Shape);
    let empty = Tensor::zeros(&[0, 3]).unwrap();
    assert_eq!(kind(&empty, &[2]), ErrorKind::Index);
    assert_eq!(kind(&empty, &[1, 1]), ErrorKind::Shape);

    // Variance accepts floating and complex inputs; integers are refused.
    let integers = Tensor::from_slice(&[1i64, 2, 3]).unwrap();
    assert_eq!(kind(&integers, &[]), ErrorKind::Dtype);

    // A refused call leaves the input usable.
    assert_eq!(
        matrix
            .var_dims(&options(&[], false, 0))
            .unwrap()
            .to_vec::<f32>()
            .unwrap(),
        vec![0.0]
    );
}

mod shape_classes;
mod typed_shapes;

#[test]
fn variance_and_std_bare_and_axis_forms_use_sample_correction() {
    let input = Tensor::from_slice(&[1.0f32, 3.0, 5.0, 7.0])
        .unwrap()
        .reshape(&[2, 2])
        .unwrap();
    let variance = input.var().unwrap();
    let deviation = input.std().unwrap();
    assert_eq!(variance.shape(), &[]);
    assert_eq!(deviation.shape(), &[]);
    assert_eq!(variance.to_vec::<f32>().unwrap(), [20.0 / 3.0]);
    assert_eq!(deviation.to_vec::<f32>().unwrap(), [(20.0f32 / 3.0).sqrt()]);

    let rows = input.var_dim(-1, true).unwrap();
    assert_eq!(rows.shape(), &[2, 1]);
    assert_eq!(rows.to_vec::<f32>().unwrap(), [2.0, 2.0]);
    assert_eq!(
        input.std_dim(-1, false).unwrap().to_vec::<f32>().unwrap(),
        [2.0f32.sqrt(); 2]
    );

    let population = VarOptions::new([1], false, 0);
    assert_eq!(
        input
            .var_dims(&population)
            .unwrap()
            .to_vec::<f32>()
            .unwrap(),
        [1.0; 2]
    );
    assert_eq!(
        input
            .std_dims(&population)
            .unwrap()
            .to_vec::<f32>()
            .unwrap(),
        [1.0; 2]
    );
}
