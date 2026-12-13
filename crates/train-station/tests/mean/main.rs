//! `mean` axes, empty-domain, IEEE and error contract on the public API; gradients are in `gradient`,
//! invariance and layouts in `invariance`.
use std::collections::BTreeSet;

mod gradient;
mod invariance;

use train_station::kernel::DispatchMode;
use train_station::runtime::{CpuExecutionOptions, CpuFeatures};
use train_station::{BuiltinCpuProvider, ErrorKind, ReduceOptions, Runtime, Tensor};

/// Kernel names with the host feature each needs, scalar first.
fn forced_kernels(host: CpuFeatures) -> Vec<&'static str> {
    let mut kernels = vec!["mean_cpu_scalar"];
    for (name, available) in [
        ("mean_cpu_sse", host.sse2()),
        ("mean_cpu_avx2", host.avx2()),
        ("mean_cpu_avx512", host.avx512f()),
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

fn options(dims: &[isize], keepdim: bool) -> ReduceOptions {
    ReduceOptions::new(dims.to_vec(), keepdim)
}

/// Quarter steps in `[-1.5, 1.5]`: every partial sum of up to 4099 of them is exact in F32, so
/// the canonical tree order cannot change the sum.
fn dyadic(count: usize) -> Vec<f32> {
    (0..count)
        .map(|index| ((index * 5 + 3) % 13) as f32 * 0.25 - 1.5)
        .collect()
}

/// Output shape and the reduced coordinates of `shape` under `dims`, written from the definition:
/// empty `dims` reduces every axis, negative axes wrap once and `keepdim` leaves size-one axes.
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

/// The mean of every output element: the F64 sum of its reduced elements over their count, rounded
/// once. An empty reduced domain is NaN.
fn expected_mean(
    values: &[f32],
    shape: &[usize],
    (dims, keepdim): (&[isize], bool),
) -> (Vec<usize>, Vec<f32>) {
    let (out_shape, reduced) = plan(shape, dims, keepdim);
    let kept_shape: Vec<usize> = shape
        .iter()
        .zip(&reduced)
        .filter_map(|(&size, &gone)| (!gone).then_some(size))
        .collect();
    let outputs: usize = kept_shape.iter().product();
    let extent: usize = shape
        .iter()
        .zip(&reduced)
        .filter_map(|(&size, &gone)| gone.then_some(size))
        .product();

    let mut sums = vec![0.0f64; outputs];
    for (flat, &value) in values.iter().enumerate() {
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

        sums[slot] += f64::from(value);
    }

    let means = sums
        .into_iter()
        .map(|sum| {
            if extent == 0 {
                f32::NAN
            } else {
                (sum / extent as f64) as f32
            }
        })
        .collect();

    (out_shape, means)
}

/// Bit equality, except that two NaNs agree.
fn assert_same_values(actual: &Tensor, expected: &(Vec<usize>, Vec<f32>)) {
    assert_eq!(actual.shape(), expected.0.as_slice());
    let actual = actual.to_vec::<f32>().unwrap();
    assert_eq!(actual.len(), expected.1.len());

    for (index, (&got, &want)) in actual.iter().zip(&expected.1).enumerate() {
        assert!(
            (got.is_nan() && want.is_nan()) || got.to_bits() == want.to_bits(),
            "element {index}: got {:#010x}, expected {:#010x}",
            got.to_bits(),
            want.to_bits()
        );
    }
}

fn assert_mean(input: &Tensor, values: &[f32], axes: (&[isize], bool)) {
    let expected = expected_mean(values, input.shape(), axes);
    let output = input.mean_dims(&options(axes.0, axes.1)).unwrap();
    assert_same_values(&output, &expected);
}

#[test]
fn axes_and_keepdim_match_the_definition_for_every_shape_class() {
    let cases: [(&[usize], &[&[isize]]); 11] = [
        (&[], &[&[], &[0], &[-1]]),
        (&[1], &[&[], &[0], &[-1]]),
        (&[7], &[&[], &[0], &[-1]]),
        (
            &[2, 3],
            &[&[], &[0], &[1], &[-1], &[-2], &[0, 1], &[1, 0], &[-1, -2]],
        ),
        (
            &[2, 3, 4],
            &[
                &[],
                &[0],
                &[1],
                &[2],
                &[-3],
                &[-1],
                &[0, 2],
                &[2, 0],
                &[-3, -1],
                &[0, -1],
                &[1, 2],
                &[0, 1, 2],
                &[2, 0, 1],
            ],
        ),
        (&[4, 1, 3], &[&[1], &[0, 1], &[-2, 2], &[]]),
        (&[1, 1, 1], &[&[], &[1], &[0, 2]]),
        (&[3, 17], &[&[0], &[1], &[]]),
        (&[37, 33], &[&[0], &[1], &[]]),
        (&[2, 2, 5, 3, 2], &[&[0, 4], &[1, 3], &[2], &[-1], &[]]),
        // Rank 9 exceeds the inline metadata rank of 8.
        (
            &[2, 1, 2, 1, 2, 1, 2, 1, 3],
            &[&[1, 4, 8], &[0, 2, 4, 6], &[-1], &[]],
        ),
    ];

    for runtime in runtimes() {
        runtime.enter(|| {
            for (shape, axes) in &cases {
                let count: usize = shape.iter().product();
                let values = dyadic(count);
                let input = float_tensor(&values, shape);
                for dims in *axes {
                    for keepdim in [false, true] {
                        assert_mean(&input, &values, (dims, keepdim));
                    }
                }
            }
        });
    }
}

#[test]
fn vector_lengths_across_the_simd_tails_reduce_to_the_exact_mean() {
    let lengths = [
        1usize, 2, 3, 4, 5, 7, 8, 9, 15, 16, 17, 31, 32, 33, 63, 64, 65, 255, 256, 257, 1023, 4099,
    ];
    let mut reached = BTreeSet::new();
    for runtime in runtimes() {
        runtime.clear_selected_paths();
        runtime.enter(|| {
            for &length in &lengths {
                let values = dyadic(length);
                assert_mean(&float_tensor(&values, &[length]), &values, (&[], false));

                // The same elements as rows of a matrix, reduced along either axis.
                if length % 2 == 0 {
                    let input = float_tensor(&values, &[2, length / 2]);
                    assert_mean(&input, &values, (&[1], false));
                    assert_mean(&input, &values, (&[0], true));
                }
            }
        });

        reached.extend(runtime.selected_paths().iter().map(|path| path.name));
    }

    // Every host-available kernel actually ran, not only the automatic choice.
    for name in forced_kernels(CpuFeatures::detect()) {
        assert!(reached.contains(name), "{name} was not selected");
    }
}

#[test]
fn an_empty_reduced_domain_is_nan_and_an_empty_output_publishes_nothing() {
    // (shape, (dims, keepdim), expected output shape); every output element is NaN.
    type EmptyCase = (&'static [usize], (&'static [isize], bool), &'static [usize]);
    let cases: [EmptyCase; 11] = [
        // A true scalar output over an empty domain: one NaN.
        (&[0], (&[], false), &[]),
        (&[0], (&[0], false), &[]),
        (&[0, 3], (&[], false), &[]),
        (&[0, 3], (&[], true), &[1, 1]),
        (&[0, 0], (&[], false), &[]),
        // An empty domain per output element.
        (&[0, 3], (&[0], false), &[3]),
        (&[0, 3], (&[-2], true), &[1, 3]),
        (&[2, 0], (&[1], false), &[2]),
        (&[2, 0, 4], (&[1], false), &[2, 4]),
        (&[2, 0, 4], (&[0, 1], true), &[1, 1, 4]),
        (&[3, 0], (&[-1], true), &[3, 1]),
    ];

    for runtime in runtimes() {
        runtime.enter(|| {
            for (shape, (dims, keepdim), out_shape) in cases {
                let input = Tensor::zeros(shape).unwrap();
                let output = input.mean_dims(&options(dims, keepdim)).unwrap();
                assert_eq!(output.shape(), out_shape, "{shape:?} {dims:?}");
                let values = output.to_vec::<f32>().unwrap();
                assert_eq!(values.len(), out_shape.iter().product::<usize>());
                assert!(
                    values.iter().all(|value| value.is_nan()),
                    "{shape:?} {dims:?}"
                );
            }

            // An empty output (the reduced domain is not empty) has no elements and no values.
            for (shape, dims, out_shape) in [
                (&[2usize, 0][..], &[0isize][..], &[0usize][..]),
                (&[0, 3], &[1], &[0]),
                (&[0, 3, 2], &[1, 2], &[0]),
            ] {
                let input = Tensor::zeros(shape).unwrap();
                let output = input.mean_dims(&options(dims, false)).unwrap();
                assert_eq!(output.shape(), out_shape);
                assert!(output.to_vec::<f32>().unwrap().is_empty());
            }

            // A rank-zero input has one element: its mean is itself, with or without an axis.
            let scalar = Tensor::scalar(-2.5f32).unwrap();
            for dims in [&[][..], &[0], &[-1]] {
                for keepdim in [false, true] {
                    let output = scalar.mean_dims(&options(dims, keepdim)).unwrap();
                    assert_eq!(output.shape(), &[] as &[usize]);
                    assert_eq!(output.to_vec::<f32>().unwrap(), vec![-2.5]);
                }
            }
        });
    }
}

#[test]
fn misuse_is_refused_by_kind_before_any_kernel_runs() {
    let kind = |input: &Tensor, dims: &[isize]| {
        input
            .mean_dims(&options(dims, false))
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
    assert_eq!(kind(&matrix, &[0, 1, 0]), ErrorKind::Shape);

    // The same checks apply to a rank-zero input and to empty inputs.
    let scalar = Tensor::scalar(1.0f32).unwrap();
    assert_eq!(kind(&scalar, &[1]), ErrorKind::Index);
    assert_eq!(kind(&scalar, &[-2]), ErrorKind::Index);
    assert_eq!(kind(&scalar, &[0, -1]), ErrorKind::Shape);
    let empty = Tensor::zeros(&[0, 3]).unwrap();
    assert_eq!(kind(&empty, &[2]), ErrorKind::Index);
    assert_eq!(kind(&empty, &[1, 1]), ErrorKind::Shape);
    let heap_rank = Tensor::zeros(&[1, 1, 1, 1, 1, 1, 1, 1, 2]).unwrap();
    assert_eq!(kind(&heap_rank, &[9]), ErrorKind::Index);
    assert_eq!(kind(&heap_rank, &[8, -1]), ErrorKind::Shape);

    // A refused call leaves the input usable.
    assert_eq!(
        matrix
            .mean_dims(&options(&[], false))
            .unwrap()
            .to_vec::<f32>()
            .unwrap(),
        vec![0.0]
    );
}

#[test]
fn ieee_values_reach_the_mean_at_every_lane_position() {
    let inf = f32::INFINITY;
    for runtime in runtimes() {
        runtime.enter(|| {
            for length in [1usize, 3, 4, 8, 9, 16, 17, 33, 100] {
                for position in 0..length {
                    let mut values = dyadic(length);
                    // One special value at every position moves through every lane and tail.
                    for (special, expected) in [(f32::NAN, f32::NAN), (inf, inf), (-inf, -inf)] {
                        values[position] = special;
                        let output = float_tensor(&values, &[length])
                            .mean()
                            .unwrap()
                            .to_vec::<f32>()
                            .unwrap()[0];
                        assert!(
                            (output.is_nan() && expected.is_nan()) || output == expected,
                            "length {length} position {position} special {special}: {output}"
                        );
                    }
                }
            }

            // Opposite infinities, and infinity beside NaN, give NaN wherever they sit.
            for (first, second) in [(0usize, 1usize), (0, 16), (3, 31), (7, 8)] {
                let mut values = dyadic(33);
                values[first] = inf;
                values[second] = -inf;
                let output = float_tensor(&values, &[33]).mean().unwrap();
                assert!(output.to_vec::<f32>().unwrap()[0].is_nan());
            }

            // Two infinities of one sign stay infinite; the count does not enter the infinity.
            let output = float_tensor(&[inf, 1.0, inf, 2.0], &[4]).mean().unwrap();
            assert_eq!(output.to_vec::<f32>().unwrap(), vec![inf]);

            // A NaN in one row leaves the other rows finite.
            let rows = float_tensor(&[1.0, f32::NAN, 3.0, 5.0, 7.0, 9.0], &[2, 3])
                .mean_dims(&options(&[1], false))
                .unwrap()
                .to_vec::<f32>()
                .unwrap();
            assert!(rows[0].is_nan());
            assert_eq!(rows[1], 7.0);

            // The F32 sum overflows before the division: the mean of two huge values is infinite.
            let huge = f32::MAX;
            let output = float_tensor(&[huge, huge], &[2]).mean().unwrap();
            assert_eq!(output.to_vec::<f32>().unwrap(), vec![inf]);

            // The sum of an opposite pair of large values cancels exactly.
            let output = float_tensor(&[huge, -huge], &[2]).mean().unwrap();
            assert_eq!(output.to_vec::<f32>().unwrap(), vec![0.0]);

            // Signed zeros and a subnormal: every sum of zeros is a zero.
            for values in [[0.0f32, 0.0, 0.0], [-0.0, -0.0, -0.0], [-0.0, 0.0, -0.0]] {
                let output = float_tensor(&values, &[3]).mean().unwrap();
                assert_eq!(output.to_vec::<f32>().unwrap()[0], 0.0);
            }

            let tiny = f32::from_bits(1);
            let output = float_tensor(&[tiny, tiny], &[2]).mean().unwrap();
            assert_eq!(output.to_vec::<f32>().unwrap()[0].to_bits(), 1);
        });
    }
}

#[test]
fn a_large_offset_mean_stays_within_the_accumulation_bound() {
    // 4099 values near 1e7: the canonical tree sums them in F32, so the result carries the
    // rounding of a tree sum (at most ceil(log2(n)) + 1 roundings of relative 2^-24) and not that of
    // a left-to-right sum.
    let values: Vec<f32> = (0..4099).map(|index| 1.0e7 + (index % 7) as f32).collect();
    let exact: f64 = values.iter().map(|&value| f64::from(value)).sum::<f64>() / 4099.0;
    let bound = exact * 14.0 * 2.0f64.powi(-24);
    for runtime in runtimes() {
        runtime.enter(|| {
            let output = float_tensor(&values, &[4099])
                .mean()
                .unwrap()
                .to_vec::<f32>()
                .unwrap()[0];

            assert!(
                (f64::from(output) - exact).abs() <= bound,
                "{output} against {exact} within {bound}"
            );
        });
    }
}

mod shape_classes;
mod typed_shapes;

#[test]
fn mean_bare_and_axis_forms_preserve_shapes_values_and_dtype_options() {
    let input = Tensor::from_slice(&[1.0f32, 2.0, 3.0, 4.0, 5.0, 6.0])
        .unwrap()
        .reshape(&[2, 3])
        .unwrap();
    let full = input.mean().unwrap();
    assert_eq!(full.shape(), &[]);
    assert_eq!(full.to_vec::<f32>().unwrap(), [3.5]);

    let columns = input.mean_dim(-2, true).unwrap();
    assert_eq!(columns.shape(), &[1, 3]);
    assert_eq!(columns.to_vec::<f32>().unwrap(), [2.5, 3.5, 4.5]);

    let widened = input
        .mean_dims(&ReduceOptions::new([1], false).with_dtype(&train_station::F64_DTYPE))
        .unwrap();
    assert_eq!(widened.to_vec::<f64>().unwrap(), [2.0, 5.0]);

    assert!(
        Tensor::from_slice::<f32>(&[])
            .unwrap()
            .mean()
            .unwrap()
            .to_vec::<f32>()
            .unwrap()[0]
            .is_nan()
    );
}
