//! `std` forward and gradient on the public API: the value is the F32 square root of
//! the variance, so it inherits the `n <= correction` divisor-zero domain, and the gradient is
//! ATen's `std_backward`: `var_backward` applied to `seed / (2 * std)`, zero where `std == 0`. The
//! literal rows are native LibTorch 2.14 observations. The forward
//! tests are here; gradients are in `gradient` and `layouts`.
mod gradient;
mod layouts;

use train_station::kernel::DispatchMode;
use train_station::runtime::{CpuExecutionOptions, CpuFeatures};
use train_station::{BackwardOptions, BuiltinCpuProvider, ErrorKind, Runtime, Tensor, VarOptions};

const NAN: f32 = f32::NAN;
const INF: f32 = f32::INFINITY;

/// One runtime per forced `std` kernel and worker count, plus the automatic choice.
fn runtimes() -> Vec<Runtime> {
    let host = CpuFeatures::detect();
    let mut dispatches = vec![DispatchMode::automatic()];

    for (name, available) in [
        ("std_cpu_scalar", true),
        ("std_cpu_sse", host.sse2()),
        ("std_cpu_avx2", host.avx2() && host.fma()),
        ("std_cpu_avx512", host.avx512f()),
    ] {
        if available {
            dispatches.push(DispatchMode::force(name, "1.0.0"));
        }
    }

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

fn leaf(values: &[f32], shape: &[usize]) -> Tensor {
    float_tensor(values, shape).requires_grad(true).unwrap()
}

fn options(dims: &[isize], keepdim: bool, correction: usize) -> VarOptions {
    VarOptions::new(dims.to_vec(), keepdim, correction)
}

/// Quarter steps in `[-1.5, 1.5]`: with a power-of-two reduced extent of at most 16 the mean, the
/// squared deviations and their sums are exact in F32.
fn dyadic(count: usize) -> Vec<f32> {
    (0..count)
        .map(|index| ((index * 5 + 3) % 13) as f32 * 0.25 - 1.5)
        .collect()
}

/// Output slot of every element, output count and reduced extent, from the definition: empty
/// `dims` reduces every axis and negative axes wrap once.
fn slots(shape: &[usize], dims: &[isize]) -> (Vec<usize>, usize, usize) {
    let rank = shape.len() as isize;
    let mut reduced = vec![dims.is_empty(); shape.len()];

    for &dim in dims {
        if rank > 0 {
            reduced[(if dim < 0 { dim + rank } else { dim }) as usize] = true;
        }
    }

    let outputs: usize = shape
        .iter()
        .zip(&reduced)
        .filter_map(|(&size, &gone)| (!gone).then_some(size))
        .product();
    let extent: usize = shape
        .iter()
        .zip(&reduced)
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

/// Per-slot canonical mean (F64 sum rounded to F32) and standard deviation (F32 square root of the
/// F32 variance, whose divisor is `max(0, n - correction)`), written from the definition.
fn means_and_deviations(
    values: &[f32],
    (slot_of, outputs, extent): (&[usize], usize, usize),
    correction: usize,
) -> (Vec<f32>, Vec<f32>) {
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
    let deviations = squares
        .into_iter()
        .map(|sum| ((sum / divisor) as f32).sqrt())
        .collect();

    (means, deviations)
}

/// Bit equality, except that two NaNs agree.
fn assert_same_values(actual: &[f32], expected: &[f32]) {
    assert_eq!(actual.len(), expected.len());
    for (index, (&got, &want)) in actual.iter().zip(expected).enumerate() {
        assert!(
            (got.is_nan() && want.is_nan()) || got.to_bits() == want.to_bits(),
            "element {index}: got {got} ({:#010x}), expected {want} ({:#010x})",
            got.to_bits(),
            want.to_bits()
        );
    }
}

/// The gradient written from `std_backward`: the cotangent becomes `seed / (std * 2)` (zero where
/// `std == 0`) and `var_backward` follows, where the whole-tensor form (empty `dims` or a rank-zero
/// input) at `dof <= 0` is that cotangent times NaN on the mean and `+Inf` elsewhere.
fn expected_gradient(
    (values, shape): (&[f32], &[usize]),
    (dims, correction): (&[isize], usize),
    seed: &[f32],
) -> Vec<f32> {
    let (slot_of, outputs, extent) = slots(shape, dims);
    let (means, deviations) = means_and_deviations(values, (&slot_of, outputs, extent), correction);
    let whole_tensor = dims.is_empty() || shape.is_empty();
    let degrees_of_freedom = extent as f64 - correction as f64;

    slot_of
        .iter()
        .zip(values)
        .map(|(&slot, &value)| {
            let deviation = deviations[slot];
            let cotangent = if deviation == 0.0 {
                0.0
            } else {
                seed[slot] / (deviation * 2.0)
            };

            if whole_tensor && degrees_of_freedom <= 0.0 {
                return cotangent * if value == means[slot] { NAN } else { INF };
            }
            let factor = (2.0 / degrees_of_freedom) as f32;

            factor * cotangent * (value - means[slot])
        })
        .collect()
}

fn backward(output: &Tensor, seed: &[f32]) {
    output
        .backward_with(
            BackwardOptions::new()
                .with_seed(float_tensor(seed, output.shape()))
                .with_retain(false),
        )
        .unwrap();
}

/// Gradient of `std` over `dims` with `seed`.
fn gradient(input: (&[f32], &[usize]), axes: (&[isize], usize), seed: &[f32]) -> Vec<f32> {
    let (values, shape) = input;
    let input = leaf(values, shape);
    let output = input.std_dims(&options(axes.0, false, axes.1)).unwrap();
    backward(&output, seed);

    let grad = input.grad().unwrap();
    assert_eq!(grad.shape(), shape);
    grad.to_vec::<f32>().unwrap()
}

/// Shape classes with their axis lists: rank 0, singleton, vector, matrices, rank 3, a unit axis,
/// and rank 9 (above the inline metadata rank of 8).
fn shape_classes() -> [(&'static [usize], &'static [&'static [isize]]); 7] {
    [
        (&[], &[&[], &[0], &[-1]]),
        (&[1], &[&[], &[0]]),
        (&[8], &[&[], &[0]]),
        (&[2, 4], &[&[], &[0], &[1], &[-1], &[0, 1], &[1, 0]]),
        (
            &[2, 2, 4],
            &[&[], &[0], &[1], &[2], &[0, 2], &[2, 0], &[1, 2], &[0, 1, 2]],
        ),
        (&[4, 1, 2], &[&[1], &[0, 1], &[-2, 2], &[]]),
        (
            &[2, 1, 2, 1, 2, 1, 2, 1, 1],
            &[&[1, 4, 8], &[0, 2, 4, 6], &[]],
        ),
    ]
}

#[test]
fn the_value_is_the_f32_square_root_of_the_variance_for_every_axes_correction_and_class() {
    for runtime in runtimes() {
        runtime.enter(|| {
            for (shape, axes_list) in shape_classes() {
                let values = dyadic(shape.iter().product());
                let input = float_tensor(&values, shape);

                for dims in axes_list {
                    let (slot_of, outputs, extent) = slots(shape, dims);

                    // Corrections 2 and 5 reach `n <= correction`.
                    for correction in [0, 1, 2, 5] {
                        let (_, deviations) =
                            means_and_deviations(&values, (&slot_of, outputs, extent), correction);
                        for keepdim in [false, true] {
                            let output =
                                input.std_dims(&options(dims, keepdim, correction)).unwrap();
                            assert_same_values(&output.to_vec::<f32>().unwrap(), &deviations);
                        }
                    }
                }
            }
        });
    }
}

#[test]
fn the_correction_boundary_is_infinity_for_a_spread_row_and_nan_for_a_constant_row() {
    for runtime in runtimes() {
        runtime.enter(|| {
            let spread = float_tensor(&[1.0, 2.0, 4.0], &[3]);
            let constant = float_tensor(&[2.0, 2.0, 2.0], &[3]);

            for correction in [3, 4, 100, i64::MAX as usize, usize::MAX] {
                let value = spread.std_dims(&options(&[], false, correction)).unwrap();
                assert_eq!(value.to_vec::<f32>().unwrap()[0], INF, "{correction}");

                let value = constant.std_dims(&options(&[], false, correction)).unwrap();
                assert!(value.to_vec::<f32>().unwrap()[0].is_nan(), "{correction}");
            }

            // Below the boundary a constant row is exactly zero.
            for correction in [0, 1, 2] {
                let value = constant.std_dims(&options(&[], false, correction)).unwrap();
                assert_eq!(value.to_vec::<f32>().unwrap()[0].to_bits(), 0);
            }

            // A singleton is zero at correction 0 and NaN above.
            let single = float_tensor(&[3.0, 4.0], &[2, 1]);
            let zero = single.std_dims(&options(&[1], false, 0)).unwrap();
            assert_same_values(&zero.to_vec::<f32>().unwrap(), &[0.0, 0.0]);
            let none = single.std_dims(&options(&[1], false, 1)).unwrap();
            assert_same_values(&none.to_vec::<f32>().unwrap(), &[NAN, NAN]);
        });
    }
}

#[test]
fn refusals_report_their_kind_before_any_kernel_runs() {
    let input = float_tensor(&dyadic(6), &[2, 3]);

    for (dims, kind) in [
        (&[1isize, 1][..], ErrorKind::Shape),
        (&[0, -2], ErrorKind::Shape),
        (&[2], ErrorKind::Index),
        (&[-3], ErrorKind::Index),
    ] {
        let error = input.std_dims(&options(dims, false, 1)).err().unwrap();
        assert_eq!(error.kind(), kind, "{dims:?}");
    }

    let integers = Tensor::from_iter([1i64, 2, 3], &[3]).unwrap();
    assert_eq!(
        integers
            .std_dims(&options(&[], false, 1))
            .err()
            .unwrap()
            .kind(),
        ErrorKind::Dtype
    );
}
