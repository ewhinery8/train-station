//! Exact dyadic scan fixtures shared by the two operation test owners.

use crate::dtype::{Bf16, F16};
use crate::kernel::DispatchMode;
use crate::ops::{
    cumsum::scan::{Accumulator, ScanElement},
    shared::simd::Isa,
};
use crate::runtime::CpuExecutionOptions;
use crate::{BackwardOptions, BuiltinCpuProvider, Runtime, Tensor};

pub(crate) trait TestElement: ScanElement + std::fmt::Debug {
    fn from_double(value: f64) -> Self;
    fn to_double(self) -> f64;
    fn bits(self) -> u64;
}

impl TestElement for f64 {
    fn from_double(value: f64) -> Self {
        value
    }
    fn to_double(self) -> f64 {
        self
    }
    fn bits(self) -> u64 {
        self.to_bits()
    }
}

macro_rules! half_test_element {
    ($element:ty) => {
        impl TestElement for $element {
            fn from_double(value: f64) -> Self {
                Self::from_f64(value)
            }
            fn to_double(self) -> f64 {
                f64::from(self.to_f32())
            }
            fn bits(self) -> u64 {
                u64::from(self.to_bits())
            }
        }
    };
}

half_test_element!(F16);
half_test_element!(Bf16);

pub(crate) fn apply(input: &Tensor, dim: isize, product: bool) -> Tensor {
    if product {
        input.cumprod(dim).unwrap()
    } else {
        input.cumsum(dim).unwrap()
    }
}

pub(crate) fn matches<E: TestElement>(actual: &[E], expected: &[E]) -> bool {
    actual.len() == expected.len()
        && actual.iter().zip(expected).all(|(&value, &want)| {
            if want.to_double().is_nan() {
                value.to_double().is_nan()
            } else {
                value.bits() == want.bits()
            }
        })
}

pub(crate) fn assert_values<E: TestElement>(actual: &[E], expected: &[f64]) {
    let expected: Vec<_> = expected.iter().copied().map(E::from_double).collect();
    assert!(matches(actual, &expected), "{actual:?} != {expected:?}");
}

pub(crate) fn seeded<E: TestElement>(values: &[f64], seeds: &[f64], product: bool) {
    let primal: Vec<_> = values.iter().copied().map(E::from_double).collect();
    let seeds: Vec<_> = seeds.iter().copied().map(E::from_double).collect();

    let input = Tensor::from_slice(&primal)
        .unwrap()
        .requires_grad(true)
        .unwrap();

    let output = apply(&input, 0, product);
    output
        .backward_with(BackwardOptions {
            seed: Some(Tensor::from_slice(&seeds).unwrap()),
            retain: false,
        })
        .unwrap();

    // Enumerating each prefix with the differentiated factor omitted is independent of
    // the implementation's division/reverse-sum and first/second-zero algorithm.
    let expected: Vec<_> = (0..values.len())
        .map(|input_index| {
            let total = (input_index..values.len())
                .map(|output_index| {
                    let derivative = if product {
                        (0..=output_index)
                            .filter(|&index| index != input_index)
                            .map(|index| values[index])
                            .product::<f64>()
                    } else {
                        1.0
                    };
                    seeds[output_index].to_double() * derivative
                })
                .sum::<f64>();
            // A mathematically absent contribution has the +0 of the zero-aware VJP fill.
            if total == 0.0 { 0.0 } else { total }
        })
        .collect();

    let gradient = input.grad().unwrap();
    assert_eq!(gradient.dtype().identity(), input.dtype().identity());
    assert_values(&gradient.to_vec::<E>().unwrap(), &expected);
}

pub(crate) fn configuration_invariance<E: TestElement>(product: bool) {
    let family = if product { "cumprod" } else { "cumsum" };
    let band = if E::descriptor().identity() == crate::F64_DTYPE.identity() {
        "_f64"
    } else {
        ""
    };
    let mut special_baseline = None;
    for (isa, tier) in [
        (None, "scalar"),
        (Some(Isa::Sse), "sse"),
        (Some(Isa::Avx2), "avx2"),
        (Some(Isa::Avx512), "avx512"),
    ] {
        if isa.is_some_and(|isa| !isa.host_available()) {
            continue;
        }

        let kernel = format!("{family}{band}_cpu_{tier}");

        for workers in [1, 2, 4] {
            let runtime = Runtime::builder()
                .cpu_features(crate::runtime::CpuFeatures::ALL)
                .fusion(false)
                .dispatch_mode(DispatchMode::force(&kernel, "1.0.0"))
                .cpu_execution(CpuExecutionOptions::new().with_max_workers(workers))
                .install(BuiltinCpuProvider)
                .unwrap()
                .build()
                .unwrap();

            runtime.enter(|| {
                for rows in [0, 1, 2, 3, 4, 5, 7, 8, 9, 15, 16, 17] {
                    for extent in [0, 1, 3, 17] {
                        let values = (0..rows * extent)
                            .map(|index| E::from_double([1.0, -1.0, 0.5, 2.0][index % 4]));
                        let input = Tensor::from_iter(values, &[rows, extent]).unwrap();
                        check_views::<E>(&input, product);
                    }
                }
            });

            let special = runtime.enter(|| {
                let lane = [
                    -0.0,
                    f64::from_bits(1),
                    f64::INFINITY,
                    f64::NEG_INFINITY,
                    f64::from_bits(0xfff8_4000_0000_0000),
                    0.5,
                ];
                let values = lane.repeat(17).into_iter().map(E::from_double);
                let input = Tensor::from_iter(values, &[17, lane.len()]).unwrap();
                let mut results = Vec::new();
                for (view, axis) in [(input.clone(), 1), (input.transpose(0, 1).unwrap(), 0)] {
                    results.extend(
                        apply(&view, axis, product)
                            .to_vec::<E>()
                            .unwrap()
                            .into_iter()
                            .map(E::bits),
                    );
                }

                results
            });

            if let Some(baseline) = &special_baseline {
                assert_eq!(&special, baseline, "{kernel}, workers {workers}");
            } else {
                special_baseline = Some(special);
            }

            #[cfg(feature = "parallel")]
            forced_team::<E>((&kernel, workers), product);
        }
    }
}

pub(crate) fn seeded_columns<E: TestElement>(product: bool) {
    let values = [2.0, 0.0, -1.0, 0.5, 3.0, 0.0]
        .into_iter()
        .map(E::from_double);
    let input = Tensor::from_iter(values, &[2, 3])
        .unwrap()
        .requires_grad(true)
        .unwrap();
    let values = [0.5, -0.5, -1.0, 1.0, 2.0, 0.25]
        .into_iter()
        .map(E::from_double);
    let seed = Tensor::from_iter(values, &[3, 2])
        .unwrap()
        .transpose(0, 1)
        .unwrap();

    apply(&input, -2, product)
        .backward_with(BackwardOptions {
            seed: Some(seed),
            retain: false,
        })
        .unwrap();

    let expected = if product {
        [0.25, 2.0, 2.0, -1.0, 0.0, -0.25]
    } else {
        [0.0, 0.0, 2.25, -0.5, 1.0, 0.25]
    };

    assert_values(&input.grad().unwrap().to_vec::<E>().unwrap(), &expected);
}

pub(crate) fn wide_rows<E: TestElement>(product: bool) {
    let (primal, seed_values) = typed_grid::<E>();
    for dim in [0isize, 1] {
        let input = Tensor::from_iter(primal.clone(), &[9, 5])
            .unwrap()
            .requires_grad(true)
            .unwrap();
        let forward = apply(&input, dim, product);
        let published = forward.to_vec::<E>().unwrap();
        let seed = Tensor::from_iter(seed_values.clone(), &[9, 5]).unwrap();

        forward
            .backward_with(BackwardOptions {
                seed: Some(seed),
                retain: false,
            })
            .unwrap();
        let gradient = input.grad().unwrap();
        assert_eq!(gradient.dtype().identity(), input.dtype().identity());
        let found = gradient.to_vec::<E>().unwrap();

        let expect = if product {
            along_lines((&primal, &published, &seed_values), dim, reverse_prod::<E>)
        } else {
            along_lines((&primal, &published, &seed_values), dim, |_, _, seeds| {
                reverse_sum::<E>(seeds)
            })
        };

        assert_eq!(found.len(), expect.len());
        for (index, (got, want)) in found.iter().zip(&expect).enumerate() {
            assert_eq!(got.bits(), want.bits(), "dim {dim} index {index}");
        }
    }
}

pub(crate) fn wide_f32(product: bool) {
    let (primal, seed_values) = float_grid();
    for dim in [0isize, 1] {
        let input = Tensor::from_iter(primal.clone(), &[9, 5])
            .unwrap()
            .requires_grad(true)
            .unwrap();
        let forward = apply(&input, dim, product);
        let published = forward.to_vec::<f32>().unwrap();
        let seed = Tensor::from_iter(seed_values.clone(), &[9, 5]).unwrap();

        forward
            .backward_with(BackwardOptions {
                seed: Some(seed),
                retain: false,
            })
            .unwrap();
        let gradient = input.grad().unwrap();
        assert_eq!(gradient.dtype().identity(), input.dtype().identity());
        let found = gradient.to_vec::<f32>().unwrap();

        let expect = if product {
            along_lines((&primal, &published, &seed_values), dim, reverse_prod_f32)
        } else {
            along_lines((&primal, &published, &seed_values), dim, |_, _, seeds| {
                reverse_sum_f32(seeds)
            })
        };

        assert_eq!(found.len(), expect.len());
        for (index, (got, want)) in found.iter().zip(&expect).enumerate() {
            assert_eq!(got.to_bits(), want.to_bits(), "dim {dim} index {index}");
        }
    }
}

fn typed_grid<E: TestElement>() -> (Vec<E>, Vec<E>) {
    let (values, seeds) = float_grid();
    (
        values
            .into_iter()
            .map(|value| E::from_double(f64::from(value)))
            .collect(),
        seeds
            .into_iter()
            .map(|value| E::from_double(f64::from(value)))
            .collect(),
    )
}

fn float_grid() -> (Vec<f32>, Vec<f32>) {
    let pattern = [2.0, -1.0, 0.5, 2.0, 0.25];
    let seed_pattern = [0.5, -1.0, 2.0, -0.5, 0.25];
    let mut values = Vec::with_capacity(9 * 5);
    let mut seeds = Vec::with_capacity(9 * 5);
    for _row in 0..9 {
        for col in 0..5 {
            values.push(pattern[col]);
            seeds.push(seed_pattern[col]);
        }
    }
    (values, seeds)
}

fn along_lines<T: Copy>(
    grid: (&[T], &[T], &[T]),
    dim: isize,
    line: impl Fn(&[T], &[T], &[T]) -> Vec<T>,
) -> Vec<T> {
    let (inputs, outputs, seeds) = grid;
    let cols = 5;
    let rows = inputs.len() / cols;
    let mut out = vec![inputs[0]; inputs.len()];

    if dim == 1 {
        for row in 0..rows {
            let start = row * cols;
            let got = line(
                &inputs[start..start + cols],
                &outputs[start..start + cols],
                &seeds[start..start + cols],
            );
            out[start..start + cols].copy_from_slice(&got);
        }
        return out;
    }

    for col in 0..cols {
        let input: Vec<T> = (0..rows).map(|row| inputs[row * cols + col]).collect();
        let output: Vec<T> = (0..rows).map(|row| outputs[row * cols + col]).collect();
        let seed: Vec<T> = (0..rows).map(|row| seeds[row * cols + col]).collect();
        for (row, value) in line(&input, &output, &seed).into_iter().enumerate() {
            out[row * cols + col] = value;
        }
    }

    out
}

fn reverse_sum<E: TestElement>(seeds: &[E]) -> Vec<E> {
    let mut carry = E::Acc::ZERO;
    let mut out = vec![E::ZERO; seeds.len()];
    for index in (0..seeds.len()).rev() {
        carry = carry + seeds[index].widen();
        out[index] = E::narrow(carry);
    }
    out
}

fn reverse_prod<E: TestElement>(inputs: &[E], outputs: &[E], seeds: &[E]) -> Vec<E> {
    let mut carry = E::Acc::ZERO;
    let mut out = vec![E::ZERO; inputs.len()];
    for index in (0..inputs.len()).rev() {
        carry = carry + seeds[index].widen() * outputs[index].widen();
        out[index] = E::narrow(carry / inputs[index].widen());
    }
    out
}

fn reverse_sum_f32(seeds: &[f32]) -> Vec<f32> {
    let mut carry = 0.0f64;
    let mut out = vec![0.0; seeds.len()];
    for index in (0..seeds.len()).rev() {
        carry += f64::from(seeds[index]);
        out[index] = carry as f32;
    }
    out
}

fn reverse_prod_f32(inputs: &[f32], outputs: &[f32], seeds: &[f32]) -> Vec<f32> {
    let mut carry = 0.0f64;
    let mut out = vec![0.0; inputs.len()];
    for index in (0..inputs.len()).rev() {
        carry += f64::from(seeds[index] * outputs[index]);
        out[index] = (carry as f32) / inputs[index];
    }
    out
}

#[cfg(feature = "parallel")]
fn forced_team<E: TestElement>((kernel, workers): (&str, u32), product: bool) {
    let schedule = match workers {
        1 => "serial-scalar-cleanup",
        2 => "team2-scalar-cleanup",
        4 => "team4-scalar-cleanup",
        _ => unreachable!(),
    };

    let runtime = Runtime::builder()
        .cpu_features(crate::runtime::CpuFeatures::ALL)
        .fusion(false)
        .dispatch_trace_limit(1)
        .dispatch_mode(DispatchMode::force_schedule(
            (kernel, "1.0.0"),
            (schedule, workers),
        ))
        .cpu_execution(CpuExecutionOptions::new().with_max_workers(workers))
        .install(BuiltinCpuProvider)
        .unwrap()
        .build()
        .unwrap();

    if runtime
        .cpu_executor()
        .client_worker_limit(runtime.cpu_client())
        < workers as usize
    {
        return;
    }

    runtime.enter(|| {
        // Read+write traffic exceeds the existing four-worker admission threshold for half.
        let input = Tensor::from_iter(std::iter::repeat_n(E::ONE, 1025 * 65), &[1025, 65]).unwrap();
        let output = if product {
            input.cumprod(1)
        } else {
            input.cumsum(1)
        };
        let actual = output
            .and_then(|output| output.to_vec::<E>())
            .unwrap_or_else(|error| panic!("{kernel} {schedule}: {error}"));
        let expected: Vec<_> = (0..actual.len())
            .map(|index| {
                E::from_double(if product {
                    1.0
                } else {
                    (index % 65 + 1) as f64
                })
            })
            .collect();

        assert!(matches(&actual, &expected));
        assert!(
            runtime
                .selected_paths()
                .iter()
                .any(|path| path.name == kernel && path.workers() == workers)
        );
    });
}

fn check_views<E: TestElement>(input: &Tensor, product: bool) {
    use crate::{IndexSpec, SliceRange};

    let mut views = vec![input.clone(), input.transpose(0, 1).unwrap()];

    if input.shape()[0] > 1 {
        views.push(
            input
                .slice(0, SliceRange::new(1, input.shape()[0]))
                .unwrap(),
        );
    }

    if input.numel() != 0 {
        let reverse = IndexSpec::Slice {
            start: None,
            end: None,
            step: -1,
        };
        views.push(input.index(&[reverse, reverse]).unwrap());
        views.push(
            input
                .slice(0, SliceRange::new(0, 1))
                .unwrap()
                .expand(input.shape())
                .unwrap(),
        );
    }

    for view in views {
        let values = view.to_vec::<E>().unwrap();
        for axis in 0..2 {
            let mut expected = vec![E::ZERO; values.len()];
            let shape = view.shape();
            for row in 0..shape[1 - axis] {
                let mut carry = if product { 1.0 } else { 0.0 };
                for index in 0..shape[axis] {
                    let offset = if axis == 0 {
                        index * shape[1] + row
                    } else {
                        row * shape[1] + index
                    };
                    carry = if product {
                        carry * values[offset].to_double()
                    } else {
                        carry + values[offset].to_double()
                    };
                    expected[offset] = E::from_double(carry);
                }
            }

            let actual = apply(&view, axis as isize, product).to_vec::<E>().unwrap();
            assert!(
                matches(&actual, &expected),
                "axis {axis}, shape {shape:?}: {actual:?} != {expected:?}"
            );
        }
    }
}
