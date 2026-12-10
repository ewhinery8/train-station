//! Analytic oracles and configuration invariance for real floating norms.

pub(super) mod configuration;
pub(super) mod dtype;

use crate::dtype::{Bf16, C64, C128, Complex, Element, F16};
use crate::gradtrack::{BackwardOptions, Differentiation, RequestedInputs, RequestedVjp};
use crate::ops::shared::simd::CpuFeatures;
use crate::runtime::{BuiltinCpuProvider, Runtime};
use crate::tensor::Tensor;

use super::{Norm, NormOptions};

pub(super) trait TestElement:
    Element + super::element::NormStorage + std::fmt::Debug
{
    const TOLERANCE: f64;
    fn encode(value: f64) -> Self;
    fn decode(self) -> f64;
    fn bits(self) -> u64;
}

impl TestElement for f64 {
    const TOLERANCE: f64 = 2.0e-14;

    fn encode(value: f64) -> Self {
        value
    }

    fn decode(self) -> f64 {
        self
    }

    fn bits(self) -> u64 {
        self.to_bits()
    }
}

macro_rules! half_element {
    ($half:ty, $tolerance:expr) => {
        impl TestElement for $half {
            const TOLERANCE: f64 = $tolerance;

            fn encode(value: f64) -> Self {
                Self::from_f64(value)
            }

            fn decode(self) -> f64 {
                f64::from(self.to_f32())
            }

            fn bits(self) -> u64 {
                u64::from(self.to_bits())
            }
        }
    };
}

half_element!(F16, 0.002);
half_element!(Bf16, 0.016);

pub(super) fn input<S: TestElement>(values: &[f64], shape: &[usize]) -> Tensor {
    Tensor::from_iter(values.iter().copied().map(S::encode), shape).unwrap()
}

fn close(actual: f64, expected: f64, tolerance: f64) -> bool {
    if actual.is_nan() || expected.is_nan() {
        return actual.is_nan() && expected.is_nan();
    }
    if actual.is_infinite() || expected.is_infinite() || expected == 0.0 {
        return actual == expected;
    }
    (actual - expected).abs() <= tolerance * expected.abs()
}

fn check_values<S: TestElement>(actual: &Tensor, expected: &[f64]) {
    assert_eq!(actual.dtype().identity(), S::descriptor().identity());
    let values = actual.to_vec::<S>().unwrap();
    assert_eq!(values.len(), expected.len());

    for (actual, &expected) in values.into_iter().zip(expected) {
        assert!(
            close(actual.decode(), expected, S::TOLERANCE),
            "{actual:?} != {expected}"
        );
    }
}

fn check_orders<S: TestElement>() {
    // Every finite-order norm of two unit magnitudes is 2^(1/p),
    // with closed-form derivative +/- seed * norm/2. Infinity divides ties equally.
    let tensor = input::<S>(&[1.0, -1.0, -1.0, 1.0], &[2, 2])
        .requires_grad(true)
        .unwrap();
    let seed = input::<S>(&[0.5, -1.5], &[2]);

    for order in [
        0.0,
        0.5,
        1.0,
        1.5,
        2.0,
        3.0,
        -1.0,
        f32::INFINITY,
        f32::NEG_INFINITY,
    ] {
        tensor.zero_grad().unwrap();
        let output = tensor
            .norm_dims(&NormOptions::new(order, Some(Box::new([1])), false))
            .unwrap();

        let norm = if order == 0.0 {
            2.0
        } else if order.is_infinite() {
            1.0
        } else {
            2.0f64.powf(1.0 / f64::from(order))
        };

        check_values::<S>(&output, &[norm, norm]);

        output
            .backward_with(BackwardOptions {
                seed: Some(seed.clone()),
                ..BackwardOptions::default()
            })
            .unwrap();

        let slope = if order == 0.0 {
            0.0
        } else if order.is_infinite() {
            0.5
        } else {
            norm / 2.0
        };

        check_values::<S>(
            &tensor.grad().unwrap(),
            &[0.5 * slope, -0.5 * slope, 1.5 * slope, -1.5 * slope],
        );
    }
}

#[test]
fn all_orders_and_nonuniform_seeded_vjps_match_closed_forms() {
    check_orders::<f64>();
    check_orders::<F16>();
    check_orders::<Bf16>();
}

fn check_edges<S: TestElement>() {
    let two = NormOptions::new(2.0, Some(Box::new([-1])), false);
    let tensor = input::<S>(
        &[0.0, -0.0, 300.0, 400.0, 1.0, f64::INFINITY, 1.0, f64::NAN],
        &[4, 2],
    )
    .requires_grad(true)
    .unwrap();
    let output = tensor.norm_dims(&two).unwrap();
    check_values::<S>(&output, &[0.0, 500.0, f64::INFINITY, f64::NAN]);

    output
        .backward_with(BackwardOptions {
            seed: Some(input::<S>(&[0.5, 2.0, -1.0, 1.0], &[4])),
            ..BackwardOptions::default()
        })
        .unwrap();

    check_values::<S>(
        &tensor.grad().unwrap(),
        &[0.0, 0.0, 1.2, 1.6, -0.0, f64::NAN, f64::NAN, f64::NAN],
    );

    let empty = input::<S>(&[], &[2, 0]).requires_grad(true).unwrap();
    let output = empty.norm_dims(&two).unwrap();
    check_values::<S>(&output, &[0.0, 0.0]);
    output
        .backward_with(BackwardOptions {
            seed: Some(input::<S>(&[1.0, -2.0], &[2])),
            ..BackwardOptions::default()
        })
        .unwrap();
    assert!(empty.grad().unwrap().to_vec::<S>().unwrap().is_empty());

    for order in [-1.0, f32::INFINITY, f32::NEG_INFINITY] {
        assert!(
            empty
                .norm_dims(&NormOptions::new(order, None, false))
                .is_err()
        );
    }

    assert!(
        tensor
            .norm_dims(&NormOptions::new(f32::NAN, None, false))
            .is_err()
    );
}

#[test]
fn zeros_empty_domains_nonfinite_values_and_half_square_overflow() {
    check_edges::<f64>();
    check_edges::<F16>();
    check_edges::<Bf16>();
}

#[test]
fn f64_never_narrows_and_singletons_avoid_spurious_overflow() {
    let options = NormOptions::new(2.0, None, false);

    let result = input::<f64>(&[3.0e100, 4.0e100], &[2])
        .norm_dims(&options)
        .unwrap();
    check_values::<f64>(&result, &[5.0e100]);

    let result = input::<f64>(&[3.0e-100, 4.0e-100], &[2])
        .norm_dims(&options)
        .unwrap();
    check_values::<f64>(&result, &[5.0e-100]);

    for value in [f64::MAX, f64::from_bits(1), -0.0] {
        for order in [-2.0, 0.5, 2.0, 3.0] {
            let result = input::<f64>(&[value], &[])
                .norm_dims(&NormOptions::new(order, None, false))
                .unwrap();

            assert_eq!(
                result.to_vec::<f64>().unwrap()[0].to_bits(),
                value.abs().to_bits()
            );
        }
    }
}

#[test]
fn half_singletons_preserve_subnormals() {
    let options = NormOptions::new(2.0, None, false);
    let tiny = F16::from_bits(1);
    let output = Tensor::from_slice(&[tiny])
        .unwrap()
        .norm_dims(&options)
        .unwrap();
    assert_eq!(output.to_vec::<F16>().unwrap()[0].to_bits(), 1);

    let tiny = Bf16::from_bits(1);
    let output = Tensor::from_slice(&[tiny])
        .unwrap()
        .norm_dims(&options)
        .unwrap();
    assert_eq!(output.to_vec::<Bf16>().unwrap()[0].to_bits(), 1);
}

fn check_seed_boundary<S: TestElement>() {
    let tensor = input::<S>(&[3.0, 4.0, 5.0, 12.0], &[2, 2])
        .requires_grad(true)
        .unwrap();

    let output = tensor
        .norm_dims(&NormOptions::new(2.0, Some(Box::new([1])), false))
        .unwrap();

    for seed in [
        Tensor::from_slice(&[0.5f32, -1.0]).unwrap(),
        input::<S>(&[0.5], &[1]),
    ] {
        assert!(
            output
                .backward_with(BackwardOptions {
                    seed: Some(seed),
                    ..BackwardOptions::default()
                })
                .is_err()
        );
        assert!(tensor.grad().is_none());
    }
}

#[test]
fn seed_dtype_and_shape_are_rejected_before_the_typed_vjp() {
    check_seed_boundary::<f64>();
    check_seed_boundary::<F16>();
    check_seed_boundary::<Bf16>();
}

fn check_axes<S: TestElement>() {
    let tensor = input::<S>(&[3.0, -4.0], &[2, 1]).expand(&[2, 5]).unwrap();

    let output = tensor
        .norm_dims(&NormOptions::new(1.0, Some(Box::new([0, -1])), true))
        .unwrap();
    assert_eq!(output.shape(), &[1, 1]);
    check_values::<S>(&output, &[35.0]);

    assert!(
        tensor
            .norm_dims(&NormOptions::new(2.0, Some(Box::new([1, -1])), false))
            .is_err()
    );
    assert!(
        tensor
            .norm_dims(&NormOptions::new(2.0, Some(Box::new([2])), false))
            .is_err()
    );
}

#[test]
fn multi_axis_keepdim_broadcast_and_negative_stride_views() {
    check_axes::<f64>();
    check_axes::<F16>();
    check_axes::<Bf16>();
    check_negative_stride::<f64>();
    check_negative_stride::<F16>();
    check_negative_stride::<Bf16>();
}

fn check_negative_stride<S: TestElement>() {
    let values = [S::encode(3.0), S::encode(-4.0)];
    let width = size_of::<S>();
    let layout =
        crate::layout::Layout::with_offset_strides(&[2], width, &[-(width as isize)], width)
            .unwrap();
    let plan = crate::ops::shared::reduction::Reduction::prepare(
        &[2],
        &crate::ops::ReduceOptions::new(vec![0], false),
    )
    .unwrap();
    let source = crate::ops::shared::row_walk::RowSource {
        ptr: values.as_ptr().cast(),
        layout: &layout,
        plan: &plan,
    };

    let row = super::row::NormRow::<S>::new(source, 0);
    let sum = row.sum(2.0, None);

    // This addresses both lanes in reverse order through byte strides, without materializing.
    assert_eq!(S::narrow(sum).decode(), 25.0);
}

#[test]
fn requested_vjp_skips_saves_and_execution_without_input_demand() {
    let options = NormOptions::new(2.0, None, false);
    let demand = RequestedInputs::from_ordinals(&[]);
    let requested = Norm::REQUESTED.unwrap();

    assert_eq!(
        (requested.save)(&options, demand, crate::gradtrack::SavedOrigin::input(0)),
        crate::gradtrack::SaveKind::None
    );
    assert!(
        (requested.vjp)(&options, RequestedVjp::new(demand, &[], &[]))
            .unwrap()
            .is_empty()
    );
}

#[test]
fn complex_requested_vjp_preserves_width_and_nonuniform_real_seeds() {
    check_complex_requested_vjp::<C64>();
    check_complex_requested_vjp::<C128>();
}

fn check_complex_requested_vjp<C: Complex>() {
    let input = Tensor::from_iter([C::from_parts(3.0, 4.0), C::from_parts(-4.0, 3.0)], &[2, 1])
        .unwrap()
        .requires_grad(true)
        .unwrap();

    let output = input
        .norm_dims(&NormOptions::new(2.0, Some(Box::new([1])), false))
        .unwrap();
    assert_eq!(output.shape(), &[2]);

    let seed = if C::descriptor().identity() == C64::descriptor().identity() {
        assert_eq!(output.to_vec::<f32>().unwrap(), [5.0, 5.0]);
        Tensor::from_slice(&[1.25f32, -2.5]).unwrap()
    } else {
        assert_eq!(output.to_vec::<f64>().unwrap(), [5.0, 5.0]);
        Tensor::from_slice(&[1.25f64, -2.5]).unwrap()
    };

    output
        .backward_with(BackwardOptions {
            seed: Some(seed),
            retain: false,
        })
        .unwrap();

    let gradient = input.grad().unwrap();
    assert_eq!(gradient.dtype(), input.dtype());
    assert_eq!(gradient.shape(), input.shape());

    assert_eq!(
        gradient
            .to_vec::<C>()
            .unwrap()
            .into_iter()
            .map(Complex::parts)
            .collect::<Vec<_>>(),
        [(0.75, 1.0), (2.0, -1.5)]
    );
}

#[test]
fn analytic_checker_rejects_value_and_nonfinite_class_faults() {
    for tolerance in [f64::TOLERANCE, F16::TOLERANCE, Bf16::TOLERANCE] {
        assert!(close(5.0, 5.0, tolerance));
        assert!(!close(6.0, 5.0, tolerance));
        assert!(!close(1.0, 0.0, tolerance));
        assert!(!close(0.0, f64::NAN, tolerance));
        assert!(!close(f64::INFINITY, f64::MAX, tolerance));
    }
}

const NORM_EXTENTS: &[usize] = &[1, 3, 4, 7, 8, 9, 15, 16, 17, 31, 32, 33];

fn feature_runtimes() -> Vec<Runtime> {
    let host = CpuFeatures::detect();
    let mut requested = vec![CpuFeatures::none()];

    if host.sse2() {
        requested.push(CpuFeatures::none().with_sse2(true));
    }

    if host.avx2() && host.fma() {
        requested.push(
            CpuFeatures::none()
                .with_sse2(true)
                .with_avx2(true)
                .with_fma(true),
        );
    }

    if host.avx512f() {
        requested.push(CpuFeatures::none().with_sse2(true).with_avx512f(true));
    }

    requested
        .into_iter()
        .map(|features| {
            Runtime::builder()
                .install(BuiltinCpuProvider)
                .expect("builtin")
                .cpu_features(features)
                .build()
                .expect("runtime")
        })
        .collect()
}

fn norm_values(count: usize, special: bool) -> Vec<f32> {
    (0..count)
        .map(|index| {
            if !special {
                return (index as f32 - 4.0) * 0.5;
            }
            match index % 7 {
                0 => 0.0,
                1 => -0.0,
                2 => f32::from_bits(1),
                3 => f32::NAN,
                4 => f32::INFINITY,
                5 => f32::NEG_INFINITY,
                _ => -2.5,
            }
        })
        .collect()
}

#[allow(clippy::too_many_arguments)] // Runtime plus the row, order, axes, and seed.
fn norm_bits(
    runtime: &Runtime,
    values: &[f32],
    shape: &[usize],
    order: f32,
    dims: Option<&[isize]>,
    seed: &[f32],
) -> Vec<u32> {
    runtime.enter(|| {
        let input = Tensor::from_iter(values.iter().copied(), shape)
            .unwrap()
            .requires_grad(true)
            .unwrap();
        let options = NormOptions::new(
            order,
            dims.map(|axes| axes.to_vec().into_boxed_slice()),
            false,
        );
        let cotangent = if dims.is_none() {
            Tensor::scalar(seed[0]).unwrap()
        } else {
            Tensor::from_slice(seed).unwrap()
        };

        input
            .norm_dims(&options)
            .unwrap()
            .backward_with(BackwardOptions {
                seed: Some(cotangent),
                retain: false,
            })
            .unwrap();

        input
            .grad()
            .unwrap()
            .to_vec::<f32>()
            .unwrap()
            .into_iter()
            .map(f32::to_bits)
            .collect()
    })
}

#[allow(clippy::too_many_arguments)] // Runtimes plus the row, order, axes, and seed.
fn assert_norm_sets(
    runtimes: &[Runtime],
    values: &[f32],
    shape: &[usize],
    order: f32,
    dims: Option<&[isize]>,
    seed: &[f32],
) {
    let expected = norm_bits(&runtimes[0], values, shape, order, dims, seed);

    for runtime in runtimes.iter().skip(1) {
        assert_eq!(
            norm_bits(runtime, values, shape, order, dims, seed),
            expected
        );
    }
}

#[test]
fn norm_vjps_match_across_feature_sets() {
    let runtimes = feature_runtimes();
    let orders = [0.0f32, 1.0, 2.0, f32::INFINITY, 0.5, 3.0];

    for &extent in NORM_EXTENTS {
        for special in [false, true] {
            let values = norm_values(extent, special);
            for order in orders {
                assert_norm_sets(&runtimes, &values, &[extent], order, None, &[0.5]);
            }
        }

        let rows = norm_values(extent * 2, false);
        assert_norm_sets(
            &runtimes,
            &rows,
            &[2, extent],
            2.0,
            Some(&[1]),
            &[1.5, -0.25],
        );

        let strided = norm_values(extent * 3, true);
        assert_norm_sets(
            &runtimes,
            &strided,
            &[extent, 3],
            f32::INFINITY,
            Some(&[0]),
            &[1.0, -2.0, 0.5],
        );
    }

    let zeros = vec![0.0f32; 16];
    let zero_norm = norm_bits(&runtimes[0], &zeros, &[16], 2.0, None, &[f32::INFINITY]);
    assert!(zero_norm.iter().all(|bits| f32::from_bits(*bits).is_nan()));
    assert_norm_sets(&runtimes, &zeros, &[16], 2.0, None, &[f32::INFINITY]);

    let quiet = norm_bits(&runtimes[0], &zeros, &[16], 0.0, None, &[4.0]);
    assert!(quiet.iter().all(|bits| *bits == 0));

    let wide: Vec<f64> = (0..9).map(|index| index as f64 - 4.0).collect();
    let reference = runtimes[0].enter(|| wide_norm_bits(&wide));

    for runtime in runtimes.iter().skip(1) {
        assert_eq!(runtime.enter(|| wide_norm_bits(&wide)), reference);
    }
}

fn wide_norm_bits(values: &[f64]) -> Vec<u64> {
    let input = Tensor::from_iter(values.iter().copied(), &[values.len()])
        .unwrap()
        .requires_grad(true)
        .unwrap();

    input
        .norm_dims(&NormOptions::new(1.0, None, false))
        .unwrap()
        .backward_with(BackwardOptions {
            seed: Some(Tensor::scalar(-1.5f64).unwrap()),
            retain: false,
        })
        .unwrap();

    input
        .grad()
        .unwrap()
        .to_vec::<f64>()
        .unwrap()
        .into_iter()
        .map(f64::to_bits)
        .collect()
}
