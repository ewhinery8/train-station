//! Clamp contract tests.

pub(super) mod int_tests;

use super::{Clamp, ClampBounds, ClampScalar, kernels::int};
use crate::dtype::{Bf16, Element, F16};
use crate::operation::DtypeDomain;
use crate::plan::Executable;
use crate::runtime::{CpuExecutionOptions, CpuFeatures};
use crate::tensor::Tensor;
use crate::{BackwardOptions, BuiltinCpuProvider, ErrorKind, GeluApproximation, Runtime};

#[test]
fn closed_interval_keeps_the_endpoints() {
    let input = Tensor::from_slice(&[-2.0f32, -1.0, 0.0, 1.0, 3.0]).unwrap();
    let output = input.clamp(-1.0, 1.0).unwrap().to_vec::<f32>().unwrap();
    assert_eq!(output, [-1.0, -1.0, 0.0, 1.0, 1.0]);
}

#[test]
fn reversed_bounds_give_the_maximum() {
    let input = Tensor::from_slice(&[-2.0f32, 0.0, 2.0]).unwrap();
    let output = input.clamp(1.0, -1.0).unwrap().to_vec::<f32>().unwrap();
    assert_eq!(output, [-1.0, -1.0, -1.0]);
}

#[test]
fn catalog_declares_the_float_and_ten_integer_domain() {
    let runtime = Runtime::builder()
        .install(BuiltinCpuProvider)
        .unwrap()
        .build()
        .unwrap();
    let descriptor = runtime.catalog().operation_for::<Clamp>().unwrap();
    assert_eq!(descriptor.domain().dtypes, DtypeDomain::OneOf(int::DTYPES));
    assert_eq!(int::DTYPES.len(), 14);
}

#[test]
fn whole_double_attributes_cover_the_entire_signed_scalar_range() {
    let low = i64::MIN as f64;
    let high = f64::from_bits((-low).to_bits() - 1);
    let bounds = ClampBounds::new(low, high)
        .whole_bounds_as_integers()
        .unwrap();

    assert_eq!(bounds.min_scalar(), ClampScalar::Int(i64::MIN));
    assert_eq!(bounds.max_scalar(), ClampScalar::Int(high as i64));
    assert_eq!(
        ClampBounds::new(f64::from_bits(low.to_bits() + 1), 0)
            .whole_bounds_as_integers()
            .unwrap_err()
            .kind(),
        ErrorKind::Dtype
    );
    assert_eq!(
        ClampBounds::new(0, -low)
            .whole_bounds_as_integers()
            .unwrap_err()
            .kind(),
        ErrorKind::Dtype
    );

    let fractional = ClampBounds::new(0.5, f64::INFINITY)
        .whole_bounds_as_integers()
        .unwrap();
    assert_eq!(fractional.min_scalar(), ClampScalar::Float(0.5));
    assert_eq!(fractional.max_scalar(), ClampScalar::Float(f64::INFINITY));
}

fn float_contract<T: Element>(convert: fn(f64) -> T, widen: fn(T) -> f64, tiny: f64) {
    // The pinned FunctionsManual.cpp uses strict scalar-bound endpoint masks.
    let values = [
        f64::NEG_INFINITY,
        -2.0,
        -1.0,
        -tiny,
        -0.0,
        0.0,
        tiny,
        1.0,
        2.0,
        f64::INFINITY,
        f64::NAN,
    ];
    let seeds = [
        f64::NAN,
        f64::INFINITY,
        -3.0,
        0.5,
        -0.0,
        2.0,
        -0.5,
        7.0,
        f64::NEG_INFINITY,
        f64::NAN,
        1.0,
    ];

    for (min, max) in [
        (-1.0, 1.0),
        (0.0, 0.0),
        (1.0, -1.0),
        (0.0, tiny),
        (f64::NAN, 1.0),
    ] {
        let input = Tensor::from_slice(&values.map(convert))
            .unwrap()
            .requires_grad(true)
            .unwrap();

        let output = input.clamp(min, max).unwrap();
        output
            .backward_with(BackwardOptions {
                seed: Some(Tensor::from_slice(&seeds.map(convert)).unwrap()),
                ..BackwardOptions::default()
            })
            .unwrap();

        let gradient = input.grad().unwrap();
        assert_eq!(gradient.dtype(), input.dtype());
        let actual = output.to_vec::<T>().unwrap();
        let slopes = gradient.to_vec::<T>().unwrap();

        for (index, &value) in values.iter().enumerate() {
            let expected = if min.is_nan() || max.is_nan() {
                f64::NAN
            } else if value.is_nan() {
                value
            } else if min > max || value > max {
                max
            } else if value < min {
                min
            } else {
                value
            };
            assert_float_bits(widen(actual[index]), expected);

            let slope = if min < value && value < max {
                seeds[index]
            } else {
                0.0
            };
            assert_eq!(widen(slopes[index]).to_bits(), slope.to_bits());
        }

        float_snapshot((&values.map(convert), &output), (min, max), widen);
        let mut leaf = input.clone();
        assert_eq!(
            leaf.clamp_(min, max).unwrap_err().kind(),
            ErrorKind::Gradient
        );
    }
}

fn assert_float_bits(actual: f64, expected: f64) {
    if expected.is_nan() {
        assert!(actual.is_nan());
    } else {
        assert_eq!(actual.to_bits(), expected.to_bits());
    }
}

fn float_snapshot<T: Element>(
    (values, expected): (&[T], &Tensor),
    (min, max): (f64, f64),
    widen: fn(T) -> f64,
) {
    let mut snapshot = Tensor::from_slice(values).unwrap();
    let alias = snapshot.clone();
    snapshot.clamp_(min, max).unwrap();

    let result = snapshot.to_vec::<T>().unwrap();
    let expected = expected.to_vec::<T>().unwrap();
    let original = alias.to_vec::<T>().unwrap();

    for index in 0..values.len() {
        assert_float_bits(widen(result[index]), widen(expected[index]));
        assert_float_bits(widen(original[index]), widen(values[index]));
    }
}

#[test]
fn f32_special_values_subnormal_bounds_and_seeded_vjp_keep_the_frozen_contract() {
    float_contract(
        |value| value as f32,
        f64::from,
        f64::from(f32::from_bits(1)),
    );
}

#[test]
fn f64_special_values_subnormal_bounds_and_seeded_vjp_keep_the_frozen_contract() {
    float_contract(|value| value, |value| value, f64::from_bits(1));
}

#[test]
fn f16_special_values_subnormal_bounds_and_seeded_vjp_keep_the_frozen_contract() {
    float_contract(
        |value| F16::from_f32(value as f32),
        |value| f64::from(value.to_f32()),
        f64::from(F16::from_bits(1).to_f32()),
    );
}

#[test]
fn bf16_special_values_subnormal_bounds_and_seeded_vjp_keep_the_frozen_contract() {
    float_contract(
        |value| Bf16::from_f32(value as f32),
        |value| f64::from(value.to_f32()),
        f64::from(Bf16::from_bits(1).to_f32()),
    );
}

/// Two clamp intervals, then two leaky slopes.
type ActivationChain = ((f64, f64), (f64, f64), (f64, f64));

/// The four rows cover both ordered clamp bodies and a NaN fill on either side of the pair.
const ACTIVATION_VARIANTS: [ActivationChain; 4] = [
    ((-0.5, 1.25), (0.0, 2.0), (0.25, -1.5)),
    ((1.0, -1.0), (f64::NAN, 1.0), (0.0, 2.0)),
    (
        (f64::NAN, 0.0),
        (-0.25, 0.5),
        (f32::from_bits(0x3dcc_cccd) as f64, -0.0),
    ),
    ((f64::NAN, f64::NAN), (f64::NAN, 0.0), (1.0, 0.0)),
];

fn activation_sample(length: usize) -> Vec<f32> {
    let specials = [
        0.0,
        -0.0,
        1.0,
        -1.0,
        0.5,
        -0.5,
        3.0,
        -3.0,
        f32::MIN_POSITIVE,
        -f32::MIN_POSITIVE,
        f32::from_bits(1),
        f32::from_bits(0x8000_0001),
        1.0e-20,
        -1.0e-20,
        8.0,
        -8.0,
        f32::INFINITY,
        f32::NEG_INFINITY,
        f32::NAN,
        f32::from_bits(0x7fc0_0001),
    ];

    (0..length)
        .map(|index| {
            let from_end = length - 1 - index;
            if index < specials.len() {
                specials[index]
            } else if from_end < specials.len() {
                specials[from_end]
            } else {
                ((index % 19) as f32 - 9.0) * 0.31
            }
        })
        .collect()
}

fn activation_chain(input: &Tensor, chain: ActivationChain) -> Tensor {
    let (first, second, slopes) = chain;
    input
        .neg()
        .unwrap()
        .clamp(first.0, first.1)
        .unwrap()
        .clamp(second.0, second.1)
        .unwrap()
        .leaky_relu(slopes.0)
        .unwrap()
        .leaky_relu(slopes.1)
        .unwrap()
        .gelu(GeluApproximation::Erf)
        .unwrap()
        .gelu(GeluApproximation::Tanh)
        .unwrap()
}

fn f32_bits(tensor: &Tensor) -> Vec<u32> {
    tensor
        .to_vec::<f32>()
        .unwrap()
        .iter()
        .map(|value| value.to_bits())
        .collect()
}

fn activation_runtime(fusion: bool, workers: u32, features: CpuFeatures) -> Runtime {
    Runtime::builder()
        .fusion(fusion)
        .cpu_features(features)
        .cpu_execution(CpuExecutionOptions::new().with_max_workers(workers))
        .dispatch_trace_limit(32)
        .install(BuiltinCpuProvider)
        .unwrap()
        .build()
        .unwrap()
}

fn assert_attribute_tiles(artifact: &Executable) {
    let plan = artifact.plan();
    let names: Vec<_> = plan
        .fusion()
        .unwrap()
        .nodes()
        .iter()
        .map(|node| node.identity().name)
        .collect();

    assert_eq!(
        names,
        [
            "neg",
            "clamp",
            "clamp",
            "leaky_relu",
            "leaky_relu",
            "gelu",
            "gelu",
        ]
    );

    let nodes = &plan.tiled.as_ref().unwrap().nodes;
    assert!(!nodes[0].paired);
    assert!(nodes[1].paired && !nodes[2].paired);
    assert!(nodes[3].paired && !nodes[4].paired);
    assert!(nodes[5].paired && !nodes[6].paired);
}

fn activation_gradient(input: &Tensor, activate: impl FnOnce(&Tensor) -> Tensor) -> Vec<u32> {
    let tracked = input.clone().requires_grad(true).unwrap();
    let output = activate(&tracked);

    let seed = Tensor::from_slice(
        &(0..input.shape()[0])
            .map(|index| match index % 7 {
                0 => 0.0,
                1 => -0.0,
                2 => 1.0,
                3 => -2.5,
                4 => f32::from_bits(1),
                5 => 4.0,
                _ => -0.125,
            })
            .collect::<Vec<_>>(),
    )
    .unwrap();

    output
        .backward_with(BackwardOptions {
            seed: Some(seed),
            ..BackwardOptions::default()
        })
        .unwrap();

    f32_bits(&tracked.grad().unwrap())
}

#[test]
fn fused_attribute_chain_matches_the_unfused_forward_and_seeded_gradient() {
    let length = 1025;
    let values = activation_sample(length);
    let plain = activation_runtime(false, 1, CpuFeatures::none());
    let (forward, gradient) = plain.enter(|| {
        let input = Tensor::from_slice(&values).unwrap();
        let forward: Vec<_> = ACTIVATION_VARIANTS
            .iter()
            .map(|&chain| f32_bits(&activation_chain(&input, chain)))
            .collect();
        let gradient = activation_gradient(&input, |tracked| {
            activation_chain(tracked, ACTIVATION_VARIANTS[0])
        });

        let paths = plain.selected_paths();
        assert!(!paths.is_empty());
        assert!(paths.iter().all(|path| path.name != "interpreted_tile"));
        (forward, gradient)
    });

    for workers in [1, 2] {
        for features in [CpuFeatures::none(), CpuFeatures::detect()] {
            let runtime = activation_runtime(true, workers, features);
            runtime.enter(|| {
                let input = Tensor::from_slice(&values).unwrap();
                // The odd-tail fixture is below the automatic realization traffic threshold.
                for (&variant, expected) in ACTIVATION_VARIANTS.iter().zip(&forward) {
                    let artifact = activation_chain(&input, variant).executable().unwrap();
                    assert_attribute_tiles(&artifact);
                    let output = artifact.run(&runtime, &[&input]).unwrap().remove(0);
                    assert_eq!(f32_bits(&output), *expected);
                    let paths = runtime.selected_paths();
                    assert_eq!(paths.len(), 1);
                    assert_eq!(paths[0].name, "interpreted_tile");
                    runtime.clear_selected_paths();
                }

                let artifact = activation_chain(&input, ACTIVATION_VARIANTS[0])
                    .executable()
                    .unwrap();
                let actual = activation_gradient(&input, |tracked| {
                    artifact.run(&runtime, &[tracked]).unwrap().remove(0)
                });
                assert_eq!(actual, gradient);
                let paths = runtime.selected_paths();
                assert!(!paths.is_empty());
                assert!(paths.iter().all(|path| path.name != "interpreted_tile"));
            });
        }
    }
}

#[test]
fn attribute_tiles_decline_for_short_half_f64_and_strided_inputs() {
    let plain = activation_runtime(false, 1, CpuFeatures::detect());
    let fused = activation_runtime(true, 1, CpuFeatures::detect());
    let chain = ACTIVATION_VARIANTS[0];
    let short = activation_sample(17);
    let short_bits = plain.enter(|| {
        f32_bits(&activation_chain(
            &Tensor::from_slice(&short).unwrap(),
            chain,
        ))
    });
    fused.enter(|| {
        let output = activation_chain(&Tensor::from_slice(&short).unwrap(), chain);
        assert_eq!(f32_bits(&output), short_bits);
    });

    let wide = activation_sample(1025);
    let f64_values: Vec<f64> = wide.iter().map(|value| f64::from(*value)).collect();
    let f64_bits = plain.enter(|| {
        activation_chain(&Tensor::from_slice(&f64_values).unwrap(), chain)
            .to_vec::<f64>()
            .unwrap()
            .iter()
            .map(|value| value.to_bits())
            .collect::<Vec<_>>()
    });
    fused.enter(|| {
        let actual = activation_chain(&Tensor::from_slice(&f64_values).unwrap(), chain)
            .to_vec::<f64>()
            .unwrap()
            .iter()
            .map(|value| value.to_bits())
            .collect::<Vec<_>>();
        assert_eq!(actual, f64_bits);
    });

    let half: Vec<F16> = wide.iter().copied().map(F16::from_f32).collect();
    let half_bits = plain.enter(|| {
        activation_chain(&Tensor::from_slice(&half).unwrap(), chain)
            .to_vec::<F16>()
            .unwrap()
            .iter()
            .map(|value| value.to_bits())
            .collect::<Vec<_>>()
    });
    fused.enter(|| {
        let actual = activation_chain(&Tensor::from_slice(&half).unwrap(), chain)
            .to_vec::<F16>()
            .unwrap()
            .iter()
            .map(|value| value.to_bits())
            .collect::<Vec<_>>();
        assert_eq!(actual, half_bits);
    });

    let declined = fused.selected_paths();
    assert!(!declined.is_empty());
    assert!(declined.iter().all(|path| path.name != "interpreted_tile"));

    let matrix = activation_sample(32 * 33);
    let strided_bits = plain.enter(|| {
        let view = Tensor::from_slice(&matrix)
            .unwrap()
            .reshape(&[32, 33])
            .unwrap()
            .transpose(0, 1)
            .unwrap();
        assert!(!view.layout().is_contiguous());
        f32_bits(&activation_chain(&view, chain))
    });
    fused.enter(|| {
        let view = Tensor::from_slice(&matrix)
            .unwrap()
            .reshape(&[32, 33])
            .unwrap()
            .transpose(0, 1)
            .unwrap();
        assert_eq!(f32_bits(&activation_chain(&view, chain)), strided_bits);
    });
}
