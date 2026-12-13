//! Dtype forward/seeded-VJP contracts and actual registered configuration coverage.

use std::fmt::Debug;

use crate::dtype::Element;
use crate::ops::{LogSoftmax, Softmax};
use crate::runtime::CpuExecutionOptions;
use crate::{
    BackwardOptions, Bf16, BuiltinCpuProvider, ErrorKind, F16, Runtime, SliceRange, Tensor,
};

trait Sample: Element + Debug {
    const EPSILON: f64;
    const ACCUMULATOR_EPSILON: f64;
    const HALF_SUBNORMAL: f64;
    fn encode(value: f64) -> Self;
    fn number(self) -> f64;
    fn bits(self) -> u64;
}

impl Sample for f64 {
    const EPSILON: f64 = f64::EPSILON;
    const ACCUMULATOR_EPSILON: f64 = f64::EPSILON;
    const HALF_SUBNORMAL: f64 = 0.0;
    fn encode(value: f64) -> Self {
        value
    }
    fn number(self) -> f64 {
        self
    }
    fn bits(self) -> u64 {
        self.to_bits()
    }
}

macro_rules! half_sample {
    ($sample:ty, $epsilon:expr, $half_subnormal:expr) => {
        impl Sample for $sample {
            const EPSILON: f64 = $epsilon;
            const ACCUMULATOR_EPSILON: f64 = f32::EPSILON as f64;
            const HALF_SUBNORMAL: f64 = $half_subnormal;
            fn encode(value: f64) -> Self {
                Self::from_f64(value)
            }
            fn number(self) -> f64 {
                f64::from(self.to_f32())
            }
            fn bits(self) -> u64 {
                u64::from(self.to_bits())
            }
        }
    };
}
half_sample!(F16, 1.0 / 1024.0, 1.0 / 33_554_432.0);
half_sample!(
    Bf16,
    1.0 / 128.0,
    (f32::from_bits(0x0001_0000) as f64) * 0.5
);

fn apply(source: &Tensor, log: bool, axis: isize) -> Tensor {
    if log {
        source.log_softmax(axis)
    } else {
        source.softmax(axis)
    }
    .unwrap()
}

fn close<S: Sample>(actual: f64, expected: f64, scale: f64) -> bool {
    if !expected.is_finite() {
        return if expected.is_nan() {
            actual.is_nan()
        } else {
            actual == expected
        };
    }
    (actual - expected).abs()
        <= 32.0 * S::ACCUMULATOR_EPSILON * scale + S::EPSILON * expected.abs() + S::HALF_SUBNORMAL
}

// Independent scalar libm formula; compensated binary64 summation avoids sharing
// the implementation's blocked tree or polynomial exponential.
fn oracle(values: &[f64], log: bool) -> Vec<f64> {
    let maximum = values.iter().copied().fold(f64::NEG_INFINITY, f64::max);
    if !maximum.is_finite() || values.iter().any(|value| value.is_nan()) {
        return vec![f64::NAN; values.len()];
    }
    let mut total = 0.0;
    let mut correction = 0.0;
    for value in values {
        let term = (value - maximum).exp() - correction;
        let next = total + term;
        correction = (next - total) - term;
        total = next;
    }
    values
        .iter()
        .map(|value| {
            if log {
                (value - maximum) - total.ln()
            } else {
                (value - maximum).exp() / total
            }
        })
        .collect()
}

fn edges<S: Sample>() {
    let mut masked_blocks = vec![f64::NEG_INFINITY; 2051];
    masked_blocks[1537] = 2.0;
    masked_blocks[2050] = 2.0;

    for log in [false, true] {
        for values in [
            vec![3.0],
            vec![-0.0, 0.0, -0.0, 0.0],
            vec![2.0; 17],
            vec![1.0e30; 3],
            masked_blocks.clone(),
            vec![f64::NEG_INFINITY, -1.0, 1.0, f64::NEG_INFINITY, 0.0],
            vec![f64::NEG_INFINITY; 3],
            vec![1.0, f64::INFINITY, -1.0],
            vec![1.0, f64::NAN, -1.0],
            vec![80.0, -80.0, f64::from(f32::from_bits(1)), -0.0],
        ] {
            let encoded: Vec<S> = values.iter().copied().map(S::encode).collect();
            let decoded: Vec<f64> = encoded.iter().map(|value| value.number()).collect();
            let output = apply(&Tensor::from_slice(&encoded).unwrap(), log, -1);
            assert_eq!(output.dtype().identity(), S::descriptor().identity());
            let actual = output.to_vec::<S>().unwrap();

            for (actual, expected) in actual.iter().zip(oracle(&decoded, log)) {
                assert!(
                    close::<S>(actual.number(), expected, 1.0),
                    "{log} {decoded:?}: {actual:?} != {expected}"
                );
            }
        }

        let source = Tensor::from_iter(std::iter::empty::<S>(), &[2, 0, 3])
            .unwrap()
            .requires_grad(true)
            .unwrap();

        for axis in [0, 1, -1] {
            let empty = apply(&source, log, axis);
            assert_eq!(empty.shape(), &[2, 0, 3]);
            assert!(empty.to_vec::<S>().unwrap().is_empty());

            empty
                .backward_with(BackwardOptions {
                    seed: Some(Tensor::from_iter(std::iter::empty::<S>(), &[2, 0, 3]).unwrap()),
                    retain: false,
                })
                .unwrap();

            assert!(source.grad().unwrap().to_vec::<S>().unwrap().is_empty());
            source.zero_grad().unwrap();
        }

        let scalar = Tensor::from_iter([S::encode(3.0)], &[]).unwrap();
        let actual = apply(&scalar, log, 0).to_vec::<S>().unwrap();
        assert_eq!(actual[0].number(), if log { 0.0 } else { 1.0 });

        assert_eq!(scalar.softmax(1).err().unwrap().kind(), ErrorKind::Index);
        assert_eq!(
            scalar.log_softmax(1).err().unwrap().kind(),
            ErrorKind::Index
        );
    }
}

#[test]
fn f64_and_half_keep_dtype_on_empty_singleton_constant_masked_and_nonfinite_rows() {
    edges::<f64>();
    edges::<F16>();
    edges::<Bf16>();
}

fn seeded<S: Sample>() {
    for extent in [1, 7, 17, 511, 512, 513, 1023, 1024, 1025] {
        let data: Vec<S> = (0..extent * 3)
            .map(|index| S::encode((index % 17) as f64 * 0.125 - 1.0))
            .collect();

        for log in [false, true] {
            for strided in [false, true] {
                let shape = if strided { [extent, 3] } else { [3, extent] };
                let source = Tensor::from_iter(data.iter().copied(), &shape).unwrap();
                let source = if strided {
                    source.transpose(0, 1).unwrap()
                } else {
                    source
                };
                let source = source.requires_grad(true).unwrap();

                let output = apply(&source, log, -1);
                let rounded = output.to_vec::<S>().unwrap();
                let values = source.to_vec::<S>().unwrap();

                let seed = Tensor::from_iter(
                    (0..extent * 3).map(|index| S::encode((index % 11) as f64 * 0.125 - 0.75)),
                    &[extent, 3],
                )
                .unwrap()
                .transpose(0, 1)
                .unwrap();
                let seed_values = seed.to_vec::<S>().unwrap();

                for pass in 0..2 {
                    output
                        .backward_with(BackwardOptions {
                            seed: Some(seed.clone()),
                            retain: pass == 0,
                        })
                        .unwrap();

                    let gradient = source.grad().unwrap();
                    assert_eq!(gradient.dtype().identity(), S::descriptor().identity());
                    let gradients = gradient.to_vec::<S>().unwrap();

                    for row in 0..3 {
                        let start = row * extent;
                        let probabilities: Vec<f64> = rounded[start..start + extent]
                            .iter()
                            .map(|value| value.number())
                            .collect();
                        let seeds: Vec<f64> = seed_values[start..start + extent]
                            .iter()
                            .map(|value| value.number())
                            .collect();
                        let dot: f64 = if log {
                            seeds.iter().sum()
                        } else {
                            seeds
                                .iter()
                                .zip(&probabilities)
                                .map(|(seed, probability)| seed * probability)
                                .sum()
                        };

                        let inputs: Vec<f64> = values[start..start + extent]
                            .iter()
                            .map(|value| value.number())
                            .collect();

                        for (index, expected) in oracle(&inputs, log).into_iter().enumerate() {
                            let actual = rounded[start + index].number();
                            assert!(close::<S>(actual, expected, 1.0));

                            let expected_gradient = if log {
                                seeds[index] - probabilities[index].exp() * dot
                            } else {
                                probabilities[index] * (seeds[index] - dot)
                            };

                            let actual_gradient = gradients[start + index].number();
                            let scale = seeds.iter().map(|value| value.abs()).sum::<f64>().max(1.0);

                            assert!(
                                close::<S>(
                                    actual_gradient,
                                    expected_gradient * (pass + 1) as f64,
                                    scale
                                ),
                                "{log} {strided} {extent}: {actual_gradient} != {expected_gradient}"
                            );
                        }
                    }
                }
            }
        }
    }
}

#[test]
fn f64_and_half_seeded_vjps_use_saved_output_precision_and_preserve_retained_passes() {
    seeded::<f64>();
    seeded::<F16>();
    seeded::<Bf16>();
}

fn configurations<S: Sample>(runtime: &Runtime) {
    for extent in [
        0, 1, 7, 15, 16, 17, 31, 32, 33, 63, 64, 65, 511, 512, 513, 1023, 1024, 1025, 8193,
    ] {
        let backing = Tensor::from_iter(
            (0..(extent + 1) * 3).map(|index| S::encode((index % 17) as f64 * 0.25 - 0.75)),
            &[3, extent + 1],
        )
        .unwrap();

        let offset = backing.slice(1, SliceRange::new(1, extent + 1)).unwrap();
        let strided = offset.transpose(0, 1).unwrap();

        for (source, axis) in [(offset, 1), (strided, 0)] {
            let packed = source.contiguous().unwrap();
            for source in [source, packed] {
                assert!(
                    crate::kernel::verify_multi_output(
                        runtime,
                        &Softmax::new(axis),
                        std::slice::from_ref(&source)
                    ) > 0
                );
                assert!(
                    crate::kernel::verify_multi_output(
                        runtime,
                        &LogSoftmax::new(axis),
                        std::slice::from_ref(&source)
                    ) > 0
                );
            }
        }
    }

    // Zero strides and every exceptional maximum take the same ordered fallback.
    for value in [-0.0, f64::NEG_INFINITY, f64::INFINITY, f64::NAN] {
        let source = Tensor::from_iter([S::encode(value); 3], &[3, 1])
            .unwrap()
            .expand(&[3, 17])
            .unwrap();

        assert!(
            crate::kernel::verify_multi_output(
                runtime,
                &Softmax::new(-1),
                std::slice::from_ref(&source)
            ) > 0
        );
        assert!(crate::kernel::verify_multi_output(runtime, &LogSoftmax::new(-1), &[source]) > 0);
    }
}

#[test]
fn actual_f64_and_half_kernel_configurations_are_bitwise_invariant() {
    let runtime = Runtime::builder()
        .cpu_execution(CpuExecutionOptions::new().with_max_workers(4))
        .install(BuiltinCpuProvider)
        .unwrap()
        .build()
        .unwrap();

    runtime.enter(|| {
        configurations::<f64>(&runtime);
        configurations::<F16>(&runtime);
        configurations::<Bf16>(&runtime);
    });
}

#[test]
fn independent_formula_checker_rejects_wrong_forward_and_seeded_gradient_values() {
    for log in [false, true] {
        let expected = oracle(&[-1.0, 0.0, 1.0], log);
        assert!(close::<f64>(expected[0], expected[0], 1.0));
        assert!(!close::<f64>(expected[0] + 0.25, expected[0], 1.0));
        assert!(!close::<F16>(expected[0] + 0.25, expected[0], 1.0));
        assert!(!close::<Bf16>(expected[0] + 1.0, expected[0], 1.0));
    }

    assert!(!close::<f64>(0.25, -0.25, 1.0));
    assert!(!close::<F16>(0.25, -0.25, 1.0));
    assert!(!close::<Bf16>(0.25, -0.25, 1.0));
    assert!(!close::<f64>(0.0, f64::NAN, 1.0));
}

#[test]
fn empty_requested_vjp_does_not_read_saves_or_seeds() {
    use crate::gradtrack::{RequestedInputs, RequestedVjp, SaveKind, SavedOrigin};

    let demand = RequestedInputs::from_ordinals(&[]);
    let request = RequestedVjp::new(demand, &[], &[]);

    assert!(
        super::super::requested::vjp::<false>(&0, request)
            .unwrap()
            .is_empty()
    );
    assert!(
        super::super::requested::vjp::<true>(&0, request)
            .unwrap()
            .is_empty()
    );
    assert_eq!(
        super::super::requested::save(&0, demand, SavedOrigin::output(0)),
        SaveKind::None
    );
}

fn forced_gradients<S: Sample>() {
    use crate::kernel::DispatchMode;
    use crate::ops::shared::simd::Isa;

    for log in [false, true] {
        let family = if log { "log_softmax" } else { "softmax" };
        let mut reference = None;

        for (isa, suffix) in [
            (None, "scalar"),
            (Some(Isa::Sse), "sse"),
            (Some(Isa::Avx2), "avx2"),
        ] {
            if !Isa::optional_available(isa) {
                continue;
            }

            let runtime = Runtime::builder()
                .dispatch_mode(DispatchMode::force(
                    format!("{family}_cpu_{suffix}"),
                    "1.0.0",
                ))
                .install(BuiltinCpuProvider)
                .unwrap()
                .build()
                .unwrap();

            let actual = runtime.enter(|| {
                let source = Tensor::from_iter(
                    (0..3 * 1025).map(|index| S::encode((index % 19) as f64 * 0.125 - 1.0)),
                    &[3, 1025],
                )
                .unwrap()
                .requires_grad(true)
                .unwrap();

                let output = apply(&source, log, 1);
                let seed = Tensor::from_iter(
                    (0..3 * 1025).map(|index| S::encode((index % 13) as f64 * 0.125 - 0.5)),
                    &[3, 1025],
                )
                .unwrap();

                output
                    .backward_with(BackwardOptions {
                        seed: Some(seed),
                        retain: false,
                    })
                    .unwrap();

                source
                    .grad()
                    .unwrap()
                    .to_vec::<S>()
                    .unwrap()
                    .into_iter()
                    .map(S::bits)
                    .collect::<Vec<_>>()
            });

            match &reference {
                None => reference = Some(actual),
                Some(expected) => assert_eq!(&actual, expected, "{family} {suffix}"),
            }
        }
    }
}

#[test]
fn seeded_vjp_bits_match_for_forced_scalar_sse_and_avx2_forward_outputs() {
    forced_gradients::<f64>();
    forced_gradients::<F16>();
    forced_gradients::<Bf16>();
}

fn reversed_rows<S: Sample + crate::ops::softmax::kernels::float::RowStorage>() {
    use crate::ops::shared::simd::Isa;

    let values: Vec<S> = (0..17)
        .map(|index| S::encode(index as f64 * 0.125 - 1.0))
        .collect();
    let reversed: Vec<S> = values.iter().rev().copied().collect();

    for log in [false, true] {
        let expected = apply(&Tensor::from_slice(&reversed).unwrap(), log, 0)
            .to_vec::<S>()
            .unwrap();

        for isa in [None, Some(Isa::Sse), Some(Isa::Avx2), Some(Isa::Avx512)] {
            if !Isa::optional_available(isa) {
                continue;
            }
            let mut destination = vec![S::encode(123.0); 19];

            // SAFETY: the source starts at its final initialized element; the negative stride
            // visits only this allocation. The exclusive output row leaves both canaries intact.
            unsafe {
                let pointers = (
                    values.as_ptr().add(16).cast(),
                    destination.as_mut_ptr().add(1).cast(),
                );
                let strides = (-(size_of::<S>() as isize), size_of::<S>() as isize);

                if log {
                    crate::ops::softmax::kernels::typed_row::run::<S, true>(
                        isa, pointers, strides, 17,
                    );
                } else {
                    crate::ops::softmax::kernels::typed_row::run::<S, false>(
                        isa, pointers, strides, 17,
                    );
                }
            }

            assert_eq!(destination[0].bits(), S::encode(123.0).bits());
            assert_eq!(destination[18].bits(), S::encode(123.0).bits());

            for (actual, expected) in destination[1..18].iter().zip(&expected) {
                assert_eq!(actual.bits(), expected.bits());
            }
        }
    }
}

#[test]
fn negative_row_strides_preserve_bits_and_destination_canaries() {
    reversed_rows::<f64>();
    reversed_rows::<F16>();
    reversed_rows::<Bf16>();
}
