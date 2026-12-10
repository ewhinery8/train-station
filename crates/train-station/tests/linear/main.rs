//! `linear` F32 forward contract on the public API: IEEE value classes, rank and bias forms,
//! the empty contraction, refusals and late state; operand layouts are in `layouts` and
//! gradients in `gradient`.
//!
//! The expected values are written from the definition the kernels document: an ascending-K
//! fused multiply-add chain from `+0`, or the fused sum tree when there is one output
//! feature, then one separately rounded bias add (not a LibTorch claim; the validation
//! family judges the reference).
use std::collections::BTreeSet;

#[path = "../contraction_support/mod.rs"]
mod contraction_support;
mod gradient;
mod layouts;
mod state;
mod sweep;

use train_station::{
    BuiltinCpuProvider, CpuExecutionOptions, CpuFeatures, DispatchMode, Runtime, Tensor,
};

/// NaN payloads of both signs, both infinities, both zeros, a subnormal and finite values.
const SPECIAL: [u32; 10] = [
    0x7fc12345,
    0xff812345,
    0x7f800000,
    0xff800000,
    0,
    0x8000_0000,
    1,
    0x3f80_0000,
    0xc049_0fdb,
    0x7f7f_ffff,
];

/// Kernel names with the host feature each needs, scalar first.
fn forced_kernels(host: CpuFeatures) -> Vec<&'static str> {
    let mut kernels = vec!["linear_cpu_scalar"];

    for (name, available) in [
        ("linear_cpu_sse", host.sse2()),
        ("linear_cpu_avx2", host.avx2() && host.fma()),
        ("linear_cpu_avx512", host.avx512f() && host.fma()),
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

fn special(index: usize) -> f32 {
    f32::from_bits(SPECIAL[index % SPECIAL.len()])
}

fn float_tensor(values: &[f32], shape: &[usize]) -> Tensor {
    Tensor::from_iter(values.iter().copied(), shape).unwrap()
}

fn bits(tensor: &Tensor) -> Vec<u32> {
    tensor
        .to_vec::<f32>()
        .unwrap()
        .iter()
        .map(|value| value.to_bits())
        .collect()
}

/// Deterministic finite values with full mantissas, so rounding differences show.
fn finite(count: usize, seed: u32) -> Vec<f32> {
    let mut state = seed.wrapping_mul(2654435761).wrapping_add(12345);
    (0..count)
        .map(|_| {
            state = state.wrapping_mul(1664525).wrapping_add(1013904223);
            ((state >> 8) as f32 / (1 << 23) as f32) * 4.0 - 2.0
        })
        .collect()
}

#[derive(Clone)]
enum Bias {
    Absent,
    Scalar(f32),
    Vector(Vec<f32>),
}

/// One linear call: logical row-major values, with the weight vector form when `weight` is rank 1.
#[derive(Clone)]
struct Problem {
    input: (Vec<usize>, Vec<f32>),
    weight: (Vec<usize>, Vec<f32>),
    bias: Bias,
}

impl Problem {
    fn tensors(&self) -> (Tensor, Tensor, Option<Tensor>) {
        let bias = match &self.bias {
            Bias::Absent => None,
            Bias::Scalar(value) => Some(float_tensor(&[*value], &[])),
            Bias::Vector(values) => Some(float_tensor(values, &[values.len()])),
        };

        (
            float_tensor(&self.input.1, &self.input.0),
            float_tensor(&self.weight.1, &self.weight.0),
            bias,
        )
    }

    /// The output shape and the bits written from the definition.
    fn expected(&self) -> (Vec<usize>, Vec<u32>) {
        let k = *self.input.0.last().unwrap();
        let vector = self.weight.0.len() == 1;
        let n = if vector { 1 } else { self.weight.0[0] };
        let prefix = &self.input.0[..self.input.0.len() - 1];
        let rows: usize = prefix.iter().product();
        let fused = CpuFeatures::detect().fma();

        let mut shape = prefix.to_vec();
        if !vector {
            shape.push(n);
        }

        let mut values = Vec::with_capacity(rows * n);
        for row in 0..rows {
            for column in 0..n {
                let mut accumulator = 0.0f32;
                for term in 0..k {
                    let (left, right) = (
                        self.input.1[row * k + term],
                        self.weight.1[column * k + term],
                    );
                    accumulator = if fused {
                        left.mul_add(right, accumulator)
                    } else {
                        accumulator + left * right
                    };
                }
                if (n == 1 || rows == 1) && k != 0 {
                    // One output feature, and one input row (the matrix-vector product of
                    // the weight), are the tree, and its leaves are fused on every host.
                    let terms: Vec<(f32, f32)> = (0..k)
                        .map(|term| {
                            (
                                self.input.1[row * k + term],
                                self.weight.1[column * k + term],
                            )
                        })
                        .collect();
                    accumulator = contraction_support::contraction_tree(&terms);
                }

                match &self.bias {
                    Bias::Absent => {}
                    Bias::Scalar(value) => accumulator += *value,
                    Bias::Vector(values) => accumulator += values[column],
                }

                values.push(accumulator);
            }
        }

        (shape, values.iter().map(|value| value.to_bits()).collect())
    }
}

/// Bit equality, except that two NaNs agree: the payload of a propagated NaN is not specified.
fn same(got: u32, want: u32) -> bool {
    got == want || (f32::from_bits(got).is_nan() && f32::from_bits(want).is_nan())
}

fn assert_outputs(label: &str, output: &Tensor, expected: &(Vec<usize>, Vec<u32>)) {
    assert_eq!(output.shape(), expected.0.as_slice(), "{label}: shape");
    let actual = bits(output);
    assert_eq!(actual.len(), expected.1.len(), "{label}: length");

    for (index, (&got, &want)) in actual.iter().zip(&expected.1).enumerate() {
        assert!(
            same(got, want),
            "{label}: element {index}: got {got:#010x}, expected {want:#010x}"
        );
    }
}

fn assert_problem(label: &str, problem: &Problem) {
    let (input, weight, bias) = problem.tensors();
    let output = input.linear(&weight, bias.as_ref()).unwrap();
    assert_outputs(label, &output, &problem.expected());
}

#[test]
fn every_value_class_triple_matches_the_one_term_definition() {
    let classes: Vec<f32> = (0..SPECIAL.len()).map(special).collect();
    for runtime in runtimes() {
        runtime.enter(|| {
            // Input [10, 1] against weight [10, 1]: every input class times every weight class.
            let base = Problem {
                input: (vec![10, 1], classes.clone()),
                weight: (vec![10, 1], classes.clone()),
                bias: Bias::Absent,
            };
            assert_problem("no bias", &base);

            // Every bias class, as a scalar and through a column rotation of the vector bias.
            for shift in 0..SPECIAL.len() {
                let scalar = Problem {
                    bias: Bias::Scalar(special(shift)),
                    ..base.clone()
                };
                assert_problem("scalar bias", &scalar);

                let rotated: Vec<f32> = (0..10).map(|column| special(column + shift)).collect();
                let vector = Problem {
                    bias: Bias::Vector(rotated),
                    ..base.clone()
                };
                assert_problem("vector bias", &vector);
            }
        });
    }
}

/// An input row, a weight row, a bias and the predicate the one output must satisfy.
type IeeeCase<'a> = (&'a [f32], &'a [f32], f32, fn(f32) -> bool);

#[test]
fn nan_and_infinity_publish_the_ieee_result_of_the_chain() {
    for runtime in runtimes() {
        runtime.enter(|| {
            let nan = f32::NAN;
            let inf = f32::INFINITY;

            // (input row, weight row, bias, expected class by predicate).
            let cases: [IeeeCase<'_>; 6] = [
                (&[nan, 1.0], &[1.0, 1.0], 0.0, f32::is_nan),
                (&[inf, 1.0], &[0.0, 1.0], 0.0, f32::is_nan),
                (&[inf, 1.0], &[1.0, 1.0], f32::NEG_INFINITY, f32::is_nan),
                (&[inf, 0.0], &[1.0, 1.0], 1.0, |value| {
                    value == f32::INFINITY
                }),
                (&[1.0, 2.0], &[1.0, 1.0], nan, f32::is_nan),
                (&[1.0, -2.0], &[1.0, 1.0], f32::NEG_INFINITY, |value| {
                    value == f32::NEG_INFINITY
                }),
            ];

            for (input, weight, bias, check) in cases {
                let output = float_tensor(input, &[1, 2])
                    .linear(
                        &float_tensor(weight, &[1, 2]),
                        Some(&float_tensor(&[bias], &[1])),
                    )
                    .unwrap();
                assert!(check(output.to_vec::<f32>().unwrap()[0]), "{input:?}");
            }
        });
    }
}

/// Input, weight and bias forms: `(input shape, weight shape, bias form)`; `None`, scalar or vector.
type Form = (&'static [usize], &'static [usize], Option<bool>);

const FORMS: [Form; 41] = [
    (&[1], &[1], None),
    (&[4], &[4], Some(true)),
    (&[4], &[5, 4], Some(false)),
    (&[1, 1], &[1, 1], Some(false)),
    (&[3, 4], &[4], None),
    (&[1, 3, 4], &[4], Some(true)),
    (&[3, 4], &[5, 4], None),
    (&[3, 4], &[5, 4], Some(true)),
    (&[3, 4], &[5, 4], Some(false)),
    (&[7, 9], &[17, 9], Some(false)),
    (&[6, 8], &[16, 8], Some(false)),
    (&[5, 7], &[15, 7], None),
    (&[2, 3, 4], &[5, 4], Some(false)),
    (&[2, 3, 4], &[4], Some(true)),
    (&[4, 1, 3], &[2, 3], Some(true)),
    (&[1, 33], &[1, 33], Some(false)),
    (&[40, 65], &[3, 65], Some(false)),
    (&[3, 300], &[18, 300], Some(false)),
    (&[1, 4099], &[2, 4099], None),
    (&[2, 2, 1, 3, 1, 2, 2, 1, 3], &[4, 3], Some(false)),
    (&[2, 2, 1, 3, 1, 2, 2, 1, 3], &[3], Some(true)),
    (&[0, 4], &[3, 4], Some(false)),
    (&[1, 0, 4], &[4], Some(true)),
    (&[3, 4], &[0, 4], Some(false)),
    (&[2, 0, 4], &[3, 4], None),
    (&[2, 0], &[3, 0], Some(false)),
    (&[1, 2, 0], &[0], Some(true)),
    (&[0], &[0], Some(true)),
    (&[0], &[3, 0], Some(false)),
    (&[2, 3, 0], &[0, 0], None),
    (&[64, 1], &[64, 1], Some(false)),
    (&[65, 65], &[65, 65], Some(false)),
    // Large enough for a team of four: few rows whose output tiles are claimed, column
    // windows and equal shares of rows on private packs, the fewest rows whose one window
    // a team repays and one row fewer, and leading axes folded into rows.
    (&[4, 96], &[1400, 96], Some(false)),
    (&[9, 80], &[400, 80], Some(false)),
    (&[45, 300], &[67, 300], Some(true)),
    (&[1300, 33], &[7, 33], Some(true)),
    (&[32, 600], &[16, 600], Some(false)),
    (&[31, 600], &[16, 600], None),
    (&[2, 3, 2, 96], &[240, 96], Some(false)),
    (&[3, 1, 2, 96], &[700, 96], None),
    (&[1, 5, 1, 260, 33], &[7, 33], Some(false)),
];

fn form_problem(&(input, weight, bias): &Form, seed: u32) -> Problem {
    let count = |shape: &[usize]| shape.iter().product::<usize>();
    let n = if weight.len() == 1 { 1 } else { weight[0] };
    Problem {
        input: (input.to_vec(), finite(count(input), seed)),
        weight: (weight.to_vec(), finite(count(weight), seed + 1)),
        bias: match bias {
            None => Bias::Absent,
            Some(true) => Bias::Scalar(finite(1, seed + 2)[0]),
            Some(false) => Bias::Vector(finite(n, seed + 3)),
        },
    }
}

#[test]
fn rank_bias_and_empty_forms_match_the_definition_at_every_kernel() {
    let mut reached = BTreeSet::new();
    for runtime in runtimes() {
        runtime.clear_selected_paths();
        runtime.enter(|| {
            for (index, form) in FORMS.iter().enumerate() {
                assert_problem(&format!("form {index}"), &form_problem(form, index as u32));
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
fn nonfinite_operands_in_longer_chains_match_the_definition() {
    for runtime in runtimes() {
        runtime.enter(|| {
            for (index, (input, weight, bias)) in [
                (&[6usize, 17][..], &[9usize, 17][..], Some(false)),
                (&[2, 3, 33], &[33], Some(true)),
                (&[5, 300], &[4, 300], None),
            ]
            .into_iter()
            .enumerate()
            {
                let mut problem = form_problem(&(input, weight, bias), 90 + index as u32);

                // Sparse special values keep most outputs finite and make some nonfinite.
                for (position, value) in problem.input.1.iter_mut().enumerate() {
                    if position % 29 == 3 {
                        *value = special(position / 29);
                    }
                }

                for (position, value) in problem.weight.1.iter_mut().enumerate() {
                    if position % 31 == 7 {
                        *value = special(position / 31 + 2);
                    }
                }

                assert_problem("sparse specials", &problem);
            }
        });
    }
}

#[test]
fn the_empty_contraction_follows_the_addmm_fusion_of_the_bias() {
    let classes: Vec<f32> = (0..SPECIAL.len()).map(special).collect();
    for runtime in runtimes() {
        runtime.enter(|| {
            let weight = Tensor::zeros(&[10, 0]).unwrap();
            let vector_bias = float_tensor(&classes, &[10]);
            let negative_zero = Tensor::scalar(-0.0f32).unwrap();
            let rank2 = Tensor::zeros(&[2, 0]).unwrap();
            let rank3 = Tensor::zeros(&[2, 2, 0]).unwrap();
            let rank1 = Tensor::zeros(&[0]).unwrap();

            let check = |label: &str, output: Tensor, copied: bool, scalar: Option<u32>| {
                for (index, &got) in bits(&output).iter().enumerate() {
                    let class = classes[index % 10].to_bits();
                    let want = match scalar {
                        Some(bias) if copied => bias,
                        Some(bias) => (0.0f32 + f32::from_bits(bias)).to_bits(),
                        None if copied => class,
                        None => (0.0f32 + f32::from_bits(class)).to_bits(),
                    };

                    assert!(same(got, want), "{label}: element {index}: {got:#010x}");
                }
            };

            // LibTorch fuses any bias beside a rank-2 input, and a contiguous vector bias beside
            // a contiguous input, into `addmm`, which copies it: `-0` stays `-0`. Every other form
            // adds the bias to the `+0` of an empty `matmul`: `-0` becomes `+0`.
            let output = rank2.linear(&weight, Some(&vector_bias)).unwrap();
            assert_eq!(output.shape(), &[2, 10]);
            check("rank 2 vector", output, true, None);
            check(
                "rank 2 scalar",
                rank2.linear(&weight, Some(&negative_zero)).unwrap(),
                true,
                Some(0x8000_0000),
            );

            let output = rank3.linear(&weight, Some(&vector_bias)).unwrap();
            assert_eq!(output.shape(), &[2, 2, 10]);
            check("rank 3 vector", output, true, None);
            check(
                "rank 3 scalar",
                rank3.linear(&weight, Some(&negative_zero)).unwrap(),
                false,
                Some(0x8000_0000),
            );

            check(
                "rank 1 vector",
                rank1.linear(&weight, Some(&vector_bias)).unwrap(),
                true,
                None,
            );
            check(
                "rank 1 scalar",
                rank1.linear(&weight, Some(&negative_zero)).unwrap(),
                false,
                Some(0x8000_0000),
            );

            // No bias, and a vector weight (which LibTorch refuses to fuse), give `+0`.
            assert_eq!(bits(&rank2.linear(&weight, None).unwrap()), vec![0; 20]);
            let vector = Tensor::zeros(&[0]).unwrap();
            assert_eq!(
                bits(&rank3.linear(&vector, Some(&negative_zero)).unwrap()),
                vec![0; 4]
            );
            assert_eq!(
                rank2
                    .linear(&vector, Some(&negative_zero))
                    .err()
                    .unwrap()
                    .kind(),
                train_station::ErrorKind::Shape
            );
        });
    }
}
