//! Nonuniform seeded half activation checks. The oracle uses the independent half
//! codec, host F64 transcendental functions and the declared intermediate roundings.

use train_station::runtime::{CpuExecutionOptions, CpuFeatures, CpuThreading};
use train_station::{BackwardOptions, Bf16, BuiltinCpuProvider, F16, Runtime, Tensor};

use super::super::{decode, encode, operand, packed};
use crate::Fixture;
use crate::correctness::oracle::{
    gelu_erf_f64, gelu_erf_grad_f64, gelu_tanh_f64, gelu_tanh_grad_f64, libm_erf, libm_erfc,
    sigmoid_f64, silu_f64,
};
use crate::worker::process::encode_tensor_bytes;
use crate::worker::{CandidateCall, CandidateRegistry, EncodedTensor};

#[derive(Clone, Copy, Debug, Eq, PartialEq, Hash)]
enum Form {
    Erf,
    Erfc,
    Sigmoid,
    Silu,
    Relu,
    GeluErf,
    GeluTanh,
    LeakyRelu,
}

const FORMS: [Form; 8] = [
    Form::Erf,
    Form::Erfc,
    Form::Sigmoid,
    Form::Silu,
    Form::Relu,
    Form::GeluErf,
    Form::GeluTanh,
    Form::LeakyRelu,
];
const SLOPE: f64 = 0.1;

fn rounded(value: f32, brain: bool) -> f32 {
    decode(encode(f64::from(value), brain), brain) as f32
}

impl Form {
    #[inline]
    const fn family(self) -> &'static str {
        match self {
            Self::Erf => "erf",
            Self::Erfc => "erfc",
            Self::Sigmoid => "sigmoid",
            Self::Silu => "silu",
            Self::Relu => "relu",
            Self::GeluErf | Self::GeluTanh => "gelu",
            Self::LeakyRelu => "leaky_relu",
        }
    }

    fn attributes(self) -> Vec<u8> {
        match self {
            Self::GeluErf => vec![0],
            Self::GeluTanh => vec![1],
            Self::LeakyRelu => SLOPE.to_le_bytes().to_vec(),
            _ => vec![],
        }
    }

    fn value(self, input: f32) -> f32 {
        let value = f64::from(input);

        match self {
            Self::Erf => libm_erf(value) as f32,
            Self::Erfc => libm_erfc(value) as f32,
            Self::Sigmoid => sigmoid_f64(value) as f32,
            Self::Silu => silu_f64(value) as f32,
            Self::Relu => {
                if input < 0.0 {
                    0.0
                } else {
                    input
                }
            }
            Self::GeluErf => gelu_erf_f64(value) as f32,
            Self::GeluTanh => gelu_tanh_f64(value) as f32,
            Self::LeakyRelu => {
                if input > 0.0 {
                    input
                } else {
                    input * SLOPE as f32
                }
            }
        }
    }

    fn gradient(self, input: f32, seed: f32, brain: bool) -> f32 {
        let round = |value| rounded(value, brain);

        match self {
            Self::Erf | Self::Erfc => {
                let square = round(input * input);
                let exponential = round((-f64::from(square)).exp() as f32);
                let scale = std::f64::consts::FRAC_2_SQRT_PI as f32;
                let scale = if self == Self::Erfc { -scale } else { scale };

                round(round(exponential * scale) * seed)
            }
            Self::Sigmoid => {
                let output = round(self.value(input));

                if brain {
                    round(seed * (1.0 - output) * output)
                } else {
                    round(round(seed * round(1.0 - output)) * output)
                }
            }
            Self::Silu => {
                let exponential = (-f64::from(input)).exp() as f32;
                let sigmoid = 1.0 / (1.0 + exponential);

                round(seed * sigmoid * (1.0 + input * (1.0 - sigmoid)))
            }
            Self::Relu => {
                if input <= 0.0 {
                    0.0
                } else {
                    seed
                }
            }
            Self::GeluErf => round(gelu_erf_grad_f64(f64::from(input), f64::from(seed)) as f32),
            Self::GeluTanh => round(gelu_tanh_grad_f64(f64::from(input), f64::from(seed)) as f32),
            Self::LeakyRelu => round(if input > 0.0 {
                seed
            } else {
                seed * SLOPE as f32
            }),
        }
    }
}

#[derive(Debug)]
struct Row {
    form: Form,
    brain: bool,
    fixture: Fixture,
    seeds: Vec<f32>,
    forward: EncodedTensor,
    gradient: EncodedTensor,
}

impl Row {
    fn new(form: Form, brain: bool) -> Self {
        // The GELU grid retains the existing native parity region. Its deep
        // negative cancellation tails have separate mathematical-accuracy gates.
        let mut values = if matches!(form, Form::GeluErf | Form::GeluTanh) {
            vec![
                -0.375,
                -0.25,
                -0.125,
                -0.0,
                0.0,
                2.0f32.powi(-24),
                2.0f32.powi(-14),
                0.25,
                0.5,
                0.75,
                1.0,
                1.25,
                1.5,
                2.0,
                2.5,
                3.0,
                3.25,
            ]
        } else {
            vec![
                -8.0,
                -4.0,
                -2.0,
                -1.0,
                -0.5,
                -0.25,
                -0.0,
                0.0,
                2.0f32.powi(-24),
                2.0f32.powi(-14),
                0.25,
                0.5,
                1.0,
                2.0,
                4.0,
                8.0,
                12.0,
            ]
        };

        if form == Form::Erf {
            // ATen's half erf approximation has a documented tiny-input
            // conflict; retain the existing native parity domain here.
            values[8] = 0.375;
            values[9] = 0.75;
        }

        let values: Vec<_> = values
            .into_iter()
            .map(|value| rounded(value, brain))
            .collect();
        let shape = [values.len()];
        let seeds: Vec<_> = (0..values.len())
            .map(|index| [-2.0, -0.5, 0.25, 1.0, 2.0, -1.0, 0.5, -0.25][index % 8])
            .collect();

        let (base, tensor) = operand("input", &values, &shape, (brain, false));
        let forward: Vec<_> = values.iter().map(|&value| form.value(value)).collect();
        let gradient: Vec<_> = values
            .iter()
            .zip(&seeds)
            .map(|(&value, &seed)| form.gradient(value, seed, brain))
            .collect();

        Self {
            form,
            brain,
            fixture: Fixture::new(vec![base], vec![tensor]),
            seeds,
            forward: packed(&forward, &shape, brain, false),
            gradient: packed(&gradient, &shape, brain, false),
        }
    }

    fn seed_tensor(&self) -> Tensor {
        if self.brain {
            Tensor::from_slice(
                &self
                    .seeds
                    .iter()
                    .map(|&seed| Bf16::from_bits(encode(f64::from(seed), true)))
                    .collect::<Vec<_>>(),
            )
            .unwrap()
        } else {
            Tensor::from_slice(
                &self
                    .seeds
                    .iter()
                    .map(|&seed| F16::from_bits(encode(f64::from(seed), false)))
                    .collect::<Vec<_>>(),
            )
            .unwrap()
        }
    }
}

fn candidate(
    registry: &CandidateRegistry,
    runtime: &Runtime,
    row: &Row,
) -> (EncodedTensor, EncodedTensor) {
    runtime.enter(|| {
        let inputs = row.fixture.import().unwrap();
        let outputs = registry
            .invoke(CandidateCall {
                name: row.form.family(),
                version: "1.0.0",
                attributes: &row.form.attributes(),
                inputs: &inputs,
            })
            .unwrap();
        let shape: Vec<_> = outputs[0].shape().iter().map(|&dim| dim as u64).collect();
        let forward = EncodedTensor::new(shape.clone(), encode_tensor_bytes(&outputs[0]).unwrap());

        outputs[0]
            .backward_with(BackwardOptions::new().with_seed(row.seed_tensor()))
            .unwrap();
        let gradient = inputs[0].grad().unwrap();

        assert_eq!(
            gradient.dtype().name(),
            if row.brain { "bf16" } else { "f16" }
        );

        (
            forward,
            EncodedTensor::new(shape, encode_tensor_bytes(&gradient).unwrap()),
        )
    })
}

fn runtime(features: CpuFeatures) -> Runtime {
    Runtime::builder()
        .cpu_features(features)
        .cpu_execution(CpuExecutionOptions::new().with_threading(CpuThreading::CallerOnly))
        .install(BuiltinCpuProvider)
        .unwrap()
        .build()
        .unwrap()
}

fn runtimes() -> Vec<(&'static str, Runtime)> {
    let host = CpuFeatures::detect();
    let mut result = vec![("scalar", runtime(CpuFeatures::none()))];

    if host.sse2() {
        result.push(("sse2", runtime(CpuFeatures::none().with_sse2(true))));
    }
    if host.avx2() && host.fma() {
        result.push((
            "avx2",
            runtime(
                CpuFeatures::none()
                    .with_sse2(true)
                    .with_avx2(true)
                    .with_fma(true),
            ),
        ));
    }

    result
}

#[test]
fn nonuniform_half_activation_vjps_match_staged_oracles_on_every_isa() {
    let registry = CandidateRegistry::seed().unwrap();
    let mut rows_checked = 0;

    for brain in [false, true] {
        for form in FORMS {
            let row = Row::new(form, brain);
            let mut baseline = None;

            assert!(row.seeds.windows(2).all(|pair| pair[0] != pair[1]));
            for (isa, runtime) in runtimes() {
                let (forward, gradient) = candidate(&registry, &runtime, &row);

                assert_eq!(forward, row.forward, "{form:?} brain={brain} {isa} forward");
                assert_eq!(gradient, row.gradient, "{form:?} brain={brain} {isa} VJP");

                let actual = (forward, gradient);

                if let Some(expected) = &baseline {
                    assert_eq!(&actual, expected, "{form:?} brain={brain} {isa} bits");
                } else {
                    baseline = Some(actual);
                }
            }

            rows_checked += 1;
        }
    }

    assert_eq!(rows_checked, 16);
}

#[cfg(feature = "libtorch-reference")]
#[test]
fn nonuniform_half_activation_native_vjps_match_the_same_staged_oracles() {
    use crate::worker::{
        CaseRequest, GradSlot, ProtocolLimits, RunKind, WorkerOutcome, probe_native_case,
    };

    let mut rows_checked = 0;

    for brain in [false, true] {
        for form in FORMS {
            let row = Row::new(form, brain);
            // Native wire seeds are F32/F64. These dyadic values are exactly
            // representable in both half types, matching seed_tensor's values.
            let seed = packed(&row.seeds, &[row.seeds.len()], brain, true);
            let request = CaseRequest::new(
                format!("nonuniform-{form:?}-{brain}"),
                (form.family(), "1.0.0"),
                (form.attributes(), row.fixture.encode().unwrap()),
            )
            .with_run_kind(RunKind::Vjp)
            .with_seed(seed);
            let outcome = probe_native_case(&request, ProtocolLimits::DEFAULT).unwrap();
            let WorkerOutcome::Checked { outputs, grads, .. } = outcome else {
                panic!("native {form:?} brain={brain} did not return a checked VJP");
            };

            assert_eq!(
                outputs,
                [row.forward],
                "native {form:?} brain={brain} forward"
            );
            assert_eq!(
                grads,
                [GradSlot::Defined(row.gradient)],
                "native {form:?} brain={brain} VJP"
            );
            rows_checked += 1;
        }
    }

    assert_eq!(rows_checked, 16);
}
