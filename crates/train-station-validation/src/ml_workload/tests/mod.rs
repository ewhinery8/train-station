//! Tests for workload packing and wire words, plus the workload specs the sibling test files share.

pub(super) mod batch_schedule;
pub(super) mod bce_tests;
pub(super) mod embedding_tests;
pub(super) mod group_norm_tests;
pub(super) mod gru_tests;
pub(super) mod kl_tests;
pub(super) mod lstm_tests;
pub(super) mod pooling;
pub(super) mod prepared_tests;
pub(super) mod regression_tests;
pub(super) mod rmsprop;
pub(super) mod rnn_tests;
pub(super) mod scope;
pub(super) mod transformer_tests;

use train_station::{Bool, Tensor};
use train_station_examples::layers::Activation;
use train_station_examples::layers::pooling::AverageDivisor;
use train_station_examples::optimizers::{AdamWSettings, SgdSettings};

use super::*;

fn mlp(amsgrad: bool, batches: Vec<usize>) -> WorkloadSpec {
    WorkloadSpec {
        steps: 3,
        precision: Precision::F32,
        workload: Workload::Mlp(MlpSpec {
            widths: [3, 4, 2],
            activation: Activation::Gelu,
            batches,
            update_batches: Vec::new(),
            settings: MlpOptimizer::AdamW(AdamWSettings {
                learning_rate: 0.05,
                beta1: 0.9,
                beta2: 0.99,
                epsilon: 1e-6,
                weight_decay: 0.2,
                amsgrad,
            }),
            unused_parameter: true,
            zero_gate: false,
            skip_zero_grad: true,
            adagrad_clock_offset: false,
        }),
    }
}

pub(super) fn mlp_for_scopes(batches: Vec<usize>) -> WorkloadSpec {
    mlp(false, batches)
}

pub(super) fn class_loss_for_scopes() -> WorkloadSpec {
    class_loss()
}

fn class_loss() -> WorkloadSpec {
    WorkloadSpec {
        steps: 3,
        precision: Precision::F32,
        workload: Workload::ClassLoss(ClassSpec {
            batch: 5,
            classes: 3,
            weights: true,
            ignore_index: Some(2),
            smoothing: 0.1,
            settings: SgdSettings {
                learning_rate: 0.5,
                momentum: 0.9,
                nesterov: true,
            },
        }),
    }
}

fn conv(out_channels: usize, groups: usize, stride: usize) -> ConvLayer {
    ConvLayer {
        out_channels,
        kernel: 3,
        stride,
        padding: 1,
        dilation: 2,
        groups,
    }
}

pub(super) fn cnn(divisor: AverageDivisor) -> WorkloadSpec {
    WorkloadSpec {
        steps: 3,
        precision: Precision::F32,
        workload: Workload::Cnn(CnnSpec {
            batch: 2,
            input_channels: 2,
            height: 9,
            width: 8,
            conv1: conv(4, 2, 2),
            max_pool: PoolLayer {
                size: 2,
                step: 1,
                border: 1,
            },
            conv2: conv(4, 4, 1),
            avg_pool: PoolLayer {
                size: 2,
                step: 1,
                border: 1,
            },
            divisor,
            max_dilation: 1,
            max_ceil_mode: false,
            avg_ceil_mode: false,
            divisor_override: None,
            residual: false,
            zero_padded_max: false,
            dropped_pooling_option: None,
            outputs: 3,
            settings: SgdSettings {
                learning_rate: 0.1,
                momentum: 0.9,
                nesterov: true,
            },
        }),
    }
}

/// A residual network: the second convolution preserves the pooled shape.
fn cnn_residual() -> WorkloadSpec {
    let mut spec = cnn(AverageDivisor::ExcludePad);
    let Workload::Cnn(body) = &mut spec.workload else {
        unreachable!()
    };

    body.residual = true;
    body.conv2 = ConvLayer {
        out_channels: 4,
        kernel: 3,
        stride: 1,
        padding: 1,
        dilation: 1,
        groups: 4,
    };
    body.max_pool.border = 0;

    spec
}

pub(super) fn norm(input: NormInput, dropout: bool) -> WorkloadSpec {
    WorkloadSpec {
        steps: 3,
        precision: Precision::F32,
        workload: Workload::Norm(NormSpec {
            batch: 4,
            channels: 3,
            input,
            width: 5,
            eval_rows: 3,
            momentum: 0.1,
            dropout: dropout.then_some(DropoutSpec {
                rate: 0.25,
                seed: 7,
            }),
            settings: SgdSettings {
                learning_rate: 0.1,
                momentum: 0.9,
                nesterov: false,
            },
            biased_variance: false,
            eval_batch_statistics: false,
            rms_final: false,
        }),
    }
}

pub(super) fn transformer(mask: MaskKind, adam: bool, gate: bool) -> WorkloadSpec {
    WorkloadSpec {
        steps: 3,
        precision: Precision::F32,
        workload: Workload::Transformer(TransformerSpec {
            vocabulary: 7,
            width: 4,
            heads: 2,
            hidden: 6,
            batch: 2,
            queries: 3,
            keys: if mask == MaskKind::Explicit { 5 } else { 3 },
            mask,
            tied_output: false,
            table_fault: super::TiedTableFault::None,
            adam,
            settings: AdamWSettings {
                learning_rate: 0.05,
                beta1: 0.9,
                beta2: 0.99,
                epsilon: 1e-3,
                weight_decay: if adam { 0.0 } else { 0.1 },
                amsgrad: !adam,
            },
            zero_gate: gate,
            flip_mask: false,
            mask_after_softmax: false,
            omit_scale: false,
        }),
    }
}

/// The flat normalization workload with `change` applied to its spec.
fn norm_with(change: fn(&mut NormSpec)) -> WorkloadSpec {
    let mut spec = norm(NormInput::Flat { features: 6 }, true);
    let Workload::Norm(body) = &mut spec.workload else {
        unreachable!()
    };
    change(body);
    spec
}

fn b2a_specs() -> Vec<WorkloadSpec> {
    vec![
        cnn_residual(),
        norm_with(|body| body.rms_final = true),
        norm_with(|body| body.dropout = Some(DropoutSpec { rate: 1.0, seed: 7 })),
        cnn(AverageDivisor::IncludePad),
        cnn(AverageDivisor::ExcludePad),
        norm(NormInput::Flat { features: 6 }, true),
        norm(
            NormInput::Spatial {
                height: 3,
                width: 2,
            },
            false,
        ),
        transformer(MaskKind::Causal, true, true),
        transformer(MaskKind::FusedCausal, false, false),
        transformer(MaskKind::Explicit, false, true),
    ]
}

/// Deterministic nonuniform values for every input of `spec`. Running variances are positive
/// and ids lie in the vocabulary.
pub(super) fn inputs(spec: &WorkloadSpec) -> Vec<Tensor> {
    let classes = match &spec.workload {
        Workload::ClassLoss(class) => class.classes,
        Workload::Transformer(transformer) => transformer.vocabulary,
        _ => 1,
    };

    let variance = match &spec.workload {
        Workload::Norm(norm) => Some(norm.parameter_shapes().len() - 1),
        _ => None,
    };

    spec.input_specs()
        .iter()
        .enumerate()
        .map(|(position, input)| {
            let count: usize = input.shape.iter().product();

            match input.element {
                ElementType::Bool => {
                    let values = (0..count).map(|index| Bool::from_bool(index % 5 != 4));
                    Tensor::from_iter(values, &input.shape).unwrap()
                }
                ElementType::F32 if variance == Some(position) => {
                    let values = (0..count).map(|index| 1.0 + (index % 3) as f32 * 0.25);
                    Tensor::from_iter(values, &input.shape).unwrap()
                }
                ElementType::F32 => {
                    let values = (0..count).map(|index| ((index * 37 % 101) as f32 - 50.0) / 60.0);
                    Tensor::from_iter(values, &input.shape).unwrap()
                }
                ElementType::I64 => {
                    let values = (0..count).map(|index| (index % classes) as i64);
                    Tensor::from_iter(values, &input.shape).unwrap()
                }
            }
        })
        .collect()
}

pub(super) fn words(spec: &WorkloadSpec) -> GraphWords {
    GraphWords::decode(&words_to_bytes(&spec.to_words().unwrap())).unwrap()
}

#[test]
fn pack_length_equals_layout_total_and_replays_bitwise() {
    for spec in [mlp(false, vec![4]), mlp(true, vec![2, 3]), class_loss()] {
        let data = inputs(&spec);
        let first = pack(&spec, &data).unwrap();
        assert_eq!(first.len(), spec.pack_len());
        assert!(first.iter().all(|value| value.is_finite()));
        let second = pack(&spec, &inputs(&spec)).unwrap();
        assert_eq!(first, second, "a replay must be bitwise identical");
    }
}

#[test]
fn b2a_packs_have_the_layout_length_replay_bitwise_and_are_finite() {
    for spec in b2a_specs() {
        let first = pack(&spec, &inputs(&spec)).unwrap();
        assert_eq!(first.len(), spec.pack_len(), "{:?}", spec.workload);
        assert!(first.iter().all(|value| value.is_finite()));
        assert_eq!(first, pack(&spec, &inputs(&spec)).unwrap());
        let total: usize = spec.layout().iter().map(|segment| segment.len).sum();
        assert_eq!(total, first.len());
    }
}

#[test]
fn inference_leaves_the_running_statistics_alone_and_the_gate_gradient_is_zero() {
    let spec = norm(NormInput::Flat { features: 6 }, true);
    let values = pack(&spec, &inputs(&spec)).unwrap();
    let layout = spec.layout();
    let find = |step, name: &str| {
        let mut offset = 0;
        for segment in &layout {
            if segment.step == step && segment.name == name {
                return values[offset..offset + segment.len].to_vec();
            }
            offset += segment.len;
        }

        panic!("segment {name} of step {step}");
    };

    assert_eq!(find(2, "running_mean"), find(3, "eval_running_mean"));
    assert_eq!(
        find(2, "running_variance"),
        find(3, "eval_running_variance")
    );
    assert_ne!(find(0, "running_mean"), find(2, "running_mean"));

    let spec = transformer(MaskKind::Causal, true, true);
    let values = pack(&spec, &inputs(&spec)).unwrap();
    let mut offset = 0;
    let mut gates = Vec::new();

    for segment in spec.layout() {
        if segment.name == "gate" && segment.group == Group::Gradient {
            gates.push(values[offset..offset + segment.len].to_vec());
        }
        offset += segment.len;
    }

    assert_eq!(gates[0], vec![1.0; GATE_LENGTH]);
    assert_eq!(gates[2], vec![0.0; GATE_LENGTH], "present and exactly zero");
}

#[test]
fn b2a_words_round_trip_and_the_candidate_refuses_reference_only_attributes() {
    for spec in b2a_specs() {
        let decoded = Request::decode(&words(&spec)).unwrap();
        assert_eq!(decoded, Request::Run(Box::new(spec.clone())));

        let good = spec.to_words().unwrap();
        for cut in [3, 7, 8, good.len() - 1] {
            let bytes = words_to_bytes(&good[..cut]);
            let decoded = GraphWords::decode(&bytes).and_then(|words| Request::decode(&words));
            assert!(decoded.is_err(), "truncation to {cut} words must fail");
        }

        let mut long = good.clone();
        long.push(0);
        assert!(Request::decode(&GraphWords::decode(&words_to_bytes(&long)).unwrap()).is_err());
    }

    let mut biased = norm(NormInput::Flat { features: 6 }, false);
    let Workload::Norm(body) = &mut biased.workload else {
        unreachable!()
    };
    body.biased_variance = true;

    assert_eq!(
        Request::decode(&words(&biased)).unwrap(),
        Request::Run(Box::new(biased.clone()))
    );
    assert!(Session::new(&biased, &inputs(&biased)).is_err());

    let mut flipped = transformer(MaskKind::Causal, true, false);
    let Workload::Transformer(body) = &mut flipped.workload else {
        unreachable!()
    };
    body.flip_mask = true;
    assert!(Session::new(&flipped, &inputs(&flipped)).is_err());

    for change in [
        (|body: &mut TransformerSpec| body.mask_after_softmax = true) as fn(&mut TransformerSpec),
        |body| body.omit_scale = true,
    ] {
        let mut planted = transformer(MaskKind::Causal, true, false);
        let Workload::Transformer(body) = &mut planted.workload else {
            unreachable!()
        };
        change(body);

        assert_eq!(
            Request::decode(&words(&planted)).unwrap(),
            Request::Run(Box::new(planted.clone()))
        );
        assert!(Session::new(&planted, &inputs(&planted)).is_err());
    }

    let mut zero_padded = cnn(AverageDivisor::IncludePad);
    let Workload::Cnn(body) = &mut zero_padded.workload else {
        unreachable!()
    };
    body.zero_padded_max = true;

    assert_eq!(
        Request::decode(&words(&zero_padded)).unwrap(),
        Request::Run(Box::new(zero_padded.clone()))
    );
    assert!(Session::new(&zero_padded, &inputs(&zero_padded)).is_err());

    // A geometry that does not fit, a wrong optimizer and a foreign flag are malformed.
    let mut wrong_optimizer = cnn(AverageDivisor::IncludePad).to_words().unwrap();
    wrong_optimizer[5] = 2;
    assert!(
        Request::decode(&GraphWords::decode(&words_to_bytes(&wrong_optimizer)).unwrap()).is_err()
    );
    let mut foreign = cnn(AverageDivisor::IncludePad).to_words().unwrap();
    foreign[6] |= 1;
    assert!(Request::decode(&GraphWords::decode(&words_to_bytes(&foreign)).unwrap()).is_err());
    let mut oversized = cnn(AverageDivisor::IncludePad).to_words().unwrap();
    oversized[9] = 1; // height 1: the first window does not fit
    assert!(Request::decode(&GraphWords::decode(&words_to_bytes(&oversized)).unwrap()).is_err());
}

#[test]
fn words_round_trip_and_malformed_attributes_are_rejected() {
    for spec in [mlp(true, vec![2, 3]), class_loss()] {
        assert_eq!(
            Request::decode(&words(&spec)).unwrap(),
            Request::Run(Box::new(spec))
        );
    }

    let good = mlp(false, vec![4]).to_words().unwrap();
    for cut in [1, 2, 3, 6, good.len() - 1] {
        let bytes = words_to_bytes(&good[..cut]);
        let decoded = GraphWords::decode(&bytes).and_then(|words| Request::decode(&words));
        assert!(decoded.is_err(), "truncation to {cut} words must fail");
    }

    let mut long = good.clone();
    long.push(0);
    assert!(Request::decode(&GraphWords::decode(&words_to_bytes(&long)).unwrap()).is_err());

    for (index, word) in [(1, ABI + 1), (2, 9), (3, 2), (4, 2), (6, 64)] {
        let mut bad = good.clone();
        bad[index] = word;
        let words = GraphWords::decode(&words_to_bytes(&bad)).unwrap();
        assert!(Request::decode(&words).is_err(), "word {index} = {word}");
    }

    let ping = GraphWords::decode(&words_to_bytes(&ping_words())).unwrap();
    assert_eq!(Request::decode(&ping).unwrap(), Request::Ping);
}

#[test]
fn the_candidate_has_no_f64_shadow_and_checks_its_inputs() {
    let mut spec = mlp(false, vec![4]);
    spec.precision = Precision::F64Shadow;
    assert!(Session::new(&spec, &inputs(&spec)).is_err());

    let spec = mlp(false, vec![4]);
    let mut data = inputs(&spec);
    data.pop();
    assert!(Session::new(&spec, &data).is_err());

    let mut data = inputs(&spec);
    data[0] = Tensor::zeros(&[1]).unwrap();
    assert!(Session::new(&spec, &data).is_err());
}

#[test]
fn the_ping_answers_the_wire_revision() {
    let ping = GraphWords::decode(&words_to_bytes(&ping_words())).unwrap();
    let answer = apply(&ping, &[]).unwrap();
    assert_eq!(answer.to_vec::<f32>().unwrap(), vec![ABI as f32]);
}
