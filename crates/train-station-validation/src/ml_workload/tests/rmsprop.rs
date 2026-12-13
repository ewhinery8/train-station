//! Tests for the multilayer-perceptron workload with the RMSprop and Adagrad optimizers.

use train_station::runtime::{CpuExecutionOptions, CpuThreading};
use train_station::{BuiltinCpuProvider, Runtime, Tensor};
use train_station_examples::layers::Activation;
use train_station_examples::optimizers::{AdagradSettings, RmsPropSettings};

use super::super::{Session, pack};
use crate::ml_workload::{
    Group, MlpOptimizer, MlpSpec, Precision, Request, Workload, WorkloadSpec,
};

fn spec(options: usize) -> WorkloadSpec {
    WorkloadSpec {
        steps: 4,
        precision: Precision::F32,
        workload: Workload::Mlp(MlpSpec {
            widths: [3, 4, 2],
            activation: Activation::Relu,
            batches: vec![2, 3],
            update_batches: Vec::new(),
            settings: MlpOptimizer::RmsProp(RmsPropSettings {
                learning_rate: 0.02,
                alpha: 0.8,
                epsilon: 0.1,
                weight_decay: if options & 1 != 0 { 0.2 } else { 0.0 },
                momentum: if options & 2 != 0 { 0.6 } else { 0.0 },
                centered: options & 4 != 0,
            }),
            unused_parameter: true,
            zero_gate: true,
            skip_zero_grad: false,
            adagrad_clock_offset: false,
        }),
    }
}

fn check_wire_and_states(spec: fn(usize) -> WorkloadSpec) {
    for options in 0..8 {
        let spec = spec(options);
        assert_eq!(
            Request::decode(&crate::ml_workload::tests::words(&spec)).unwrap(),
            Request::Run(Box::new(spec.clone()))
        );

        let values = pack(&spec, &crate::ml_workload::tests::inputs(&spec)).unwrap();
        assert_eq!(values.len(), spec.pack_len());
        assert!(values.iter().all(|value| value.is_finite()));

        let mut offset = 0;
        for segment in spec.layout() {
            let slice = &values[offset..offset + segment.len];
            offset += segment.len;

            if segment.group == Group::Flags {
                assert_eq!(slice, [1.0, 1.0, 1.0, 1.0, 0.0, 1.0]);
            } else if segment.group == Group::Count {
                assert_eq!(
                    slice,
                    [if segment.name == "unused" {
                        0.0
                    } else {
                        (segment.step + 1) as f32
                    }]
                );
            } else if segment.name == "unused" && segment.group != Group::Parameter {
                let Workload::Mlp(mlp) = &spec.workload else {
                    unreachable!()
                };

                let initial = match mlp.settings {
                    MlpOptimizer::Adagrad(settings) if segment.group == Group::SecondMoment => {
                        settings.initial_accumulator_value
                    }
                    _ => 0.0,
                };

                assert!(slice.iter().all(|value| *value == initial));
            } else if segment.name == "gate" && segment.group == Group::Gradient {
                assert_eq!(slice, [f32::from(segment.step < 2); 3]);
            }
        }
    }
}

fn check_sessions(spec: fn(usize) -> WorkloadSpec) {
    let run = |options| {
        let runtime = Runtime::builder()
            .cpu_execution(options)
            .install(BuiltinCpuProvider)
            .unwrap()
            .build()
            .unwrap();

        runtime.enter(|| {
            let spec = spec(7);
            let inputs = crate::ml_workload::tests::inputs(&spec);

            let baseline = runtime.memory_stats().requested_live_bytes();
            let expected = pack(&spec, &inputs).unwrap();
            assert_eq!(runtime.memory_stats().requested_live_bytes(), baseline);

            for _ in 0..4 {
                let mut session = Session::new(&spec, &inputs).unwrap();
                let mut trace = Vec::new();
                for _ in 0..4 {
                    trace.extend(session.update().unwrap());
                }

                assert!(session.update().is_err());
                drop(session);
                assert_eq!(trace, expected);
                assert_eq!(runtime.memory_stats().requested_live_bytes(), baseline);
            }

            let mut invalid = inputs.clone();
            invalid[0] = Tensor::zeros(&[1]).unwrap();
            let before = runtime.memory_stats().requested_live_bytes();
            assert!(Session::new(&spec, &invalid).is_err());
            assert_eq!(runtime.memory_stats().requested_live_bytes(), before);

            drop(invalid);
            drop(inputs);
            assert_eq!(runtime.memory_stats().requested_live_bytes(), 0);

            expected.into_iter().map(f32::to_bits).collect::<Vec<_>>()
        })
    };

    let serial = run(CpuExecutionOptions::new().with_max_workers(1));
    assert_eq!(serial, run(CpuExecutionOptions::new().with_max_workers(4)));
    assert_eq!(
        serial,
        run(CpuExecutionOptions::new()
            .with_max_workers(4)
            .with_threading(CpuThreading::CallerOnly))
    );
}

fn adagrad_spec(options: usize) -> WorkloadSpec {
    let mut spec = spec(options);
    let Workload::Mlp(mlp) = &mut spec.workload else {
        unreachable!()
    };
    mlp.settings = MlpOptimizer::Adagrad(AdagradSettings {
        learning_rate: 0.02,
        lr_decay: if options & 2 != 0 { 0.3 } else { 0.0 },
        initial_accumulator_value: if options & 4 != 0 { 0.4 } else { 0.0 },
        weight_decay: if options & 1 != 0 { 0.2 } else { 0.0 },
        epsilon: 0.1,
    });

    spec
}

#[test]
fn rmsprop_wire_layout_absent_and_present_zero_states_cover_all_options() {
    check_wire_and_states(spec);
}

#[test]
fn rmsprop_sessions_release_state_and_replay_under_caller_only_and_worker_limits() {
    check_sessions(spec);
}

#[test]
fn adagrad_wire_layout_absent_and_present_zero_states_cover_all_options() {
    check_wire_and_states(adagrad_spec);

    let mut spec = adagrad_spec(7);
    let Workload::Mlp(mlp) = &mut spec.workload else {
        unreachable!()
    };
    mlp.adagrad_clock_offset = true;

    assert_eq!(
        Request::decode(&crate::ml_workload::tests::words(&spec)).unwrap(),
        Request::Run(Box::new(spec.clone()))
    );
    assert!(Session::new(&spec, &crate::ml_workload::tests::inputs(&spec)).is_err());

    let mut words = spec.to_words().unwrap();
    words[5] = super::super::spec::OPTIMIZER_RMSPROP;
    let words = crate::contract::GraphWords::decode(&super::super::words_to_bytes(&words)).unwrap();
    assert!(Request::decode(&words).is_err());
}

#[test]
fn adagrad_sessions_release_state_and_replay_under_caller_only_and_worker_limits() {
    check_sessions(adagrad_spec);
}
