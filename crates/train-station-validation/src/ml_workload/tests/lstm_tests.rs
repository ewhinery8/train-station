//! Tests for the LSTM workload.

use train_station::runtime::{CpuExecutionOptions, CpuThreading};
use train_station::{BuiltinCpuProvider, Runtime, Tensor};

use super::super::{Session, pack};
use crate::ml_workload::{LstmFault, LstmSpec, Precision, Request, Workload, WorkloadSpec};

pub(in super::super) fn spec(truncated: bool) -> WorkloadSpec {
    WorkloadSpec {
        steps: 4,
        precision: Precision::F32,
        workload: Workload::Lstm(LstmSpec {
            truncated,
            fault: LstmFault::None,
            native_cell: false,
        }),
    }
}

fn inputs(spec: &WorkloadSpec) -> Vec<Tensor> {
    spec.input_specs()
        .iter()
        .enumerate()
        .map(|(index, input)| {
            Tensor::from_iter(
                (0..input.shape.iter().product::<usize>())
                    .map(|position| ((position + index) % 7) as f32 * 0.125),
                &input.shape,
            )
            .unwrap()
        })
        .collect()
}

#[test]
fn lstm_wire_and_input_boundaries_are_enforced() {
    let spec = spec(true);
    assert_eq!(
        Request::decode(&crate::ml_workload::tests::words(&spec)).unwrap(),
        Request::Run(Box::new(spec.clone()))
    );

    let inputs = inputs(&spec);
    assert_eq!(pack(&spec, &inputs).unwrap().len(), spec.pack_len());

    for (index, invalid) in [
        (1, super::super::ABI - 1),
        (5, 1),
        (6, 1),
        (7, 2),
        (8, 6),
        (9, 2),
    ] {
        let mut words = spec.to_words().unwrap();
        words[index] = invalid;
        let words =
            crate::contract::GraphWords::decode(&super::super::words_to_bytes(&words)).unwrap();
        assert!(Request::decode(&words).is_err());
    }

    assert!(Session::new(&spec, &inputs[..inputs.len() - 1]).is_err());

    let mut wrong = inputs.clone();
    wrong[3] = Tensor::from_iter([0i64; 4], &[2, 2]).unwrap();
    assert!(Session::new(&spec, &wrong).is_err());
    wrong[3] = Tensor::zeros(&[4]).unwrap();
    assert!(Session::new(&spec, &wrong).is_err());

    for fault in [
        LstmFault::OmitDetach,
        LstmFault::ExtraDetach,
        LstmFault::SwapInputForget,
        LstmFault::HiddenOnlyDetach,
        LstmFault::CellOnlyDetach,
    ] {
        let mut changed = spec.clone();
        let Workload::Lstm(body) = &mut changed.workload else {
            unreachable!()
        };
        body.fault = fault;
        assert_eq!(
            Request::decode(&crate::ml_workload::tests::words(&changed)).unwrap(),
            Request::Run(Box::new(changed.clone()))
        );
        assert!(Session::new(&changed, &inputs).is_err());
    }

    let mut control = spec.clone();
    let Workload::Lstm(body) = &mut control.workload else {
        unreachable!()
    };
    body.native_cell = true;
    assert!(Session::new(&control, &inputs).is_err());

    let mut shadow = spec;
    shadow.precision = Precision::F64Shadow;
    assert!(Session::new(&shadow, &inputs).is_err());
}

#[test]
fn lstm_sessions_replay_retire_and_preserve_worker_bits() {
    let run = |options| {
        let runtime = Runtime::builder()
            .cpu_execution(options)
            .install(BuiltinCpuProvider)
            .unwrap()
            .build()
            .unwrap();

        runtime.enter(|| {
            let mut bits = Vec::new();

            for truncated in [false, true] {
                let spec = spec(truncated);
                let inputs = inputs(&spec);
                let live = runtime.memory_stats().requested_live_bytes();
                let expected = pack(&spec, &inputs).unwrap();

                for _ in 0..3 {
                    let mut session = Session::new(&spec, &inputs).unwrap();
                    let mut trace = Vec::new();

                    for _ in 0..spec.steps {
                        trace.extend(session.update().unwrap());
                    }

                    assert!(session.update().is_err());
                    drop(session);
                    assert_eq!(trace, expected);
                    assert!(inputs.iter().all(|input| input.grad().is_none()));
                    assert_eq!(runtime.memory_stats().requested_live_bytes(), live);
                }

                let mut offset = 0;
                for segment in spec.layout() {
                    if segment.name == "input_flags" {
                        let flags = if truncated {
                            [0.0, 0.0, 0.0, 0.0, 1.0, 1.0]
                        } else {
                            [1.0; 6]
                        };
                        assert_eq!(expected[offset..offset + 6], flags);
                    }

                    if truncated
                        && matches!(
                            segment.name.as_str(),
                            "initial_hidden" | "initial_cell" | "input1" | "input2"
                        )
                    {
                        assert!(
                            expected[offset..offset + segment.len]
                                .iter()
                                .all(|value| *value == 0.0)
                        );
                    }
                    offset += segment.len;
                }

                bits.extend(expected.into_iter().map(f32::to_bits));
                drop(inputs);
                assert_eq!(runtime.memory_stats().requested_live_bytes(), 0);
            }
            bits
        })
    };

    let single = run(CpuExecutionOptions::new().with_max_workers(1));
    assert_eq!(single, run(CpuExecutionOptions::new().with_max_workers(4)));
    assert_eq!(
        single,
        run(CpuExecutionOptions::new()
            .with_max_workers(4)
            .with_threading(CpuThreading::CallerOnly))
    );
}
