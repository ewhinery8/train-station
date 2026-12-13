//! Tests for the embedding workload.

use train_station::runtime::{CpuExecutionOptions, CpuThreading};
use train_station::{Bool, BuiltinCpuProvider, Runtime, Tensor};

use super::super::{Session, pack};
use crate::ml_workload::{
    EmbeddingFault, EmbeddingSpec, Precision, Request, Workload, WorkloadSpec,
};

pub(in super::super) fn embedding_spec(product: bool) -> WorkloadSpec {
    WorkloadSpec {
        steps: 4,
        precision: Precision::F32,
        workload: Workload::Embedding(EmbeddingSpec {
            one_hot_product: product,
            masked: true,
            fault: EmbeddingFault::None,
        }),
    }
}

fn inputs(spec: &WorkloadSpec) -> Vec<Tensor> {
    let mut inputs = vec![
        Tensor::from_iter((0..15).map(|index| index as f32 * 0.125), &[5, 3]).unwrap(),
        Tensor::from_iter([2.0f32, -3.0], &[2]).unwrap(),
    ];

    for step in 0..spec.steps {
        let mask = if step == 1 {
            [false; 6]
        } else {
            [false, true, true, true, false, true]
        };
        inputs.extend([
            Tensor::from_iter([0i64, 1, 1, 3, 0, 3], &[2, 3]).unwrap(),
            Tensor::from_iter(mask.map(Bool::from_bool), &[2, 3, 1]).unwrap(),
            Tensor::from_iter(
                (0..18).map(|index| (index as f32 % 5.0 - 2.0) * 0.25),
                &[2, 3, 3],
            )
            .unwrap(),
        ]);
    }

    inputs
}

#[test]
fn embedding_wire_rejects_stale_options_faults_and_noninteger_labels() {
    for product in [false, true] {
        let spec = embedding_spec(product);
        assert_eq!(
            Request::decode(&crate::ml_workload::tests::words(&spec)).unwrap(),
            Request::Run(Box::new(spec.clone()))
        );

        let inputs = inputs(&spec);
        assert_eq!(pack(&spec, &inputs).unwrap().len(), spec.pack_len());
        assert!(inputs.iter().all(|input| input.grad().is_none()));

        for (index, invalid) in [
            (1, super::super::ABI - 1),
            (5, 1),
            (6, 1),
            (7, 2),
            (8, 2),
            (9, 4),
        ] {
            let mut words = spec.to_words().unwrap();
            words[index] = invalid;
            let words =
                crate::contract::GraphWords::decode(&super::super::words_to_bytes(&words)).unwrap();
            assert!(Request::decode(&words).is_err());
        }

        let mut wrong = inputs.clone();
        wrong[2] = Tensor::from_iter([0.0f32; 6], &[2, 3]).unwrap();
        assert!(Session::new(&spec, &wrong).is_err());
        wrong[2] = Tensor::from_iter([0i64, 1, 1, 3, 0, 16_777_217], &[2, 3]).unwrap();
        assert!(pack(&spec, &wrong).is_err());
        assert!(Session::new(&spec, &inputs[..inputs.len() - 1]).is_err());

        for fault in [
            EmbeddingFault::OmitMask,
            EmbeddingFault::NormalizeFrequency,
            EmbeddingFault::ShiftOneHot,
        ] {
            let mut fault_spec = spec.clone();
            let Workload::Embedding(body) = &mut fault_spec.workload else {
                unreachable!()
            };
            body.fault = fault;
            assert_eq!(
                Request::decode(&crate::ml_workload::tests::words(&fault_spec)).unwrap(),
                Request::Run(Box::new(fault_spec.clone()))
            );
            assert!(Session::new(&fault_spec, &inputs).is_err());
        }

        let mut shadow = spec.clone();
        shadow.precision = Precision::F64Shadow;
        assert!(Session::new(&shadow, &inputs).is_err());
    }
}

#[test]
fn embedding_sessions_retire_and_replay_under_worker_and_caller_only_policies() {
    let run = |options| {
        let runtime = Runtime::builder()
            .cpu_execution(options)
            .install(BuiltinCpuProvider)
            .unwrap()
            .build()
            .unwrap();

        runtime.enter(|| {
            let spec = embedding_spec(false);
            let inputs = inputs(&spec);

            let live = runtime.memory_stats().requested_live_bytes();
            let expected = pack(&spec, &inputs).unwrap();
            assert_eq!(expected, pack(&embedding_spec(true), &inputs).unwrap());
            assert_eq!(runtime.memory_stats().requested_live_bytes(), live);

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

            drop(inputs);
            assert_eq!(runtime.memory_stats().requested_live_bytes(), 0);
            expected.into_iter().map(f32::to_bits).collect::<Vec<_>>()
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
