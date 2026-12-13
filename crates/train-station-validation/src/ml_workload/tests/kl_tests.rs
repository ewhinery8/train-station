//! Tests for the KL-divergence workload.

use train_station::runtime::{CpuExecutionOptions, CpuThreading};
use train_station::{BuiltinCpuProvider, Runtime, Tensor};

use super::super::{Session, pack};
use crate::ml_workload::{
    KlFault, KlReduction, KlSpec, Precision, Request, Workload, WorkloadSpec,
};

pub(in super::super) fn spec(reduction: KlReduction) -> WorkloadSpec {
    WorkloadSpec {
        steps: 4,
        precision: Precision::F32,
        workload: Workload::Kl(KlSpec {
            reduction,
            learning_rate: 0.015625,
            fault: KlFault::None,
        }),
    }
}

fn inputs(spec: &WorkloadSpec) -> Vec<Tensor> {
    let mut inputs = crate::ml_workload::tests::inputs(spec);
    for step in 0..spec.steps {
        inputs[3 + 3 * step] =
            Tensor::from_iter([0.0f32, 0.25, 0.75, 0.0, 1.0, 0.5, 0.0, 0.125], &[2, 4]).unwrap();
    }
    inputs
}

#[test]
fn kl_wire_validates_reduction_options_faults_and_exact_inputs() {
    for reduction in [
        KlReduction::None,
        KlReduction::Sum,
        KlReduction::Mean,
        KlReduction::BatchMean,
    ] {
        let spec = spec(reduction);
        assert_eq!(
            Request::decode(&crate::ml_workload::tests::words(&spec)).unwrap(),
            Request::Run(Box::new(spec.clone()))
        );

        let inputs = inputs(&spec);
        let values = pack(&spec, &inputs).unwrap();
        assert_eq!(values.len(), spec.pack_len());
        assert!(values.iter().all(|value| value.is_finite()));

        let mut offset = 0;
        for segment in spec.layout() {
            if segment.group == super::super::Group::Flags {
                assert_eq!(values[offset..offset + 2], [1.0, 0.0]);
            }
            offset += segment.len;
        }

        for (index, invalid) in [
            (1, super::super::ABI - 1),
            (5, 1),
            (6, 1),
            (7, 4),
            (9, 4),
            (8, f32::NAN.to_bits()),
            (8, f32::INFINITY.to_bits()),
            (8, (-1.0f32).to_bits()),
        ] {
            let mut words = spec.to_words().unwrap();
            words[index] = invalid;
            let words =
                crate::contract::GraphWords::decode(&super::super::words_to_bytes(&words)).unwrap();
            assert!(Request::decode(&words).is_err());
        }

        let mut wrong = inputs.clone();
        wrong[2] = Tensor::zeros(&[8]).unwrap();
        assert!(Session::new(&spec, &wrong).is_err());
        wrong = inputs.clone();
        wrong[3] = Tensor::from_iter([0.0f64; 8], &[2, 4]).unwrap();
        assert!(Session::new(&spec, &wrong).is_err());
        assert!(Session::new(&spec, &inputs[..inputs.len() - 1]).is_err());

        let mut fault = spec.clone();
        let Workload::Kl(body) = &mut fault.workload else {
            unreachable!()
        };
        body.fault = KlFault::LogBeforeMask;

        assert_eq!(
            Request::decode(&crate::ml_workload::tests::words(&fault)).unwrap(),
            Request::Run(Box::new(fault.clone()))
        );
        assert!(Session::new(&fault, &inputs).is_err());
        fault.precision = Precision::F64Shadow;
        assert!(Session::new(&fault, &inputs).is_err());
    }
}

#[test]
fn kl_sessions_retire_and_replay_under_worker_and_caller_only_policies() {
    let run = |options| {
        let runtime = Runtime::builder()
            .cpu_execution(options)
            .install(BuiltinCpuProvider)
            .unwrap()
            .build()
            .unwrap();

        runtime.enter(|| {
            let spec = spec(KlReduction::None);
            let inputs = inputs(&spec);

            let live = runtime.memory_stats().requested_live_bytes();
            let expected = pack(&spec, &inputs).unwrap();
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
