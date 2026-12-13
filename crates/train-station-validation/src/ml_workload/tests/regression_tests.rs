//! Tests for the regression-loss workloads.

use train_station::runtime::{CpuExecutionOptions, CpuThreading};
use train_station::{BuiltinCpuProvider, Runtime, Tensor};

use super::super::{Session, pack};
use crate::ml_workload::{
    LossReduction, Precision, RegressionLoss, RegressionSpec, Request, Workload, WorkloadSpec,
};

pub(in super::super) fn spec(loss: RegressionLoss, reduction: LossReduction) -> WorkloadSpec {
    WorkloadSpec {
        steps: 4,
        precision: Precision::F32,
        workload: Workload::Regression(RegressionSpec {
            loss,
            reduction,
            threshold: 0.75,
            l1: 0.125,
            l2: 0.25,
            learning_rate: 0.015625,
            raw_zero_beta: false,
        }),
    }
}

#[test]
fn regression_wire_validates_loss_reduction_options_and_exact_input_shapes() {
    for loss in [
        RegressionLoss::Mse,
        RegressionLoss::Mae,
        RegressionLoss::Huber,
        RegressionLoss::SmoothL1,
        RegressionLoss::Cosine,
    ] {
        for reduction in [LossReduction::None, LossReduction::Sum, LossReduction::Mean] {
            let spec = spec(loss, reduction);
            assert_eq!(
                Request::decode(&crate::ml_workload::tests::words(&spec)).unwrap(),
                Request::Run(Box::new(spec.clone()))
            );

            let inputs = crate::ml_workload::tests::inputs(&spec);
            let values = pack(&spec, &inputs).unwrap();
            assert_eq!(values.len(), spec.pack_len());
            assert!(values.iter().all(|value| value.is_finite()));

            let mut offset = 0;
            for segment in spec.layout() {
                if segment.group == super::super::Group::Flags {
                    assert_eq!(values[offset..offset + segment.len], [1.0, 1.0, 0.0]);
                }
                offset += segment.len;
            }

            for (index, invalid) in [
                (5, 1),
                (6, 1),
                (7, 5),
                (8, 3),
                (9, f32::NAN.to_bits()),
                (10, (-1.0f32).to_bits()),
                (12, f32::INFINITY.to_bits()),
            ] {
                let mut words = spec.to_words().unwrap();
                words[index] = invalid;
                let words =
                    crate::contract::GraphWords::decode(&super::super::words_to_bytes(&words))
                        .unwrap();
                assert!(Request::decode(&words).is_err());
            }

            let mut wrong = inputs.clone();
            wrong[3] = Tensor::zeros(&[6]).unwrap();
            assert!(Session::new(&spec, &wrong).is_err());
        }
    }

    let mut raw = spec(RegressionLoss::SmoothL1, LossReduction::None);
    let Workload::Regression(body) = &mut raw.workload else {
        unreachable!()
    };
    body.threshold = 0.0;
    body.raw_zero_beta = true;

    assert_eq!(
        Request::decode(&crate::ml_workload::tests::words(&raw)).unwrap(),
        Request::Run(Box::new(raw.clone()))
    );
    assert!(Session::new(&raw, &crate::ml_workload::tests::inputs(&raw)).is_err());
}

#[test]
fn regression_sessions_retire_and_replay_under_worker_and_caller_only_policies() {
    let run = |options| {
        let runtime = Runtime::builder()
            .cpu_execution(options)
            .install(BuiltinCpuProvider)
            .unwrap()
            .build()
            .unwrap();

        runtime.enter(|| {
            let spec = spec(RegressionLoss::Cosine, LossReduction::None);
            let inputs = crate::ml_workload::tests::inputs(&spec);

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
