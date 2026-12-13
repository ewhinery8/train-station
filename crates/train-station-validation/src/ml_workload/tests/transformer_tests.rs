//! Tests for the transformer workload.

use train_station::runtime::{CpuExecutionOptions, CpuThreading};
use train_station::{BuiltinCpuProvider, Runtime, Tensor};

use super::super::{Session, pack};
use crate::ml_workload::{MaskKind, Precision, Request, TiedTableFault, Workload, WorkloadSpec};

fn spec(mask: MaskKind) -> WorkloadSpec {
    let mut spec = crate::ml_workload::tests::transformer(mask, false, false);
    spec.steps = 4;
    let Workload::Transformer(body) = &mut spec.workload else {
        unreachable!()
    };
    body.tied_output = true;
    spec
}

#[test]
fn tied_transformer_wire_validates_output_faults_and_input_contracts() {
    for mask in [MaskKind::Causal, MaskKind::FusedCausal, MaskKind::Explicit] {
        let spec = spec(mask);
        assert_eq!(
            Request::decode(&crate::ml_workload::tests::words(&spec)).unwrap(),
            Request::Run(Box::new(spec.clone()))
        );

        let inputs = crate::ml_workload::tests::inputs(&spec);
        assert_eq!(pack(&spec, &inputs).unwrap().len(), spec.pack_len());

        for (index, invalid) in [(1, super::super::ABI - 1), (15, 2), (16, 3)] {
            let mut words = spec.to_words().unwrap();
            words[index] = invalid;
            let words =
                crate::contract::GraphWords::decode(&super::super::words_to_bytes(&words)).unwrap();
            assert!(Request::decode(&words).is_err());
        }

        for fault in [TiedTableFault::OmitProjection, TiedTableFault::OmitLookup] {
            let mut changed = spec.clone();
            let Workload::Transformer(body) = &mut changed.workload else {
                unreachable!()
            };
            body.table_fault = fault;
            assert_eq!(
                Request::decode(&crate::ml_workload::tests::words(&changed)).unwrap(),
                Request::Run(Box::new(changed.clone()))
            );
            assert!(Session::new(&changed, &inputs).is_err());
            body_of(&mut changed).tied_output = false;
            assert!(Request::decode(&crate::ml_workload::tests::words(&changed)).is_err());
        }

        let mut changed = inputs.clone();
        changed[17] = Tensor::from_iter([0.0f32; 6], &[2, 3]).unwrap();
        assert!(Session::new(&spec, &changed).is_err());
        changed[17] = Tensor::from_iter([0i64, 1, 1, 3, 0, 99], &[2, 3]).unwrap();
        assert!(pack(&spec, &changed).is_err());
        assert!(Session::new(&spec, &inputs[..inputs.len() - 1]).is_err());

        let mut shadow = spec.clone();
        shadow.precision = Precision::F64Shadow;
        assert!(Session::new(&shadow, &inputs).is_err());
        assert!(inputs.iter().all(|input| input.grad().is_none()));
    }
}

fn body_of(spec: &mut WorkloadSpec) -> &mut super::super::TransformerSpec {
    let Workload::Transformer(body) = &mut spec.workload else {
        unreachable!()
    };
    body
}

#[test]
fn tied_transformer_sessions_retire_and_replay_under_worker_and_caller_only_policies() {
    let run = |options| {
        let runtime = Runtime::builder()
            .cpu_execution(options)
            .install(BuiltinCpuProvider)
            .unwrap()
            .build()
            .unwrap();

        runtime.enter(|| {
            let mut result = Vec::new();

            for mask in [MaskKind::Causal, MaskKind::FusedCausal, MaskKind::Explicit] {
                let spec = spec(mask);
                let inputs = crate::ml_workload::tests::inputs(&spec);

                let live = runtime.memory_stats().requested_live_bytes();
                let expected = pack(&spec, &inputs).unwrap();
                assert!(expected.iter().all(|value| value.is_finite()));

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
                result.extend(expected.into_iter().map(f32::to_bits));
            }

            result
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
