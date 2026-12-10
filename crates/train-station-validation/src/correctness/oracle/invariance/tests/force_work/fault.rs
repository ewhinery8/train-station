//! Predicate schedule witnesses and planted output faults.

use crate::correctness::oracle::{OracleStatus, enumerate_force_configs, run_invariance};
use crate::worker::{CaseRequest, WorkerOutcome};

pub(super) fn worker_limit() -> u32 {
    let runtime = train_station::default_runtime().unwrap();
    let admitted = runtime
        .cpu_executor()
        .client_worker_limit(runtime.cpu_client());
    assert!(cfg!(feature = "parallel") || admitted == 1);
    u32::try_from(admitted.min(4)).unwrap()
}

#[test]
fn predicates_compare_concrete_schedules_and_reject_corrupted_bits() {
    let mut worker = super::open_worker();
    let limit = worker_limit();
    for family in [
        "eq",
        "ne",
        "lt",
        "le",
        "gt",
        "ge",
        "logical_and",
        "logical_or",
        "logical_not",
    ] {
        let fixture = match family {
            "logical_not" => super::unary_bool(1 << 20),
            "logical_and" | "logical_or" => super::packed_bool(1 << 20),
            _ => super::packed(1 << 18),
        };
        let configs = enumerate_force_configs(family, limit, &fixture).unwrap();
        let required: Vec<_> = configs.iter().filter(|config| config.available).collect();
        assert!(
            required.iter().any(|config| config.configuration.is_some()),
            "{family}: {configs:?}"
        );
        let request = CaseRequest::new(
            format!("{family}-fault-control"),
            (family, "1.0.0"),
            (Vec::new(), fixture.encode().unwrap()),
        );
        let WorkerOutcome::Checked { outputs, .. } = worker.execute(&request).unwrap() else {
            panic!("{family}: expected checked baseline");
        };
        let expected = u8::from(matches!(
            family,
            "eq" | "le" | "ge" | "logical_and" | "logical_or"
        ));
        assert_eq!(outputs.len(), 1);
        assert_eq!(outputs[0].bytes().len(), fixture.tensors()[0].shape()[0]);
        assert!(outputs[0].bytes().iter().all(|byte| *byte == expected));

        let report = run_invariance(&mut worker, &outputs, &request, family, limit, None).unwrap();
        assert_eq!(report.status(), OracleStatus::Pass, "{family}: {report:?}");
        assert_eq!(report.configs_compared() as usize, required.len());
        assert_eq!(report.ineligible(), 0);
        assert_eq!(report.bitwise_mismatches(), 0);
        assert_eq!(
            report.hardware_deferred() as usize,
            configs.len() - required.len()
        );

        for config in &required {
            if let (Some(configuration), Some(workers)) = (&config.configuration, config.workers) {
                assert!(
                    report.matched_paths().iter().any(|path| {
                        path.name() == config.name
                            && path.configuration() == configuration
                            && path.workers() == workers
                    }),
                    "{family}: {config:?} missing admitted path: {report:?}"
                );
            }
        }

        let corrupted = flip_first_byte(&outputs);
        let rejected =
            run_invariance(&mut worker, &corrupted, &request, family, limit, None).unwrap();
        assert_eq!(
            rejected.status(),
            OracleStatus::Fail,
            "{family}: {rejected:?}"
        );
        assert_eq!(rejected.configs_compared(), report.configs_compared());
        assert_eq!(rejected.bitwise_mismatches(), report.configs_compared());
        assert!(rejected.matched_paths().is_empty());
    }
}

pub(super) fn flip_first_byte(
    outputs: &[crate::worker::EncodedTensor],
) -> Vec<crate::worker::EncodedTensor> {
    outputs
        .iter()
        .enumerate()
        .map(|(index, tensor)| {
            let mut bytes = tensor.bytes().to_vec();
            if index == 0 {
                bytes[0] ^= 0xff;
            }
            crate::worker::EncodedTensor::new(tensor.shape().to_vec(), bytes)
        })
        .collect()
}
