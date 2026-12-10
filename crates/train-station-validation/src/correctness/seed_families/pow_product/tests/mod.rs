use std::io::Write;
use std::path::PathBuf;

use super::*;
use crate::worker::{BackendKind, CaseRequest, IsolatedWorker, WorkerConfiguration};
use crate::worker::{WorkerOutcome, WorkerRole, WorkerSettings};

/// `TS_PRODUCT_BASELINE_WORKERS` optionally names a directory of prebuilt workers, so the
/// literal fixtures can be run against a fixed worker build. It is not an eligibility override.
#[test]
fn product_class_worker_and_native_outputs() {
    let baseline = std::env::var_os("TS_PRODUCT_BASELINE_WORKERS");
    let directory = baseline.clone().map(PathBuf::from).unwrap_or_else(|| {
        let mut path = std::env::current_exe().unwrap();
        path.pop();
        path.pop();
        path
    });
    let mut failures = Vec::new();
    for role in [WorkerRole::Candidate, WorkerRole::Reference] {
        let filename = if role == WorkerRole::Candidate {
            "train-station-candidate"
        } else {
            "train-station-reference"
        };

        let config =
            WorkerConfiguration::new(role, BackendKind::Cpu, WorkerSettings::DEFAULT).unwrap();
        let mut worker = IsolatedWorker::spawn(&directory.join(filename), config).unwrap();
        worker.handshake(role).unwrap();

        for operation in ["pow", "pow_scalar"] {
            for exponent in [HUGE, -HUGE] {
                let fixture = if operation == "pow" {
                    packed_pair((&[17], &[BASE; 17]), (&[17], &[exponent; 17])).unwrap()
                } else {
                    packed_one("input", &[17], &[BASE; 17]).unwrap()
                };

                let attributes = if operation == "pow_scalar" {
                    exponent.to_le_bytes().to_vec()
                } else {
                    Vec::new()
                };
                let request = CaseRequest::new(
                    format!("product-class-{operation}-{:08x}", exponent.to_bits()),
                    (operation, "1.0.0"),
                    (attributes, fixture.encode().unwrap()),
                );
                let outcome = worker.execute(&request).unwrap();
                let outputs = match outcome {
                    WorkerOutcome::Outputs(outputs) | WorkerOutcome::Checked { outputs, .. } => {
                        outputs
                    }
                    other => panic!("product class outcome: {other:?}"),
                };
                let bits: Vec<u32> = outputs[0]
                    .bytes()
                    .as_chunks::<4>()
                    .0
                    .iter()
                    .map(|bytes| u32::from_le_bytes(*bytes))
                    .collect();

                let expected = if exponent.is_sign_negative() {
                    0
                } else {
                    0x7f80_0000
                };
                writeln!(std::io::stderr(),
                    "worker class {role:?}/{operation} x=40000001 y={:08x} expected={expected:08x} actual={bits:x?}",
                    exponent.to_bits()
                ).unwrap();

                let agrees = if baseline.is_some() && role == WorkerRole::Candidate {
                    bits.iter().all(|&bits| f32::from_bits(bits).is_nan())
                } else {
                    bits.iter().all(|&bits| bits == expected)
                };
                if !agrees {
                    failures.push((role, operation, exponent.to_bits(), bits));
                }
            }
        }

        worker.shutdown().unwrap();
    }

    assert!(
        failures.is_empty(),
        "product class observations: {failures:x?}"
    );
}
