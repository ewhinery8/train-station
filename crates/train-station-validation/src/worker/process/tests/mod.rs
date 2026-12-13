#[cfg(unix)]
pub(super) mod finish_tests;

use std::path::Path;
use std::process::Command;

use super::IsolatedWorker;
use crate::ValidationErrorKind;
use crate::worker::{BackendKind, WorkerConfiguration, WorkerRole, WorkerSettings};

fn encoded<T: train_station::Element, const WIDTH: usize>(
    values: [T; 3],
    to_le: fn(T) -> [u8; WIDTH],
) {
    let tensor = train_station::Tensor::from_slice(&values).unwrap();
    let expected: Vec<u8> = values.iter().flat_map(|value| to_le(*value)).collect();

    assert_eq!(super::encode_tensor_bytes(&tensor).unwrap(), expected);
}

#[test]
fn candidate_outputs_encode_little_endian_bytes_for_every_dtype() {
    encoded([-0.0f32, 1.5, f32::INFINITY], f32::to_le_bytes);
    encoded([-0.0f64, 1.5, f64::MIN], f64::to_le_bytes);
    encoded([i8::MIN, -1, i8::MAX], i8::to_le_bytes);
    encoded([0u8, 1, u8::MAX], u8::to_le_bytes);
    encoded([i16::MIN, -1, i16::MAX], i16::to_le_bytes);
    encoded([0u16, 1, u16::MAX], u16::to_le_bytes);
    encoded([i32::MIN, -1, i32::MAX], i32::to_le_bytes);
    encoded([0u32, 1, u32::MAX], u32::to_le_bytes);
    encoded([i64::MIN, -1, i64::MAX], i64::to_le_bytes);
    encoded([0u64, 1, u64::MAX], u64::to_le_bytes);
    encoded([i128::MIN, -1, i128::MAX], i128::to_le_bytes);
    encoded([0u128, 1, u128::MAX], u128::to_le_bytes);
    encoded(
        [
            train_station::Bool(1),
            train_station::Bool(0),
            train_station::Bool(1),
        ],
        |value| [value.0],
    );
}

#[test]
fn timed_out_and_crashed_workers_are_process_errors() {
    let fast = WorkerSettings::DEFAULT.with_timeout_milliseconds(200);
    let config = WorkerConfiguration::new(WorkerRole::Candidate, BackendKind::Cpu, fast).unwrap();

    let mut sleep = Command::new(which_sleep());
    sleep.arg("30");
    let mut worker = IsolatedWorker::from_command(sleep, config).unwrap();

    let error = worker
        .handshake(WorkerRole::Candidate)
        .expect_err("timeout");
    assert_eq!(error.kind(), ValidationErrorKind::Process);

    let mut crashed = IsolatedWorker::spawn(Path::new("/bin/true"), config).unwrap();
    let error = crashed.handshake(WorkerRole::Candidate).expect_err("crash");
    assert_eq!(error.kind(), ValidationErrorKind::Process);
}

fn which_sleep() -> &'static Path {
    if Path::new("/bin/sleep").exists() {
        Path::new("/bin/sleep")
    } else {
        Path::new("/usr/bin/sleep")
    }
}
