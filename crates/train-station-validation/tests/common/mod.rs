//! Helpers shared by the validation integration-test targets.
#![allow(dead_code)] // each target mounts this module and uses a subset

pub mod leaf_lifecycle;
pub mod selection_rows;

use std::path::{Path, PathBuf};

use train_station_validation::worker::{
    BackendKind, IsolatedWorker, WorkerConfiguration, WorkerRole, WorkerSettings,
};

/// Little-endian bytes of `values`, the storage form of an `f32` fixture.
pub fn f32_bytes(values: &[f32]) -> Vec<u8> {
    let mut bytes = Vec::with_capacity(values.len() * 4);
    for value in values {
        bytes.extend_from_slice(&value.to_le_bytes());
    }
    bytes
}

/// Spawns the worker at `path` for `role` with the target's `settings` and completes the handshake.
pub fn worker(path: &Path, role: WorkerRole, settings: WorkerSettings) -> IsolatedWorker {
    let config = WorkerConfiguration::new(role, BackendKind::Cpu, settings).unwrap();
    let mut worker = IsolatedWorker::spawn(path, config).unwrap();
    worker.handshake(role).unwrap();
    worker
}

/// The candidate worker binary built with this package.
pub fn candidate_bin() -> PathBuf {
    PathBuf::from(env!("CARGO_BIN_EXE_train-station-candidate"))
}

/// The LibTorch reference worker binary, built only with `libtorch-reference`.
#[cfg(feature = "libtorch-reference")]
pub fn reference_bin() -> PathBuf {
    PathBuf::from(env!("CARGO_BIN_EXE_train-station-reference"))
}
