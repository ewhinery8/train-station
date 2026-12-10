//! Role launch configuration for the ordinary isolated-worker transport.

use std::path::Path;
use std::process::Command;

use crate::ValidationError;
use crate::worker::{
    BackendKind, IsolatedWorker, MathMode, ProtocolLimits, WorkerConfiguration, WorkerRole,
    WorkerSettings,
};

/// Engine identity is independent of the protocol's candidate/reference role.
#[derive(Clone, Copy, Debug, Eq, Hash, PartialEq)]
pub(in crate::benchmark) enum Launcher<'a> {
    Candidate(&'a Path),
    Native(&'a Path),
    Python {
        executable: &'a Path,
        adapter: &'a Path,
        provenance: &'a Path,
        resolved_workers: u32,
    },
}

impl Launcher<'_> {
    #[inline]
    pub(in crate::benchmark) const fn engine_id(self) -> &'static str {
        match self {
            Self::Candidate(_) => "candidate",
            Self::Native(_) => "libtorch",
            Self::Python { .. } => "pytorch-python-eager",
        }
    }

    #[inline]
    pub(in crate::benchmark) const fn role(self) -> WorkerRole {
        match self {
            Self::Candidate(_) => WorkerRole::Candidate,
            Self::Native(_) | Self::Python { .. } => WorkerRole::Reference,
        }
    }

    pub(in crate::benchmark) fn spawn(self) -> Result<IsolatedWorker, ValidationError> {
        let configuration = WorkerConfiguration::new(
            self.role(),
            BackendKind::Cpu,
            WorkerSettings::new(
                1,
                MathMode::Strict,
                ProtocolLimits::scaled(512 * 1024 * 1024),
            )
            .with_timeout_milliseconds(90_000),
        )?;

        match self {
            Self::Candidate(executable) | Self::Native(executable) => {
                IsolatedWorker::spawn(executable, configuration)
            }
            Self::Python {
                executable,
                adapter,
                provenance,
                resolved_workers,
            } => {
                if resolved_workers == 0 {
                    return Err(ValidationError::setup(
                        "Python resolved worker count is zero",
                    ));
                }

                let mut command = Command::new(executable);
                command
                    .args(["-E", "-s", "-B"])
                    .arg(adapter)
                    .arg("--stdio")
                    .arg("--provenance")
                    .arg(provenance)
                    .arg("--resolved-workers")
                    .arg(resolved_workers.to_string());
                IsolatedWorker::from_command(command, configuration)
            }
        }
    }
}
