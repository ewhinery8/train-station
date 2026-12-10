//! Shared helpers for the executor probes.

use crate::runtime::{AdmissionPriority, AdmissionRequest};

pub(super) fn production(client: crate::runtime::ClientId, requested: usize) -> AdmissionRequest {
    AdmissionRequest::new(client, requested, AdmissionPriority::Production)
}

pub(super) use crate::runtime::tests::executor_tests::support::{isolate, isolated};
