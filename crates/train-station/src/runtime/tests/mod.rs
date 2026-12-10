//! Runtime lib tests and the shared child-process test support.

pub(super) mod concurrent_clients;
pub(super) mod executor_probes;
pub(super) mod executor_tests;
pub(super) mod numeric_affinity;
pub(super) mod simd;
pub(super) mod tests_reconfigure;

mod catalog;
mod executor_grant;
mod executor_scope;
pub(crate) mod support;
