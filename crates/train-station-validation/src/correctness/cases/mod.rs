//! Seed fixtures for shipped F32 CPU ops, views, and snapshot mutation.

pub(crate) mod allocation;
pub(in crate::correctness) mod copy_public;
pub(in crate::correctness) mod dtype_arg;
mod families;
mod forced;
pub(in crate::correctness) mod join_typed;
mod masked_typed;
mod order;
pub(in crate::correctness) mod scatter_typed;
pub(in crate::correctness) mod selection_typed;
pub(in crate::correctness) mod set_index_typed;
#[cfg(test)]
mod tests;
pub(in crate::correctness) mod tracked_views;
pub(in crate::correctness) mod where_typed;

pub use super::cases_catalog::shipped_operations;
pub(super) use super::cases_catalog::{RegisteredPath, family_dtype, registered_kernel_paths};
use crate::correctness::CheckKind;
use crate::{Fixture, OperationContract};
pub use families::seed_cases_for;
pub(super) use order::{OrderSpec, order_case};
use train_station::ErrorKind;

/// One resolved seed case for the V3 engine.
#[derive(Clone, Debug)]
pub struct SeedCase {
    pub case_id: String,
    pub family: String,
    pub path: String,
    pub contract: OperationContract,
    pub fixture: Fixture,
    pub attributes: Vec<u8>,
    pub scenario: String,
    pub obligation_ids: Vec<String>,
    pub derivative_order: u32,
    pub expected_error: bool,
    pub expected_error_kind: Option<ErrorKind>,
    pub seed: Option<Vec<f32>>,
    /// The F64 matrix seeds its cotangent in F64 (F32 for a narrowing cast).
    pub seed_wide: Option<Vec<f64>>,
    pub force_path: Option<(String, String)>,
    pub checks: Vec<CheckKind>,
    pub equivalence: &'static str,
    pub gap: bool,
}

impl SeedCase {
    fn with_force(mut self, name: &str, version: &str) -> Self {
        self.force_path = Some((name.to_string(), version.to_string()));
        self.case_id = format!("{}-{name}-{version}", self.case_id);
        self.obligation_ids = self
            .obligation_ids
            .iter()
            .map(|id| format!("{id}/force/{name}@{version}"))
            .collect();
        if !self.checks.contains(&CheckKind::Dispatch) {
            self.checks.push(CheckKind::Dispatch);
        }
        self
    }
}
