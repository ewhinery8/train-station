//! Forward, VJP, finite-difference, dispatch, and ledger comparison.

mod addcdiv_ledger;
mod addcmul_ledger;
mod alias;
mod arange_typed;
mod artifacts;
mod attention_edges;
mod cases;
mod cases_catalog;
mod cast_gradient_typed;
pub(crate) mod certificates;
mod check;
mod compare;
mod compare_wide;
pub(crate) mod complex_sampler;
mod compose_matrix;
pub mod construction;
mod conv;
mod conv_edges;
mod derivatives;
mod dtype_complex;
mod dtype_f64;
mod dtype_half;
mod lerp_ledger;
mod linspace_typed;
pub(in crate::correctness) mod ternary_typed;
pub use dtype_half::arithmetic as half_arithmetic;
pub use dtype_half::equality as half_equality;
pub use dtype_half::floor_remainder;
pub use dtype_half::floor_remainder_half as half_floor_remainder;
pub use dtype_half::fmod as half_fmod;
pub use dtype_half::quotient as half_quotient;
pub use dtype_half::quotient_floor as half_div_floor;
pub(crate) use linspace_typed::extended as linspace_extended;
mod dtype_int;
#[cfg(test)]
mod tests;
#[cfg(test)]
pub(crate) use dtype_int::floor_division as floor_division_int;
#[cfg(all(test, feature = "libtorch-reference"))]
pub(crate) use dtype_int::tests::floor_remainder as floor_remainder_int;
mod edge_matrix;
mod entropy_edges;
mod entropy_forms;
mod evidence;
mod execute;
mod execute_typed;
mod fused_training;
mod gather_mask_matrix;
mod gather_mask_values;
mod gradient_leaf;
mod ledger;
mod ledger_coverage;
mod norm_edges;
mod normal_typed;
mod operand_view;
pub mod oracle;
mod parity_rows;
mod policy;
mod randint_typed;
mod randperm_typed;
mod report;
pub(crate) mod report_json;
mod run;
mod scalar_rhs;
mod scatter_matrix;
mod seed_families;
mod seed_graphs;
mod seed_predicates;
mod seed_shapes;
mod shipping;
mod shipping_compose;
mod shipping_linalg;
mod shipping_reduce;
mod training_paths;
mod uniform_typed;
pub(crate) use randint_typed::dtypes as randint_dtypes;
pub(crate) use randperm_typed::dtypes as randperm_dtypes;
pub(crate) use uniform_typed::real as real_construction;

pub(crate) use cases::tracked_views::IterAxisValidation;
pub use cases::{SeedCase, seed_cases_for, shipped_operations};
pub use certificates::NativeErrorAcceptance;
pub use check::{CheckKind, CheckStatus};
pub(crate) use check::{FORWARD_VALUES, VJP_VALUES};
#[cfg(test)]
pub(crate) use compare::is_all_zero;
pub use compare::{compare_grads, compare_structure, compare_values};
pub(crate) use compare::{f32_bytes, f32_values, value_policy, vjp_policy};
pub(crate) use compare_wide::{WidePolicy, compare_wide_values};
pub(crate) use execute::wide_gradient_policy;
pub use ledger::{EquivalenceKind, Ledger, LedgerRow, ObligationKind, ReferenceNote};
pub use ledger_coverage::{
    CoverageCounts, InconclusiveAllowance, ObservedCheck, allowance_text, inconclusive_allowance,
    reconcile,
};
pub use policy::{
    ComparisonMetrics, ComparisonOutcome, ComparisonPolicy, InfinityPolicy, NanPolicy,
    SignedZeroPolicy, UnusedGradientPolicy,
};
pub use run::{Pass, ValidateRequest, run_validate_command};
pub use shipping::shipping_ledger;

// Shared eager-allocation contracts, independent fixtures and ledger source.
pub(crate) use cases::allocation::{
    AllocationScenario, FAMILIES as ALLOCATION_FAMILIES, contract as allocation_contract,
    scenarios as allocation_scenarios,
};
