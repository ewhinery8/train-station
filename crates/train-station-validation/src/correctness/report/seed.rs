//! Cotangents synthesized by the typed-case executors rather than stored in `SeedCase`.

use crate::correctness::cases::{
    SeedCase, copy_public, dtype_arg, join_typed, scatter_typed, selection_typed, set_index_typed,
    tracked_views, where_typed,
};
use crate::correctness::gather_mask_matrix::masked_scenarios;
use crate::worker::EncodedTensor;

pub(super) fn scenario_seed(case: &SeedCase) -> Option<EncodedTensor> {
    if case.derivative_order != 1
        || case.force_path.is_some()
        || case.expected_error
        || case.expected_error_kind.is_some()
    {
        return None;
    }

    let matches = |fixture, attributes| case.fixture == fixture && case.attributes == attributes;

    if case
        .scenario
        .starts_with(crate::correctness::seed_families::pow_mixed::PREFIX)
    {
        return crate::correctness::seed_families::pow_mixed::scenarios()
            .into_iter()
            .find(|scenario| scenario.gradient && scenario.case().case_id == case.case_id)
            .filter(|scenario| matches(scenario.fixture(), Vec::new()))
            .map(|scenario| scenario.seed());
    }

    match case.family.as_str() {
        "fill" if case.contract.semantic_version() == "typed-1.0.0" => {
            crate::correctness::construction::constant_scenarios()
                .into_iter()
                .find(|scenario| scenario.gradient && scenario.name() == case.scenario)
                .filter(|scenario| matches(scenario.fixture(), scenario.attributes()))
                .map(|scenario| scenario.seed())
        }
        family if dtype_arg::families().contains(&family) => dtype_arg::scenarios(family)
            .into_iter()
            .find(|scenario| scenario.gradient && scenario.name() == case.scenario)
            .filter(|scenario| matches(scenario.fixture(), scenario.attributes()))
            .map(|scenario| scenario.seed()),
        "where_cond" => where_typed::scenarios()
            .into_iter()
            .find(|scenario| scenario.gradient && scenario.name() == case.scenario)
            .filter(|scenario| matches(scenario.fixture(), Vec::new()))
            .map(|scenario| scenario.seed()),
        "stack_host" | "concatenate_host" | "compact_host" => join_typed::scenarios(&case.family)
            .into_iter()
            .find(|scenario| scenario.name == case.scenario)
            .filter(|scenario| matches(scenario.fixture(), scenario.attributes()))
            .map(|scenario| scenario.seed()),
        "select" | "iter_axis" | "index" | "unfold" => tracked_views::scenarios(&case.family)
            .into_iter()
            .find(|scenario| scenario.orders().contains(&1) && scenario.name == case.scenario)
            .filter(|scenario| matches(scenario.fixture(), scenario.attributes()))
            .map(|scenario| scenario.seed()),
        "masked_select" | "masked_fill" | "masked_scatter" => masked_scenarios(&case.family)
            .into_iter()
            .find(|scenario| scenario.gradient() && scenario.name() == case.scenario)
            .filter(|scenario| matches(scenario.fixture(), scenario.attributes()))
            .map(|scenario| scenario.seed()),
        "gather" | "index_select" => selection_typed::scenarios(&case.family)
            .into_iter()
            .find(|scenario| scenario.gradient && scenario.name == case.scenario)
            .filter(|scenario| matches(scenario.fixture(), 0i64.to_le_bytes().to_vec()))
            .map(|scenario| scenario.seed()),
        "set_index" => set_index_typed::scenarios()
            .into_iter()
            .find(|scenario| scenario.name == case.scenario)
            .filter(|scenario| matches(scenario.fixture(), scenario.attributes()))
            .map(|scenario| scenario.seed()),
        "scatter" | "scatter_add" => scatter_typed::typed_scenarios(&case.family)
            .into_iter()
            .find(|scenario| scenario.gradient && scenario.name() == case.scenario)
            .filter(|scenario| matches(scenario.fixture(), 0i64.to_le_bytes().to_vec()))
            .map(|scenario| scenario.seed()),
        copy_public::FAMILY => copy_public::scenarios()
            .into_iter()
            .find(|scenario| scenario.gradient && scenario.name == case.scenario)
            .filter(|scenario| matches(scenario.fixture(), Vec::new()))
            .map(|scenario| scenario.seed()),
        _ => None,
    }
}

#[cfg(test)]
mod tests;
