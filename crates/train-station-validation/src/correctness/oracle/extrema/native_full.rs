//! Exact native expectation for the frozen full-reduction zero-sign divergence.

use crate::correctness::SeedCase;
use crate::correctness::oracle::extrema::{encode_values, family};
use crate::correctness::seed_families::extrema_typed_cases;
use crate::worker::EncodedTensor;
use crate::{OperationContract, ValidationOperation};

pub(in crate::correctness) fn full_zero_divergence(name: &str, scenario: &str, order: u32) -> bool {
    order == 0
        && scenario == "signed_zero"
        && family(name).is_some_and(|(operation, _)| matches!(operation, "min_all" | "max_all"))
}

pub(in crate::correctness) fn native_full_outputs(case: &SeedCase) -> Option<Vec<EncodedTensor>> {
    if !full_zero_divergence(&case.family, &case.scenario, case.derivative_order) {
        return None;
    }

    let (operation, dtype) = family(&case.family)?;
    let dtype = match dtype {
        "f32" => "f32",
        "f64" => "f64",
        "f16" => "f16",
        "bf16" => "bf16",
        _ => unreachable!("full floating extrema dtype"),
    };

    let contract: OperationContract = if operation == "min_all" {
        crate::contract::MinAllValidation::contract()
    } else {
        crate::contract::MaxAllValidation::contract()
    };

    let source = extrema_typed_cases(contract, (operation, &case.family, dtype))
        .into_iter()
        .find(|source| source.scenario == "signed_zero" && source.derivative_order == 0)?;

    let (identity, obligations) = if let Some((path, version)) = &case.force_path {
        if path != &source.path || version != "1.0.0" {
            return None;
        }
        (
            format!("{}-{path}-{version}", source.case_id),
            source
                .obligation_ids
                .iter()
                .map(|id| format!("{id}/force/{path}@{version}"))
                .collect(),
        )
    } else {
        (source.case_id, source.obligation_ids)
    };

    if case.case_id != identity
        || case.obligation_ids != obligations
        || case.contract != source.contract
        || case.fixture != source.fixture
        || case.attributes != source.attributes
        || case.seed.is_some()
        || case.seed_wide.is_some()
        || case.expected_error
        || case.gap
    {
        return None;
    }

    // The native scalar/vector reductions publish +0 for this whole 51-element fixture.
    // Candidate selection still requires the first -0; no component sign is ignored.
    Some(vec![EncodedTensor::new(
        Vec::new(),
        encode_values(&[0.0], dtype),
    )])
}
