//! Exact native expectation for the frozen packed F32 amin/amax zero-sign divergence.

use crate::correctness::{CheckKind, SeedCase, seed_cases_for};
use crate::worker::EncodedTensor;

pub(in crate::correctness) fn lane_zero_divergence(
    family: &str,
    scenario: &str,
    order: u32,
) -> bool {
    order == 0 && scenario == "lane_signed_zero" && matches!(family, "min" | "max")
}

pub(in crate::correctness) fn native_lane_outputs(case: &SeedCase) -> Option<Vec<EncodedTensor>> {
    if !lane_zero_divergence(&case.family, &case.scenario, case.derivative_order)
        || case.gap
        || case.expected_error
        || case.seed.is_some()
        || case.seed_wide.is_some()
    {
        return None;
    }

    let source = seed_cases_for(&case.family, false)
        .ok()?
        .into_iter()
        .find(|source| source.scenario == "lane_signed_zero" && source.derivative_order == 0)?;

    let mut checks = source.checks.clone();

    let (identity, obligations) = if let Some((path, version)) = &case.force_path {
        let prefix = format!("{}_cpu_", case.family);
        if !matches!(
            path.strip_prefix(prefix.as_str()),
            Some("scalar" | "sse" | "avx2" | "avx512")
        ) || version != "1.0.0"
        {
            return None;
        }
        checks.push(CheckKind::Dispatch);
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
        || case.path != source.path
        || case.checks != checks
        || case.equivalence != source.equivalence
        || case.expected_error_kind != source.expected_error_kind
    {
        return None;
    }

    // Pinned amin/amax gives +0 for packed storage and -0 at stride two, for the same
    // logical 33-element input. Candidate accuracy still requires its first winner, -0.
    Some(vec![EncodedTensor::new(
        Vec::new(),
        0.0f32.to_le_bytes().to_vec(),
    )])
}
