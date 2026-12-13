//! Alias/view identity checks. Values alone never prove aliasing.

use super::{CheckKind, CheckStatus};
use crate::ViewRecipe;
use crate::correctness::cases::SeedCase;
use crate::correctness::execute::CheckRow;
use crate::worker::PathId;

pub(super) fn gap_rows(case: &SeedCase) -> Vec<CheckRow> {
    let reason = "hardware-deferred: forced kernel requires CPU features this host does not provide; target instructions are not executed".to_string();
    let evidence = b"unavailable-isa gap\n".to_vec();

    case.checks
        .iter()
        .map(|kind| {
            CheckRow::new(*kind, CheckStatus::Inconclusive, evidence.clone())
                .with_reason(Some(reason.clone()))
        })
        .collect()
}

/// Alias row of a negative-stride case. The candidate imported the fixture
/// through `Tensor::index` and ran the operation on it. LibTorch has no negative
/// strides, so there is no reference to compare: the case stays a reference gap.
pub(super) fn negative_stride_row(case: &SeedCase, paths: &[PathId]) -> CheckRow {
    let mut row = alias_row(case, paths);
    row.evidence = match &row.reason {
        None => {
            b"negative-stride fixture built by index; candidate executed; no LibTorch reference\n"
                .to_vec()
        }
        Some(reason) => reason.clone().into_bytes(),
    };
    row
}

pub(super) fn alias_row(case: &SeedCase, paths: &[PathId]) -> CheckRow {
    let (status, reason) = alias_status(case);
    let evidence = reason
        .as_deref()
        .unwrap_or("alias identities inspected")
        .as_bytes()
        .to_vec();

    CheckRow::new(CheckKind::Alias, status, evidence)
        .with_paths(paths.to_vec())
        .with_reason(reason)
}

fn alias_status(case: &SeedCase) -> (CheckStatus, Option<String>) {
    if !case
        .fixture
        .tensors()
        .iter()
        .any(|tensor| !matches!(tensor.view_recipe(), ViewRecipe::Identity))
    {
        return (
            CheckStatus::Inconclusive,
            Some("values-only identity comparison cannot prove aliasing".to_string()),
        );
    }
    match prove_view_identities(case) {
        Ok(()) => (CheckStatus::Pass, None),
        Err(reason) => (CheckStatus::Fail, Some(reason)),
    }
}

fn prove_view_identities(case: &SeedCase) -> Result<(), String> {
    let imported = case
        .fixture
        .import()
        .map_err(|error| error.message().to_string())?;

    if imported.len() != case.fixture.tensors().len() {
        return Err("imported tensor arity mismatch".to_string());
    }

    for (tensor, descriptor) in imported.iter().zip(case.fixture.tensors()) {
        match descriptor.view_recipe() {
            ViewRecipe::Transpose { .. } if tensor.layout().is_contiguous() => {
                return Err("transpose view imported as a contiguous buffer".to_string());
            }
            ViewRecipe::Slice { .. }
                if tensor.layout().byte_offset() != descriptor.byte_offset()
                    || tensor.layout().byte_strides() != descriptor.byte_strides() =>
            {
                return Err("slice view layout does not match the fixture identity".to_string());
            }
            ViewRecipe::Reverse { dim }
                if tensor
                    .layout()
                    .byte_strides()
                    .get(*dim)
                    .is_none_or(|stride| *stride >= 0) =>
            {
                return Err("reverse view imported without a negative stride".to_string());
            }
            _ => {}
        }

        if descriptor.leaf_id().is_some() && tensor.grad().is_some() {
            return Err("leaf imported with a preexisting gradient".to_string());
        }
    }

    Ok(())
}

#[cfg(test)]
mod tests;
