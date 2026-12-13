//! Fixture eligibility mirrors the masked byte-movement specialists' layout rules.
//!
//! The scalar kernels serve every layout. The compaction and blend specialists
//! need a unit-element inner run, so a fixture without one keeps only the
//! scalar path: forcing a specialist there would be rejected as ineligible.

use train_station::BOOL_DTYPE;

use crate::{Fixture, ValidationError};

pub(super) fn family(family: &str) -> bool {
    matches!(family, "masked_select" | "masked_fill")
}

pub(super) fn eligible(family: &str, fixture: &Fixture) -> Result<bool, ValidationError> {
    let tensors = fixture
        .import()
        .map_err(|error| ValidationError::setup(error.to_string()))?;

    let [first, mask] = tensors.as_slice() else {
        return Ok(false);
    };

    if mask.dtype().identity() != BOOL_DTYPE.identity() {
        return Ok(false);
    }

    let width = first.layout().element_stride() as isize;
    let first_strides = first.layout().byte_strides();
    let mask_strides = mask.layout().byte_strides();

    if first_strides.last() != Some(&width) {
        return Ok(false);
    }

    if family == "masked_select" {
        // The operation itself decides broadcast validity and the discovered count.
        return Ok(mask_strides.last() == Some(&1)
            && first.shape().last() == mask.shape().last()
            && first.masked_select(mask).is_ok());
    }

    Ok(mask_strides
        .last()
        .is_none_or(|&step| matches!(step, 0 | 1))
        && broadcasts_to(mask.shape(), first.shape()))
}

/// Whether `mask` expands to `target` by prepending dimensions or stretching extent one.
fn broadcasts_to(mask: &[usize], target: &[usize]) -> bool {
    mask.len() <= target.len()
        && mask
            .iter()
            .rev()
            .zip(target.iter().rev())
            .all(|(&mask_extent, &target_extent)| mask_extent == target_extent || mask_extent == 1)
}
