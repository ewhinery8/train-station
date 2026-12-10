//! Source-bound native publication expectations under the S17.48 numerical contract.

use super::{Targets, gradients_accept, scatter};
use crate::correctness::SeedCase;
use crate::worker::{EncodedTensor, GradSlot};

mod forms;
mod geometry;
mod rounding;
mod scopes;
mod source;

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub(super) enum Interpretation {
    LayoutDivergence,
    StableExpectedPrecision,
}

pub(super) struct Scope {
    identity: &'static str,
    interpretation: Interpretation,
    batch_weight: bool,
}

pub(super) fn interpretation(case: &SeedCase) -> Option<Interpretation> {
    source::scope(case).map(|scope| scope.interpretation)
}

pub(super) fn accepts(case: &SeedCase, gradients: &[GradSlot], targets: &Targets) -> bool {
    // Preserve the original whole-result mathematical acceptance unchanged.
    if gradients_accept(case, gradients, targets) {
        return true;
    }

    let Some(scope) = source::scope(case) else {
        return false;
    };
    if gradients.len() != case.fixture.tensors().len() {
        return false;
    }

    let dtype = crate::correctness::conv::dtype(case);
    let Some(input) = forms::input(case, dtype) else {
        return false;
    };

    let mut normalized = gradients.to_vec();
    if !normalize((case, dtype), (0, &input), (&mut normalized, targets)) {
        return false;
    }

    if scope.batch_weight {
        let Some(weight) = forms::weight(case, dtype) else {
            return false;
        };
        if !normalize((case, dtype), (1, &weight), (&mut normalized, targets)) {
            return false;
        }
    }

    gradients_accept(case, &normalized, targets)
}

fn normalize(
    (case, dtype): (&SeedCase, &str),
    (ordinal, forms): (usize, &forms::Forms),
    (gradients, targets): (&mut [GradSlot], &Targets),
) -> bool {
    let target = &targets.gradients[ordinal];
    if forms.exact.len() != target.values.len()
        || forms
            .exact
            .iter()
            .zip(&target.values)
            .any(|(&left, &right)| !rounding::same(left, right))
    {
        return false;
    }

    let Some(GradSlot::Defined(actual)) = gradients.get(ordinal) else {
        return false;
    };
    let tensor = &case.fixture.tensors()[ordinal];
    let base = case
        .fixture
        .bases()
        .iter()
        .find(|base| base.id() == tensor.base_id())
        .unwrap();

    if actual.shape()
        != base
            .shape()
            .iter()
            .map(|&value| value as u64)
            .collect::<Vec<_>>()
        || actual.bytes().len() != base.bytes().len()
    {
        return false;
    }

    let canonical = scatter(case, ordinal, target);
    if super::accepts(dtype, actual, &canonical) {
        return true;
    }

    let actual_values = super::super::dtypes::decode(dtype, actual.bytes());
    let mut matches = false;
    for form in &forms.staged {
        let physical = physical(case, ordinal, form);
        matches |= physical
            .iter()
            .zip(&actual_values)
            .all(|(&left, &right)| rounding::same(left, right));
    }

    if !matches {
        return false;
    }

    let bytes = super::super::dtypes::encode(dtype, &canonical.values);
    gradients[ordinal] = GradSlot::Defined(EncodedTensor::new(actual.shape().to_vec(), bytes));
    true
}

fn physical(case: &SeedCase, ordinal: usize, logical: &[f64]) -> Vec<f64> {
    let tensor = &case.fixture.tensors()[ordinal];
    let base = case
        .fixture
        .bases()
        .iter()
        .find(|base| base.id() == tensor.base_id())
        .unwrap();
    let mut physical = vec![0.0; base.bytes().len() / 2];

    for (mut index, &value) in logical.iter().enumerate() {
        let mut offset = tensor.byte_offset() as isize;
        for axis in (0..tensor.shape().len()).rev() {
            offset += (index % tensor.shape()[axis]) as isize * tensor.byte_strides()[axis];
            index /= tensor.shape()[axis];
        }
        physical[offset as usize / 2] = value;
    }

    physical
}

#[cfg(test)]
pub(super) fn test_forms(case: &SeedCase, ordinal: usize) -> Option<[Vec<f64>; 2]> {
    let scope = source::scope(case)?;
    let dtype = crate::correctness::conv::dtype(case);
    let forms = match ordinal {
        0 => forms::input(case, dtype)?,
        1 if scope.batch_weight => forms::weight(case, dtype)?,
        _ => return None,
    };
    Some(forms.staged.map(|form| physical(case, ordinal, &form)))
}
