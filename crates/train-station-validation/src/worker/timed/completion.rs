//! Completion, published leaf-slot disposal and final returned-handle retirement.

use std::hint::black_box;

use train_station::Tensor;

use super::{Hold, IterationReceipt, TimingMutant, TimingTicket, ValidationError, complete};
use crate::contract::operation_error;

pub(super) fn reset_before_call(
    request: &super::CaseRequest,
    leaves: &[Tensor],
) -> Result<(), ValidationError> {
    // Completed trunc calls start fresh and reset after success; refusal preserves slots.
    if !super::equality::completes_div_trunc(request) {
        for leaf in leaves {
            leaf.zero_grad().map_err(operation_error)?;
        }
    }
    Ok(())
}

/// Outputs and a receipt produced by the work that actually succeeded.
pub(super) struct Iteration {
    pub(super) tensors: Vec<Tensor>,
    pub(super) receipt: IterationReceipt,
}

impl Iteration {
    #[inline]
    pub(super) const fn new(tensors: Vec<Tensor>, receipt: IterationReceipt) -> Self {
        Self { tensors, receipt }
    }
}

/// Completion and drop remain inside the clock; missing work stays observable.
pub(super) fn finish(
    mutant: TimingMutant,
    iteration: Iteration,
) -> Result<IterationReceipt, ValidationError> {
    finish_with_leaves(mutant, (&[], 0), iteration)
}

pub(super) fn finish_call(
    ticket: TimingTicket,
    (hold, iteration): (&Hold, Iteration),
) -> Result<IterationReceipt, ValidationError> {
    if hold.retire_leaf_gradients {
        if !hold.leaves.is_empty() {
            let leaves: Vec<_> = hold
                .leaves
                .iter()
                .zip(&hold.prepared)
                .map(|(leaf, input)| leaf.as_ref().unwrap_or(input).clone())
                .collect();
            return finish_with_leaves(ticket.mutant(), (&leaves, ticket.tracking()), iteration);
        }
        finish_with_leaves(
            ticket.mutant(),
            (&hold.prepared, ticket.tracking()),
            iteration,
        )
    } else {
        finish(ticket.mutant(), iteration)
    }
}

pub(super) fn finish_with_leaves(
    mutant: TimingMutant,
    (leaves, tracking): (&[Tensor], u8),
    mut iteration: Iteration,
) -> Result<IterationReceipt, ValidationError> {
    if tracking != 0 {
        if iteration.tensors.len() != 1 + tracking.count_ones() as usize {
            return Err(ValidationError::setup(
                "completed backward omitted a published tensor",
            ));
        }

        for (slot, leaf) in leaves.iter().enumerate() {
            if tracking & (1 << slot) != 0 {
                let gradient = leaf.grad().ok_or_else(|| {
                    ValidationError::setup("completed backward omitted leaf publication")
                })?;

                if gradient.dtype() != leaf.dtype() || gradient.shape() != leaf.shape() {
                    return Err(ValidationError::setup(
                        "completed backward gradient metadata differs from input",
                    ));
                }
            } else if leaf.grad().is_some() {
                return Err(ValidationError::setup(
                    "completed backward published an unrequested gradient",
                ));
            }
        }
    }

    if mutant != TimingMutant::OmitFence {
        let (value, completion) = complete(&iteration.tensors)?;
        black_box(value);
        iteration.receipt.merge(completion);
    }

    for leaf in leaves {
        leaf.zero_grad().map_err(operation_error)?;
    }

    drop(iteration.tensors);
    iteration.receipt.merge(IterationReceipt::retired());

    Ok(iteration.receipt)
}

pub(super) fn byte_len(tensor: &Tensor) -> u64 {
    (tensor.numel() as u64).saturating_mul(tensor.dtype().width() as u64)
}
