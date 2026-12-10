//! Replaying one dispatched operation on private outputs.

use std::any::Any;

use crate::consist::Consist;
use crate::execution::candidate::{Fault, Launch, checkout_outputs, output_slots, run_bound};
use crate::execution::publish::OutputPlan;
use crate::execution::reference::{Compare, Reference, Referent, Retained, TrialRun, block_spans};
use crate::execution::value::StorageState;
use crate::kernel::{KernelIdentity, KernelInput, KernelOutcome, KernelOutput};
use crate::operation::{Numerics, OutputAlias};
use crate::runtime::{AdmissionPriority, AdmissionRequest, Candidate, Runtime};

/// `(offset, bytes)` of every output's initialized elements.
pub(super) fn output_layout(runtime: &Runtime, outputs: &[OutputPlan<'_>]) -> Vec<(usize, usize)> {
    outputs
        .iter()
        .map(|plan| {
            let spec = plan.spec(runtime);
            let width = runtime
                .dtype(plan.dtype())
                .expect("validated output dtype")
                .width();
            (spec.layout.byte_offset(), spec.layout.numel() * width)
        })
        .collect()
}

/// `offset + bytes` of every output: the size a private block of it is checked out at.
pub(super) fn output_sizes(runtime: &Runtime, outputs: &[OutputPlan<'_>]) -> Vec<usize> {
    output_layout(runtime, outputs)
        .into_iter()
        .map(|(offset, bytes)| offset + bytes)
        .collect()
}

/// The published production outputs of a call as a reference, or `None` when any
/// output has no live published value.
pub(super) fn published_outputs(
    runtime: &Runtime,
    outputs: &[OutputPlan<'_>],
) -> Option<Reference> {
    let layout = output_layout(runtime, outputs);
    let mut spans = Vec::with_capacity(layout.len());

    for (plan, (offset, bytes)) in outputs.iter().zip(layout) {
        let storage = match plan {
            OutputPlan::Borrow(value) => value.storage.borrow(),
            OutputPlan::Live(value) => value.storage.borrow(),
            OutputPlan::Retained(_) => return None,
        };

        let StorageState::InTheClear(body) = &*storage else {
            return None;
        };

        spans.push((body.bytes().0.wrapping_add(offset), bytes));
    }

    Some(Reference::from_spans(spans))
}

/// The inputs and output contract of one dispatched operation, replayable on private
/// outputs.
pub(crate) struct OperationReplay<'a> {
    pub(super) runtime: &'a Runtime,
    pub(super) attributes: &'a (dyn Any + Send + Sync),
    pub(super) numerics: Numerics,
    pub(super) inputs: &'a [KernelInput<'a>],
    pub(super) outputs: &'a [OutputPlan<'a>],
    pub(super) aliases: &'a [OutputAlias],
    pub(super) exact: bool,
}

impl OperationReplay<'_> {
    #[inline]
    pub(crate) const fn runtime(&self) -> &Runtime {
        self.runtime
    }

    /// Identity of the kernel at a catalog index.
    #[inline]
    pub(crate) fn kernel_identity(&self, index: u32) -> KernelIdentity {
        self.runtime.catalog().kernels()[index as usize].identity()
    }

    /// Bytes one set of private outputs occupies.
    pub(crate) fn output_bytes(&self) -> u64 {
        output_layout(self.runtime, self.outputs)
            .iter()
            .map(|(_, bytes)| *bytes as u64)
            .sum()
    }

    /// Bytes of every private output block, for the size classes a session leaves behind.
    pub(crate) fn output_sizes(&self) -> Vec<usize> {
        output_sizes(self.runtime, self.outputs)
    }

    /// The published production outputs of this call, or `None` when any output has
    /// no live published value to compare with.
    pub(crate) fn referent(&self) -> Option<Referent> {
        published_outputs(self.runtime, self.outputs).map(Referent::published)
    }

    /// Runs `candidate` once on private outputs under a tuning-priority grant and times
    /// it from output checkout to team join.
    ///
    /// # Errors
    ///
    /// [`Fault`] when the grant is short, the blocks cannot be had or the kernel fails.
    pub(crate) fn run(
        &self,
        candidate: &Candidate,
        compare: Compare<'_>,
    ) -> Result<TrialRun, Fault> {
        let runtime = self.runtime;
        let configuration = candidate.configuration;
        let layout = output_layout(runtime, self.outputs);
        let clock = runtime.tuning_clock();
        let started = clock();

        // Declared before the scope: dropped after the team has joined.
        let mut blocks = output_slots(self.outputs, self.aliases);
        let scratch = configuration.resources().scratch_bytes();
        checkout_outputs(
            runtime,
            (self.outputs, self.aliases),
            (blocks.as_mut(), self.exact, scratch),
        )
        .map_err(|_| Fault::Memory)?;

        let launch = Launch {
            device: self
                .outputs
                .first()
                .and_then(|plan| runtime.device(plan.device().id())),
            runtime,
            kernel: &runtime.catalog().kernels()[candidate.kernel_index as usize],
            attributes: self.attributes,
            numerics: self.numerics,
        };

        let client = runtime.cpu_client();
        let workers = configuration.workers().max(1) as usize;
        let request = AdmissionRequest::new(client, workers, AdmissionPriority::Tuning);

        runtime
            .cpu_executor()
            .scoped_with(request, |grant| {
                if !configuration.resources().fits_grant(grant.team_size()) {
                    return Err(Fault::Unfit);
                }
                let exact = grant
                    .exact_team(client, workers)
                    .map_err(|_| Fault::Unfit)?;
                exact.bind(configuration.resources());

                let mut outputs: Consist<_> = self
                    .outputs
                    .iter()
                    .zip(blocks.as_mut())
                    .map(|(plan, block)| {
                        let allocation = block.as_mut().expect("fresh output block");
                        let allocation = allocation.allocation_mut();
                        // SAFETY: exclusive private allocation covers the validated
                        // output layout; it drops after this scope joins.
                        unsafe {
                            KernelOutput::new(
                                plan.spec(runtime),
                                allocation.as_mut_ptr(),
                                allocation.capacity(),
                            )
                        }
                    })
                    .collect();

                run_bound(
                    &launch,
                    &exact,
                    (self.inputs, outputs.as_mut(), configuration),
                )
                .and_then(KernelOutcome::wait)
                .map_err(|_| Fault::Failed)
            })
            .map_err(|_| Fault::Unfit)??;

        #[cfg(test)]
        crate::runtime::after_trial(candidate, &block_spans(&blocks, &layout));
        let finished = clock();
        let nanos = finished.saturating_sub(started);

        let matches = match compare {
            Compare::Against(reference) => reference.matches(&block_spans(&blocks, &layout)),
            Compare::Skip | Compare::Keep => true,
        };

        let validation_nanos = clock().saturating_sub(finished);
        let kept = matches!(compare, Compare::Keep).then(|| Retained::of_blocks(blocks, layout));

        Ok(TrialRun {
            nanos,
            validation_nanos,
            matches,
            kept,
        })
    }
}
