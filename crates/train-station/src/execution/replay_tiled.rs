//! Replaying one tiled region on private outputs.

use crate::consist::Consist;
use crate::error::ErrorKind;
use crate::execution::candidate::Fault;
use crate::execution::publish::OutputPlan;
use crate::execution::reference::{Compare, Referent, Retained, TrialRun, block_spans};
use crate::execution::replay::{output_layout, output_sizes, published_outputs};
use crate::execution::tiled::{Storage, TiledRun};
use crate::runtime::{AdmissionPriority, AdmissionRequest, Candidate, Runtime};

/// A tiled invocation, replayable with any schedule of its plan's finite list.
pub(crate) struct TiledReplay<'a> {
    pub(super) run: &'a TiledRun<'a>,
    pub(super) outputs: &'a [OutputPlan<'a>],
}

impl TiledReplay<'_> {
    #[inline]
    pub(crate) fn runtime(&self) -> &Runtime {
        self.run.runtime
    }

    /// Bytes one set of private outputs occupies.
    pub(crate) fn output_bytes(&self) -> u64 {
        output_layout(self.run.runtime, self.outputs)
            .iter()
            .map(|(_, bytes)| *bytes as u64)
            .sum()
    }

    /// Bytes of every private output block, for the size classes a session leaves behind.
    pub(crate) fn output_sizes(&self) -> Vec<usize> {
        output_sizes(self.run.runtime, self.outputs)
    }

    /// The published production output of this call, if it is live.
    pub(crate) fn referent(&self) -> Option<Referent> {
        published_outputs(self.run.runtime, self.outputs).map(Referent::published)
    }

    /// Runs `candidate` once on a private output block under a tuning-priority grant,
    /// timed from block checkout to team join. The block and the scratch frame are
    /// declared before the scope and released after the team has joined.
    ///
    /// # Errors
    ///
    /// [`Fault`] when the grant is short, storage cannot be had or a rank fails.
    pub(crate) fn run(
        &self,
        candidate: &Candidate,
        compare: Compare<'_>,
    ) -> Result<TrialRun, Fault> {
        let runtime = self.run.runtime;
        let configuration = candidate.configuration;
        let layout = output_layout(runtime, self.outputs);
        let clock = runtime.tuning_clock();
        let started = clock();
        let workers = configuration.workers().max(1) as usize;
        let request =
            AdmissionRequest::new(runtime.cpu_client(), workers, AdmissionPriority::Tuning);

        let launched = runtime
            .cpu_executor()
            .scoped_with(request, |grant| {
                if !configuration.resources().fits_grant(grant.team_size()) {
                    return Err(Fault::Unfit);
                }
                self.run
                    .launch(grant, (&self.outputs[0], configuration, Storage::Trial))
                    .map_err(|error| {
                        if error.kind() == ErrorKind::Allocation {
                            Fault::Memory
                        } else {
                            Fault::Failed
                        }
                    })
            })
            .map_err(|_| Fault::Unfit)??;

        if launched.failure.is_some() {
            return Err(Fault::Failed);
        }

        let blocks = Consist::One([Some(launched.held)]);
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
