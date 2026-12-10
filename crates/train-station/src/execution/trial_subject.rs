//! The replayable form of a tuning subject: what a session times, compares and keeps.

use crate::execution::candidate::Fault;
use crate::execution::publish::OutputPlan;
use crate::execution::reference::{Compare, Referent, TrialRun};
use crate::execution::replay::OperationReplay;
use crate::execution::replay_tiled::TiledReplay;
use crate::execution::tiled::TiledRun;
use crate::kernel::KernelIdentity;
use crate::memory::payload_alignment;
use crate::plan::VariantReplay;
use crate::runtime::{Candidate, Runtime};

const TILED: KernelIdentity = KernelIdentity {
    name: "interpreted_tile",
    version: "1.0.0",
};
const VARIANT: KernelIdentity = KernelIdentity {
    name: "compiled_variant",
    version: "1.0.0",
};

/// One call, one tiled region or one compiled definition, replayable on private
/// outputs. Candidates name a kernel schedule, a tiled schedule or a variant.
pub(crate) enum TrialSubject<'a> {
    Operation(OperationReplay<'a>),
    Tiled(TiledReplay<'a>),
    Variants(VariantReplay<'a>),
}

impl<'a> TrialSubject<'a> {
    #[inline]
    pub(super) fn tiled(run: &'a TiledRun<'a>, outputs: &'a [OutputPlan<'a>]) -> Self {
        Self::Tiled(TiledReplay { run, outputs })
    }

    #[inline]
    pub(crate) fn runtime(&self) -> &Runtime {
        match self {
            Self::Operation(replay) => replay.runtime(),
            Self::Tiled(replay) => replay.runtime(),
            Self::Variants(replay) => replay.runtime(),
        }
    }

    /// Identity named in a quarantine diagnostic for the candidate at `index`.
    pub(crate) fn kernel_identity(&self, index: u32) -> KernelIdentity {
        match self {
            Self::Operation(replay) => replay.kernel_identity(index),
            Self::Tiled(_) => TILED,
            Self::Variants(_) => VARIANT,
        }
    }

    /// Bytes one set of private outputs occupies.
    pub(crate) fn output_bytes(&self) -> u64 {
        match self {
            Self::Operation(replay) => replay.output_bytes(),
            Self::Tiled(replay) => replay.output_bytes(),
            Self::Variants(replay) => replay.output_bytes(),
        }
    }

    /// Evicts the cached blocks of the size classes this subject's outputs use. Run when
    /// a session ends, with the call's own outputs still live: the trial blocks it
    /// returned to the ready cache are the only ones of those classes left, and keeping
    /// them would make every later production call cycle through more blocks than before.
    pub(crate) fn release_residue(&self) {
        let sizes = match self {
            Self::Operation(replay) => replay.output_sizes(),
            Self::Tiled(replay) => replay.output_sizes(),
            Self::Variants(replay) => replay.output_sizes(),
        };
        let pool = self.runtime().pool();
        for bytes in sizes.into_iter().filter(|&bytes| bytes >= 64) {
            pool.trim_class(bytes, payload_alignment(bytes, 4));
        }
    }

    /// The bytes every candidate of this step must reproduce. Runs no timed trial; a
    /// compiled definition makes its reference by running the complete source.
    pub(crate) fn referent(&self) -> Option<Referent> {
        match self {
            Self::Operation(replay) => replay.referent(),
            Self::Tiled(replay) => replay.referent(),
            Self::Variants(replay) => replay.referent(),
        }
    }

    /// The candidate whose first run becomes the reference of a preparation.
    pub(crate) fn reference_candidate(&self, incumbent: Candidate) -> Candidate {
        match self {
            Self::Variants(_) => Candidate::SOURCE,
            _ => incumbent,
        }
    }

    /// Runs `candidate` once on private outputs under a tuning-priority grant.
    ///
    /// # Errors
    ///
    /// [`Fault`] when the grant is short, storage cannot be had or the run fails.
    pub(crate) fn run(
        &self,
        candidate: &Candidate,
        compare: Compare<'_>,
    ) -> Result<TrialRun, Fault> {
        match self {
            Self::Operation(replay) => replay.run(candidate, compare),
            Self::Tiled(replay) => replay.run(candidate, compare),
            Self::Variants(replay) => replay.run(candidate, compare),
        }
    }
}
