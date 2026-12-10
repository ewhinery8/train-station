//! A tiled region as a tuning subject: its finite, prevalidated schedule list.
//!
//! The plan builds every schedule it may run, with the scratch frame each needs, when
//! it is compiled. A tuned winner is therefore always one of that list: a record whose
//! winner is not in it is ignored, never bound.

use crate::kernel::KernelConfiguration;
use crate::layout::Layout;
use crate::operation::{FailureBehavior, Numerics, TensorSpec};
use crate::plan::Identity;
use crate::runtime::Runtime;
use crate::runtime::tuning::TuningDecline;
use crate::runtime::tuning::record::Candidate;
use crate::runtime::tuning::subject::{
    Barren, Frame, KeyCache, Kind, Order, Proposed, Residency, Subject,
};

/// One tiled invocation: the region's identity, the actual operands and its list.
pub(crate) struct TiledCase<'a> {
    pub(crate) runtime: &'a Runtime,
    /// The region definition's canonical identity bytes.
    pub(crate) definition: &'a [u8],
    pub(crate) inputs: &'a [TensorSpec<&'a Layout>],
    pub(crate) output: TensorSpec<&'a Layout>,
    pub(crate) numerics: Numerics,
    pub(crate) configurations: &'a [KernelConfiguration],
    pub(crate) failure: FailureBehavior,
    pub(crate) worker_limit: u32,
    /// The call was recorded for gradients and is never replayed.
    pub(crate) tracked: bool,
    pub(crate) key: KeyCache,
}

impl TiledCase<'_> {
    fn frame(&self) -> Frame {
        Frame {
            residency: Residency::NotApplicable,
            worker_limit: self.worker_limit,
            preferred_numa: self.runtime.preferred_numa(),
        }
    }
}

impl Subject for TiledCase<'_> {
    #[inline]
    fn runtime(&self) -> &Runtime {
        self.runtime
    }

    fn ineligible(&self, _: &Candidate) -> Option<TuningDecline> {
        if !self.runtime.dispatch_mode().is_automatic() {
            Some(TuningDecline::ForcedDispatch)
        } else if !self.numerics.is_strict() {
            Some(TuningDecline::Numerics)
        } else if !self.failure.is_content_total()
            || self
                .configurations
                .iter()
                .any(|configuration| !configuration.replay())
        {
            Some(TuningDecline::NotReplayable)
        } else if self.tracked {
            Some(TuningDecline::TrackedInputs)
        } else {
            None
        }
    }

    #[inline]
    fn residency(&self) -> Residency {
        Residency::NotApplicable
    }

    #[inline]
    fn key_cache(&self) -> &KeyCache {
        &self.key
    }

    fn encode(&self, identity: &mut Identity<'_>) {
        Frame::begin(identity, Kind::Tiled);
        identity.field(self.definition);
        identity.word(usize::from(self.numerics.bits()));
        identity.word(self.inputs.len());
        for spec in self.inputs {
            identity.geometry(*spec);
        }
        identity.geometry(self.output);
        self.frame().end(identity);
    }

    fn bucket(&self, identity: &mut Identity<'_>) {
        Frame::begin(identity, Kind::Tiled);
        identity.field(self.definition);
        identity.word(usize::from(self.numerics.bits()));
        for spec in self.inputs {
            identity.bucketed_geometry(*spec);
        }
        identity.bucketed_geometry(self.output);
        identity.word(self.worker_limit as usize);
    }

    fn proposals(&self, incumbent: Candidate) -> Result<Proposed, Barren> {
        let parameters = incumbent.configuration.parameters();
        let mut candidates: Vec<Candidate> = Vec::with_capacity(self.configurations.len());

        for configuration in self.configurations {
            if !configuration.replay() {
                return Err(Barren::NotReplayable);
            }
            if candidates
                .iter()
                .any(|existing| existing.configuration.parameters() == configuration.parameters())
            {
                continue;
            }
            candidates.push(Candidate {
                kernel_index: 0,
                ordinal: candidates.len() as u8,
                configuration: *configuration,
            });
        }

        // A schedule outside the list has no scratch frame and cannot be launched.
        let position = candidates
            .iter()
            .position(|candidate| candidate.configuration.parameters() == parameters)
            .ok_or(Barren::NoCandidates { omitted: 0 })?;

        Ok(Proposed {
            candidates,
            incumbent: position,
            omitted: 0,
            order: Order::Analytical,
        })
    }
}
