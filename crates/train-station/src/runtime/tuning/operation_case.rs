//! A single-operation call as a tuning subject.

use crate::plan::Identity;
use crate::runtime::Runtime;
use crate::runtime::tuning::candidates::{Call, operation_proposals};
use crate::runtime::tuning::key::KeyFacts;
use crate::runtime::tuning::record::Candidate;
use crate::runtime::tuning::subject::{Barren, KeyCache, Proposed, Residency, Subject};
use crate::runtime::tuning::{TuningDecline, TuningState};

/// One dispatched operation: its call facts and its streamed key.
pub(crate) struct OperationCase<'c, 'a> {
    pub(crate) call: &'c Call<'a>,
    pub(crate) facts: KeyFacts<'c>,
    pub(crate) key: KeyCache,
}

impl Subject for OperationCase<'_, '_> {
    #[inline]
    fn runtime(&self) -> &Runtime {
        self.call.runtime
    }

    fn ineligible(&self, incumbent: &Candidate) -> Option<TuningDecline> {
        TuningState::ineligible(self.call, incumbent.configuration)
    }

    #[inline]
    fn residency(&self) -> Residency {
        Residency::NotApplicable
    }

    #[inline]
    fn encode(&self, identity: &mut Identity<'_>) {
        self.facts.encode(identity);
    }

    #[inline]
    fn key_cache(&self) -> &KeyCache {
        &self.key
    }

    fn bucket(&self, identity: &mut Identity<'_>) {
        self.facts.encode_bucket(identity);
    }

    fn proposals(&self, incumbent: Candidate) -> Result<Proposed, Barren> {
        Ok(operation_proposals(self.call, incumbent))
    }
}
