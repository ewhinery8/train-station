//! Register-sized proofs returned by actual work, aggregated only in timed loops.

use super::super::timed_paths::{FLAG_FENCE, FLAG_MATERIALIZE, FLAG_REUSE, FLAG_SKIP};
use super::TimingScope;

const FORWARD: u8 = 1;
const BACKWARD: u8 = 2;
const EVALUATED: u8 = 4;
const FENCED: u8 = 8;
const MATERIALIZED: u8 = 16;
const REUSED: u8 = 32;
const RETIRED: u8 = 64;
const OBSERVED_RETIRED: u8 = crate::worker::wire::proof::RETIRED;

/// Stages required by the ticket, independent of what the iteration actually did.
#[derive(Clone, Copy, Debug, Eq, Hash, PartialEq)]
pub(super) struct RequiredWork(u8);

impl RequiredWork {
    #[inline]
    pub(super) const fn for_scope(scope: TimingScope) -> Self {
        Self(match scope {
            TimingScope::ForwardBackward => FORWARD | BACKWARD | EVALUATED,
            TimingScope::BackwardOnly | TimingScope::RetainedBackward => BACKWARD | EVALUATED,
            _ => FORWARD | EVALUATED,
        })
    }
}

/// Successful invocation, backward and completion helpers return these bits.
/// Setup and capture receipts never enter the timed block's aggregate.
#[derive(Clone, Copy, Debug, Default, Eq, Hash, PartialEq)]
pub(super) struct IterationReceipt(u8);

impl IterationReceipt {
    #[inline]
    pub(super) const fn retired() -> Self {
        Self(RETIRED)
    }

    #[inline]
    pub(super) const fn forward(materialized: bool) -> Self {
        Self(FORWARD | if materialized { MATERIALIZED } else { 0 })
    }

    #[inline]
    pub(super) const fn backward() -> Self {
        Self(BACKWARD)
    }

    #[inline]
    pub(super) const fn reused() -> Self {
        Self(REUSED)
    }

    #[inline]
    pub(super) const fn evaluated() -> Self {
        Self(EVALUATED)
    }

    #[inline]
    pub(super) const fn completion(evaluated: bool) -> Self {
        Self(FENCED | if evaluated { EVALUATED } else { 0 })
    }

    #[inline]
    pub(super) const fn evaluation_observed(self) -> bool {
        self.0 & EVALUATED != 0
    }

    #[inline]
    pub(super) fn merge(&mut self, other: Self) {
        self.0 |= other.0;
    }

    #[inline]
    const fn flags(self, required: RequiredWork) -> u8 {
        let mut flags = 0;
        if self.0 & (FENCED | EVALUATED) == FENCED | EVALUATED {
            flags |= FLAG_FENCE;
        }
        if self.0 & required.0 != required.0 {
            flags |= FLAG_SKIP;
        }
        if self.0 & REUSED != 0 {
            flags |= FLAG_REUSE;
        }
        if self.0 & MATERIALIZED != 0 {
            flags |= FLAG_MATERIALIZE;
        }
        if self.0 & RETIRED != 0 {
            flags |= OBSERVED_RETIRED;
        }

        flags
    }
}

/// Any timed iteration's fault taints the whole block; all must complete fences.
#[derive(Clone, Copy, Debug, Eq, Hash, PartialEq)]
pub(super) struct BlockReceipt(u8);

impl BlockReceipt {
    #[inline]
    pub(super) const fn new() -> Self {
        Self(FLAG_FENCE | OBSERVED_RETIRED)
    }

    #[inline]
    pub(super) fn include(&mut self, iteration: IterationReceipt, required: RequiredWork) {
        let flags = iteration.flags(required);
        let every = FLAG_FENCE | OBSERVED_RETIRED;
        self.0 = (self.0 & (flags | !every)) | (flags & !every);
    }

    #[inline]
    pub(super) const fn flags(self) -> u8 {
        self.0 & !OBSERVED_RETIRED
    }

    #[inline]
    pub(super) const fn proof_flags(self) -> u8 {
        self.0
    }
}
