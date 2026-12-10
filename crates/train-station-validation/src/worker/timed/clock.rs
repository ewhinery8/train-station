//! Explicit clock policy shared by panel execution and untimed lifecycle proof.

use std::time::Instant;

use crate::worker::{CaseRequest, RunKind};

#[derive(Clone, Copy, Debug, Eq, PartialEq, Hash)]
pub(crate) enum Clock {
    Collect,
    Disabled,
}

impl Clock {
    #[inline]
    pub(crate) fn for_request(request: &CaseRequest) -> Self {
        if request.run_kind() == RunKind::DispatchProof {
            Self::Disabled
        } else {
            Self::Collect
        }
    }

    #[inline]
    pub(crate) fn start(self) -> Option<Instant> {
        match self {
            Self::Collect => Some(Instant::now()),
            Self::Disabled => None,
        }
    }

    #[inline]
    pub(crate) fn elapsed(started: Option<Instant>) -> u64 {
        started.map_or(0, |started| started.elapsed().as_nanos() as u64)
    }
}
