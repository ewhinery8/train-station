//! Native run descriptors, including untimed state observations.

use std::{mem::size_of, ptr};

use super::abi::{
    RUN_BACKWARD_CAPTURE, RUN_BACKWARD_COMPLETED, RUN_BACKWARD_PREPARE_SEEDED,
    RUN_FORWARD_BACKWARD_CAPTURE, RUN_FORWARD_BACKWARD_COMPLETED, RUN_FORWARD_CAPTURE,
    RUN_FORWARD_COMPLETED, RUN_PREPARE_FORWARD_TRACKED, RUN_PREPARE_TRACKED_SEEDED,
    RUN_RETAINED_CAPTURE, RUN_RETAINED_COMPLETED, RUN_RETAINED_PREPARE_SEEDED,
};

use super::{
    ABI_VERSION, RUN_BACKWARD_PREPARE, RUN_BACKWARD_TIMED, RUN_DIV_TRUNC_COMPLETED, RUN_FORWARD,
    RUN_FORWARD_BACKWARD_TIMED, RUN_FORWARD_TIMED, RUN_MIXED_FLOOR_COMPLETED, RUN_PREPARE_TRACKED,
    RUN_RETAINED_PREPARE, RUN_RETAINED_TIMED, RUN_VJP, TensorDescriptor,
};
#[cfg(test)]
use super::{
    RUN_DIV_TRUNC_ACCUMULATE, RUN_DIV_TRUNC_OBSERVATION, RUN_MIXED_FLOOR_OBSERVATION,
    RUN_TIMED_OBSERVATION,
};

#[repr(C)]
#[derive(Clone, Copy, Debug, Eq, PartialEq, Hash)]
pub struct RunDescriptor {
    pub(super) abi_version: u32,
    pub(super) struct_size: u32,
    pub(super) mode: u32,
    pub(super) seed_count: u32,
    pub(super) seeds: *const TensorDescriptor,
}

impl RunDescriptor {
    #[inline]
    pub const fn stateful_reset() -> Self {
        Self::forward_mode(super::abi::RUN_STATEFUL_RESET)
    }

    #[inline]
    pub const fn stateful_invoke(capture: bool) -> Self {
        Self::forward_mode(if capture {
            super::abi::RUN_STATEFUL_CAPTURE
        } else {
            super::abi::RUN_STATEFUL_INVOKE
        })
    }

    #[inline]
    pub const fn stateful_observe() -> Self {
        Self::forward_mode(super::abi::RUN_STATEFUL_OBSERVE)
    }

    /// Cache only the immutable tracked leaves/views for a forward lifecycle.
    #[inline]
    pub const fn prepare_forward_tracked() -> Self {
        Self::forward_mode(RUN_PREPARE_FORWARD_TRACKED)
    }

    /// Imports exactly one explicit typed cotangent during preparation, outside the clock.
    #[inline]
    pub const fn seeded(self, seed: *const TensorDescriptor) -> Self {
        let mode = match self.mode {
            RUN_PREPARE_TRACKED => RUN_PREPARE_TRACKED_SEEDED,
            RUN_BACKWARD_PREPARE => RUN_BACKWARD_PREPARE_SEEDED,
            RUN_RETAINED_PREPARE => RUN_RETAINED_PREPARE_SEEDED,
            _ => panic!("only prepared backward scopes accept a staged seed"),
        };

        Self {
            mode,
            seed_count: 1,
            seeds: seed,
            ..self
        }
    }

    /// Same invocation/publication owner; capture is enabled only with the clock disabled.
    #[inline]
    pub const fn completed(self, capture: bool) -> Self {
        let mode = match (self.mode, capture) {
            (RUN_FORWARD_TIMED, true) => RUN_FORWARD_CAPTURE,
            (RUN_FORWARD_BACKWARD_TIMED, true) => RUN_FORWARD_BACKWARD_CAPTURE,
            (RUN_BACKWARD_TIMED, true) => RUN_BACKWARD_CAPTURE,
            (RUN_RETAINED_TIMED, true) => RUN_RETAINED_CAPTURE,
            (RUN_FORWARD_TIMED, false) => RUN_FORWARD_COMPLETED,
            (RUN_FORWARD_BACKWARD_TIMED, false) => RUN_FORWARD_BACKWARD_COMPLETED,
            (RUN_BACKWARD_TIMED, false) => RUN_BACKWARD_COMPLETED,
            (RUN_RETAINED_TIMED, false) => RUN_RETAINED_COMPLETED,
            _ => panic!("only prepared invocation modes have a completed publication"),
        };

        Self { mode, ..self }
    }

    #[inline]
    pub const fn forward() -> Self {
        Self::forward_mode(RUN_FORWARD)
    }

    /// Timed forward; the result exports metadata only.
    #[inline]
    pub const fn forward_timed() -> Self {
        Self::forward_mode(RUN_FORWARD_TIMED)
    }

    #[inline]
    pub const fn prepare_tracked() -> Self {
        Self::forward_mode(RUN_PREPARE_TRACKED)
    }

    /// A single explicit cotangent consumed by a backward preparation mode.
    #[inline]
    pub const fn with_seed_descriptor(mut self, seed: *const TensorDescriptor) -> Self {
        self.seed_count = 1;
        self.seeds = seed;
        self
    }

    #[inline]
    pub const fn forward_backward_timed() -> Self {
        Self::forward_mode(RUN_FORWARD_BACKWARD_TIMED)
    }

    #[inline]
    pub const fn mixed_floor_completed() -> Self {
        Self::forward_mode(RUN_MIXED_FLOOR_COMPLETED)
    }

    /// Prepared recipe100 public backward with input-ordered exports and retired leaf owners.
    #[inline]
    pub const fn div_trunc_completed() -> Self {
        Self::forward_mode(RUN_DIV_TRUNC_COMPLETED)
    }

    /// Observe recipe100 backing before and after result, leaf and optional alias disposal.
    #[cfg(test)]
    #[inline]
    pub const fn div_trunc_observation(retain_alias: bool) -> Self {
        Self {
            seed_count: retain_alias as u32,
            ..Self::forward_mode(RUN_DIV_TRUNC_OBSERVATION)
        }
    }

    #[cfg(test)]
    #[inline]
    pub const fn mixed_floor_observation(retain_alias: bool) -> Self {
        Self {
            seed_count: retain_alias as u32,
            ..Self::forward_mode(RUN_MIXED_FLOOR_OBSERVATION)
        }
    }

    #[inline]
    pub const fn backward_prepare() -> Self {
        Self::forward_mode(RUN_BACKWARD_PREPARE)
    }

    #[inline]
    pub const fn backward_timed() -> Self {
        Self::forward_mode(RUN_BACKWARD_TIMED)
    }

    #[inline]
    pub const fn retained_prepare() -> Self {
        Self::forward_mode(RUN_RETAINED_PREPARE)
    }

    #[inline]
    pub const fn retained_timed() -> Self {
        Self::forward_mode(RUN_RETAINED_TIMED)
    }

    /// Untimed snapshot of the real prepared CPU floor-division timed runner.
    /// The optional exported alias is disposed after observing result disposal.
    #[cfg(test)]
    #[inline]
    pub const fn timed_observation(retain_alias: bool) -> Self {
        Self {
            seed_count: retain_alias as u32,
            ..Self::forward_mode(RUN_TIMED_OBSERVATION)
        }
    }

    #[inline]
    const fn forward_mode(mode: u32) -> Self {
        Self {
            abi_version: ABI_VERSION,
            struct_size: size_of::<Self>() as u32,
            mode,
            seed_count: 0,
            seeds: ptr::null(),
        }
    }

    #[inline]
    pub const fn vjp(seeds: *const TensorDescriptor, seed_count: u32) -> Self {
        Self {
            abi_version: ABI_VERSION,
            struct_size: size_of::<Self>() as u32,
            mode: RUN_VJP,
            seed_count,
            seeds,
        }
    }

    /// Untimed recipe100 backward preserving the supplied existing operand gradients.
    #[cfg(test)]
    #[inline]
    pub const fn div_trunc_accumulate(seeds: *const TensorDescriptor, seed_count: u32) -> Self {
        Self {
            mode: RUN_DIV_TRUNC_ACCUMULATE,
            ..Self::vjp(seeds, seed_count)
        }
    }
}
