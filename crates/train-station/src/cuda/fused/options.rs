//! Generated-kernel geometry, tuning candidates and evidence switches.
use crate::cuda::fused::schedule::name;

pub(crate) const DEFAULT_BLOCK: u32 = 256;
pub(crate) const DEFAULT_WIDTH: u32 = 4;

/// Generated-kernel geometry and launch policy.
#[derive(Clone, Copy, Debug, Eq, PartialEq, Hash)]
pub struct FusedOptions {
    pub(crate) block: u32,
    pub(crate) width: u32,
    pub(crate) graphs: bool,
    pub(crate) candidates: bool,
    pub(crate) timing: bool,
    pub(crate) runtime_emission: bool,
}

impl Default for FusedOptions {
    fn default() -> Self {
        Self {
            block: DEFAULT_BLOCK,
            width: DEFAULT_WIDTH,
            graphs: false,
            candidates: true,
            timing: false,
            runtime_emission: true,
        }
    }
}

impl FusedOptions {
    /// The default options: block 256, width 4, candidates on, graphs and timing off.
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }

    /// Threads per block of the analytical default: 128, 256, 512 or 1024.
    #[must_use]
    pub const fn with_block(mut self, block: u32) -> Self {
        self.block = block;
        self
    }

    /// Elements per thread of the analytical default when operands allow: 1, 2, 4 or 8.
    #[must_use]
    pub const fn with_width(mut self, width: u32) -> Self {
        self.width = width;
        self
    }

    /// Launch through pooled CUDA graph instances rebound to each call's addresses (at most
    /// four per context; concurrent calls beyond that launch ordinarily). Off by default
    /// until a paired measurement shows it cheaper on the host than a plain launch; the
    /// results are bit-identical either way. A runtime policy: not part of the compile key.
    /// Tuning trials run under the same policy and compete for the same four instances.
    #[must_use]
    pub const fn with_graphs(mut self, graphs: bool) -> Self {
        self.graphs = graphs;
        self
    }

    /// Publishes the neighbouring block and width schedules to tuning (on by default). Each
    /// distinct block is one more module loaded at compile time, so every schedule exists
    /// before any trial and a trial has no first-use failure window. Off, the entry has the
    /// one default schedule and loads one module.
    #[must_use]
    pub const fn with_candidates(mut self, candidates: bool) -> Self {
        self.candidates = candidates;
        self
    }

    /// Measures each generated launch with CUDA events (off by default): the flight's start
    /// and end events keep timing enabled and the elapsed device time is recorded in the
    /// `FusedProbe`. Evidence only. It never reaches the tuning selector, which
    /// times the fenced end-to-end call, and it costs nothing when off.
    #[must_use]
    pub const fn with_timing(mut self, timing: bool) -> Self {
        self.timing = timing;
        self
    }

    /// Whether the generator may emit PTX at compile time (on by default). Off, a request is
    /// served only by an installed build-produced artifact (`CudaFusedProvider::with_artifact`)
    /// and every other request is declined, so a deployment can forbid runtime emission
    /// while the ordinary device kernels stay available.
    #[must_use]
    pub const fn with_runtime_emission(mut self, runtime_emission: bool) -> Self {
        self.runtime_emission = runtime_emission;
        self
    }

    /// Whether the generator may emit PTX at compile time.
    #[inline]
    pub const fn runtime_emission(self) -> bool {
        self.runtime_emission
    }

    /// Whether launches go through pooled CUDA graph instances.
    #[inline]
    pub const fn graphs(self) -> bool {
        self.graphs
    }

    /// Whether neighbouring block and width schedules are published to tuning.
    #[inline]
    pub const fn candidates(self) -> bool {
        self.candidates
    }

    /// Whether each generated launch is measured with CUDA events.
    #[inline]
    pub const fn timing(self) -> bool {
        self.timing
    }

    /// Threads per block of the analytical default.
    #[inline]
    pub const fn block(self) -> u32 {
        self.block
    }

    /// Elements per thread of the analytical default.
    #[inline]
    pub const fn width(self) -> u32 {
        self.width
    }

    pub(crate) const fn valid(self) -> bool {
        name(self.block, self.width).is_some()
    }
}
