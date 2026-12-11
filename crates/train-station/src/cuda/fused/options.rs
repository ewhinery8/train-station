//! Options of generated fused kernels.
use crate::cuda::fused::schedule::name;

pub(crate) const DEFAULT_BLOCK: u32 = 256;
pub(crate) const DEFAULT_WIDTH: u32 = 4;

/// Launch geometry and policy of generated fused kernels, passed to
/// [`CudaFusedProvider::options`](crate::cuda::CudaFusedProvider::options) or
/// [`Artifact::build`](crate::cuda::Artifact::build).
///
/// Start from [`FusedOptions::new`] and chain the `with_*` methods.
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
    /// The default options: block 256, width 4, candidates on, runtime emission on, graphs and
    /// timing off.
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }

    /// Sets the threads per block of the default schedule: 128, 256, 512 or 1024. Other values
    /// are rejected where the options are used.
    #[must_use]
    pub const fn with_block(mut self, block: u32) -> Self {
        self.block = block;
        self
    }

    /// Sets the elements per thread of the default schedule: 1, 2, 4 or 8. Operands that are not
    /// sufficiently aligned, or too few elements, run with width 1. Other values are rejected
    /// where the options are used.
    #[must_use]
    pub const fn with_width(mut self, width: u32) -> Self {
        self.width = width;
        self
    }

    /// Launches through pooled CUDA graph instances rebound to each call's addresses (off by
    /// default). A context pools at most four instances; concurrent calls beyond that launch
    /// ordinarily. Results are bit-identical either way.
    #[must_use]
    pub const fn with_graphs(mut self, graphs: bool) -> Self {
        self.graphs = graphs;
        self
    }

    /// Offers the neighboring block and width schedules to tuning (on by default). Each
    /// distinct block is one more module loaded when the region is compiled. Off, only the
    /// default schedule is loaded.
    #[must_use]
    pub const fn with_candidates(mut self, candidates: bool) -> Self {
        self.candidates = candidates;
        self
    }

    /// Measures each generated launch with CUDA events (off by default) and records the elapsed
    /// device time in the [`FusedProbe`](crate::cuda::FusedProbe). Diagnostic only: tuning never
    /// reads it, and it costs nothing when off.
    #[must_use]
    pub const fn with_timing(mut self, timing: bool) -> Self {
        self.timing = timing;
        self
    }

    /// Sets whether the generator may emit PTX when a region is compiled (on by default). Off,
    /// only an installed [`Artifact`](crate::cuda::Artifact) (see
    /// [`CudaFusedProvider::with_artifact`](crate::cuda::CudaFusedProvider::with_artifact)) can
    /// serve a request; any other request is declined and runs on the ordinary device kernels.
    #[must_use]
    pub const fn with_runtime_emission(mut self, runtime_emission: bool) -> Self {
        self.runtime_emission = runtime_emission;
        self
    }

    /// Whether the generator may emit PTX when a region is compiled.
    #[inline]
    pub const fn runtime_emission(self) -> bool {
        self.runtime_emission
    }

    /// Whether launches go through pooled CUDA graph instances.
    #[inline]
    pub const fn graphs(self) -> bool {
        self.graphs
    }

    /// Whether neighboring block and width schedules are offered to tuning.
    #[inline]
    pub const fn candidates(self) -> bool {
        self.candidates
    }

    /// Whether each generated launch is measured with CUDA events.
    #[inline]
    pub const fn timing(self) -> bool {
        self.timing
    }

    /// Threads per block of the default schedule.
    #[inline]
    pub const fn block(self) -> u32 {
        self.block
    }

    /// Elements per thread of the default schedule.
    #[inline]
    pub const fn width(self) -> u32 {
        self.width
    }

    pub(crate) const fn valid(self) -> bool {
        name(self.block, self.width).is_some()
    }
}
