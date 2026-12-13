//! The fused-provider API on targets without native CUDA support.

use std::sync::Arc;

use crate::cuda::{Artifact, CudaProvider, FusedOptions, FusedProbe, unsupported};
use crate::plan::{Executable, Fusion};
use crate::runtime::Provider;
use crate::{Runtime, RuntimeBuilder, TensorError};

/// Fuses chains of F32 Add and Mul into one generated kernel on a CUDA context.
///
/// At [`Runtime::compile`], a linear chain of 1 to 8 F32 `add`/`mul` nodes over at most four
/// equal-shape contiguous operands becomes one kernel, bit-identical to the ordinary kernels.
/// Any other region, dtype, layout or numerics, and any module the driver fails to load, runs
/// on the ordinary device kernels instead.
///
/// Install it after the [`CudaProvider`] it was created from. On targets without native CUDA
/// support every constructor returns [`ErrorKind::Device`](crate::ErrorKind::Device).
#[derive(Clone, Debug)]
pub struct CudaFusedProvider {
    unavailable: std::convert::Infallible,
}

impl CudaFusedProvider {
    /// The process-local identity this provider's generator is registered under. It identifies
    /// the CUDA context.
    #[inline]
    pub fn provider_identity(&self) -> crate::runtime::ProviderIdentity {
        match self.unavailable {}
    }

    /// Creates a fused provider for the context of `provider`, with default [`FusedOptions`].
    ///
    /// # Errors
    /// [`ErrorKind::Device`](crate::ErrorKind::Device): this target has no native CUDA support.
    pub fn try_new(_: &CudaProvider) -> Result<Self, TensorError> {
        Err(unsupported())
    }

    /// Sets the launch options.
    ///
    /// # Errors
    /// [`ErrorKind::Device`](crate::ErrorKind::Device): this target has no native CUDA support.
    pub fn options(self, _: FusedOptions) -> Result<Self, TensorError> {
        Err(unsupported())
    }

    /// Records generator requests, modules and launches in `probe`.
    #[must_use]
    pub fn with_probe(self, _: Arc<FusedProbe>) -> Self {
        match self.unavailable {}
    }

    /// Serves requests from a build-produced [`Artifact`]. When its manifest matches a request,
    /// the stored PTX goes to the driver and nothing is emitted. A request it does not serve is
    /// counted in the probe, then emitted at compile time or, when
    /// [`FusedOptions::with_runtime_emission`] is off, declined.
    ///
    /// An artifact is verified when it is built or parsed; installing it does not verify it
    /// again.
    #[must_use]
    pub fn with_artifact(self, _: Artifact) -> Self {
        match self.unavailable {}
    }

    /// The fusion definition `(input0 + input1) * input2` over three F32 operands of this
    /// context, each of rank `rank` with runtime-sized dimensions. The generator recognizes any
    /// supported chain by structure; this is the one definition the provider publishes.
    ///
    /// # Errors
    /// [`ErrorKind::Device`](crate::ErrorKind::Device): this target has no native CUDA support.
    pub fn definition(&self, _: &Runtime, _: usize) -> Result<Fusion, TensorError> {
        Err(unsupported())
    }

    /// Builds [`Self::definition`] for `rank` and compiles it with default compile options.
    ///
    /// # Errors
    /// [`ErrorKind::Device`](crate::ErrorKind::Device): this target has no native CUDA support.
    pub fn compile(&self, _: &Runtime, _: usize) -> Result<Arc<Executable>, TensorError> {
        Err(unsupported())
    }
}

impl Provider for CudaFusedProvider {
    fn install(&self, _: &mut RuntimeBuilder) -> Result<(), TensorError> {
        Err(unsupported())
    }
}
