//! The same fused-provider surface without a supported native CUDA target.

use std::sync::Arc;

use crate::cuda::{Artifact, CudaProvider, FusedOptions, FusedProbe, unsupported};
use crate::{Executable, Fusion, Provider, Runtime, RuntimeBuilder, TensorError};

/// Optional strict F32 Add/Mul generator; construction requires native CUDA support.
#[derive(Clone, Debug)]
pub struct CudaFusedProvider {
    unavailable: std::convert::Infallible,
}

impl CudaFusedProvider {
    /// Process-local generator ownership for this native context.
    #[inline]
    pub fn provider_identity(&self) -> crate::ProviderIdentity {
        match self.unavailable {}
    }

    /// # Errors
    /// Returns `ErrorKind::Device` when the target is unsupported.
    pub fn try_new(_: &CudaProvider) -> Result<Self, TensorError> {
        Err(unsupported())
    }

    /// # Errors
    /// Returns `ErrorKind::Device` without native CUDA support.
    pub fn options(self, _: FusedOptions) -> Result<Self, TensorError> {
        Err(unsupported())
    }

    /// Attaches launch and generation counters to the provider.
    #[must_use]
    pub fn with_probe(self, _: Arc<FusedProbe>) -> Self {
        match self.unavailable {}
    }

    /// Attaches a verified build-produced PTX artifact.
    #[must_use]
    pub fn with_artifact(self, _: Artifact) -> Self {
        match self.unavailable {}
    }

    /// # Errors
    /// Returns `ErrorKind::Device` without native CUDA support.
    pub fn definition(&self, _: &Runtime, _: usize) -> Result<Fusion, TensorError> {
        Err(unsupported())
    }

    /// # Errors
    /// Returns `ErrorKind::Device` without native CUDA support.
    pub fn compile(&self, _: &Runtime, _: usize) -> Result<Arc<Executable>, TensorError> {
        Err(unsupported())
    }
}

impl Provider for CudaFusedProvider {
    fn install(&self, _: &mut RuntimeBuilder) -> Result<(), TensorError> {
        Err(unsupported())
    }
}
