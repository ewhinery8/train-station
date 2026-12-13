//! CUDA device and fusion providers (`cuda` feature).
//!
//! [`CudaProvider`] runs F32 equal-shape contiguous Add and Mul, rank-2 Matmul, their gradients
//! and F32 fills on one CUDA device. Anything else returns [`ErrorKind::Device`] and never falls
//! back to the CPU. [`CudaFusedProvider`] fuses short Add/Mul chains into generated kernels,
//! and [`Artifact`] carries the generated PTX from a build script. Building needs no CUDA
//! toolkit: the driver (`libcuda.so.1`) and NVRTC (`libnvrtc.so.13`) load when the first
//! provider is constructed. Native execution is x86-64 Linux GNU only; on other targets
//! construction returns [`ErrorKind::Device`].
//!
//! Install the CPU provider first for the shared dtypes and operation definitions:
//!
//! ```no_run
//! use train_station::cuda::CudaProvider;
//! use train_station::{BuiltinCpuProvider, Runtime, Tensor};
//!
//! let mut builder = Runtime::builder().install(BuiltinCpuProvider)?;
//! let provider = CudaProvider::try_new(0, "training")?;
//! let device = provider.install_device(&mut builder)?;
//! let runtime = builder.default_device(device).build()?;
//! runtime.enter(|| -> Result<(), train_station::TensorError> {
//!     let output = Tensor::ones(&[32, 64])?.matmul(&Tensor::full(&[64, 32], 0.25)?)?;
//!     let host = output.to_device(runtime.cpu_device().unwrap())?;
//!     assert_eq!(host.to_vec::<f32>()?[0], 16.0);
//!     Ok(())
//! })?;
//! # Ok::<(), train_station::TensorError>(())
//! ```
//!
//! Requirements, library search (`CUDA_DRIVER_LIB_DIR`, `CUDA_NVRTC_LIB_DIR`), the supported
//! domain and resource limits are in the
//! [CUDA guide](https://github.com/ewhinery8/train-station/blob/master/docs/cuda.md).

#[cfg(all(
    target_arch = "x86_64",
    target_os = "linux",
    target_env = "gnu",
    target_pointer_width = "64"
))]
use crate::runtime::Device;
use crate::runtime::{DeviceIdentity, Provider};
use crate::{DeviceInstance, ErrorKind, RuntimeBuilder, TensorError};

#[cfg(all(
    target_arch = "x86_64",
    target_os = "linux",
    target_env = "gnu",
    target_pointer_width = "64"
))]
mod context;
#[cfg(all(
    target_arch = "x86_64",
    target_os = "linux",
    target_env = "gnu",
    target_pointer_width = "64"
))]
mod ffi;
mod fused;
#[cfg(any(
    all(
        target_arch = "x86_64",
        target_os = "linux",
        target_env = "gnu",
        target_pointer_width = "64"
    ),
    test
))]
mod kernel_signature;
#[cfg(all(
    target_arch = "x86_64",
    target_os = "linux",
    target_env = "gnu",
    target_pointer_width = "64"
))]
mod kernels;
#[cfg(all(
    target_arch = "x86_64",
    target_os = "linux",
    target_env = "gnu",
    target_pointer_width = "64"
))]
mod memory;
mod probe;
mod release;

pub use fused::{CudaFusedProvider, FusedProbe};
pub use fused::{FusedOptions, artifact as fused_artifact, ptx as fused_ptx};
pub use fused_artifact::{Artifact, ArtifactModule, Mismatch};
pub use probe::CudaProbe;
pub use release::ReleaseFailure;

/// Device provider that owns one CUDA driver context on one GPU.
///
/// Each constructed provider creates its own context; clones share it. The label given at
/// construction is diagnostic only: equal labels never make two contexts the same device.
/// Install the CPU provider first, then [`CudaProvider::install_device`] (see the module
/// documentation).
#[derive(Clone, Debug)]
pub struct CudaProvider {
    #[cfg(all(
        target_arch = "x86_64",
        target_os = "linux",
        target_env = "gnu",
        target_pointer_width = "64"
    ))]
    context: std::sync::Arc<context::Context>,
    #[cfg(not(all(
        target_arch = "x86_64",
        target_os = "linux",
        target_env = "gnu",
        target_pointer_width = "64"
    )))]
    unavailable: std::convert::Infallible,
}

impl CudaProvider {
    /// Creates a context on GPU `ordinal`, labeled `context`, and compiles the built-in kernels
    /// with NVRTC.
    ///
    /// A failure to restore the previous driver context aborts the process rather than
    /// unwinding.
    ///
    /// # Errors
    /// [`ErrorKind::Device`] for every failure:
    /// - the target is not x86-64 Linux GNU;
    /// - `ordinal` is negative or the label is empty;
    /// - the driver or NVRTC library, or a required symbol, is missing (the message names what
    ///   to install), or the driver is older than 13 or NVRTC is not 13.x;
    /// - the driver, NVRTC or the device reports a failure.
    ///
    /// The first library load result is cached for the process lifetime.
    pub fn try_new(ordinal: i32, context: impl Into<String>) -> Result<Self, TensorError> {
        #[cfg(all(
            target_arch = "x86_64",
            target_os = "linux",
            target_env = "gnu",
            target_pointer_width = "64"
        ))]
        {
            Ok(Self {
                context: context::Context::new(ordinal, context)?,
            })
        }

        #[cfg(not(all(
            target_arch = "x86_64",
            target_os = "linux",
            target_env = "gnu",
            target_pointer_width = "64"
        )))]
        {
            let _ = (ordinal, context);
            Err(unsupported())
        }
    }

    /// As [`Self::try_new`], with a context whose kernel launches and host waits are counted in
    /// `probe`. Clones and generated modules share the counters; a context without a probe
    /// updates none.
    ///
    /// # Errors
    /// The errors of [`Self::try_new`].
    pub fn try_new_with_probe(
        ordinal: i32,
        context: impl Into<String>,
        probe: std::sync::Arc<CudaProbe>,
    ) -> Result<Self, TensorError> {
        #[cfg(all(
            target_arch = "x86_64",
            target_os = "linux",
            target_env = "gnu",
            target_pointer_width = "64"
        ))]
        {
            Ok(Self {
                context: context::Context::new_with_probe(ordinal, context, Some(probe))?,
            })
        }

        #[cfg(not(all(
            target_arch = "x86_64",
            target_os = "linux",
            target_env = "gnu",
            target_pointer_width = "64"
        )))]
        {
            let _ = (ordinal, context, probe);
            Err(unsupported())
        }
    }

    /// The label given at construction. It does not determine context ownership.
    #[inline]
    pub fn label(&self) -> &str {
        #[cfg(all(
            target_arch = "x86_64",
            target_os = "linux",
            target_env = "gnu",
            target_pointer_width = "64"
        ))]
        {
            &self.context.label
        }
        #[cfg(not(all(
            target_arch = "x86_64",
            target_os = "linux",
            target_env = "gnu",
            target_pointer_width = "64"
        )))]
        match self.unavailable {}
    }

    /// Process-local provider identity for kernel ownership and force requests.
    #[inline]
    pub fn provider_identity(&self) -> crate::runtime::ProviderIdentity {
        crate::runtime::ProviderIdentity::of::<Self>("1.0.0")
            .with_instance(self.identity().context_instance())
            .with_portable_name("train-station::cuda")
    }

    /// This provider's catalog identity. Its context family is `"cuda"`; an opaque
    /// instance distinguishes native contexts independently of [`Self::label`].
    #[inline]
    pub fn identity(&self) -> DeviceIdentity {
        #[cfg(all(
            target_arch = "x86_64",
            target_os = "linux",
            target_env = "gnu",
            target_pointer_width = "64"
        ))]
        {
            self.context.identity
        }
        #[cfg(not(all(
            target_arch = "x86_64",
            target_os = "linux",
            target_env = "gnu",
            target_pointer_width = "64"
        )))]
        match self.unavailable {}
    }

    /// The first eight device-memory releases the driver did not confirm, in order. Each record
    /// holds the driver status, address, size and memory kind. Later failures are counted by
    /// [`Self::unconfirmed_release_count`] and [`Self::unconfirmed_release_bytes`] but not
    /// recorded.
    pub fn release_failures(&self) -> Vec<ReleaseFailure> {
        #[cfg(all(
            target_arch = "x86_64",
            target_os = "linux",
            target_env = "gnu",
            target_pointer_width = "64"
        ))]
        {
            self.context.release_diagnostics.records()
        }
        #[cfg(not(all(
            target_arch = "x86_64",
            target_os = "linux",
            target_env = "gnu",
            target_pointer_width = "64"
        )))]
        match self.unavailable {}
    }

    #[inline]
    /// Number of releases the driver did not confirm, including those past the eight recorded.
    pub fn unconfirmed_release_count(&self) -> usize {
        #[cfg(all(
            target_arch = "x86_64",
            target_os = "linux",
            target_env = "gnu",
            target_pointer_width = "64"
        ))]
        {
            self.context.release_diagnostics.count()
        }
        #[cfg(not(all(
            target_arch = "x86_64",
            target_os = "linux",
            target_env = "gnu",
            target_pointer_width = "64"
        )))]
        match self.unavailable {}
    }

    /// Total size in bytes of the allocations whose release was not confirmed, saturating on
    /// overflow. This is not a measurement of live device memory: a failed free may have
    /// completed. After such a failure the context stays alive until the process exits.
    #[inline]
    pub fn unconfirmed_release_bytes(&self) -> usize {
        #[cfg(all(
            target_arch = "x86_64",
            target_os = "linux",
            target_env = "gnu",
            target_pointer_width = "64"
        ))]
        {
            self.context.release_diagnostics.bytes()
        }
        #[cfg(not(all(
            target_arch = "x86_64",
            target_os = "linux",
            target_env = "gnu",
            target_pointer_width = "64"
        )))]
        match self.unavailable {}
    }

    /// Registers this context's device and kernels with `builder` and returns the device, which
    /// can be passed to the builder's `default_device`.
    ///
    /// A failed registration leaves the builder unchanged, so after installing a missing
    /// operation you can retry on the same builder.
    ///
    /// # Errors
    /// - [`ErrorKind::Device`] if the canonical Add, Mul and Matmul operations are not installed
    ///   (install the CPU provider first), the target is unsupported, or the builder already
    ///   holds too many CUDA contexts.
    /// - [`ErrorKind::Catalog`] if this context or its kernels are already installed, or a
    ///   catalog is full.
    pub fn install_device(
        &self,
        builder: &mut RuntimeBuilder,
    ) -> Result<DeviceInstance, TensorError> {
        #[cfg(all(
            target_arch = "x86_64",
            target_os = "linux",
            target_env = "gnu",
            target_pointer_width = "64"
        ))]
        {
            use std::sync::Arc;
            kernel_signature::require_supported_operations(builder)?;
            let device = builder.validate_device_registration(self.context.identity)?;
            let specs = kernels::registrations(builder, &self.context, device)?;

            let backend = Arc::new(memory::Backend::new(Arc::clone(&self.context)));
            let device = builder.register_shared_device_backend(
                self.context.identity,
                Arc::clone(&backend) as Arc<dyn Device>,
            )?;
            backend.bind(device);
            kernels::install(builder, &self.context, specs)?;
            Ok(device)
        }

        #[cfg(not(all(
            target_arch = "x86_64",
            target_os = "linux",
            target_env = "gnu",
            target_pointer_width = "64"
        )))]
        {
            let _ = builder;
            Err(unsupported())
        }
    }
}

impl Provider for CudaProvider {
    fn install(&self, builder: &mut RuntimeBuilder) -> Result<(), TensorError> {
        self.install_device(builder).map(|_| ())
    }
}

#[cfg(not(all(
    target_arch = "x86_64",
    target_os = "linux",
    target_env = "gnu",
    target_pointer_width = "64"
)))]
fn unsupported() -> TensorError {
    TensorError::new(
        ErrorKind::Device,
        "CUDA companion supports Linux 64-bit only",
    )
}

#[cfg(all(
    target_arch = "x86_64",
    target_os = "linux",
    target_env = "gnu",
    target_pointer_width = "64"
))]
fn error(message: impl Into<String>) -> TensorError {
    TensorError::new(ErrorKind::Device, message)
}

#[cfg(all(
    test,
    not(all(
        target_arch = "x86_64",
        target_os = "linux",
        target_env = "gnu",
        target_pointer_width = "64"
    ))
))]
mod tests;
