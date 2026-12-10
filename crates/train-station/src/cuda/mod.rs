#![doc = include_str!("README.md")]

#[cfg(all(
    target_arch = "x86_64",
    target_os = "linux",
    target_env = "gnu",
    target_pointer_width = "64"
))]
use crate::Device;
use crate::{DeviceIdentity, DeviceInstance, ErrorKind, Provider, RuntimeBuilder, TensorError};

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

/// CUDA provider with an explicitly named, independently owned driver context.
///
/// The owned label describes the context; an opaque instance identifies its kernels
/// and device within a catalog. Original-backend provenance governs allocation and transfer.
/// No context-name strings are leaked or interned.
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
    /// Creates the device context and compiles its finite kernel module with NVRTC.
    ///
    /// Context restoration failure aborts the process rather than unwinding.
    ///
    /// # Errors
    /// Unsupported target, invalid ordinal/name, driver, compiler or device failure.
    /// Missing runtime libraries or symbols return a `Device` error naming what to install.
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

    /// Creates a context whose native launches and completion waits update `probe`.
    /// Clones and generated modules share the same observation. Unobserved contexts
    /// perform no counter updates.
    ///
    /// # Errors
    /// The same construction failures as [`Self::try_new`].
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

    /// The owned diagnostic label; it does not determine context ownership.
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
    pub fn provider_identity(&self) -> crate::ProviderIdentity {
        crate::ProviderIdentity::of::<Self>("1.0.0")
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

    /// First eight unconfirmed physical releases in this issuing context.
    /// Records retain native status, address, extent and kind; excess failures
    /// still retain the context and remain included in the aggregate counters.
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
    /// Number of unconfirmed physical releases recorded by this context.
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

    /// Sum of extents whose release was unconfirmed, saturating on overflow.
    /// This is not a measurement of live device bytes: a failed free may have
    /// completed. The issuing context stays quarantined until process exit.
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

    /// Installs this provider and returns its device for default placement.
    /// Registration errors leave the builder unchanged. Missing canonical operations
    /// can be installed before retrying on the same builder.
    ///
    /// # Errors
    /// Missing core operations, duplicate context/kernel, or unsupported target.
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
