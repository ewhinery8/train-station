//! Kernel registration and nonmutating provider-installation preflight.

use std::any::TypeId;

use crate::error::TensorError;
use crate::kernel::{Kernel, KernelDescriptor, KernelFeature, KernelSpec};
use crate::operation::CatalogOpId;
use crate::runtime::{ProviderIdentity, RuntimeBuilder, catalog_index};

impl RuntimeBuilder {
    /// Registers a kernel for an operation already registered on this builder.
    ///
    /// Kernels may share an operation. Duplicate kernel identities for the
    /// same operation and provider fail. [`Kernel::CPU_ONLY`] restricts CPU kernels
    /// before their eligibility callbacks run, independently of provider identity.
    ///
    /// # Errors
    ///
    /// [`ErrorKind::Catalog`](crate::ErrorKind::Catalog) under the conditions of
    /// [`Self::validate_kernel_registration`].
    pub fn register_kernel<K: Kernel>(
        &mut self,
        spec: KernelSpec,
        kernel: K,
    ) -> Result<(), TensorError> {
        self.register_kernel_with_features(spec, kernel, &[])
    }

    /// Registers a kernel with all named capabilities it requires.
    ///
    /// Requirements belong only to this operation, kernel identity and provider.
    /// Disabling any requirement excludes the kernel from selection.
    ///
    /// # Errors
    ///
    /// As [`Self::register_kernel`].
    #[allow(clippy::too_many_arguments)] // Registration needs the descriptor, body and requirements.
    pub fn register_kernel_with_features<K: Kernel>(
        &mut self,
        spec: KernelSpec,
        kernel: K,
        features: &[KernelFeature],
    ) -> Result<(), TensorError> {
        let (operation, provider_order) = self.kernel_registration::<K>(spec)?;
        if provider_order as usize == self.providers.len() {
            self.providers.push(spec.provider);
        }

        self.kernels.push(KernelDescriptor {
            operation: spec.operation,
            identity: spec.identity,
            catalog: operation.catalog(),
            op_index: operation.index(),
            priority: spec.priority,
            provider: spec.provider,
            provider_order,
            features: features.into(),
            requirements: (
                K::REQUIRED_NUMERICS,
                K::DOMAIN,
                K::ACCEPTS_DEPENDENCIES,
                K::CPU_ONLY,
            ),
            kernel: Box::new(kernel),
        });

        Ok(())
    }

    /// Checks a kernel registration without changing the builder.
    ///
    /// Uses the same identity, attribute and provider-capacity checks as registration.
    /// A successful check remains valid while the relevant registrations are unchanged.
    ///
    /// # Errors
    /// Invalid identities, missing operation, mismatched attributes, duplicate kernel identity, or
    /// exhausted provider indices return [`ErrorKind::Catalog`](crate::ErrorKind::Catalog).
    pub fn validate_kernel_registration<K: Kernel>(
        &self,
        spec: KernelSpec,
    ) -> Result<(), TensorError> {
        self.kernel_registration::<K>(spec).map(|_| ())
    }

    fn kernel_registration<K: Kernel>(
        &self,
        spec: KernelSpec,
    ) -> Result<(CatalogOpId, u32), TensorError> {
        validate_kernel_spec(spec)?;

        let operation = {
            let operation = self
                .operations
                .iter()
                .find(|operation| operation.identity() == spec.operation)
                .ok_or_else(|| TensorError::catalog("kernel operation is not registered"))?;

            if operation.attributes_type() != TypeId::of::<K::Attributes>() {
                return Err(TensorError::catalog(
                    "kernel attribute type does not match operation",
                ));
            }

            operation.id()
        };

        if self.kernels.iter().any(|existing| {
            existing.operation() == spec.operation
                && existing.identity() == spec.identity
                && existing.provider() == spec.provider
        }) {
            return Err(TensorError::catalog("duplicate kernel identity"));
        }

        let provider_order = provider_order(self, spec.provider)?;
        Ok((operation, provider_order))
    }
}

fn validate_kernel_spec(spec: KernelSpec) -> Result<(), TensorError> {
    if spec.operation.name.is_empty() || spec.operation.version.is_empty() {
        return Err(TensorError::catalog(
            "kernel operation identity must be nonempty",
        ));
    }
    if spec.identity.name.is_empty() {
        return Err(TensorError::catalog("kernel name must be nonempty"));
    }
    if spec.identity.version.is_empty() {
        return Err(TensorError::catalog("kernel version must be nonempty"));
    }
    if spec.provider.version.is_empty() {
        return Err(TensorError::catalog("provider version must be nonempty"));
    }

    Ok(())
}

fn provider_order(
    builder: &RuntimeBuilder,
    identity: ProviderIdentity,
) -> Result<u32, TensorError> {
    if let Some(index) = builder
        .providers
        .iter()
        .position(|existing| *existing == identity)
    {
        return catalog_index(index, "provider catalog overflowed");
    }
    catalog_index(builder.providers.len(), "provider catalog overflowed")
}
#[cfg(test)]
mod tests;
