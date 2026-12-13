//! Which registered kernels may run a call: the one rule selection and tuning share.
use super::{Any, Catalog, CatalogOpId, KernelDescriptor, KernelSignature};
use crate::operation::OperationDescriptor;

/// Kernel indexes selection offers for this call, in catalog order. Integral and
/// complex kernels are never offered to a real floating first input.
pub(super) fn offered<'a>(
    catalog: &Catalog,
    descriptor: &'a OperationDescriptor,
    signature: KernelSignature<'_>,
) -> &'a [u32] {
    if descriptor.has_nonreal_candidates()
        && signature
            .inputs
            .first()
            .is_some_and(|input| catalog.is_real_float(input.dtype))
    {
        descriptor.without_nonreal_candidates()
    } else {
        descriptor.all_candidates()
    }
}

/// Feature gate, required numerics and device-checked `supports` for one kernel.
pub(super) fn is_eligible(
    catalog: &Catalog,
    kernel: &KernelDescriptor,
    call: (&dyn Any, KernelSignature<'_>),
) -> bool {
    let (attributes, signature) = call;
    kernel.features_enabled(catalog.disabled_kernel_features())
        && signature.numerics.contains(kernel.required_numerics())
        && kernel.supports(attributes, signature)
}

/// Every eligible kernel index for a call, in selection order. Used to build the
/// candidate shortlist of a tuning session.
pub(crate) fn eligible_kernels(
    catalog: &Catalog,
    invocation: (CatalogOpId, &dyn Any),
    signature: KernelSignature<'_>,
) -> Vec<u32> {
    let descriptor = catalog
        .operation(invocation.0)
        .expect("validated operation id");
    offered(catalog, descriptor, signature)
        .iter()
        .copied()
        .filter(|&index| {
            is_eligible(
                catalog,
                &catalog.kernels()[index as usize],
                (invocation.1, signature),
            )
        })
        .collect()
}
