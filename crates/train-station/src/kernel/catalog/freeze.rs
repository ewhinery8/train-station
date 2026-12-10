//! Catalog freeze: validate priorities and fix each operation's candidate order.
use super::{
    DEFAULT_KERNEL_PRIORITY, KernelDescriptor, KernelDomain, OperationDescriptor, TensorError,
};

type FrozenTables = (Box<[OperationDescriptor]>, Box<[KernelDescriptor]>);

/// Groups kernels by operation and orders each group: `Any` kernels first, `Integral` and `Complex` kernels
/// last, each part by descending priority and then provider order. The first non-`Any`
/// position is stored on the operation so selection can drop the suffix for float inputs.
pub(crate) fn freeze_kernels(
    mut operations: Vec<OperationDescriptor>,
    kernels: Vec<KernelDescriptor>,
) -> Result<FrozenTables, TensorError> {
    let mut grouped: Vec<Vec<u32>> = (0..operations.len()).map(|_| Vec::new()).collect();

    for (index, kernel) in kernels.iter().enumerate() {
        let slot = grouped
            .get_mut(kernel.op_index() as usize)
            .ok_or_else(|| TensorError::catalog("kernel operation index is invalid"))?;
        slot.push(crate::runtime::catalog_index(
            index,
            "kernel catalog overflowed",
        )?);
    }

    for (operation, mut candidates) in operations.iter_mut().zip(grouped) {
        validate_candidate_priorities(&kernels, &candidates)?;
        candidates.sort_by_key(|&index| {
            let kernel = &kernels[index as usize];
            (
                kernel.domain(),
                std::cmp::Reverse(kernel.priority()),
                kernel.provider_order(),
            )
        });

        let any = candidates
            .partition_point(|&index| kernels[index as usize].domain() == KernelDomain::Any);
        operation.set_kernel_candidates(
            candidates.into_boxed_slice(),
            u16::try_from(any)
                .map_err(|_| TensorError::catalog("operation has too many kernels"))?,
        );
    }

    Ok((operations.into_boxed_slice(), kernels.into_boxed_slice()))
}

fn validate_candidate_priorities(
    kernels: &[KernelDescriptor],
    candidates: &[u32],
) -> Result<(), TensorError> {
    let mut defaults = 0u32;

    for (offset, &index) in candidates.iter().enumerate() {
        let kernel = &kernels[index as usize];
        if kernel.priority() == DEFAULT_KERNEL_PRIORITY {
            defaults += 1;
            if defaults > 1 {
                return Err(TensorError::catalog("ambiguous equal-priority defaults"));
            }
        }

        for &other_index in &candidates[..offset] {
            let other = &kernels[other_index as usize];
            if kernel.priority() == other.priority()
                && kernel.provider_order() == other.provider_order()
            {
                return Err(TensorError::catalog(
                    "ambiguous equal-priority kernels from one provider",
                ));
            }
        }
    }

    Ok(())
}
