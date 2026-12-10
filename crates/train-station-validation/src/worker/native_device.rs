//! Native device selection for the LibTorch reference: CUDA 0 for the forced CUDA kernels
//! and for the chain probe, whose `(x + y) * z` has its own `z` buffer.

use super::CaseRequest;
use super::ffi::ConfigurationDescriptor;
use super::native::{OwnedInputs, ShapePair, owned_ones_of};
use crate::ValidationError;

/// True when the request runs on CUDA 0 in both workers.
pub(super) fn cuda(request: &CaseRequest) -> bool {
    crate::developer::cuda::request(request).is_some()
        || crate::developer::cuda::chain_request(request)
}

/// The reference context of `request`: CUDA 0 or CPU with `threads` (one when `None`).
pub(super) fn configuration(
    request: &CaseRequest,
    threads: Option<u32>,
) -> ConfigurationDescriptor {
    match (cuda(request), threads) {
        (true, threads) => ConfigurationDescriptor::cuda_threads(threads.unwrap_or(1)),
        (false, Some(threads)) => ConfigurationDescriptor::cpu_threads(threads),
        (false, None) => ConfigurationDescriptor::cpu(),
    }
}

/// F32 ones for `x`, `y` and a third operand shaped like `x`, each with its own storage key.
pub(super) fn owned_chain(
    pair: &ShapePair,
    config: (bool, u8, bool),
) -> Result<OwnedInputs, ValidationError> {
    let mut owned = owned_ones_of(pair, config, false)?;
    let mut third = owned_ones_of(
        &ShapePair {
            left: pair.left,
            right: (0, [1, 1, 1]),
        },
        config,
        false,
    )?;

    // Descriptor pointers address inner heap buffers, which moving the vectors keeps in place.
    let key = owned.descriptors.len() as u32 + 1;
    for descriptor in &mut third.descriptors {
        descriptor.storage_key = key;
    }

    owned._shapes.append(&mut third._shapes);
    owned._strides.append(&mut third._strides);
    owned._bytes.append(&mut third._bytes);
    owned._base_shapes.append(&mut third._base_shapes);
    owned.descriptors.append(&mut third.descriptors);

    Ok(owned)
}
