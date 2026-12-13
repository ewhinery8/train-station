//! One-pass fallback estimates for kernels without declared work facts.

use crate::kernel::{KernelSignature, WorkFacts, layout_access, span_bytes};
use crate::operation::OutputAlias;

/// Estimate one read of each input and one write of every fresh output.
///
/// Actual passes and FLOPs are unknown. One FLOP per fresh output element is
/// only a ranking proxy, independent of output order, not an operation count.
/// Issued and cache bytes use the layout model, not measured hardware traffic.
pub(super) fn opaque_traffic(layouts: KernelSignature<'_>, aliases: &[OutputAlias]) -> WorkFacts {
    let mut logical = 0u64;
    let mut issued = 0u64;
    let mut cache = 0u64;
    let mut flops = 0u64;
    let mut dtype = 1u16;
    let outputs = layouts
        .outputs
        .iter()
        .zip(aliases)
        .filter(|(_, alias)| matches!(alias, OutputAlias::Fresh))
        .map(|(output, _)| (output, true));

    for (spec, is_output) in layouts
        .inputs
        .iter()
        .map(|input| (input, false))
        .chain(outputs)
    {
        let (logical_bytes, cache_bytes, issued_bytes) = if is_output {
            // Output resolution proves fresh layouts contiguous; their spans have no holes.
            let bytes = span_bytes(spec.layout);
            (bytes, bytes, bytes)
        } else {
            layout_access(spec.layout, spec.layout.numel() as u64)
        };

        logical = logical.saturating_add(logical_bytes);
        issued = issued.saturating_add(issued_bytes);
        cache = cache.saturating_add(cache_bytes);
        dtype = dtype.max(spec.layout.element_stride().min(u16::MAX as usize) as u16);

        if is_output {
            flops = flops.saturating_add(spec.layout.numel() as u64);
        }
    }

    WorkFacts::analytical((flops, logical, issued, cache), (dtype, 1, 1), false)
}
