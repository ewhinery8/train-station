//! Row-major walks over the reachable element offsets of a layout, and the packed copy on them.

use crate::layout::Layout;
use crate::layout::axes::INLINE_RANK;

/// Row-major walk of reachable element byte offsets. Empty layouts visit nothing.
pub(crate) fn visit_logical_offsets(layout: &Layout, visit: impl FnMut(usize)) {
    let numel = layout.numel();

    if numel == 0 {
        return;
    }

    let rank = layout.rank();
    if rank == 0 {
        let mut visit = visit;
        visit(layout.byte_offset());
        return;
    }

    if rank <= INLINE_RANK {
        let mut coords = [0usize; INLINE_RANK];
        walk_offsets(layout, &mut coords[..rank], visit);
    } else {
        let mut coords = vec![0usize; rank];
        walk_offsets(layout, &mut coords, visit);
    }
}

/// Packed copy of logical source elements.
pub(crate) struct LogicalCopy {
    pub source: *const u8,
    pub destination: *mut u8,
    pub width: usize,
}

/// Copies each logical source element to packed destinations `dest_stride` apart.
///
/// # Safety
/// Every layout offset must identify `width` initialized encoded bytes in the
/// live source allocation. The destination must exclusively own enough bytes
/// for every packed write; source and destination allocations must not overlap.
/// `width` must not exceed either element stride.
pub(crate) unsafe fn copy_logical(plan: LogicalCopy, layout: &Layout, dest_stride: usize) {
    if layout.numel() == 0 {
        return;
    }

    if layout.is_contiguous() && layout.element_stride() == plan.width && dest_stride == plan.width
    {
        // SAFETY: the validated contiguous layout has exactly numel initialized
        // encodings without padding; the exclusive destination does not overlap.
        unsafe {
            plan.destination.copy_from_nonoverlapping(
                plan.source.add(layout.byte_offset()),
                layout.numel() * plan.width,
            );
        }
        return;
    }

    let mut index = 0usize;
    visit_logical_offsets(layout, |offset| {
        // SAFETY: caller supplies a proven span; each offset is a valid scalar
        // start in `source`, and `index * dest_stride` is the packed destination
        // slot. `width` is the encoded dtype width.
        unsafe {
            plan.destination
                .add(index * dest_stride)
                .copy_from_nonoverlapping(plan.source.add(offset), plan.width);
        }
        index += 1;
    });
}

fn walk_offsets(layout: &Layout, coords: &mut [usize], mut visit: impl FnMut(usize)) {
    let shape = layout.shape();
    let strides = layout.byte_strides();
    let mut offset = layout.byte_offset();

    for index in 0..layout.numel() {
        visit(offset);
        if index + 1 == layout.numel() {
            break;
        }

        for dim in (0..coords.len()).rev() {
            if coords[dim] < shape[dim] - 1 {
                coords[dim] += 1;
                offset = offset.wrapping_add_signed(strides[dim]);
                break;
            }
            // Reset to a reachable start, without stepping beyond this axis.
            // Unsigned modular arithmetic handles signed strides and offsets
            // above isize::MAX; the checked span proves each resulting offset.
            offset = offset.wrapping_sub((strides[dim] as usize).wrapping_mul(coords[dim]));
            coords[dim] = 0;
        }
    }
}
