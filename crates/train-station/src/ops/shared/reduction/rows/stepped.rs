//! Strided rows whose reduced steps are evenly spaced: runs load into packed blocks.

use super::RowView;
use crate::layout::Layout;
use crate::ops::shared::canonical::{
    BLOCK, BlockSpan, ContiguousLeaf, contiguous_block, reduce_blocks,
};
use crate::ops::shared::reduction::Reduction;

/// Canonical sum of the blocks in `span` of output `row`, when its reduced steps come in
/// evenly spaced runs; `None` when every step stands alone.
///
/// Each block holds the strided leaf's elements in its order and takes the contiguous leaf
/// of the same lane tree.
pub(super) fn stepped_blocks(view: &RowView<'_>, row: usize, span: BlockSpan) -> Option<f32> {
    let (run, step) = stepped_run(view.plan, view.layout);
    if run <= 1 {
        return None;
    }

    let mut packed = [0.0f32; BLOCK];
    Some(reduce_blocks((span.lo, span.hi), |block| {
        let start = block * BLOCK;
        let count = view.extent.min(start + BLOCK) - start;
        let mut filled = 0;

        while filled < count {
            let first = start + filled;
            let length = (run - first % run).min(count - filled);
            let offset = view.plan.element_offset(view.layout, (row, first));
            // SAFETY: `length` steps from `first` are initialized F32s of the realized
            // input, `step` bytes apart.
            unsafe {
                load_run(
                    view.ptr.add(offset),
                    step,
                    &mut packed[filled..filled + length],
                );
            }
            filled += length;
        }

        contiguous_block(ContiguousLeaf {
            ptr: packed.as_ptr(),
            count,
            block: 0,
            kind: view.kind,
        })
    }))
}

/// How many consecutive reduced steps of one output row are evenly spaced in storage, and
/// the bytes between them: 4 for adjacent elements, 0 for a broadcast one.
fn stepped_run(plan: &Reduction, layout: &Layout) -> (usize, isize) {
    let (shape, strides) = (layout.shape(), layout.byte_strides());
    let step = plan.reduced().last().map_or(0, |&axis| strides[axis]);
    let mut run = 1usize;

    for &axis in plan.reduced().iter().rev() {
        if strides[axis] != (run as isize).wrapping_mul(step) {
            break;
        }
        run *= shape[axis];
    }

    (run, step)
}

/// Loads `slots.len()` F32s spaced `step` bytes apart from `source`.
///
/// # Safety
/// Every such element is live and initialized.
unsafe fn load_run(source: *const u8, step: isize, slots: &mut [f32]) {
    // SAFETY: the caller proves the run. Sources need not be aligned.
    unsafe {
        match step {
            4 => std::ptr::copy_nonoverlapping(
                source,
                slots.as_mut_ptr().cast::<u8>(),
                slots.len() * 4,
            ),
            0 => slots.fill(source.cast::<f32>().read_unaligned()),
            _ => {
                for (index, slot) in slots.iter_mut().enumerate() {
                    *slot = source
                        .wrapping_offset(index as isize * step)
                        .cast::<f32>()
                        .read_unaligned();
                }
            }
        }
    }
}
