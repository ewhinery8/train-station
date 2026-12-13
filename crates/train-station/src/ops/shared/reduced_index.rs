//! Byte offset and packed index of one reduced-row element.

use crate::layout::Layout;
use crate::ops::shared::reduction::Reduction;

pub(crate) struct ReducedView<'a> {
    pub source: *const u8,
    pub layout: &'a Layout,
    pub plan: &'a Reduction,
}

impl ReducedView<'_> {
    #[inline]
    pub(crate) fn offset(&self, index: (usize, usize)) -> usize {
        self.plan.element_offset(self.layout, index)
    }
}

pub(crate) struct PackedIndex<'a> {
    pub shape: &'a [usize],
    pub plan: &'a Reduction,
    pub coordinates: &'a mut [usize],
}

#[inline]
pub(crate) fn linear_index(packed: &mut PackedIndex<'_>, index: (usize, usize)) -> usize {
    let PackedIndex {
        shape,
        plan,
        coordinates,
    } = packed;
    let (row, step) = index;
    coordinates.fill(0);
    let mut row_rest = row;

    for &axis in plan.kept().iter().rev() {
        let size = shape[axis].max(1);
        coordinates[axis] = row_rest % size;
        row_rest /= size;
    }

    let mut step_rest = step;
    for &axis in plan.reduced().iter().rev() {
        let size = shape[axis].max(1);
        coordinates[axis] = if shape[axis] == 0 {
            0
        } else {
            step_rest % size
        };
        step_rest /= size;
    }

    let mut packed_index = 0usize;
    for (axis, &extent) in shape.iter().enumerate() {
        packed_index = packed_index * extent.max(1) + coordinates[axis];
    }

    packed_index
}
