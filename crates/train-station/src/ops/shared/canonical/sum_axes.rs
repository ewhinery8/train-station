//! Reduced and kept axes for one broadcast-reduction adjoint.

use crate::layout::Layout;
use crate::ops::shared::INLINE_RANK;

pub(in crate::ops::shared) struct ReduceAxes {
    reduced: [usize; INLINE_RANK],
    reduced_dims: [usize; INLINE_RANK],
    reduced_len: usize,
    kept: [usize; INLINE_RANK],
    kept_dims: [usize; INLINE_RANK],
    kept_len: usize,
    reduced_heap: Vec<usize>,
    reduced_dim_heap: Vec<usize>,
    kept_heap: Vec<usize>,
    kept_dim_heap: Vec<usize>,
    spill: bool,
}

impl ReduceAxes {
    pub(in crate::ops::shared) fn build(shape: &[usize], target: &[usize], leading: usize) -> Self {
        let mut axes = Self {
            reduced: [0; INLINE_RANK],
            reduced_dims: [0; INLINE_RANK],
            reduced_len: 0,
            kept: [0; INLINE_RANK],
            kept_dims: [0; INLINE_RANK],
            kept_len: 0,
            reduced_heap: Vec::new(),
            reduced_dim_heap: Vec::new(),
            kept_heap: Vec::new(),
            kept_dim_heap: Vec::new(),
            spill: shape.len() > INLINE_RANK,
        };

        for (axis, dim) in shape.iter().copied().enumerate().take(leading) {
            axes.push_reduced(axis, dim);
        }

        for (index, dim) in target.iter().copied().enumerate() {
            let axis = leading + index;
            if dim == shape[axis] {
                axes.push_kept(axis, dim.max(1));
            } else {
                axes.push_reduced(axis, shape[axis]);
            }
        }

        axes
    }

    fn push_reduced(&mut self, axis: usize, dim: usize) {
        if self.spill {
            self.reduced_heap.push(axis);
            self.reduced_dim_heap.push(dim.max(1));
        } else {
            self.reduced[self.reduced_len] = axis;
            self.reduced_dims[self.reduced_len] = dim.max(1);
            self.reduced_len += 1;
        }
    }

    fn push_kept(&mut self, axis: usize, dim: usize) {
        if self.spill {
            self.kept_heap.push(axis);
            self.kept_dim_heap.push(dim);
        } else {
            self.kept[self.kept_len] = axis;
            self.kept_dims[self.kept_len] = dim;
            self.kept_len += 1;
        }
    }

    pub(in crate::ops::shared) fn reduced_count(&self) -> usize {
        self.reduced().len()
    }

    fn reduced(&self) -> &[usize] {
        if self.reduced_heap.is_empty() {
            &self.reduced[..self.reduced_len]
        } else {
            &self.reduced_heap
        }
    }

    fn reduced_dims(&self) -> &[usize] {
        if self.reduced_dim_heap.is_empty() {
            &self.reduced_dims[..self.reduced_len]
        } else {
            &self.reduced_dim_heap
        }
    }

    fn kept(&self) -> &[usize] {
        if self.kept_heap.is_empty() {
            &self.kept[..self.kept_len]
        } else {
            &self.kept_heap
        }
    }

    fn kept_dims(&self) -> &[usize] {
        if self.kept_dim_heap.is_empty() {
            &self.kept_dims[..self.kept_len]
        } else {
            &self.kept_dim_heap
        }
    }

    pub(in crate::ops::shared) fn packed_suffix(&self, layout: &Layout) -> bool {
        if !layout.is_contiguous() {
            return false;
        }

        let reduced = self.reduced();
        let rank = layout.rank();
        let count = reduced.len();

        count == 0
            || reduced
                .iter()
                .enumerate()
                .all(|(index, axis)| *axis == rank - count + index)
    }

    /// Reduced axes are a leading prefix and kept axes are the trailing suffix.
    pub(in crate::ops::shared) fn leading_axes(&self, rank: usize) -> bool {
        let reduced = self.reduced();
        let kept = self.kept();

        if reduced.is_empty() || kept.is_empty() {
            return false;
        }

        let tail = reduced.len();
        reduced
            .iter()
            .enumerate()
            .all(|(index, axis)| *axis == index)
            && kept
                .iter()
                .enumerate()
                .all(|(index, axis)| *axis == tail + index)
            && tail + kept.len() == rank
    }

    /// Reduced axes are a leading prefix and kept axes are the contiguous tail.
    pub(in crate::ops::shared) fn leading_reduced(&self, layout: &Layout) -> bool {
        layout.is_contiguous() && self.leading_axes(layout.rank())
    }

    /// Every reduced axis has byte stride 0, so the seed does not change with the step.
    pub(in crate::ops::shared) fn repeated_seed(&self, layout: &Layout) -> bool {
        if !layout.byte_offset().is_multiple_of(layout.element_stride())
            || self.reduced().is_empty()
        {
            return false;
        }

        let strides = layout.byte_strides();
        self.reduced().iter().all(|axis| strides[*axis] == 0)
    }

    /// Byte step of consecutive destination indices, or `-1` when the kept axes carry.
    pub(in crate::ops::shared) fn destination_stride(&self, layout: &Layout) -> isize {
        let strides = layout.byte_strides();
        let kept = self.kept();

        if kept.is_empty() || kept.iter().all(|axis| strides[*axis] == 0) {
            return 0;
        }
        if kept.len() == 1 {
            return strides[kept[0]];
        }

        -1
    }

    /// Seed is one value for every destination.
    pub(in crate::ops::shared) fn uniform_seed(&self, layout: &Layout) -> bool {
        self.repeated_seed(layout) && self.destination_stride(layout) == 0
    }

    pub(in crate::ops::shared) fn offset(&self, place: AxisPlace<'_>) -> usize {
        let AxisPlace {
            layout,
            dest,
            step,
            coords,
        } = place;

        coords.fill(0);
        decode_into(step, (self.reduced_dims(), self.reduced()), coords);
        decode_into(dest, (self.kept_dims(), self.kept()), coords);

        let strides = layout.byte_strides();
        let mut offset = layout.byte_offset();
        for axis in 0..coords.len() {
            offset =
                offset.wrapping_add_signed((coords[axis] as isize).wrapping_mul(strides[axis]));
        }

        offset
    }

    /// Next reduced-step address. One stride add; no rank division.
    #[inline]
    #[allow(clippy::too_many_arguments)]
    pub(in crate::ops::shared) fn advance_step(
        &self,
        layout: &Layout,
        coords: &mut [usize],
        mut offset: usize,
    ) -> usize {
        let strides = layout.byte_strides();
        let axes = self.reduced();
        let dims = self.reduced_dims();

        for slot in (0..axes.len()).rev() {
            let axis = axes[slot];
            let dim = dims[slot].max(1);
            if coords[axis] + 1 < dim {
                coords[axis] += 1;
                return offset.wrapping_add_signed(strides[axis]);
            }

            let rewind = strides[axis].wrapping_mul(coords[axis] as isize);
            offset = offset.wrapping_sub_signed(rewind);
            coords[axis] = 0;
        }

        offset
    }
}

pub(in crate::ops::shared) struct AxisPlace<'a> {
    pub layout: &'a Layout,
    pub dest: usize,
    pub step: usize,
    pub coords: &'a mut [usize],
}

fn decode_into(mut index: usize, map: (&[usize], &[usize]), coords: &mut [usize]) {
    let (dims, axes) = map;
    for slot in (0..axes.len()).rev() {
        let dim = dims[slot].max(1);
        coords[axes[slot]] = index % dim;
        index /= dim;
    }
}

pub(in crate::ops::shared) fn coords_mut<'a>(
    rank: usize,
    inline: &'a mut [usize; INLINE_RANK],
    heap: &'a mut Vec<usize>,
) -> &'a mut [usize] {
    if rank <= inline.len() {
        &mut inline[..rank]
    } else {
        heap.resize(rank, 0);
        heap.as_mut_slice()
    }
}
