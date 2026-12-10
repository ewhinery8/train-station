//! Stride cursor for one layout. Replaces per-element rank division.

use super::span::{Dim, INLINE, collapse, drop_singular};
use crate::layout::Layout;

/// Logical-index cursor. Setup is once; each step adds a stride.
pub(crate) struct LayoutWalk {
    offset: usize,
    origin: usize,
    inner_len: usize,
    inner_stride: isize,
    inner_pos: usize,
    outer_len: usize,
    outer_size: [usize; INLINE],
    outer_stride: [isize; INLINE],
    outer_coord: [usize; INLINE],
    spill: Option<Box<WalkSpill>>,
}

struct WalkSpill {
    size: Box<[usize]>,
    stride: Box<[isize]>,
    coord: Box<[usize]>,
}

impl LayoutWalk {
    pub(crate) fn prepare(layout: &Layout) -> Self {
        let mut walk = Self {
            offset: layout.byte_offset(),
            origin: layout.byte_offset(),
            inner_len: 1,
            inner_stride: 0,
            inner_pos: 0,
            outer_len: 0,
            outer_size: [0; INLINE],
            outer_stride: [0; INLINE],
            outer_coord: [0; INLINE],
            spill: None,
        };
        if layout.numel() <= 1 || layout.rank() == 0 {
            return walk;
        }
        let rank = layout.rank();
        if rank <= INLINE {
            let mut dims = [Dim::EMPTY; INLINE];
            fill_one(&mut dims[..rank], layout);
            let len = collapse_one(&mut dims[..rank]);
            walk.load_dims(&dims[..len]);
        } else {
            let mut dims = vec![Dim::EMPTY; rank];
            fill_one(&mut dims, layout);
            let len = collapse_one(&mut dims);
            walk.load_dims(&dims[..len]);
        }
        walk
    }

    #[inline]
    pub(crate) fn offset(&self) -> usize {
        self.offset
    }

    pub(crate) fn seek(&mut self, index: usize) {
        let inner = self.inner_len.max(1);
        self.inner_pos = index % inner;
        self.decode_outer(index / inner);
        self.offset = self
            .origin
            .wrapping_add_signed(self.inner_stride.wrapping_mul(self.inner_pos as isize))
            .wrapping_add_signed(self.outer_bytes());
    }

    #[inline]
    pub(crate) fn advance(&mut self) {
        if self.inner_pos + 1 < self.inner_len {
            self.inner_pos += 1;
            self.offset = self.offset.wrapping_add_signed(self.inner_stride);
            return;
        }
        let rewind = self.inner_stride.wrapping_mul(self.inner_pos as isize);
        self.offset = self.offset.wrapping_sub_signed(rewind);
        self.inner_pos = 0;
        self.carry_outer();
    }

    fn load_dims(&mut self, dims: &[Dim]) {
        if dims.is_empty() {
            return;
        }
        let inner = dims.len() - 1;
        self.inner_len = dims[inner].size.max(1);
        self.inner_stride = dims[inner].stride[0];
        self.outer_len = inner;
        if inner <= INLINE {
            for (axis, dim) in dims.iter().enumerate().take(inner) {
                self.outer_size[axis] = dim.size.max(1);
                self.outer_stride[axis] = dim.stride[0];
            }
            return;
        }
        let mut size = Vec::with_capacity(inner);
        let mut stride = Vec::with_capacity(inner);
        for dim in dims.iter().take(inner) {
            size.push(dim.size.max(1));
            stride.push(dim.stride[0]);
        }
        self.spill = Some(Box::new(WalkSpill {
            coord: vec![0; inner].into_boxed_slice(),
            size: size.into_boxed_slice(),
            stride: stride.into_boxed_slice(),
        }));
    }

    fn decode_outer(&mut self, mut row: usize) {
        for axis in (0..self.outer_len).rev() {
            let dim = self.axis_size(axis).max(1);
            self.set_coord(axis, row % dim);
            row /= dim;
        }
    }

    fn carry_outer(&mut self) {
        for axis in (0..self.outer_len).rev() {
            let dim = self.axis_size(axis).max(1);
            let coord = self.axis_coord(axis);
            if coord + 1 < dim {
                self.set_coord(axis, coord + 1);
                self.offset = self.offset.wrapping_add_signed(self.axis_stride(axis));
                return;
            }
            let rewind = self.axis_stride(axis).wrapping_mul(coord as isize);
            self.offset = self.offset.wrapping_sub_signed(rewind);
            self.set_coord(axis, 0);
        }
    }

    fn outer_bytes(&self) -> isize {
        let mut sum = 0isize;
        for axis in 0..self.outer_len {
            sum = sum.wrapping_add(
                self.axis_stride(axis)
                    .wrapping_mul(self.axis_coord(axis) as isize),
            );
        }
        sum
    }

    fn axis_size(&self, axis: usize) -> usize {
        match &self.spill {
            Some(spill) => spill.size[axis],
            None => self.outer_size[axis],
        }
    }

    fn axis_stride(&self, axis: usize) -> isize {
        match &self.spill {
            Some(spill) => spill.stride[axis],
            None => self.outer_stride[axis],
        }
    }

    fn axis_coord(&self, axis: usize) -> usize {
        match &self.spill {
            Some(spill) => spill.coord[axis],
            None => self.outer_coord[axis],
        }
    }

    fn set_coord(&mut self, axis: usize, coord: usize) {
        match &mut self.spill {
            Some(spill) => spill.coord[axis] = coord,
            None => self.outer_coord[axis] = coord,
        }
    }
}

fn fill_one(dims: &mut [Dim], layout: &Layout) {
    for (axis, dim) in dims.iter_mut().enumerate() {
        dim.size = layout.shape()[axis];
        dim.stride[0] = layout.byte_strides()[axis];
    }
}

fn collapse_one(dims: &mut [Dim]) -> usize {
    let len = drop_singular(dims, dims.len());
    collapse(dims, len, 1)
}
