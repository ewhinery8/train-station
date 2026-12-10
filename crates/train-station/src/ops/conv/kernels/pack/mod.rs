//! Virtual convolution matrices. Only bounded panels are materialized.
use crate::ops::conv::element::Element;
use crate::ops::conv::shape::Geometry;
use crate::{KernelInput, Layout};

#[derive(Clone, Copy, Debug, Eq, PartialEq, Hash)]
pub(in crate::ops::conv) enum Kind {
    Forward,
    Input,
    Weight,
}

#[derive(Clone, Copy)]
pub(in crate::ops::conv) struct Operand<'a, S: Element = f32> {
    address: *const u8,
    borrow: std::marker::PhantomData<&'a S>,
    strides: [isize; 4],
}
// SAFETY: the scoped kernel call retains the immutable input lease through every rank.
unsafe impl<S: Element> Sync for Operand<'_, S> {}
impl<'a, S: Element> Operand<'a, S> {
    pub fn new<const D: usize>(input: KernelInput<'a>, weight: bool) -> Self {
        let layout = input.spec().layout;
        let mut strides = [0; 4];
        let rank = layout.rank();
        let leading = rank - D;

        if leading == 2 {
            strides[0] = layout.byte_strides()[0];
        }
        strides[1] = layout.byte_strides()[leading - 1];
        strides[4 - D..].copy_from_slice(&layout.byte_strides()[leading..]);
        debug_assert!(!weight || leading == 2);

        Self {
            address: input.as_ptr().wrapping_add(layout.byte_offset()),
            borrow: std::marker::PhantomData,
            strides,
        }
    }

    #[inline]
    pub fn read(self, index: [usize; 4]) -> S::Accumulator {
        let offset =
            index
                .into_iter()
                .zip(self.strides)
                .fold(0isize, |offset, (coordinate, stride)| {
                    offset.wrapping_add((coordinate as isize).wrapping_mul(stride))
                });

        // SAFETY: callers admit only coordinates in the validated live layout.
        // Effective element alignment need not be the allocation's alignment.
        unsafe {
            self.address
                .wrapping_offset(offset)
                .cast::<S>()
                .read_unaligned()
                .widen()
        }
    }
}

/// Logical odometer; division is paid only when binding a panel origin.
#[derive(Clone, Copy)]
pub(in crate::ops::conv) struct Cursor {
    pub index: [usize; 3],
    shape: [usize; 3],
}

impl Cursor {
    pub fn new(linear: usize, shape: [usize; 3]) -> Self {
        let width = shape[2].max(1);
        let plane = shape[1].max(1);
        Self {
            index: [
                linear / width / plane,
                linear / width % plane,
                linear % width,
            ],
            shape,
        }
    }

    #[inline]
    pub fn advance(&mut self) {
        for axis in (0..3).rev() {
            self.index[axis] += 1;
            if self.index[axis] < self.shape[axis] {
                break;
            }
            self.index[axis] = 0;
        }
    }
}

#[derive(Clone, Copy)]
pub(in crate::ops::conv) struct Task<'a, S: Element = f32> {
    pub geometry: Geometry,
    pub kind: Kind,
    pub left: Operand<'a, S>,
    pub right: Operand<'a, S>,
    pub bias: Option<Bias<'a, S>>,
}

impl<S: Element> Task<'_, S> {
    #[inline]
    pub fn dimensions(self) -> (usize, usize, usize) {
        dimensions(self.geometry, self.kind)
    }

    #[inline]
    pub fn row_shape(self) -> [usize; 3] {
        let geo = self.geometry;
        match self.kind {
            Kind::Forward => [geo.input[0], geo.output[2], geo.output[3]],
            Kind::Input => [geo.input[0], geo.input[2], geo.input[3]],
            Kind::Weight => [geo.weight[1], geo.weight[2], geo.weight[3]],
        }
    }

    #[inline]
    pub fn k_shape(self) -> [usize; 3] {
        let geo = self.geometry;
        match self.kind {
            Kind::Forward => [geo.weight[1], geo.weight[2], geo.weight[3]],
            Kind::Input => [geo.weight[0] / geo.groups, geo.weight[2], geo.weight[3]],
            Kind::Weight => [geo.input[0], geo.output[2], geo.output[3]],
        }
    }

    #[inline]
    pub fn left_value(self, group: usize, (row, k): ([usize; 3], [usize; 3])) -> S::Accumulator {
        match self.kind {
            Kind::Forward => self.patch(group, (row, k)),
            Kind::Weight => self.patch(group, (k, row)),
            Kind::Input => self
                .input_point(group, (row, k))
                .map_or(S::ZERO, |point| self.left.read(point)),
        }
    }

    #[inline]
    pub fn input_point(
        self,
        group: usize,
        (row, k): ([usize; 3], [usize; 3]),
    ) -> Option<[usize; 4]> {
        let geo = self.geometry;
        let mut point = [row[0], group * (geo.weight[0] / geo.groups) + k[0], 0, 0];

        for axis in 0..2 {
            let padded = row[axis + 1] + geo.padding[axis];
            let delta = k[axis + 1] * geo.dilation[axis];

            if padded < delta {
                return None;
            }

            let position = padded - delta;
            if !position.is_multiple_of(geo.stride[axis]) {
                return None;
            }

            let position = position / geo.stride[axis];
            if position >= geo.output[axis + 2] {
                return None;
            }

            point[axis + 2] = position;
        }

        Some(point)
    }

    #[inline]
    fn patch(self, group: usize, (position, kernel): ([usize; 3], [usize; 3])) -> S::Accumulator {
        let geo = self.geometry;
        let mut point = [position[0], group * geo.weight[1] + kernel[0], 0, 0];

        for axis in 0..2 {
            let padded =
                position[axis + 1] * geo.stride[axis] + kernel[axis + 1] * geo.dilation[axis];

            if padded < geo.padding[axis] {
                return S::ZERO;
            }

            let coordinate = padded - geo.padding[axis];
            if coordinate >= geo.input[axis + 2] {
                return S::ZERO;
            }

            point[axis + 2] = coordinate;
        }

        self.left.read(point)
    }

    #[inline]
    pub fn right_value(self, group: usize, (k, column): ([usize; 3], usize)) -> S::Accumulator {
        let geo = self.geometry;
        match self.kind {
            Kind::Forward => self.right.read([
                group * (geo.weight[0] / geo.groups) + column,
                k[0],
                k[1],
                k[2],
            ]),
            Kind::Input => self.right.read([
                group * (geo.weight[0] / geo.groups) + k[0],
                column,
                k[1],
                k[2],
            ]),
            Kind::Weight => self.right.read([
                k[0],
                group * (geo.weight[0] / geo.groups) + column,
                k[1],
                k[2],
            ]),
        }
    }
}

pub(in crate::ops::conv) fn dimensions(geo: Geometry, kind: Kind) -> (usize, usize, usize) {
    if geo.input[1] == 0 {
        return (0, 0, 0);
    }

    let patches = geo.input[0] * geo.output[2] * geo.output[3];
    let kernel = geo.weight[2] * geo.weight[3];

    match kind {
        Kind::Forward => (patches, geo.weight[0] / geo.groups, geo.weight[1] * kernel),
        Kind::Input => (
            geo.input[0] * geo.input[2] * geo.input[3],
            geo.weight[1],
            geo.weight[0] / geo.groups * kernel,
        ),
        Kind::Weight => (geo.weight[1] * kernel, geo.weight[0] / geo.groups, patches),
    }
}

pub(in crate::ops::conv) fn output_coordinates(
    geometry: (Geometry, Kind),
    group: usize,
    row: usize,
) -> (usize, usize) {
    let (base, stride) = output_indices(geometry, group, row);
    (base * 4, stride * 4)
}

pub(in crate::ops::conv) fn output_indices(
    (geo, kind): (Geometry, Kind),
    group: usize,
    row: usize,
) -> (usize, usize) {
    if kind == Kind::Weight {
        let kernel = geo.weight[1] * geo.weight[2] * geo.weight[3];
        (group * (geo.weight[0] / geo.groups) * kernel + row, kernel)
    } else {
        let shape = if kind == Kind::Input {
            geo.input
        } else {
            geo.output
        };
        let spatial = shape[2] * shape[3];
        let batch = row / spatial;
        let point = row % spatial;
        (
            batch * shape[1] * spatial + group * (shape[1] / geo.groups) * spatial + point,
            spatial,
        )
    }
}

pub(in crate::ops::conv) fn valid_output<const D: usize>(
    geo: Geometry,
    kind: Kind,
    layout: &Layout,
) -> bool {
    let which = match kind {
        Kind::Forward => 0,
        Kind::Input => 1,
        Kind::Weight => 2,
    };
    geo.layout::<D>(which, layout.element_stride())
        .is_ok_and(|expected| expected == *layout)
}

/// Live optional bias vector used only at the final contraction store.
#[derive(Clone, Copy)]
pub(in crate::ops::conv) struct Bias<'a, S: Element = f32> {
    address: *const u8,
    borrow: std::marker::PhantomData<&'a S>,
    stride: isize,
}
// SAFETY: the scoped call retains its immutable bias vector until all ranks complete.
unsafe impl<S: Element> Sync for Bias<'_, S> {}
impl<'a, S: Element> Bias<'a, S> {
    pub fn new(input: KernelInput<'a>) -> Self {
        Self {
            address: input
                .as_ptr()
                .wrapping_add(input.spec().layout.byte_offset()),
            borrow: std::marker::PhantomData,
            stride: input.spec().layout.byte_strides()[0],
        }
    }

    #[inline]
    pub fn read(self, channel: usize) -> S::Accumulator {
        // SAFETY: forward inference proved the vector covers every output channel.
        unsafe {
            self.address
                .wrapping_offset((channel as isize).wrapping_mul(self.stride))
                .cast::<S>()
                .read_unaligned()
                .widen()
        }
    }
}

/// One logical K panel and a destination lane inside a packed A micro-panel.
#[derive(Clone, Copy)]
pub(in crate::ops::conv) struct LeftPanel {
    pub dest: *mut f32,
    pub k0: usize,
    pub klen: usize,
    pub rows: usize,
}

impl Task<'_> {
    /// Pack contiguous input-channel runs while preserving the canonical K indices.
    /// # Safety
    /// `dest` addresses one lane of an exclusive initialized-or-uninitialized
    /// `rows*klen` panel. The caller owns that panel through every access.
    pub unsafe fn pack_channels_last(
        self,
        (group, position): (usize, [usize; 3]),
        panel: LeftPanel,
    ) -> bool {
        if self.kind != Kind::Forward || self.left.strides[1] != 4 {
            return false;
        }
        let geo = self.geometry;
        let spatial = geo.weight[2] * geo.weight[3];
        let end = panel.k0 + panel.klen;

        for ky in 0..geo.weight[2] {
            for kx in 0..geo.weight[3] {
                let kernel = ky * geo.weight[3] + kx;
                let first = if panel.k0 > kernel {
                    (panel.k0 - kernel).div_ceil(spatial)
                } else {
                    0
                };
                let last = if end > kernel {
                    (end - 1 - kernel) / spatial + 1
                } else {
                    0
                };
                let last = last.min(geo.weight[1]);

                if first >= last {
                    continue;
                }

                let padded_y = position[1] * geo.stride[0] + ky * geo.dilation[0];
                let padded_x = position[2] * geo.stride[1] + kx * geo.dilation[1];
                let inside = padded_y >= geo.padding[0]
                    && padded_x >= geo.padding[1]
                    && padded_y - geo.padding[0] < geo.input[2]
                    && padded_x - geo.padding[1] < geo.input[3];

                let source = if inside {
                    let coordinates = [
                        position[0],
                        group * geo.weight[1] + first,
                        padded_y - geo.padding[0],
                        padded_x - geo.padding[1],
                    ];
                    let offset = coordinates.into_iter().zip(self.left.strides).fold(
                        0isize,
                        |offset, (coordinate, stride)| {
                            offset.wrapping_add((coordinate as isize).wrapping_mul(stride))
                        },
                    );
                    self.left.address.wrapping_offset(offset).cast::<f32>()
                } else {
                    std::ptr::null()
                };

                let offset = (first * spatial + kernel - panel.k0) * panel.rows;
                let mut dest = panel.dest.wrapping_add(offset);

                for channel in first..last {
                    // SAFETY: channel stride is exactly one f32, coordinates are in
                    // the live layout, and each logical K index owns one pack slot.
                    unsafe {
                        let value = if inside {
                            source.add(channel - first).read_unaligned()
                        } else {
                            0.
                        };
                        dest.write(value);
                        dest = dest.wrapping_add(spatial * panel.rows);
                    }
                }
            }
        }

        true
    }
}

#[cfg(feature = "validation")]
impl Task<'_> {
    /// Copies contiguous kernel-width runs into the unchanged canonical K slots.
    /// # Safety
    /// `panel` owns one lane of an exclusive `rows*klen` A micro-panel.
    pub unsafe fn pack_nchw_runs(
        self,
        (group, position): (usize, [usize; 3]),
        panel: LeftPanel,
    ) -> bool {
        let geo = self.geometry;
        if self.kind != Kind::Forward
            || geo.dilation[1] != 1
            || self.left.strides[3] != 4
            || self.left.strides[2] != (geo.input[3] * 4) as isize
            || self.left.strides[1] != (geo.input[2] * geo.input[3] * 4) as isize
            || (geo.input[0] > 1
                && self.left.strides[0]
                    != (geo.input[1] * geo.input[2] * geo.input[3] * 4) as isize)
        {
            return false;
        }

        let mut kernel = Cursor::new(panel.k0, self.k_shape());
        let mut term = 0;
        while term < panel.klen {
            let run = (geo.weight[3] - kernel.index[2]).min(panel.klen - term);
            let padded_y = position[1] * geo.stride[0] + kernel.index[1] * geo.dilation[0];
            let padded_x = position[2] * geo.stride[1] + kernel.index[2];
            let first = geo.padding[1].saturating_sub(padded_x).min(run);
            let last = (geo.input[3] + geo.padding[1])
                .saturating_sub(padded_x)
                .min(run);
            let inside_y = padded_y >= geo.padding[0] && padded_y - geo.padding[0] < geo.input[2];

            let source = if inside_y && first < last {
                let coordinates = [
                    position[0],
                    group * geo.weight[1] + kernel.index[0],
                    padded_y - geo.padding[0],
                    padded_x + first - geo.padding[1],
                ];
                let offset = coordinates.into_iter().zip(self.left.strides).fold(
                    0isize,
                    |offset, (coordinate, stride)| {
                        offset.wrapping_add((coordinate as isize).wrapping_mul(stride))
                    },
                );
                self.left.address.wrapping_offset(offset).cast::<f32>()
            } else {
                std::ptr::null()
            };

            for index in 0..run {
                // SAFETY: valid width runs stay inside the admitted source row;
                // padding reads no source. This lane owns each written K slot.
                unsafe {
                    let value = if inside_y && index >= first && index < last {
                        source.add(index - first).read_unaligned()
                    } else {
                        0.0
                    };
                    panel.dest.add((term + index) * panel.rows).write(value);
                }
            }

            term += run;
            kernel.index[2] += run;

            if kernel.index[2] == geo.weight[3] {
                kernel.index[2] = 0;
                kernel.index[1] += 1;
                if kernel.index[1] == geo.weight[2] {
                    kernel.index[1] = 0;
                    kernel.index[0] += 1;
                }
            }
        }

        true
    }
}

#[cfg(feature = "validation")]
mod native;
#[cfg(all(test, feature = "validation"))]
mod tests;
