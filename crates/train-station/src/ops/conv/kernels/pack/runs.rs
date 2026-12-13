//! Row-run packers: whole image-row runs of the virtual matrices copied into packed panels.
//!
//! Every slot receives the value `Task::left_value` or `Task::right_value` defines for it,
//! literal padding zeros included, so the contraction chains are unchanged.

use super::{Cursor, Kind, Task};

/// One K block of a packed micro-panel: `lanes` interleaved logical rows or columns.
#[derive(Clone, Copy)]
pub(in crate::ops::conv) struct Panel {
    pub dest: *mut f32,
    /// First logical row of a left panel, or column of a right panel.
    pub first: usize,
    pub lanes: usize,
    pub k0: usize,
    pub klen: usize,
}

/// A strided run of slots inside one packed micro-panel.
#[derive(Clone, Copy)]
struct Slots {
    dest: *mut f32,
    step: usize,
    count: usize,
}

/// Kernel areas whose taps are resolved once per image-row run of lanes.
const TAPS: usize = 64;

/// The lanes of a run of consecutive positions that one kernel tap samples.
#[derive(Clone, Copy)]
struct Reach {
    /// Byte offset of the first sample from the origin of its channel plane.
    offset: isize,
    /// First lane with a sample; every other lane of the run holds a literal zero.
    first: usize,
    samples: usize,
}

impl Reach {
    const NONE: Self = Self {
        offset: 0,
        first: 0,
        samples: 0,
    };
}

impl Task<'_> {
    /// Whether forward packing reads whole channel runs of a channels-last image instead.
    #[inline]
    pub fn packs_channel_runs(self) -> bool {
        self.kind == Kind::Forward && self.left.strides[1] == 4
    }

    /// Packs `panel.lanes` consecutive rows of the left matrix, K-major and lane-interleaved.
    ///
    /// # Safety
    /// `panel.dest` owns `lanes * klen` exclusive F32 slots. The rows and K terms are inside
    /// this task's dimensions for `group`.
    pub unsafe fn pack_left(self, group: usize, panel: Panel) {
        // SAFETY: the caller's contract is each packer's.
        unsafe {
            if self.kind == Kind::Weight {
                self.pack_kernel_rows(group, panel);
            } else {
                self.pack_position_rows(group, panel);
            }
        }
    }

    /// Forward and input-adjoint rows are positions: one image-row run of lanes per K term.
    ///
    /// # Safety
    /// As [`Self::pack_left`].
    unsafe fn pack_position_rows(self, group: usize, panel: Panel) {
        let geo = self.geometry;
        let shape = self.row_shape();
        let [_, _, width] = self.k_shape();
        let area = geo.weight[2] * geo.weight[3];
        let channel = group
            * if self.kind == Kind::Forward {
                geo.weight[1]
            } else {
                geo.weight[0] / geo.groups
            };
        let steps = self.steps();
        let mut lane = 0;

        while lane < panel.lanes {
            let position = Cursor::new(panel.first + lane, shape).index;
            let count = (shape[2] - position[2]).min(panel.lanes - lane);
            let resolve = |tap: usize| {
                self.reach(
                    (position[1], position[2], count),
                    [tap / width, tap % width],
                )
            };
            // A tap's reach does not depend on its channel.
            let mut taps = [Reach::NONE; TAPS];
            if area <= TAPS {
                for (tap, slot) in taps[..area].iter_mut().enumerate() {
                    *slot = resolve(tap);
                }
            }

            let mut plane = self.left_address([position[0], channel + panel.k0 / area, 0, 0]);
            let mut tap = panel.k0 % area;
            for term in 0..panel.klen {
                let reach = if area <= TAPS {
                    taps[tap]
                } else {
                    resolve(tap)
                };
                let slots = Slots {
                    dest: panel.dest.wrapping_add(term * panel.lanes + lane),
                    step: 1,
                    count,
                };

                // SAFETY: the run stays in one image row and its slots in this lane block.
                unsafe { write((plane.wrapping_offset(reach.offset), reach), steps, slots) };
                tap += 1;
                if tap == area {
                    tap = 0;
                    plane = plane.wrapping_offset(self.left.strides[1]);
                }
            }

            lane += count;
        }
    }

    /// Weight-adjoint rows are kernel taps: each lane walks its K terms one output row at a time.
    ///
    /// # Safety
    /// As [`Self::pack_left`].
    unsafe fn pack_kernel_rows(self, group: usize, panel: Panel) {
        let geo = self.geometry;
        let [_, height, width] = self.k_shape();
        let start = Cursor::new(panel.k0, self.k_shape()).index;
        let steps = self.steps();
        let mut kernel = Cursor::new(panel.first, self.row_shape());

        for lane in 0..panel.lanes {
            let channel = group * geo.weight[1] + kernel.index[0];
            let mut position = start;
            let mut term = 0;

            while term < panel.klen {
                let count = (width - position[2]).min(panel.klen - term);
                let reach = self.reach(
                    (position[1], position[2], count),
                    [kernel.index[1], kernel.index[2]],
                );
                let plane = self.left_address([position[0], channel, 0, 0]);
                let slots = Slots {
                    dest: panel.dest.wrapping_add(term * panel.lanes + lane),
                    step: panel.lanes,
                    count,
                };

                // SAFETY: the run stays in one output row and its slots in this lane.
                unsafe { write((plane.wrapping_offset(reach.offset), reach), steps, slots) };
                term += count;
                position[2] = 0;
                position[1] += 1;
                if position[1] == height {
                    position[1] = 0;
                    position[0] += 1;
                }
            }

            kernel.advance();
        }
    }

    /// Lanes between samples of one tap, and bytes between those samples in the operand.
    #[inline]
    fn steps(self) -> (usize, isize) {
        let step = self.geometry.stride[1];
        if self.kind == Kind::Input {
            (step, self.left.strides[3])
        } else {
            (1, step as isize * self.left.strides[3])
        }
    }

    /// What one kernel tap samples along `count` consecutive positions from `(row, column)`:
    /// the zero-padded image, or for an input adjoint the stride-dilated cotangent.
    #[inline]
    fn reach(self, (row, column, count): (usize, usize, usize), kernel: [usize; 2]) -> Reach {
        let geo = self.geometry;
        let strides = self.left.strides;
        let step = geo.stride[1];

        if self.kind == Kind::Input {
            let line = (row + geo.padding[0])
                .checked_sub(kernel[0] * geo.dilation[0])
                .and_then(|padded| exact_quotient(padded, geo.stride[0]))
                .filter(|&line| line < geo.output[2]);
            let base = column + geo.padding[1];
            let shift = kernel[1] * geo.dilation[1];
            // The first lane that maps to an output column, and that column.
            let (first, sample) = if base >= shift {
                let sample = ceil_quotient(base - shift, step);
                (sample * step - (base - shift), sample)
            } else {
                (shift - base, 0)
            };

            match line {
                Some(line) if first < count && sample < geo.output[3] => Reach {
                    offset: line as isize * strides[2] + sample as isize * strides[3],
                    first,
                    samples: ceil_quotient(count - first, step).min(geo.output[3] - sample),
                },
                _ => Reach::NONE,
            }
        } else {
            let padded_y = row * geo.stride[0] + kernel[0] * geo.dilation[0];
            let padded_x = column * step + kernel[1] * geo.dilation[1];
            let inside = padded_y >= geo.padding[0] && padded_y - geo.padding[0] < geo.input[2];
            let first = ceil_quotient(geo.padding[1].saturating_sub(padded_x), step).min(count);
            let last = ceil_quotient(
                (geo.input[3] + geo.padding[1]).saturating_sub(padded_x),
                step,
            )
            .min(count);

            if inside && first < last {
                Reach {
                    offset: (padded_y - geo.padding[0]) as isize * strides[2]
                        + (padded_x + first * step - geo.padding[1]) as isize * strides[3],
                    first,
                    samples: last - first,
                }
            } else {
                Reach::NONE
            }
        }
    }

    #[inline]
    fn left_address(self, index: [usize; 4]) -> *const u8 {
        let offset = index.into_iter().zip(self.left.strides).fold(
            0isize,
            |offset, (coordinate, stride)| {
                offset.wrapping_add((coordinate as isize).wrapping_mul(stride))
            },
        );
        self.left.address.wrapping_offset(offset)
    }

    /// Packs `panel.lanes` consecutive columns of the right matrix, K-major and lane-interleaved.
    ///
    /// # Safety
    /// `panel.dest` owns `lanes * klen` exclusive F32 slots. The columns and K terms are inside
    /// this task's dimensions for `group`.
    pub unsafe fn pack_right(self, group: usize, panel: Panel) {
        let geo = self.geometry;
        let strides = self.right.strides;
        let outputs = (group * (geo.weight[0] / geo.groups)) as isize;
        // Byte offset of the group, the column stride and the strides of the three K axes.
        let (origin, column, mut axes) = match self.kind {
            Kind::Forward => (
                outputs * strides[0],
                strides[0],
                [strides[1], strides[2], strides[3]],
            ),
            Kind::Input => (
                outputs * strides[0],
                strides[1],
                [strides[0], strides[2], strides[3]],
            ),
            Kind::Weight => (
                outputs * strides[1],
                strides[1],
                [strides[0], strides[2], strides[3]],
            ),
        };
        let mut shape = self.k_shape();

        // K axes that are contiguous in storage merge into longer runs.
        if axes[1] == shape[2] as isize * axes[2] {
            shape = [shape[0], 1, shape[1] * shape[2]];
            axes[1] = 0;
            if axes[0] == shape[2] as isize * axes[2] {
                shape = [1, 1, shape[0] * shape[2]];
                axes[0] = 0;
            }
        }

        let start = Cursor::new(panel.k0, shape).index;
        for lane in 0..panel.lanes {
            let base = self
                .right
                .address
                .wrapping_offset(origin + (panel.first + lane) as isize * column);
            let mut index = start;
            let mut term = 0;

            while term < panel.klen {
                let count = (shape[2] - index[2]).min(panel.klen - term);
                let offset = index[0] as isize * axes[0]
                    + index[1] as isize * axes[1]
                    + index[2] as isize * axes[2];
                let slots = Slots {
                    dest: panel.dest.wrapping_add(term * panel.lanes + lane),
                    step: panel.lanes,
                    count,
                };

                // SAFETY: the run stays inside one admitted line of the right operand and
                // its slots inside this lane.
                unsafe { copy(base.wrapping_offset(offset), axes[2], slots) };
                term += count;
                index[2] = 0;
                index[1] += 1;
                if index[1] == shape[1] {
                    index[1] = 0;
                    index[0] += 1;
                }
            }
        }
    }
}

/// `value / step` rounded up; unit steps skip the division.
#[inline]
fn ceil_quotient(value: usize, step: usize) -> usize {
    if step == 1 {
        value
    } else {
        value.div_ceil(step)
    }
}

/// `value / step` when it is exact; unit steps skip the division.
#[inline]
fn exact_quotient(value: usize, step: usize) -> Option<usize> {
    if step == 1 {
        Some(value)
    } else {
        value.is_multiple_of(step).then(|| value / step)
    }
}

/// Writes one tap's samples from `source` and literal zeros to the other lanes of `slots`.
///
/// # Safety
/// `reach.samples` values spaced `steps.1` bytes from `source` are live, and `slots` are
/// exclusive.
#[inline]
unsafe fn write(
    (source, reach): (*const u8, Reach),
    (lane_step, source_step): (usize, isize),
    slots: Slots,
) {
    // SAFETY: the caller proves both runs. A sample in every lane means consecutive lanes.
    unsafe {
        if reach.samples != slots.count {
            // Consecutive samples leave zeros on both sides; strided ones between them too.
            let (head, tail) = if lane_step == 1 {
                (reach.first, reach.first + reach.samples)
            } else {
                (slots.count, slots.count)
            };
            for lane in (0..head).chain(tail..slots.count) {
                slots.dest.add(lane * slots.step).write(0.0);
            }
            let samples = Slots {
                dest: slots.dest.wrapping_add(reach.first * slots.step),
                step: slots.step * lane_step,
                count: reach.samples,
            };
            copy(source, source_step, samples);
        } else if slots.step == 1 && source_step == 4 {
            // Register-tile heights copy as fixed-size moves.
            let dest = slots.dest.cast::<u8>();
            match slots.count {
                6 => std::ptr::copy_nonoverlapping(source, dest, 24),
                14 => std::ptr::copy_nonoverlapping(source, dest, 56),
                count => std::ptr::copy_nonoverlapping(source, dest, count * 4),
            }
        } else {
            copy(source, source_step, slots);
        }
    }
}

/// Copies `slots.count` F32 values spaced `step` bytes apart.
///
/// # Safety
/// The source run is live and initialized; `slots` are exclusive.
#[inline]
unsafe fn copy(source: *const u8, step: isize, slots: Slots) {
    for index in 0..slots.count {
        // SAFETY: the caller proves both runs. Sources need not be aligned.
        unsafe {
            let value = source
                .wrapping_offset(index as isize * step)
                .cast::<f32>()
                .read_unaligned();
            slots.dest.add(index * slots.step).write(value);
        }
    }
}

#[cfg(feature = "validation")]
impl Task<'_> {
    /// Copies contiguous kernel-width runs into the unchanged canonical K slots.
    ///
    /// # Safety
    /// `panel` owns one lane of an exclusive `rows*klen` A micro-panel.
    pub unsafe fn pack_nchw_runs(
        self,
        (group, position): (usize, [usize; 3]),
        panel: super::LeftPanel,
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
