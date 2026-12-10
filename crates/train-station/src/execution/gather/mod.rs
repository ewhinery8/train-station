//! Execute-time classification and tile gathering of non-packed external inputs.
//!
//! A guarded tile plan does not freeze its operand layouts. Each invocation classifies
//! every external input as packed (read in place) or gathered (copied once per tile into
//! a rank-private buffer through the plan's signed, broadcast-mapped traversal).
use std::ptr;
use std::rc::Rc;

use crate::execution::value::Value;
use crate::layout::Layout;
use crate::plan::layout::Walk;

/// Most gathered inputs one rank buffers per tile.
pub(crate) const GATHER_MAX: usize = 4;
/// Most external inputs of a 64-node unary/binary chain.
pub(crate) const MAX_EXTERNAL: usize = 65;
const PACKED: u8 = u8::MAX;
const MAX_RANK: usize = 64;

#[cfg(test)]
std::thread_local! {
    static GATHERED_INPUTS: std::cell::RefCell<[usize; MAX_EXTERNAL]> =
        const { std::cell::RefCell::new([0; MAX_EXTERNAL]) };
}

/// The packed or gathered role of every external input of one invocation.
pub(super) struct Gather {
    slots: [u8; MAX_EXTERNAL],
    count: usize,
    local: Option<Walk>,
}

impl Gather {
    /// Classifies `inputs` against the fresh packed `output`; `None` when more than
    /// `capacity` inputs need a buffer. A packed input has the output's shape, is
    /// contiguous and its first element is 4-byte aligned.
    pub(super) fn classify(
        inputs: &[Rc<Value>],
        origins: &[*const f32],
        (output, capacity): (&Layout, usize),
    ) -> Option<Self> {
        debug_assert!(inputs.len() <= MAX_EXTERNAL && inputs.len() == origins.len());
        let mut slots = [PACKED; MAX_EXTERNAL];
        let mut count = 0;

        for (index, (input, origin)) in inputs.iter().zip(origins).enumerate() {
            let layout = input.layout();
            if layout.shape() == output.shape() && layout.is_contiguous() && origin.is_aligned() {
                continue;
            }
            if count == capacity {
                return None;
            }
            slots[index] = count as u8;
            count += 1;
        }

        Some(Self {
            slots,
            count,
            local: None,
        })
    }

    /// Builds the traversal at execution when the plan did not freeze one.
    #[must_use]
    pub(super) fn with_walk(mut self, inputs: &[Rc<Value>], output: &Layout) -> Self {
        if self.count > 0 {
            let layouts: Vec<_> = inputs.iter().map(|input| input.layout()).collect();
            self.local = Some(Walk::from_layouts(&layouts, output));
        }

        self
    }

    #[inline]
    pub(super) const fn count(&self) -> usize {
        self.count
    }

    #[inline]
    pub(super) const fn local(&self) -> Option<&Walk> {
        self.local.as_ref()
    }

    #[inline]
    pub(super) fn slot(&self, external: usize) -> Option<usize> {
        let slot = self.slots[external];
        (slot != PACKED).then_some(slot as usize)
    }
}

/// Per-job view of a classification and its traversal. Rank buffers are passed per call.
pub(super) struct TileGather<'a> {
    pub(super) gather: &'a Gather,
    pub(super) walk: &'a Walk,
    pub(super) origins: &'a [*const f32],
}

impl TileGather<'_> {
    #[inline]
    pub(super) fn slot(&self, external: usize) -> Option<usize> {
        self.gather.slot(external)
    }

    /// Makes every gathered input readable for logical elements `start..start + length`
    /// in row-major output order. A tile that lies inside one aligned unit-stride run
    /// is read in place; everything else is copied into the rank buffer.
    ///
    /// # Safety
    /// Every origin and the traversal describe initialized scalars of live inputs, the
    /// range lies inside the output, and each buffer holds `length` writable floats.
    pub(super) unsafe fn fill(
        &self,
        buffers: &[*mut f32; GATHER_MAX],
        (start, length): (usize, usize),
    ) -> [*const f32; GATHER_MAX] {
        let mut pointers = [ptr::null::<f32>(); GATHER_MAX];
        let rank = self.walk.shape.len();
        let mut coordinates = [0usize; MAX_RANK];
        let mut rest = start;

        for axis in (0..rank).rev() {
            coordinates[axis] = rest % self.walk.shape[axis];
            rest /= self.walk.shape[axis];
        }

        for (external, origin) in self.origins.iter().enumerate() {
            let Some(slot) = self.gather.slot(external) else {
                continue;
            };
            #[cfg(test)]
            GATHERED_INPUTS.with(|counts| counts.borrow_mut()[external] += 1);

            let strides = &self.walk.strides[external];
            let mut offset: isize = 0;

            for (&coordinate, &stride) in coordinates[..rank].iter().zip(strides.iter()) {
                offset = offset.wrapping_add((coordinate as isize).wrapping_mul(stride));
            }

            let inner = self.walk.shape[rank - 1];
            let step = strides[rank - 1];
            let first = origin.cast::<u8>().wrapping_offset(offset);

            if step == 4
                && length <= inner - coordinates[rank - 1]
                && first.cast::<f32>().is_aligned()
            {
                pointers[slot] = first.cast::<f32>();
                continue;
            }
            pointers[slot] = buffers[slot];
            // SAFETY: forwarded; the buffer holds `length` floats and the walk reaches
            // only initialized scalars of this input.
            unsafe {
                copy_input(
                    (strides, &self.walk.shape),
                    (*origin, coordinates, offset),
                    (buffers[slot], length),
                );
            }
        }

        pointers
    }
}

/// Copies `length` logical elements, advancing the signed-stride odometer.
///
/// # Safety
/// `origin + offset` and every stepped address reach initialized F32 scalars; the
/// destination holds `length` writable floats.
unsafe fn copy_input(
    (strides, shape): (&[isize], &[usize]),
    (origin, mut coordinates, mut offset): (*const f32, [usize; MAX_RANK], isize),
    (destination, length): (*mut f32, usize),
) {
    let last = shape.len() - 1;
    let (inner, step) = (shape[last], strides[last]);
    let mut written = 0;

    while written < length {
        let run = (inner - coordinates[last]).min(length - written);
        let source = origin.cast::<u8>().wrapping_offset(offset);

        // SAFETY: forwarded from the caller; the run stays inside the inner axis.
        unsafe { read_run((source, step), (destination.add(written), run)) };
        written += run;
        coordinates[last] += run;
        offset = offset.wrapping_add(step.wrapping_mul(run as isize));

        if coordinates[last] == inner {
            coordinates[last] = 0;
            offset = offset.wrapping_sub(step.wrapping_mul(inner as isize));

            for axis in (0..last).rev() {
                coordinates[axis] += 1;
                offset = offset.wrapping_add(strides[axis]);
                if coordinates[axis] < shape[axis] {
                    break;
                }
                offset = offset.wrapping_sub(strides[axis].wrapping_mul(shape[axis] as isize));
                coordinates[axis] = 0;
            }
        }
    }
}

/// # Safety
/// `source + i * stride` reaches an initialized (possibly unaligned) F32 for every
/// `i < count`, and `destination` holds `count` writable floats that do not overlap.
unsafe fn read_run((source, stride): (*const u8, isize), (destination, count): (*mut f32, usize)) {
    if stride == 4 {
        // SAFETY: a byte copy of `count` contiguous floats between distinct buffers.
        unsafe { ptr::copy_nonoverlapping(source, destination.cast::<u8>(), count * 4) };
    } else if stride == 0 {
        // SAFETY: one initialized scalar, repeated.
        let value = unsafe { source.cast::<f32>().read_unaligned() };
        for index in 0..count {
            // SAFETY: in the destination run.
            unsafe { destination.add(index).write(value) };
        }
    } else {
        for index in 0..count {
            // SAFETY: the signed map reaches an initialized scalar per element.
            let value = unsafe {
                source
                    .wrapping_offset((index as isize).wrapping_mul(stride))
                    .cast::<f32>()
                    .read_unaligned()
            };
            // SAFETY: in the destination run.
            unsafe { destination.add(index).write(value) };
        }
    }
}

#[cfg(test)]
mod tests;
