//! Typed extrema outputs share one winning value and native logical index.

use crate::kernel::KernelCall;

#[derive(Clone, Copy, Debug, Eq, Hash, PartialEq)]
pub(super) enum OutputMode {
    Value,
    Index,
    Pair,
}

pub(super) struct Sink {
    values: Option<*mut u8>,
    indices: Option<*mut i64>,
}

// SAFETY: joined workers own disjoint rows of the exclusive output leases.
unsafe impl Sync for Sink {}

impl Sink {
    pub fn new(call: &mut KernelCall<'_>, mode: OutputMode) -> Self {
        let outputs = call.outputs();
        let first = outputs[0].spec().layout.byte_offset();

        // SAFETY: each offset is inside its exclusive output lease (or its empty end).
        let first = unsafe { outputs[0].as_mut_ptr().add(first) };
        let values = (mode != OutputMode::Index).then_some(first);

        let indices = match mode {
            OutputMode::Value => None,
            OutputMode::Index => Some(first.cast()),
            OutputMode::Pair => {
                let base = outputs[1].spec().layout.byte_offset();
                // SAFETY: inference grants a contiguous I64 second output.
                Some(unsafe { outputs[1].as_mut_ptr().add(base).cast() })
            }
        };

        Self { values, indices }
    }

    #[inline]
    pub fn store<E: Copy>(&self, row: usize, winner: (E, usize)) {
        // SAFETY: inference proves E values and I64 indices; each dense row is written once.
        unsafe {
            if let Some(pointer) = self.values {
                pointer.cast::<E>().add(row).write(winner.0);
            }
            if let Some(pointer) = self.indices {
                pointer.add(row).write(winner.1 as i64);
            }
        }
    }
}
