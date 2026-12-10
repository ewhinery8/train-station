//! Exact ordered extrema over the ten integer encodings and canonical Bool bytes.

use crate::dtype::NumericKind;
use crate::error::TensorError;
use crate::kernel::KernelCall;
use crate::layout::Layout;
use crate::ops::min::kernels::integer_lanes::Integer;
use crate::ops::min::output::{OutputMode, Sink};
use crate::ops::shared::reduction::{ReduceOptions, Reduction};
use crate::ops::shared::row_walk::for_output_rows;
use crate::ops::shared::simd::Isa;

pub(in crate::ops::min) fn execute(
    call: &mut KernelCall<'_>,
    options: &ReduceOptions,
    mode: (bool, Option<Isa>, OutputMode),
) -> Result<(), TensorError> {
    let kind = NumericKind::from_identity(call.inputs()[0].spec().dtype)
        .expect("inferred built-in ordered dtype");
    match kind {
        NumericKind::Bool | NumericKind::U8 => run::<u8>(call, options, mode),
        NumericKind::I8 => run::<i8>(call, options, mode),
        NumericKind::I16 => run::<i16>(call, options, mode),
        NumericKind::U16 => run::<u16>(call, options, mode),
        NumericKind::I32 => run::<i32>(call, options, mode),
        NumericKind::U32 => run::<u32>(call, options, mode),
        NumericKind::I64 => run::<i64>(call, options, mode),
        NumericKind::U64 => run::<u64>(call, options, mode),
        NumericKind::I128 => run::<i128>(call, options, mode),
        NumericKind::U128 => run::<u128>(call, options, mode),
        _ => unreachable!("floating extrema use their typed lane bodies"),
    }
}

fn run<E: Integer>(
    call: &mut KernelCall<'_>,
    options: &ReduceOptions,
    mode: (bool, Option<Isa>, OutputMode),
) -> Result<(), TensorError> {
    let plan = Reduction::prepare(call.inputs()[0].spec().layout.shape(), options)?;
    let sink = Sink::new(call, mode.2);
    let input = call.inputs()[0];
    let source = Source::<E> {
        pointer: input.as_ptr().cast(),
        layout: input.spec().layout,
        packed: plan.packed_suffix(input.spec().layout),
        plan: &plan,
    };

    let width = E::width(mode.1);
    let inner = plan.inner_rows(source.layout);

    for_output_rows(call, plan.output_count().div_ceil(width), |group| {
        let row = group * width;
        let count = width.min(plan.output_count() - row);

        if width > 1 && count == width && inner - row % inner >= width {
            let offset = plan.element_offset(source.layout, (row, 0));

            // SAFETY: inner proves adjacent complete vectors at every step; admission proved ISA
            // and the input lease remains live until all read-only workers join.
            let indices = unsafe {
                E::independent(
                    source.pointer.cast::<u8>().add(offset).cast(),
                    (plan.reduced_extent(), inner),
                    (mode.0, mode.1),
                )
            };

            for (lane, &index) in indices.iter().enumerate().take(width) {
                sink.store(row + lane, (source.load(row + lane, index), index));
            }
        } else {
            for row in row..row + count {
                let index = source.winner(row, (mode.0, mode.1));
                sink.store(row, (source.load(row, index), index));
            }
        }
    })
}

struct Source<'a, E> {
    pointer: *const E,
    layout: &'a Layout,
    packed: bool,
    plan: &'a Reduction,
}

// SAFETY: the input lease remains live until all read-only workers join.
unsafe impl<E: Sync> Sync for Source<'_, E> {}

impl<E: Integer> Source<'_, E> {
    #[inline]
    fn load(&self, row: usize, step: usize) -> E {
        let offset = self.plan.element_offset(self.layout, (row, step));

        // SAFETY: the reduction map identifies an initialized element of the inferred E encoding.
        unsafe {
            self.pointer
                .cast::<u8>()
                .add(offset)
                .cast::<E>()
                .read_unaligned()
        }
    }

    fn winner(&self, row: usize, mode: (bool, Option<Isa>)) -> usize {
        if self.packed {
            let offset = self.plan.element_offset(self.layout, (row, 0));

            // SAFETY: the packed suffix is a nonempty, contiguous initialized E slice.
            let values = unsafe {
                std::slice::from_raw_parts(
                    self.pointer.cast::<u8>().add(offset).cast::<E>(),
                    self.plan.reduced_extent(),
                )
            };
            return E::packed(values, mode);
        }

        let mut best = self.load(row, 0);
        let mut index = 0;
        for step in 1..self.plan.reduced_extent() {
            let next = self.load(row, step);
            if if mode.0 { next < best } else { next > best } {
                best = next;
                index = step;
            }
        }

        index
    }
}
