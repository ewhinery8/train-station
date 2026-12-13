//! Separately rounded Mul blocks feeding the existing canonical sum leaf.

use crate::TensorError;
use crate::kernel::{IsaLane, KernelCall, KernelInput};
use crate::ops::{
    shared::canonical::{
        BLOCK, BlockSpan, ContiguousLeaf, LeafKind, block_spans, combine_planned, contiguous_block,
        reduce_blocks, spans_cover,
    },
    shared::drivers::packed_binary_tile,
    shared::lanes::F32x1,
    shared::span::LayoutWalk,
};
use crate::tensor::Layout;

pub(crate) fn run(
    call: &mut KernelCall<'_>,
    (mappings, operands): (&[Layout; 2], [usize; 2]),
    projected: [Option<usize>; 2],
) -> Result<(), TensorError> {
    let configuration = call.configuration().expect("structured configuration");
    let inputs = [call.inputs()[operands[0]], call.inputs()[operands[1]]];
    let count = mappings[0].numel();
    let blocks = count.div_ceil(BLOCK);
    let exponent = u32::from(configuration.tile_k());
    let workers = configuration.workers();

    let workers = if spans_cover(blocks, workers, exponent) {
        workers
    } else {
        1
    };

    let (spans, ranks) = block_spans(blocks, workers, exponent);
    let mut pointers = [std::ptr::null_mut(); 2];

    for (stage, ordinal) in projected.into_iter().enumerate() {
        if let Some(ordinal) = ordinal {
            let output = &mut call.outputs()[ordinal];
            pointers[stage] = output
                .as_mut_ptr()
                .wrapping_add(output.spec().layout.byte_offset())
                .cast::<f32>();
        }
    }

    let job = Product {
        inputs,
        mappings,
        retained: pointers[0],
        count,
        isa: configuration.isa(),
    };

    let mut parts = [(0, 0, 0.0f32); 4];
    let slots = Slots(parts.as_mut_ptr());

    if ranks == 1 {
        parts[0] = (spans[0].lo, spans[0].hi, job.span(spans[0]));
    } else if ranks > 1 {
        call.run_ranked(ranks, |rank| {
            let span = spans[rank];
            let value = job.span(span);
            // SAFETY: one joined rank owns each slot; the caller reads after join.
            unsafe { slots.write(rank, (span.lo, span.hi, value)) };
        })?;
    }

    if !pointers[1].is_null() {
        // SAFETY: exclusive rank-0 output; every partial has joined.
        unsafe { pointers[1].write(combine_planned(blocks, &parts[..ranks])) };
    }

    Ok(())
}

struct Product<'a> {
    inputs: [KernelInput<'a>; 2],
    mappings: &'a [Layout; 2],
    retained: *mut f32,
    count: usize,
    isa: IsaLane,
}
// SAFETY: initialized inputs outlive joined ranks; disjoint canonical blocks own
// disjoint retained writes, with no owner-local mutable state crossing workers.
unsafe impl Sync for Product<'_> {}
impl Product<'_> {
    fn span(&self, span: BlockSpan) -> f32 {
        let mut products = [std::mem::MaybeUninit::<f32>::uninit(); BLOCK];
        let mut gathered = [[std::mem::MaybeUninit::<f32>::uninit(); BLOCK]; 2];
        let mut walks = self.mappings.each_ref().map(LayoutWalk::prepare);

        reduce_blocks((span.lo, span.hi), |block| {
            let start = block * BLOCK;
            let length = (self.count - start).min(BLOCK);

            let pointers: [*const f32; 2] = std::array::from_fn(|operand| {
                let layout = &self.mappings[operand];
                if layout.is_contiguous() && layout.element_stride() == 4 {
                    return self.inputs[operand]
                        .as_ptr()
                        .wrapping_add(layout.byte_offset() + start * 4)
                        .cast();
                }

                walks[operand].seek(start);
                for value in &mut gathered[operand][..length] {
                    // SAFETY: the expanded layout maps only initialized source locations.
                    value.write(unsafe {
                        self.inputs[operand]
                            .as_ptr()
                            .add(walks[operand].offset())
                            .cast::<f32>()
                            .read_unaligned()
                    });
                    walks[operand].advance();
                }

                gathered[operand].as_ptr().cast::<f32>()
            });

            let output = products.as_mut_ptr().cast::<f32>();
            // SAFETY: inputs span length initialized scalars; output owns BLOCK slots;
            // the selected ISA is from the runtime-filtered source configuration.
            unsafe {
                multiply(self.isa, pointers, (output, length));
            }

            if !self.retained.is_null() {
                // SAFETY: this block owns the disjoint projected logical range.
                unsafe { std::ptr::copy_nonoverlapping(output, self.retained.add(start), length) };
            }

            contiguous_block(ContiguousLeaf {
                ptr: output,
                count: length,
                block: 0,
                kind: leaf(self.isa),
            })
        })
    }
}

#[derive(Clone, Copy)]
struct Slots(*mut (usize, usize, f32));
// SAFETY: ranks write separate slots; the owner reads after all ranks join.
unsafe impl Sync for Slots {}
impl Slots {
    /// # Safety
    /// `rank` is this worker's slot and no other worker writes it.
    unsafe fn write(self, rank: usize, value: (usize, usize, f32)) {
        // SAFETY: caller proves rank's unique slot ownership.
        unsafe { self.0.add(rank).write(value) }
    }
}

fn leaf(isa: IsaLane) -> LeafKind {
    match isa {
        IsaLane::Avx512 => LeafKind::Avx512,
        IsaLane::Avx2 => LeafKind::Avx2,
        IsaLane::Sse => LeafKind::Sse,
        _ => LeafKind::Scalar,
    }
}

/// # Safety
/// `inputs` address `length` initialized elements, `output` addresses `length` exclusive element
/// slots, and the host supports the ISA `isa` selects.
unsafe fn multiply(isa: IsaLane, inputs: [*const f32; 2], (output, length): (*mut f32, usize)) {
    // SAFETY: caller proves all spans and runtime ISA eligibility.
    unsafe {
        match isa {
            #[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
            IsaLane::Avx512 => avx512(inputs, (output, length)),
            #[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
            IsaLane::Avx2 => avx2(inputs, (output, length)),
            #[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
            IsaLane::Sse => sse(inputs, (output, length)),
            _ => {
                packed_binary_tile::<_, F32x1>(
                    crate::ops::mul::MulBody,
                    inputs[0],
                    inputs[1],
                    output,
                    0,
                    length,
                    false,
                );
            }
        }
    }
}

macro_rules! sum_vector {
    ($name:ident, $feature:literal, $lanes:ty) => {
        /// # Safety
        /// The host supports the enabled target feature, `inputs` address `length` initialized
        /// elements, and `output` addresses `length` exclusive element slots.
        #[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
        #[target_feature(enable = $feature)]
        unsafe fn $name(inputs: [*const f32; 2], (output, length): (*mut f32, usize)) {
            // SAFETY: target feature and caller-proven input/output spans.
            unsafe {
                packed_binary_tile::<_, $lanes>(
                    crate::ops::mul::MulBody,
                    inputs[0],
                    inputs[1],
                    output,
                    0,
                    length,
                    false,
                );
            }
        }
    };
}
sum_vector!(sse, "sse2", crate::ops::shared::lanes::F32x4);
sum_vector!(avx2, "avx2", crate::ops::shared::lanes::F32x8);
sum_vector!(avx512, "avx512f", crate::ops::shared::lanes::F32x16);
