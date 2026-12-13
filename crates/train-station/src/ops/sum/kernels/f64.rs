//! F64 `sum` kernels: the canonical tree with `W = 32`, `B = 512`, one kernel per ISA.

use crate::dtype::F64_DTYPE;
use crate::error::TensorError;
use crate::kernel::{
    ConfigurationQuery, ConfigurationSet, DEFAULT_KERNEL_PRIORITY, IsaLane, Kernel, KernelCall,
    KernelIdentity, KernelOutcome, KernelOutput, KernelSignature, KernelSpec, reduction_tree,
};
use crate::layout::Layout;
use crate::ops::shared::canonical::{
    BLOCK_F64, BlockSpan, ContiguousLeafF64, LeafKind, block_spans, combine_planned,
    contiguous_block_f64, reduce_blocks, spans_cover, strided_block_f64,
};
use crate::ops::shared::simd::{Isa, SpecialistReg, register_specialist};
use crate::ops::shared::span::LayoutWalk;
use crate::runtime::{BuiltinCpuProvider, CPU_DEVICE, ProviderIdentity, RuntimeBuilder};

use crate::ops::sum::{KERNEL_VERSION, SUM};

/// One F64 `sum` kernel per ISA (`isa` is `None` for the scalar leaf).
macro_rules! sum_f64_kernel {
    ($ty:ident, $isa:expr, $lane:expr, $leaf:expr) => {
        /// Canonical F64 sum with the leaf of one ISA.
        #[derive(Clone, Copy, Debug, Default, Eq, Hash, PartialEq)]
        pub struct $ty;

        // SAFETY: F64 CPU only; `supports` admits one input and a rank-0 packed output;
        // the destination is fully initialized; an empty input writes `+0` and reads nothing.
        unsafe impl Kernel for $ty {
            type Attributes = ();

            fn supports(&self, _attributes: &(), signature: KernelSignature<'_>) -> bool {
                supports_f64(signature) && Isa::optional_available($isa)
            }

            fn configurations(
                &self,
                _attributes: &(),
                query: ConfigurationQuery<'_>,
            ) -> ConfigurationSet {
                reduction_tree(query, $lane)
            }

            fn run(
                &self,
                _attributes: &(),
                mut call: KernelCall<'_>,
            ) -> Result<KernelOutcome, TensorError> {
                execute_sum(&mut call, $leaf)?;
                Ok(KernelOutcome::Ready)
            }
        }
    };
}

sum_f64_kernel!(
    SumF64CpuScalarKernel,
    Option::<Isa>::None,
    IsaLane::Scalar,
    LeafKind::Scalar
);
sum_f64_kernel!(
    SumF64CpuSseKernel,
    Some(Isa::Sse),
    IsaLane::Sse,
    LeafKind::Sse
);
sum_f64_kernel!(
    SumF64CpuAvx2Kernel,
    Some(Isa::Avx2),
    IsaLane::Avx2,
    LeafKind::Avx2
);
sum_f64_kernel!(
    SumF64CpuAvx512Kernel,
    Some(Isa::Avx512),
    IsaLane::Avx512,
    LeafKind::Avx512
);

fn supports_f64(signature: KernelSignature<'_>) -> bool {
    let KernelSignature {
        inputs, outputs, ..
    } = signature;
    inputs.len() == 1
        && outputs.len() == 1
        && inputs
            .iter()
            .chain(outputs.iter())
            .all(|spec| spec.dtype == F64_DTYPE.identity() && spec.device == CPU_DEVICE)
        && outputs[0].layout.is_contiguous()
        && outputs[0].layout.byte_offset() == 0
        && outputs[0].layout.element_stride() == F64_DTYPE.element_stride()
        && outputs[0].layout.rank() == 0
}

pub(in crate::ops::sum) fn install_kernels(
    builder: &mut RuntimeBuilder,
) -> Result<(), TensorError> {
    builder.register_kernel(
        spec("sum_f64_cpu_scalar", DEFAULT_KERNEL_PRIORITY - 1),
        SumF64CpuScalarKernel,
    )?;

    for (isa, name) in [
        (Isa::Avx512, "sum_f64_cpu_avx512"),
        (Isa::Avx2, "sum_f64_cpu_avx2"),
        (Isa::Sse, "sum_f64_cpu_sse"),
    ] {
        // One step beside the F32 kernel of the same ISA: a catalog allows one kernel per priority.
        let spec = spec(name, isa.priority() + 1);
        let feature = isa.feature();
        match isa {
            Isa::Avx512 => register_specialist(
                builder,
                SpecialistReg {
                    spec,
                    kernel: SumF64CpuAvx512Kernel,
                    feature,
                },
            )?,
            Isa::Avx2 => register_specialist(
                builder,
                SpecialistReg {
                    spec,
                    kernel: SumF64CpuAvx2Kernel,
                    feature,
                },
            )?,
            Isa::Sse => register_specialist(
                builder,
                SpecialistReg {
                    spec,
                    kernel: SumF64CpuSseKernel,
                    feature,
                },
            )?,
        }
    }

    Ok(())
}

fn spec(name: &'static str, priority: i32) -> KernelSpec {
    KernelSpec {
        operation: SUM,
        identity: KernelIdentity {
            name,
            version: KERNEL_VERSION,
        },
        priority,
        provider: ProviderIdentity::of::<BuiltinCpuProvider>("1.0.0"),
    }
}

fn execute_sum(call: &mut KernelCall<'_>, kind: LeafKind) -> Result<(), TensorError> {
    let total = reduce_input(call, kind)?;
    let offset = call.outputs()[0].spec().layout.byte_offset();
    let out: &mut KernelOutput<'_> = &mut call.outputs()[0];
    // SAFETY: infer built a rank-0 F64 destination; realize gave exclusive storage.
    unsafe { out.as_mut_ptr().add(offset).cast::<f64>().write(total) };
    Ok(())
}

/// Canonical F64 sum of every logical input element.
fn reduce_input(call: &mut KernelCall<'_>, kind: LeafKind) -> Result<f64, TensorError> {
    #[cfg(test)]
    crate::runtime::note_numeric_affinity();

    let input = call.inputs()[0];
    let layout = input.spec().layout;
    let n = layout.numel();
    let configuration = call.configuration();
    let workers = configuration
        .map(|configuration| configuration.workers())
        .unwrap_or(1)
        .max(1);
    let chunk_exp = configuration
        .map(|configuration| u32::from(configuration.tile_k()))
        .unwrap_or(0);

    let blocks = if n == 0 { 0 } else { n.div_ceil(BLOCK_F64) };
    let team = if spans_cover(blocks, workers, chunk_exp) {
        workers
    } else {
        1
    };

    let (spans, count) = block_spans(blocks, team, chunk_exp);

    let view = SumView {
        ptr: input.as_ptr(),
        n,
        kind,
        contiguous: layout.is_contiguous() && layout.element_stride() == size_of::<f64>(),
        layout,
    };

    if count <= 1 {
        return Ok(if count == 1 {
            reduce_span(&view, spans[0])
        } else {
            0.0
        });
    }

    let mut parts = [(0usize, 0usize, 0.0f64); 4];
    let slots = PartialSlots(parts.as_mut_ptr());

    call.run_ranked(count, move |rank| {
        if rank >= count {
            return;
        }

        // Capture the whole Sync slot handle (disjoint field capture would not be Sync).
        let slots = slots;
        let span = spans[rank];
        let sum = reduce_span(&view, span);
        // SAFETY: this rank owns `slots[rank]`; `run_ranked` joins before the owner reads.
        unsafe { slots.0.add(rank).write((span.lo, span.hi, sum)) }
    })?;
    Ok(combine_planned(blocks, &parts[..count]))
}

struct SumView<'a> {
    ptr: *const u8,
    n: usize,
    kind: LeafKind,
    contiguous: bool,
    layout: &'a Layout,
}

// SAFETY: the owner joins the team before dropping the input lease.
unsafe impl Send for SumView<'_> {}
// SAFETY: workers only read the input; each writes a distinct partial slot.
unsafe impl Sync for SumView<'_> {}

#[derive(Clone, Copy)]
struct PartialSlots(*mut (usize, usize, f64));
// SAFETY: the pointer addresses the owner's stack array, which outlives the join.
unsafe impl Send for PartialSlots {}
// SAFETY: ranks write disjoint slots and the owner reads only after the join.
unsafe impl Sync for PartialSlots {}

fn reduce_span(view: &SumView<'_>, span: BlockSpan) -> f64 {
    if view.contiguous {
        let ptr = view
            .ptr
            .wrapping_add(view.layout.byte_offset())
            .cast::<f64>();
        return reduce_blocks((span.lo, span.hi), |block| {
            contiguous_block_f64(ContiguousLeafF64 {
                ptr,
                count: view.n,
                block,
                kind: view.kind,
            })
        });
    }

    let mut cursor = LayoutWalk::prepare(view.layout);
    let ptr = view.ptr;
    reduce_blocks((span.lo, span.hi), |block| {
        cursor.seek(block * BLOCK_F64);
        strided_block_f64(view.n, block, |_| {
            let offset = cursor.offset();
            // SAFETY: each logical index is a layout-proven initialized f64 start.
            let value = unsafe { ptr.add(offset).cast::<f64>().read() };
            cursor.advance();
            value
        })
    })
}
