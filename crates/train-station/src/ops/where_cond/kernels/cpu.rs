//! Bool selection. Matching encodings are copied without arithmetic.
//!
//! Packed tiles read both initialized value inputs and select the result bits.
//! Scalar cleanup copies only the selected element; it does not make inputs lazy.

use crate::dtype::BOOL_DTYPE;
use crate::error::TensorError;
use crate::kernel::{
    ConfigurationQuery, ConfigurationSet, ElementwiseSpec, IsaLane, Kernel, KernelCall,
    KernelOutcome, KernelSignature, LiveSpan, cap_workers, elementwise_candidates,
    partition_contiguous, signature_access,
};
use crate::layout::Layout;
use crate::ops::shared::broadcast::infer_broadcast3;
use crate::ops::shared::cpu::{elementwise_configs, fill_input_strides};
use crate::ops::shared::drivers::register::{PrioritySlot, register_cpu_kernel};
use crate::ops::shared::simd::Isa;
use crate::ops::shared::small::Small;
use crate::ops::where_cond::{WHERE, kernels::packed, promotion};
use crate::runtime::{CPU_DEVICE, RuntimeBuilder};

const VERSION: &str = "1.0.0";

#[derive(Clone, Copy)]
struct SelectPointers {
    taken: *const u8,
    condition: *const u8,
    other: *const u8,
    destination: *mut u8,
    width: usize,
    conversions: [Option<promotion::Conversion>; 2],
}

// SAFETY: the launch joins before return, and each rank writes a disjoint index range.
unsafe impl Send for SelectPointers {}
// SAFETY: workers read the inputs and write disjoint output elements.
unsafe impl Sync for SelectPointers {}

macro_rules! where_kernel {
    ($ty:ident, $isa:expr, $lane:literal) => {
        #[doc = concat!("CPU `where` kernel selecting built-in elements by a Bool condition on the ", $lane, " lane.")]
        #[derive(Clone, Copy, Debug, Default, Eq, Hash, PartialEq)]
        pub struct $ty;
        // SAFETY: supports admits the broadcast signature; the output lease is exclusive.
        unsafe impl Kernel for $ty {
            type Attributes = ();
            fn supports(&self, _attributes: &(), signature: KernelSignature<'_>) -> bool {
                let ok = supports_where(signature);
                Isa::optional_available($isa) && ok
            }

            fn configurations(
                &self,
                _attributes: &(),
                query: ConfigurationQuery<'_>,
            ) -> ConfigurationSet {
                let lane = crate::ops::shared::drivers::run::isa_lane($isa);
                configurations(query, lane)
            }

            fn run(
                &self,
                _attributes: &(),
                mut call: KernelCall<'_>,
            ) -> Result<KernelOutcome, TensorError> {
                execute(&mut call, $isa)
            }
        }
    };
}

where_kernel!(WhereCondCpuScalarKernel, Option::<Isa>::None, "scalar");
where_kernel!(WhereCondCpuSseKernel, Some(Isa::Sse), "SSE");
where_kernel!(WhereCondCpuAvx2Kernel, Some(Isa::Avx2), "AVX2");
where_kernel!(WhereCondCpuAvx512Kernel, Some(Isa::Avx512), "AVX-512");

pub(in crate::ops::where_cond) fn install_kernel(
    builder: &mut RuntimeBuilder,
) -> Result<(), TensorError> {
    register_cpu_kernel(
        builder,
        WHERE,
        ("where_cond_cpu_scalar", VERSION),
        (None, PrioritySlot::F32),
        WhereCondCpuScalarKernel,
    )?;
    register_cpu_kernel(
        builder,
        WHERE,
        ("where_cond_cpu_avx512", VERSION),
        (Some(Isa::Avx512), PrioritySlot::F32),
        WhereCondCpuAvx512Kernel,
    )?;
    register_cpu_kernel(
        builder,
        WHERE,
        ("where_cond_cpu_avx2", VERSION),
        (Some(Isa::Avx2), PrioritySlot::F32),
        WhereCondCpuAvx2Kernel,
    )?;
    register_cpu_kernel(
        builder,
        WHERE,
        ("where_cond_cpu_sse", VERSION),
        (Some(Isa::Sse), PrioritySlot::F32),
        WhereCondCpuSseKernel,
    )
}

fn supports_where(signature: KernelSignature<'_>) -> bool {
    let KernelSignature {
        inputs, outputs, ..
    } = signature;

    if inputs.len() != 3 || outputs.len() != 1 {
        return false;
    }

    let Ok(dtype) = promotion::result_dtype(&inputs[0], &inputs[2]) else {
        return false;
    };

    inputs[1].dtype == BOOL_DTYPE.identity()
        && outputs[0].dtype == dtype.identity()
        && inputs
            .iter()
            .chain(outputs.iter())
            .all(|spec| spec.device == CPU_DEVICE)
        && outputs[0].layout.is_contiguous()
        && outputs[0].layout.byte_offset() == 0
        && outputs[0].layout.element_stride() == dtype.element_stride()
        && infer_broadcast3(
            (inputs[0].shape(), inputs[1].shape(), inputs[2].shape()),
            dtype.element_stride(),
        )
        .is_ok_and(|layout| layout.shape() == outputs[0].shape())
}

fn configurations(query: ConfigurationQuery<'_>, isa: IsaLane) -> ConfigurationSet {
    let signature = query.signature();
    let ([taken, condition, other], [output]) = (signature.inputs, signature.outputs) else {
        return ConfigurationSet::EMPTY;
    };

    if taken.dtype != output.dtype
        || other.dtype != output.dtype
        || condition.dtype != BOOL_DTYPE.identity()
        || !packed_select(taken.layout, condition.layout, other.layout, output.layout)
    {
        return elementwise_configs(query, isa);
    }

    let (logical_bytes, cache_bytes, issued_bytes) = signature_access(signature);
    elementwise_candidates(ElementwiseSpec {
        isa,
        span: LiveSpan::Packed,
        numel: output.layout.numel(),
        worker_limit: cap_workers(query),
        flops_per_element: 0,
        logical_bytes,
        issued_bytes,
        cache_bytes,
        dtype_bytes: output.layout.element_stride() as u16,
        proposal: query.proposal(),
    })
    .scalar_cleanup_only()
}

fn execute(call: &mut KernelCall<'_>, isa: Option<Isa>) -> Result<KernelOutcome, TensorError> {
    let output = call.outputs()[0].spec().layout;
    let numel = output.numel();

    if numel == 0 {
        return Ok(KernelOutcome::Ready);
    }

    let mut shape = Small::<_, 2>::filled(output.rank(), 0);
    shape.as_mut_slice().copy_from_slice(output.shape());

    let taken = call.inputs()[0];
    let condition = call.inputs()[1];
    let other = call.inputs()[2];
    // Both realized value inputs are initialized, including unselected packed lanes.
    let pointers = SelectPointers {
        taken: taken.as_ptr(),
        condition: condition.as_ptr(),
        other: other.as_ptr(),
        destination: call.outputs()[0].as_mut_ptr(),
        width: output.element_stride(),
        conversions: [
            promotion::conversion(taken.spec().dtype, call.outputs()[0].spec().dtype),
            promotion::conversion(other.spec().dtype, call.outputs()[0].spec().dtype),
        ],
    };

    let taken_base = taken.spec().layout.byte_offset();
    let condition_base = condition.spec().layout.byte_offset();
    let other_base = other.spec().layout.byte_offset();

    let strides = |layout: &Layout| {
        let mut strides = Small::<_, 2>::filled(shape.len(), 0);
        fill_input_strides(layout, shape.as_slice(), strides.as_mut_slice());
        strides
    };
    let taken_strides = strides(taken.spec().layout);
    let condition_strides = strides(condition.spec().layout);
    let other_strides = strides(other.spec().layout);

    let packed = packed_select(
        taken.spec().layout,
        condition.spec().layout,
        other.spec().layout,
        output,
    ) && pointers.conversions.iter().all(Option::is_none);

    let workers = call
        .configuration()
        .map(|configuration| configuration.workers().max(1) as usize)
        .unwrap_or(1);

    call.run_ranked(workers, move |rank| {
        if rank >= workers {
            return;
        }

        let (start, end) = partition_contiguous(numel, rank, workers);
        write_where(
            pointers,
            isa,
            packed,
            shape.as_slice(),
            (taken_strides.as_slice(), taken_base),
            (condition_strides.as_slice(), condition_base),
            (other_strides.as_slice(), other_base),
            start,
            end,
        );
    })?;

    Ok(KernelOutcome::Ready)
}

#[allow(clippy::too_many_arguments)]
fn write_where(
    pointers: SelectPointers,
    isa: Option<Isa>,
    packed: bool,
    shape: &[usize],
    taken: (&[isize], usize),
    condition: (&[isize], usize),
    other: (&[isize], usize),
    start: usize,
    end: usize,
) {
    if packed {
        // SAFETY: both value spans and the Bool span are contiguous and initialized;
        // packed blends may load either value regardless of its condition. Output is exclusive.
        unsafe {
            packed::select(
                (isa, pointers.width),
                (pointers.taken.add(taken.1), pointers.other.add(other.1)),
                (pointers.condition.add(condition.1), pointers.destination),
                (start, end),
            );
        }
        return;
    }

    for index in start..end {
        let condition_byte = read_u8(
            pointers.condition,
            flat_offset(shape, condition.0, condition.1, index),
        );
        let (source, offset, conversion) = if condition_byte != 0 {
            (
                pointers.taken,
                flat_offset(shape, taken.0, taken.1, index),
                pointers.conversions[0],
            )
        } else {
            (
                pointers.other,
                flat_offset(shape, other.0, other.1, index),
                pointers.conversions[1],
            )
        };

        // SAFETY: broadcast offsets name initialized selected elements. The packed output is
        // exclusive for this rank. Promotion writes exactly one output element.
        unsafe {
            let destination = pointers.destination.add(index * pointers.width);
            if let Some(convert) = conversion {
                convert(source.add(offset), destination, 1);
            } else {
                std::ptr::copy_nonoverlapping(source.add(offset), destination, pointers.width);
            }
        }
    }
}

#[allow(clippy::too_many_arguments)]
fn packed_select(taken: &Layout, condition: &Layout, other: &Layout, output: &Layout) -> bool {
    taken.is_contiguous()
        && other.is_contiguous()
        && condition.is_contiguous()
        && taken.shape() == output.shape()
        && other.shape() == output.shape()
        && condition.shape() == output.shape()
        && taken.element_stride() == output.element_stride()
        && other.element_stride() == output.element_stride()
        && condition.element_stride() == BOOL_DTYPE.element_stride()
}

pub(in crate::ops::where_cond) fn broadcast_strides(
    layout: &Layout,
    output_shape: &[usize],
) -> Vec<isize> {
    let mut strides = vec![0; output_shape.len()];
    fill_input_strides(layout, output_shape, &mut strides);
    strides
}

#[allow(clippy::too_many_arguments)]
pub(in crate::ops::where_cond) fn flat_offset(
    shape: &[usize],
    strides: &[isize],
    base: usize,
    index: usize,
) -> usize {
    if shape.is_empty() {
        return base;
    }

    let mut rest = index;
    let mut offset = base;
    for axis in (0..shape.len()).rev() {
        let dim = shape[axis].max(1);
        let coord = rest % dim;
        rest /= dim;
        offset = offset.wrapping_add_signed((coord as isize).wrapping_mul(strides[axis]));
    }

    offset
}

fn read_u8(source: *const u8, offset: usize) -> u8 {
    // SAFETY: `offset` addresses one initialized bool byte in the realized condition.
    unsafe { source.add(offset).read() }
}
