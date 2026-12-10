//! CPU kernels for `lerp`.
//!
//! One fused pass reads `start` and `end` (and `weight`, when it is a tensor) and writes the
//! output. A scalar weight is arithmetic: 2 reads + 1 write, against a subtract temporary and a
//! second pass. A tensor weight is 3 reads + 1 write. Packed same-dtype real floats use the host
//! SIMD lane; every other layout, including a broadcast and every tail, uses the scalar walk.
//! AVX-512 is compiled and host-gated. Its timing is hardware-deferred.

use crate::dtype::{DtypeIdentity, NumericKind};
use crate::error::{ErrorKind, TensorError};
use crate::kernel::{
    ConfigurationQuery, ConfigurationSet, ElementwiseSpec, Kernel, KernelCall, KernelOutcome,
    KernelSignature, LiveSpan, cap_workers, elementwise_candidates, partition_contiguous,
    signature_access,
};
use crate::ops::shared::INLINE_RANK;
use crate::ops::shared::cpu::fill_input_strides;
use crate::ops::shared::drivers::register::{PrioritySlot, isa_lane, register_cpu_kernel};
use crate::ops::shared::simd::Isa;
use crate::ops::shared::small::Small;
use crate::runtime::RuntimeBuilder;

use crate::ops::lerp::LERP;
use crate::ops::lerp::forward::{walk, walk::Plan, walk::Sources};
use crate::ops::lerp::infer;
use crate::ops::lerp::scalar::{LerpScalar, LerpWeight};

#[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
use super::packed;

const VERSION: &str = "1.0.0";

macro_rules! lerp_kernel {
    ($ty:ident, $isa:expr, $lane:literal, $packed:literal) => {
        #[doc = concat!("CPU `lerp` on the ", $lane, " lane.")]
        #[derive(Clone, Copy, Debug, Default, Eq, Hash, PartialEq)]
        pub struct $ty;

        // SAFETY: supports admits the broadcast signature; the output lease is exclusive.
        unsafe impl Kernel for $ty {
            type Attributes = LerpWeight;

            fn supports(&self, value: &LerpWeight, signature: KernelSignature<'_>) -> bool {
                Isa::optional_available($isa)
                    && admits(*value, signature)
                    && (!$packed || packed_float(signature))
            }

            fn configurations(
                &self,
                _value: &LerpWeight,
                query: ConfigurationQuery<'_>,
            ) -> ConfigurationSet {
                configurations($isa, query)
            }

            fn run(
                &self,
                value: &LerpWeight,
                call: KernelCall<'_>,
            ) -> Result<KernelOutcome, TensorError> {
                execute(call, $isa, *value)
            }
        }
    };
}

lerp_kernel!(LerpCpuScalarKernel, None, "scalar", false);
lerp_kernel!(LerpCpuSseKernel, Some(Isa::Sse), "SSE", true);
lerp_kernel!(LerpCpuAvx2Kernel, Some(Isa::Avx2), "AVX2", true);
lerp_kernel!(LerpCpuAvx512Kernel, Some(Isa::Avx512), "AVX-512", true);

pub(in crate::ops::lerp) fn install(builder: &mut RuntimeBuilder) -> Result<(), TensorError> {
    register_cpu_kernel(
        builder,
        LERP,
        ("lerp_cpu_scalar", VERSION),
        (None, PrioritySlot::F32),
        LerpCpuScalarKernel,
    )?;
    register_cpu_kernel(
        builder,
        LERP,
        ("lerp_cpu_avx512", VERSION),
        (Some(Isa::Avx512), PrioritySlot::F32),
        LerpCpuAvx512Kernel,
    )?;
    register_cpu_kernel(
        builder,
        LERP,
        ("lerp_cpu_avx2", VERSION),
        (Some(Isa::Avx2), PrioritySlot::F32),
        LerpCpuAvx2Kernel,
    )?;
    register_cpu_kernel(
        builder,
        LERP,
        ("lerp_cpu_sse", VERSION),
        (Some(Isa::Sse), PrioritySlot::F32),
        LerpCpuSseKernel,
    )
}

fn admits(value: LerpWeight, signature: KernelSignature<'_>) -> bool {
    let KernelSignature {
        inputs, outputs, ..
    } = signature;
    let Ok(kind) = infer::from_specs(inputs, value) else {
        return false;
    };
    let [output] = outputs else {
        return false;
    };
    let weight_shape = (inputs.len() == 3).then(|| inputs[2].shape());

    output.dtype == kind.dtype().identity()
        && output.layout.is_contiguous()
        && output.layout.byte_offset() == 0
        && output.layout.element_stride() == kind.dtype().element_stride()
        && infer::output_layout((inputs[0].shape(), inputs[1].shape(), weight_shape), kind)
            .is_ok_and(|layout| layout.shape() == output.shape())
}

fn packed_float(signature: KernelSignature<'_>) -> bool {
    let [output] = signature.outputs else {
        return false;
    };
    let Some(kind) = NumericKind::from_identity(output.dtype) else {
        return false;
    };

    is_real_float(kind)
        && signature.inputs.iter().all(|input| {
            input.dtype == output.dtype
                && input.layout.is_contiguous()
                && input.layout.byte_offset() == 0
                && input.layout.shape() == output.shape()
                && input.layout.element_stride() == output.layout.element_stride()
        })
}

fn configurations(isa: Option<Isa>, query: ConfigurationQuery<'_>) -> ConfigurationSet {
    let signature = query.signature();
    let Some(output) = signature.outputs.first() else {
        return ConfigurationSet::EMPTY;
    };

    let (logical, cache, issued) = signature_access(signature);
    let packed = packed_float(signature);

    elementwise_candidates(ElementwiseSpec {
        isa: isa_lane(isa),
        span: if packed {
            LiveSpan::Packed
        } else {
            LiveSpan::General
        },
        numel: output.layout.numel(),
        worker_limit: cap_workers(query),
        flops_per_element: 4,
        logical_bytes: logical,
        issued_bytes: issued,
        cache_bytes: cache,
        dtype_bytes: output.layout.element_stride() as u16,
        proposal: query.proposal(),
    })
}

fn execute(
    mut call: KernelCall<'_>,
    isa: Option<Isa>,
    weight: LerpWeight,
) -> Result<KernelOutcome, TensorError> {
    let numel = call.outputs()[0].spec().layout.numel();

    if numel == 0 {
        return Ok(KernelOutcome::Ready);
    }

    let sources = sources(&mut call, weight)?;
    let shape = copy_dims(call.outputs()[0].spec().shape());
    let count = sources.count as usize;

    let mut strides = [
        Small::<isize, INLINE_RANK>::filled(shape.len(), 0),
        Small::<isize, INLINE_RANK>::filled(shape.len(), 0),
        Small::<isize, INLINE_RANK>::filled(shape.len(), 0),
    ];
    let mut bases = [0; 3];
    let mut widths = [0; 3];
    for index in 0..count {
        let layout = call.inputs()[index].spec().layout;
        fill_input_strides(layout, shape.as_slice(), strides[index].as_mut_slice());
        bases[index] = layout.byte_offset();
        widths[index] = layout.element_stride();
    }

    let direct = direct_inputs(&call, shape.as_slice());
    let vector = isa.is_some() && direct && is_real_float(sources.kinds[3]) && same_dtype(sources);

    let workers = call
        .configuration()
        .map(|configuration| configuration.workers().max(1) as usize)
        .unwrap_or(1);

    call.run_ranked(workers, |rank| {
        if rank >= workers {
            return;
        }

        let (start, end) = partition_contiguous(numel, rank, workers);
        launch(
            sources,
            isa,
            vector,
            Launch {
                shape: shape.as_slice(),
                strides: [
                    strides[0].as_slice(),
                    strides[1].as_slice(),
                    strides[2].as_slice(),
                ],
                bases,
                widths,
                direct,
            },
            start,
            end,
        );
    })?;

    Ok(KernelOutcome::Ready)
}

struct Launch<'a> {
    shape: &'a [usize],
    strides: [&'a [isize]; 3],
    bases: [usize; 3],
    widths: [usize; 3],
    direct: bool,
}

#[allow(
    clippy::too_many_arguments,
    reason = "the launch carries sources, the ISA choice, the packed flag and the index span"
)]
fn launch(
    sources: Sources,
    isa: Option<Isa>,
    vector: bool,
    launch: Launch<'_>,
    start: usize,
    end: usize,
) {
    #[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
    if vector && let Some(isa) = isa {
        // SAFETY: supports admitted this ISA and a packed same-dtype real-float span.
        unsafe { packed::run(sources, isa, start, end) };
        return;
    }

    let _ = (isa, vector);
    walk::write_range(
        sources,
        &Plan {
            shape: launch.shape,
            strides: launch.strides,
            bases: launch.bases,
            widths: launch.widths,
            direct: launch.direct,
        },
        start,
        end,
    );
}

fn sources(call: &mut KernelCall<'_>, weight: LerpWeight) -> Result<Sources, TensorError> {
    let out_dtype = call.outputs()[0].spec().dtype;
    let out_width = call.outputs()[0].spec().layout.element_stride();

    let mut kinds = [NumericKind::F32; 4];
    for (kind, input) in kinds.iter_mut().zip(call.inputs()) {
        *kind = required_kind(input.spec().dtype)?;
    }
    kinds[3] = required_kind(out_dtype)?;

    let count = call.inputs().len();
    let mut inputs = [core::ptr::null(); 3];
    for (slot, input) in inputs.iter_mut().zip(call.inputs()) {
        *slot = input.as_ptr();
    }

    let scalar = match weight {
        LerpWeight::Scalar(value) => value,
        LerpWeight::Tensor => LerpScalar::from(0.0f32),
    };

    Ok(Sources {
        inputs,
        out: call.outputs()[0].as_mut_ptr(),
        kinds,
        scalar,
        count: count as u8,
        out_width,
    })
}

fn required_kind(identity: DtypeIdentity) -> Result<NumericKind, TensorError> {
    NumericKind::from_identity(identity).ok_or_else(|| {
        TensorError::new(
            ErrorKind::Dtype,
            "lerp requires a floating or complex dtype",
        )
    })
}

fn direct_inputs(call: &KernelCall<'_>, shape: &[usize]) -> bool {
    call.inputs().iter().all(|input| {
        let layout = input.spec().layout;
        layout.is_contiguous() && layout.byte_offset() == 0 && layout.shape() == shape
    })
}

fn same_dtype(sources: Sources) -> bool {
    let count = sources.count as usize;
    (0..count).all(|index| sources.kinds[index] == sources.kinds[3])
}

fn copy_dims(shape: &[usize]) -> Small<usize, INLINE_RANK> {
    let mut copied = Small::filled(shape.len(), 0);
    copied.as_mut_slice().copy_from_slice(shape);
    copied
}

const fn is_real_float(kind: NumericKind) -> bool {
    matches!(
        kind,
        NumericKind::F32 | NumericKind::F64 | NumericKind::F16 | NumericKind::Bf16
    )
}
