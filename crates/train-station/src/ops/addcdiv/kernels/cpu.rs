//! CPU kernels for `addcdiv`.
//!
//! One fused pass reads `self`, `t1` and `t2` and writes the output (arithmetic: 3 reads + 1
//! write, against a quotient temporary and a second pass). The division dominates the fused
//! arithmetic. Packed same-dtype real floats use the host SIMD lane; every other layout,
//! including a broadcast `t2` and every tail, uses the scalar walk. AVX-512 is compiled and
//! host-gated. Its timing is hardware-deferred.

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

use crate::ops::addcdiv::ADDCDIV;
use crate::ops::addcdiv::forward::{walk, walk::Plan, walk::Sources};
use crate::ops::addcdiv::infer;
use crate::ops::addcdiv::scalar::AddcdivScalar;

#[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
use super::packed;

const VERSION: &str = "1.0.0";

macro_rules! addcdiv_kernel {
    ($ty:ident, $isa:expr, $lane:literal, $packed:literal) => {
        #[doc = concat!("CPU `addcdiv` on the ", $lane, " lane.")]
        #[derive(Clone, Copy, Debug, Default, Eq, Hash, PartialEq)]
        pub struct $ty;

        // SAFETY: supports admits the broadcast signature; the output lease is exclusive.
        unsafe impl Kernel for $ty {
            type Attributes = AddcdivScalar;

            fn supports(&self, value: &AddcdivScalar, signature: KernelSignature<'_>) -> bool {
                Isa::optional_available($isa)
                    && admits(*value, signature)
                    && (!$packed || packed_float(signature))
            }

            fn configurations(
                &self,
                _value: &AddcdivScalar,
                query: ConfigurationQuery<'_>,
            ) -> ConfigurationSet {
                configurations($isa, query)
            }

            fn run(
                &self,
                value: &AddcdivScalar,
                call: KernelCall<'_>,
            ) -> Result<KernelOutcome, TensorError> {
                execute(call, $isa, *value)
            }
        }
    };
}

addcdiv_kernel!(AddcdivCpuScalarKernel, None, "scalar", false);
addcdiv_kernel!(AddcdivCpuSseKernel, Some(Isa::Sse), "SSE", true);
addcdiv_kernel!(AddcdivCpuAvx2Kernel, Some(Isa::Avx2), "AVX2", true);
addcdiv_kernel!(AddcdivCpuAvx512Kernel, Some(Isa::Avx512), "AVX-512", true);

pub(in crate::ops::addcdiv) fn install(builder: &mut RuntimeBuilder) -> Result<(), TensorError> {
    register_cpu_kernel(
        builder,
        ADDCDIV,
        ("addcdiv_cpu_scalar", VERSION),
        (None, PrioritySlot::F32),
        AddcdivCpuScalarKernel,
    )?;
    register_cpu_kernel(
        builder,
        ADDCDIV,
        ("addcdiv_cpu_avx512", VERSION),
        (Some(Isa::Avx512), PrioritySlot::F32),
        AddcdivCpuAvx512Kernel,
    )?;
    register_cpu_kernel(
        builder,
        ADDCDIV,
        ("addcdiv_cpu_avx2", VERSION),
        (Some(Isa::Avx2), PrioritySlot::F32),
        AddcdivCpuAvx2Kernel,
    )?;
    register_cpu_kernel(
        builder,
        ADDCDIV,
        ("addcdiv_cpu_sse", VERSION),
        (Some(Isa::Sse), PrioritySlot::F32),
        AddcdivCpuSseKernel,
    )
}

fn admits(value: AddcdivScalar, signature: KernelSignature<'_>) -> bool {
    let KernelSignature {
        inputs, outputs, ..
    } = signature;
    let Ok(kind) = infer::from_specs(inputs, value) else {
        return false;
    };
    let [output] = outputs else {
        return false;
    };

    output.dtype == kind.dtype().identity()
        && output.layout.is_contiguous()
        && output.layout.byte_offset() == 0
        && output.layout.element_stride() == kind.dtype().element_stride()
        && infer::output_layout(
            (inputs[0].shape(), inputs[1].shape(), inputs[2].shape()),
            kind,
        )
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
    let packed = signature.inputs.len() == 3 && packed_float(signature);

    elementwise_candidates(ElementwiseSpec {
        isa: isa_lane(isa),
        span: if packed {
            LiveSpan::Packed
        } else {
            LiveSpan::General
        },
        numel: output.layout.numel(),
        worker_limit: cap_workers(query),
        flops_per_element: 3,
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
    value: AddcdivScalar,
) -> Result<KernelOutcome, TensorError> {
    let numel = call.outputs()[0].spec().layout.numel();
    if numel == 0 {
        return Ok(KernelOutcome::Ready);
    }

    let sources = sources(&mut call, value)?;
    let shape = copy_dims(call.outputs()[0].spec().shape());

    let mut strides = [
        Small::<isize, INLINE_RANK>::filled(shape.len(), 0),
        Small::<isize, INLINE_RANK>::filled(shape.len(), 0),
        Small::<isize, INLINE_RANK>::filled(shape.len(), 0),
    ];
    let mut bases = [0; 3];
    let mut widths = [0; 3];

    for index in 0..3 {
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

fn sources(call: &mut KernelCall<'_>, value: AddcdivScalar) -> Result<Sources, TensorError> {
    let out_dtype = call.outputs()[0].spec().dtype;
    let out_width = call.outputs()[0].spec().layout.element_stride();
    let mut kinds = [NumericKind::Bool; 4];

    for (kind, input) in kinds.iter_mut().zip(call.inputs()) {
        *kind = required_kind(input.spec().dtype)?;
    }
    kinds[3] = required_kind(out_dtype)?;

    let inputs = [
        call.inputs()[0].as_ptr(),
        call.inputs()[1].as_ptr(),
        call.inputs()[2].as_ptr(),
    ];

    Ok(Sources {
        inputs,
        out: call.outputs()[0].as_mut_ptr(),
        kinds,
        value,
        out_width,
    })
}

fn required_kind(identity: DtypeIdentity) -> Result<NumericKind, TensorError> {
    NumericKind::from_identity(identity)
        .ok_or_else(|| TensorError::new(ErrorKind::Dtype, "addcdiv requires a numeric dtype"))
}

fn direct_inputs(call: &KernelCall<'_>, shape: &[usize]) -> bool {
    call.inputs().iter().all(|input| {
        let layout = input.spec().layout;
        layout.is_contiguous() && layout.byte_offset() == 0 && layout.shape() == shape
    })
}

fn same_dtype(sources: Sources) -> bool {
    sources.kinds[0] == sources.kinds[3]
        && sources.kinds[1] == sources.kinds[3]
        && sources.kinds[2] == sources.kinds[3]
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
