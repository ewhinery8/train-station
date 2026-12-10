//! Divisor cotangent for truncating fmod: `(-gy) * trunc(left / right)`.
//!
//! The quotient is the truncating division, not `(left - fmod) / right`.
//! Cancellation to zero drops the quotient sign, and large magnitudes drop
//! low bits of the quotient. The quotient uses inline [`Lanes::trunc`]. A zero divisor is no
//! error: `trunc(left / 0)` is `+-inf` (NaN for `0 / 0`) and the cotangent is the product the
//! ATen `fmod` backward composes.

use crate::dtype::{DtypeIdentity, F32_DTYPE};
use crate::error::{ErrorKind, TensorError};
use crate::kernel::{
    ConfigurationQuery, ConfigurationSet, DEFAULT_KERNEL_PRIORITY, ElementwiseSpec, IsaLane,
    Kernel, KernelCall, KernelConfiguration, KernelIdentity, KernelInput, KernelOutcome,
    KernelSignature, KernelSpec, LiveSpan, cap_workers, elementwise_candidates,
    partition_contiguous, signature_access,
};
use crate::layout::Layout;
use crate::operation::{
    Arity, DeviceDomain, DtypeDomain, EffectSet, FailureBehavior, InferredOutputs, Operation,
    OperationDomain, OperationIdentity, OperationKey, OperationSpec, OutputAlias, RankConstraint,
    TensorSpec,
};
use crate::ops::shared::INLINE_RANK;
use crate::ops::shared::lanes::{F32x1, Lanes};
use crate::runtime::{
    BuiltinCpuProvider, CPU_DEVICE, DeviceIdentity, ProviderIdentity, RuntimeBuilder,
};
use crate::tensor::Tensor;

/// Elementwise `(-seed) * trunc(dividend / divisor)` at the broadcast shape.
#[derive(Clone, Copy, Debug, Default, Eq, Hash, PartialEq)]
pub(super) struct FmodCotangent;

/// Scalar CPU kernel. Configurations stay on [`IsaLane::Scalar`].
#[derive(Clone, Copy, Debug, Default, Eq, Hash, PartialEq)]
pub(super) struct FmodCotangentCpuScalarKernel;

const COTANGENT: OperationIdentity = OperationIdentity {
    name: "fmod_cotangent",
    version: "1.0.0",
};

const F32_DTYPES: &[DtypeIdentity] = &[DtypeIdentity {
    name: "f32",
    version: "1.0.0",
}];
const CPU_DEVICES: &[DeviceIdentity] = &[CPU_DEVICE];

impl Operation for FmodCotangent {
    const FAILURE: FailureBehavior = FailureBehavior::ContentTotal;
    type Attributes = ();
    type Output = Tensor;

    #[inline]
    fn attributes(&self) -> &Self::Attributes {
        static UNIT: () = ();
        &UNIT
    }

    fn infer(
        _attributes: &Self::Attributes,
        inputs: &[TensorSpec<&Layout>],
    ) -> Result<InferredOutputs, TensorError> {
        let [seed, left, right] = inputs else {
            return Err(TensorError::new(
                ErrorKind::Shape,
                "fmod cotangent requires three inputs",
            ));
        };

        if [seed, left, right]
            .into_iter()
            .any(|spec| spec.dtype != F32_DTYPE.identity())
        {
            return Err(TensorError::new(
                ErrorKind::Dtype,
                "fmod cotangent requires f32",
            ));
        }

        if [seed, left, right]
            .into_iter()
            .any(|spec| spec.device != CPU_DEVICE)
        {
            return Err(TensorError::new(
                ErrorKind::Device,
                "fmod cotangent requires cpu",
            ));
        }

        if left.shape() != seed.shape() || right.shape() != seed.shape() {
            return Err(TensorError::new(
                ErrorKind::Shape,
                "fmod cotangent inputs must share the output shape",
            ));
        }

        let layout = Layout::from_shape(seed.shape(), F32_DTYPE.element_stride())?;

        Ok(InferredOutputs::one(TensorSpec::new(
            F32_DTYPE.identity(),
            layout,
            CPU_DEVICE,
        )))
    }

    fn key(_attributes: &Self::Attributes) -> Option<OperationKey> {
        Some(OperationKey::new([]))
    }
}

pub(super) fn divisor_cotangent(
    seed: &Tensor,
    left: &Tensor,
    right: &Tensor,
) -> Result<Tensor, TensorError> {
    seed.apply_inputs(FmodCotangent, &[left, right])
}

// SAFETY: F32 CPU only; supports admits three equal shapes and a fresh packed
// output. Empty layouts neither read nor write.
unsafe impl Kernel for FmodCotangentCpuScalarKernel {
    type Attributes = ();

    fn supports(&self, _attributes: &(), signature: KernelSignature<'_>) -> bool {
        let KernelSignature {
            inputs, outputs, ..
        } = signature;
        inputs.len() == 3
            && outputs.len() == 1
            && inputs
                .iter()
                .chain(outputs.iter())
                .all(|spec| spec.dtype == F32_DTYPE.identity() && spec.device == CPU_DEVICE)
            && outputs[0].layout.is_contiguous()
            && outputs[0].layout.byte_offset() == 0
            && outputs[0].layout.element_stride() == F32_DTYPE.element_stride()
            && inputs.iter().all(|spec| spec.shape() == outputs[0].shape())
    }

    fn configurations(&self, _attributes: &(), query: ConfigurationQuery<'_>) -> ConfigurationSet {
        let signature = query.signature();
        let packed = signature.inputs.len() == 3
            && signature.outputs.len() == 1
            && signature.inputs.iter().all(|spec| {
                spec.layout.is_contiguous()
                    && spec.layout.shape() == signature.outputs[0].shape()
                    && spec.layout.element_stride() == F32_DTYPE.element_stride()
            });

        let numel = signature
            .outputs
            .first()
            .map(|spec| spec.layout.numel())
            .unwrap_or(0);

        let (logical_bytes, cache_bytes, issued_bytes) = signature_access(signature);

        elementwise_candidates(ElementwiseSpec {
            isa: IsaLane::Scalar,
            span: if packed {
                LiveSpan::Packed
            } else {
                LiveSpan::General
            },
            numel,
            worker_limit: cap_workers(query),
            flops_per_element: 1,
            logical_bytes,
            issued_bytes,
            cache_bytes,
            dtype_bytes: 4,
            proposal: query.proposal(),
        })
    }

    fn run(
        &self,
        _attributes: &(),
        mut call: KernelCall<'_>,
    ) -> Result<KernelOutcome, TensorError> {
        run_cotangent(&mut call)
    }
}

fn run_cotangent(call: &mut KernelCall<'_>) -> Result<KernelOutcome, TensorError> {
    #[cfg(test)]
    crate::runtime::note_numeric_affinity();

    let seed = call.inputs()[0];
    let left = call.inputs()[1];
    let right = call.inputs()[2];

    let packed = [seed, left, right].into_iter().all(|input| {
        input.spec().layout.is_contiguous()
            && input.spec().layout.shape() == call.outputs()[0].spec().layout.shape()
            && input.spec().layout.element_stride() == F32_DTYPE.element_stride()
    });

    let workers = call
        .configuration()
        .unwrap_or(KernelConfiguration::OPAQUE)
        .workers()
        .max(1) as usize;
    let numel = call.outputs()[0].spec().layout.numel();

    if packed && workers > 1 && numel > 0 {
        let span = CotangentSpan::from_inputs([seed, left, right], call.outputs()[0].as_mut_ptr());

        call.run_ranked(workers, |rank| {
            if rank >= workers {
                return;
            }

            write_packed(span, partition_contiguous(numel, rank, workers));
        })?;

        return Ok(KernelOutcome::Ready);
    }

    write_cotangent([seed, left, right], &mut call.outputs()[0]);
    Ok(KernelOutcome::Ready)
}

pub(super) fn install(builder: &mut RuntimeBuilder) -> Result<(), TensorError> {
    builder.register_operation::<FmodCotangent>(OperationSpec {
        identity: COTANGENT,
        domain: OperationDomain {
            dtypes: DtypeDomain::OneOf(F32_DTYPES),
            devices: DeviceDomain::OneOf(CPU_DEVICES),
            ranks: RankConstraint::Any,
        },
        effects: EffectSet::PURE,
        failure: FailureBehavior::ContentTotal,
        input_arity: Arity::Exact(3),
        aliases: &[OutputAlias::Fresh],
    })?;

    builder.register_kernel(
        KernelSpec {
            operation: COTANGENT,
            identity: KernelIdentity {
                name: "fmod_cotangent_cpu_scalar",
                version: "1.0.0",
            },
            priority: DEFAULT_KERNEL_PRIORITY,
            provider: ProviderIdentity::of::<BuiltinCpuProvider>("1.0.0"),
        },
        FmodCotangentCpuScalarKernel,
    )
}

#[derive(Clone, Copy)]
struct CotangentSpan {
    seed: *const f32,
    left: *const f32,
    right: *const f32,
    out: *mut f32,
}

// SAFETY: each rank writes a disjoint output partition. Inputs are immutable.
unsafe impl Send for CotangentSpan {}
// SAFETY: each rank writes a disjoint output partition. Inputs are immutable.
unsafe impl Sync for CotangentSpan {}

impl CotangentSpan {
    fn from_inputs(inputs: [KernelInput<'_>; 3], out: *mut u8) -> Self {
        let pointer = |input: KernelInput<'_>| {
            input
                .as_ptr()
                .wrapping_add(input.spec().layout.byte_offset())
                .cast::<f32>()
        };

        Self {
            seed: pointer(inputs[0]),
            left: pointer(inputs[1]),
            right: pointer(inputs[2]),
            out: out.cast(),
        }
    }
}

fn write_packed(span: CotangentSpan, range: (usize, usize)) {
    for index in range.0..range.1 {
        // SAFETY: the partition is a disjoint packed F32 span of initialized inputs
        // and exclusive output bytes, with no view-offset alignment requirement.
        unsafe {
            let divisor = span.right.add(index).read_unaligned();
            let dividend = span.left.add(index).read_unaligned();
            let seed = span.seed.add(index).read_unaligned();

            span.out
                .add(index)
                .write_unaligned((-seed) * trunc_quotient(dividend, divisor));
        }
    }
}

fn write_cotangent(inputs: [KernelInput<'_>; 3], output: &mut crate::kernel::KernelOutput<'_>) {
    let destination = output.spec().layout;

    if destination.numel() == 0 {
        return;
    }

    if inputs.iter().all(|input| {
        input.spec().layout.is_contiguous()
            && input.spec().layout.shape() == destination.shape()
            && input.spec().layout.element_stride() == F32_DTYPE.element_stride()
    }) {
        let span = CotangentSpan::from_inputs(inputs, output.as_mut_ptr());
        write_packed(span, (0, destination.numel()));

        return;
    }

    let rank = destination.rank();
    let mut inline_coords = [0usize; INLINE_RANK];
    let mut heap_coords;
    let coords = if rank <= INLINE_RANK {
        &mut inline_coords[..rank]
    } else {
        heap_coords = vec![0; rank];
        &mut heap_coords[..]
    };

    let mut walk = StridedCotangent {
        bases: [inputs[0].as_ptr(), inputs[1].as_ptr(), inputs[2].as_ptr()],
        offsets: [
            inputs[0].spec().layout.byte_offset(),
            inputs[1].spec().layout.byte_offset(),
            inputs[2].spec().layout.byte_offset(),
        ],
        strides: [
            inputs[0].spec().layout.byte_strides(),
            inputs[1].spec().layout.byte_strides(),
            inputs[2].spec().layout.byte_strides(),
        ],
        out: output.as_mut_ptr(),
        out_offset: destination.byte_offset(),
        out_strides: destination.byte_strides(),
        coords,
        shape: destination.shape(),
        numel: destination.numel(),
    };

    // SAFETY: shapes match the fresh output. Stride 0 repeats an initialized element.
    unsafe { strided_cotangent(&mut walk) }
}

struct StridedCotangent<'a> {
    bases: [*const u8; 3],
    offsets: [usize; 3],
    strides: [&'a [isize]; 3],
    out: *mut u8,
    out_offset: usize,
    out_strides: &'a [isize],
    coords: &'a mut [usize],
    shape: &'a [usize],
    numel: usize,
}

/// # Safety
/// Stride rows and `coords` have the output rank. Inputs are initialized F32.
/// `out` is exclusive packed storage.
unsafe fn strided_cotangent(walk: &mut StridedCotangent<'_>) {
    for index in 0..walk.numel {
        // SAFETY: the odometer stays on layout-proven scalar starts; view offsets may be
        // unaligned.
        unsafe {
            let divisor = walk.bases[2]
                .add(walk.offsets[2])
                .cast::<f32>()
                .read_unaligned();
            let dividend = walk.bases[1]
                .add(walk.offsets[1])
                .cast::<f32>()
                .read_unaligned();
            let seed = walk.bases[0]
                .add(walk.offsets[0])
                .cast::<f32>()
                .read_unaligned();

            walk.out
                .add(walk.out_offset)
                .cast::<f32>()
                .write_unaligned((-seed) * trunc_quotient(dividend, divisor));
        }

        if index + 1 == walk.numel {
            break;
        }
        advance(walk);
    }
}

fn advance(walk: &mut StridedCotangent<'_>) {
    for dim in (0..walk.shape.len()).rev() {
        if walk.coords[dim] + 1 < walk.shape[dim] {
            walk.coords[dim] += 1;

            for lane in 0..3 {
                walk.offsets[lane] =
                    walk.offsets[lane].wrapping_add_signed(walk.strides[lane][dim]);
            }

            walk.out_offset = walk.out_offset.wrapping_add_signed(walk.out_strides[dim]);

            return;
        }

        for lane in 0..3 {
            walk.offsets[lane] = walk.offsets[lane]
                .wrapping_sub((walk.strides[lane][dim] as usize).wrapping_mul(walk.coords[dim]));
        }

        walk.out_offset = walk
            .out_offset
            .wrapping_sub((walk.out_strides[dim] as usize).wrapping_mul(walk.coords[dim]));
        walk.coords[dim] = 0;
    }
}

/// Toward-zero quotient via [`Lanes::trunc`], not libm `truncf`.
#[inline(always)]
fn trunc_quotient(dividend: f32, divisor: f32) -> f32 {
    let bits = (dividend / divisor).to_bits();
    f32::from_bits(F32x1::from_bits(bits).trunc().to_bits())
}

#[cfg(all(test, feature = "parallel"))]
mod tests;
