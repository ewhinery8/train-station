//! Original-buffer power with bounded cast tiles and promoted-precision adjoints.

use std::mem::MaybeUninit;

use crate::dtype::{Bf16, C64, C128, DtypeCaps, Element, F16, Half, NumericKind, promote};
use crate::error::TensorError;
use crate::kernel::{
    ConfigurationQuery, ConfigurationSet, Kernel, KernelCall, KernelIdentity, KernelOutcome,
    KernelSignature, KernelSpec, partition_contiguous,
};
use crate::layout::Layout;
use crate::operation::TensorSpec;
use crate::ops::shared::bodies::BinaryBody;
use crate::ops::shared::broadcast::broadcast_output_equals;
use crate::ops::shared::cpu::fill_input_strides;
use crate::ops::shared::index_lines::{Channels, Segments};
use crate::ops::shared::int::engine::IntBody;
use crate::ops::shared::lanes::{F32x1, F64x1, Lanes};
use crate::ops::shared::small::Small;
use crate::runtime::{BuiltinCpuProvider, CPU_DEVICE, ProviderIdentity, RuntimeBuilder};
use crate::tensor::Tensor;

const TILE: usize = 64;
type Conversion = unsafe fn(*const u8, *mut u8, usize) -> bool;

/// Builtin pairwise promotion, including ATen's rank-zero category precedence.
pub(super) fn result_kind(inputs: [&TensorSpec<&Layout>; 2]) -> Option<NumericKind> {
    let [left, right] = inputs;
    let first = NumericKind::from_identity(left.dtype)?;
    let second = NumericKind::from_identity(right.dtype)?;

    let result = if first == second {
        Some(first)
    } else if left.rank() == 0 && right.rank() != 0 {
        ranked(second, first)
    } else if right.rank() == 0 && left.rank() != 0 {
        ranked(first, second)
    } else {
        promote(first, second)
    }?;

    (result != NumericKind::Bool).then_some(result)
}

fn category(caps: DtypeCaps) -> u8 {
    if caps.complex {
        3
    } else if caps.real_float {
        2
    } else if caps.integer {
        1
    } else {
        0
    }
}

fn ranked(dimensioned: NumericKind, scalar: NumericKind) -> Option<NumericKind> {
    let dimensioned_category = category(dimensioned.dtype().caps());

    if category(scalar.dtype().caps()) <= dimensioned_category {
        return Some(dimensioned);
    }

    let scalar = if scalar == NumericKind::C128 && dimensioned_category == 2 {
        NumericKind::C64
    } else {
        scalar
    };
    promote(dimensioned, scalar)
}

/// Backward preserves the forward's common precision before reducing and projecting.
pub(super) fn operand(tensor: &Tensor, exemplar: &Tensor) -> Result<Tensor, TensorError> {
    tensor.cast_with(
        exemplar.dtype(),
        crate::CastOptions {
            mode: crate::CastMode::Truncate,
        },
    )
}

pub(super) fn tangents(
    seed: &Tensor,
    operands: (&Tensor, &Tensor),
    saved: &[crate::SavedValue],
) -> Result<Vec<Tensor>, TensorError> {
    let (base, exponent) = operands;

    if super::is_complex(seed.dtype().identity()) {
        return super::backward::complex_adjoint::tangents(seed, base, exponent);
    }
    if seed.dtype().identity() != crate::F32_DTYPE.identity() {
        return super::kernels::dtyped::tangents(seed, base, exponent);
    }

    let result = saved[2].tensor()?;
    let (base_grad, exponent_grad) =
        super::backward::tangent::pow_tangents(seed, [base, exponent, &result])?;

    Ok(vec![
        crate::gradtrack::sum_to(&base_grad, base.shape())?,
        crate::gradtrack::sum_to(&exponent_grad, exponent.shape())?,
    ])
}

#[derive(Clone, Copy, Debug, Default, Eq, Hash, PartialEq)]
struct PowMixedCpuPortableKernel;

// SAFETY: supports checks builtin representations and broadcast geometry. Each joined rank
// owns disjoint packed output elements; conversion tiles never read inactive tail slots.
unsafe impl Kernel for PowMixedCpuPortableKernel {
    type Attributes = ();

    fn supports(&self, _: &(), signature: KernelSignature<'_>) -> bool {
        let ([left, right], [output]) = (signature.inputs, signature.outputs) else {
            return false;
        };

        left.dtype != right.dtype
            && result_kind([left, right])
                .is_some_and(|kind| kind.dtype().identity() == output.dtype)
            && signature
                .inputs
                .iter()
                .chain(signature.outputs)
                .all(|spec| {
                    spec.device == CPU_DEVICE
                        && NumericKind::from_identity(spec.dtype).is_some_and(|kind| {
                            kind.dtype().element_stride() == spec.layout.element_stride()
                        })
                })
            && output.layout.is_contiguous()
            && output.layout.byte_offset() == 0
            && broadcast_output_equals(left.shape(), right.shape(), output.shape())
    }

    fn configurations(&self, _: &(), query: ConfigurationQuery<'_>) -> ConfigurationSet {
        crate::ops::shared::complex::configurations(query, 32)
    }

    fn run(&self, _: &(), mut call: KernelCall<'_>) -> Result<KernelOutcome, TensorError> {
        let kind =
            NumericKind::from_identity(call.outputs()[0].spec().dtype).expect("admitted output");

        macro_rules! dispatch {
            ($($kind:ident => $type:ty),* $(,)?) => { match kind {
                $(NumericKind::$kind => run::<$type>(&mut call)?,)*
                NumericKind::Bool => unreachable!("Bool pair was refused"),
            }};
        }

        dispatch!(I8 => i8, U8 => u8, I16 => i16, U16 => u16, I32 => i32, U32 => u32,
            I64 => i64, U64 => u64, I128 => i128, U128 => u128, F32 => f32, F64 => f64,
            F16 => F16, Bf16 => Bf16, C64 => C64, C128 => C128);

        Ok(KernelOutcome::Ready)
    }
}

trait Power: Element {
    fn power(self, exponent: Self) -> Self;
}

macro_rules! integer_power {
    ($($type:ty),*) => {$(impl Power for $type {
        #[inline(always)]
        fn power(self, exponent: Self) -> Self { super::kernels::int::PowIntBody.apply(self, exponent) }
    })*};
}
integer_power!(i8, u8, i16, u16, i32, u32, i64, u64, i128, u128);

impl Power for f32 {
    #[inline(always)]
    fn power(self, exponent: Self) -> Self {
        f32::from_bits(super::body::pow_lanes(F32x1::splat(self), F32x1::splat(exponent)).to_bits())
    }
}

impl Power for f64 {
    #[inline(always)]
    fn power(self, exponent: Self) -> Self {
        super::kernels::dtyped::PowBody
            .apply_f64(F64x1(self), F64x1(exponent))
            .0
    }
}

macro_rules! half_power {
    ($($type:ty),*) => {$(impl Power for $type {
        #[inline(always)]
        fn power(self, exponent: Self) -> Self { Self::narrow(self.widen().power(exponent.widen())) }
    })*};
}
half_power!(F16, Bf16);

macro_rules! complex_power {
    ($($type:ty),*) => {$(impl Power for $type {
        #[inline(always)]
        fn power(self, exponent: Self) -> Self { super::kernels::complex::power(self, exponent) }
    })*};
}
complex_power!(C64, C128);

#[derive(Clone, Copy, Debug)]
struct Source {
    pointer: *const u8,
    width: usize,
    convert: Option<Conversion>,
}

struct Job<'a> {
    sources: [Source; 2],
    output: *mut u8,
    channels: Channels<'a, 2>,
    numel: usize,
}

// SAFETY: sources remain immutable until the ranked launch joins; output ranges are disjoint.
unsafe impl Send for Job<'_> {}
// SAFETY: ranks only read sources and own disjoint packed destination slots.
unsafe impl Sync for Job<'_> {}

fn run<T: Power>(call: &mut KernelCall<'_>) -> Result<(), TensorError> {
    let layout = call.outputs()[0].spec().layout;
    if layout.is_empty() {
        return Ok(());
    }

    let target = NumericKind::from_identity(T::descriptor().identity()).expect("builtin output");
    let mut strides: [Small<isize, 8>; 2] =
        std::array::from_fn(|_| Small::filled(layout.rank(), 0));
    let output = call.outputs()[0].as_mut_ptr();
    let inputs = call.inputs();

    for (input, strides) in inputs.iter().zip(&mut strides) {
        fill_input_strides(input.spec().layout, layout.shape(), strides.as_mut_slice());
    }

    let job = Job {
        sources: std::array::from_fn(|index| {
            let input = inputs[index];
            let kind = NumericKind::from_identity(input.spec().dtype).expect("admitted input");
            Source {
                pointer: input.as_ptr(),
                width: kind.dtype().element_stride(),
                convert: (kind != target).then(|| crate::ops::cast::promotion_block(kind, target)),
            }
        }),
        output,
        channels: Channels {
            shape: layout.shape(),
            strides: std::array::from_fn(|index| strides[index].as_slice()),
            bases: std::array::from_fn(|index| inputs[index].spec().layout.byte_offset() as isize),
        },
        numel: layout.numel(),
    };

    let workers = call
        .configuration()
        .map_or(1, |configuration| configuration.workers().max(1) as usize);

    call.run_ranked(workers, |rank| {
        let job = &job;
        let (mut start, end) = partition_contiguous(job.numel, rank, workers);

        if start == end {
            return;
        }

        let mut cursor = Segments::at(job.channels, start);
        let steps = cursor.steps();
        while start < end {
            let segment = cursor.next((end - start).min(TILE));
            let mut left = [MaybeUninit::<T>::uninit(); TILE];
            let mut right = [MaybeUninit::<T>::uninit(); TILE];

            // SAFETY: segments addresses initialized source elements; the tiles cover the
            // active count and every output slot belongs exclusively to this rank.
            unsafe {
                load(
                    job.sources[0],
                    (segment.offsets[0], steps[0], segment.len),
                    &mut left,
                );
                load(
                    job.sources[1],
                    (segment.offsets[1], steps[1], segment.len),
                    &mut right,
                );

                for index in 0..segment.len {
                    job.output.cast::<T>().add(start + index).write_unaligned(
                        left[index].assume_init().power(right[index].assume_init()),
                    );
                }
            }

            start += segment.len;
        }
    })
}

/// # Safety
/// The mapping addresses `count <= TILE` initialized source elements; destination has that
/// many exclusive slots, and the conversion's destination representation is `T`.
unsafe fn load<T: Element>(
    source: Source,
    mapping: (isize, isize, usize),
    destination: &mut [MaybeUninit<T>; TILE],
) {
    let (offset, step, count) = mapping;
    let mut gathered = [MaybeUninit::<u128>::uninit(); TILE];

    let pointer = if step == source.width as isize {
        source.pointer.wrapping_offset(offset)
    } else {
        for index in 0..count {
            // SAFETY: the mapping selects initialized values; each gathered slot owns width bytes.
            unsafe {
                std::ptr::copy_nonoverlapping(
                    source.pointer.offset(offset + index as isize * step),
                    gathered.as_mut_ptr().cast::<u8>().add(index * source.width),
                    source.width,
                );
            }
        }
        gathered.as_ptr().cast()
    };

    // SAFETY: the source covers count elements; conversion initializes exactly count T slots.
    unsafe {
        if let Some(convert) = source.convert {
            convert(pointer, destination.as_mut_ptr().cast(), count);
        } else {
            std::ptr::copy_nonoverlapping(
                pointer,
                destination.as_mut_ptr().cast(),
                count * size_of::<T>(),
            );
        }
    }
}

pub(super) fn install(builder: &mut RuntimeBuilder) -> Result<(), TensorError> {
    builder.register_kernel(
        KernelSpec {
            operation: super::POW,
            identity: KernelIdentity {
                name: "pow_mixed_cpu_portable",
                version: "1.0.0",
            },
            priority: -3,
            provider: ProviderIdentity::of::<BuiltinCpuProvider>("1.0.0"),
        },
        PowMixedCpuPortableKernel,
    )
}
