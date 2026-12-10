//! Scalar-rhs kernels. Float add, sub, mul and div splat through the binary bodies.
//! Remainder, fmod and complex values walk elements: remainder and fmod have no vector
//! instruction, and the complex formulas match `complex_apply` (add is `left + (1+0i)*right`).

use crate::dtype::{
    BF16_DTYPE, Bf16, C64, C64_DTYPE, C128, C128_DTYPE, DtypeIdentity, F16, F16_DTYPE, F64_DTYPE,
    Half,
};
use crate::error::TensorError;
use crate::kernel::{
    ConfigurationQuery, ConfigurationSet, Kernel, KernelCall, KernelOutcome, KernelSignature,
};
use crate::ops::div::DivBody;
use crate::ops::div_floor::element::FloorElement;
use crate::ops::mul::MulBody;
use crate::ops::shared::INLINE_RANK;
use crate::ops::shared::bodies::BinaryBody;
use crate::ops::shared::cpu::{
    UnaryOffsets, UnaryStridedAxes, advance_unary_offsets, direct_serial, fill_input_strides,
    packed_unary,
};
use crate::ops::shared::drivers::run::{isa_lane, run_unary_body, run_unary_body_of};
use crate::ops::shared::int::dispatch::IntLane;
use crate::ops::shared::predicate::{supports_unary_f64, supports_unary_half};
use crate::ops::shared::simd::Isa;
use crate::ops::sub::SubBody;
use crate::runtime::CPU_DEVICE;

use super::cpu::AddBody;
use crate::ops::add::scalar_rhs::{FMOD, REMAINDER, ScalarBits};

mod complex;
mod integer;
mod splat;

use splat::{SplatF32, SplatF64};

#[derive(Clone, Copy, Debug, Default, Eq, Hash, PartialEq)]
pub(in crate::ops::add) struct ScalarKernel<const OP: u8, const LANE: u8, const BAND: u8>;

// SAFETY: `supports` admits only a CPU unary whose output is a contiguous exclusive lease.
// Float lanes delegate to `run_unary_body`. The element walker reads initialized input bytes
// and writes that lease, including unaligned view offsets.
unsafe impl<const OP: u8, const LANE: u8, const BAND: u8> Kernel for ScalarKernel<OP, LANE, BAND> {
    type Attributes = ScalarBits;

    fn supports(&self, _attributes: &ScalarBits, signature: KernelSignature<'_>) -> bool {
        admits::<OP, LANE, BAND>(signature)
    }

    fn configurations(
        &self,
        _attributes: &ScalarBits,
        query: ConfigurationQuery<'_>,
    ) -> ConfigurationSet {
        schedules::<OP, LANE>(query)
    }

    fn run(
        &self,
        attributes: &ScalarBits,
        call: KernelCall<'_>,
    ) -> Result<KernelOutcome, TensorError> {
        execute::<OP, LANE>(attributes, call)
    }
}

fn admits<const OP: u8, const LANE: u8, const BAND: u8>(signature: KernelSignature<'_>) -> bool {
    if signature
        .inputs
        .first()
        .is_some_and(|input| IntLane::of(input.dtype).is_some())
    {
        return BAND == 0 && LANE == 0 && integer::admits::<OP>(signature);
    }
    if !Isa::optional_available(lane_of(LANE)) {
        return false;
    }

    let float = if BAND == 0 {
        supports_unary_half(signature)
    } else {
        supports_unary_f64(signature)
    };

    if OP >= REMAINDER {
        return float;
    }

    float || complex_lane::<BAND>(signature)
}

fn schedules<const OP: u8, const LANE: u8>(query: ConfigurationQuery<'_>) -> ConfigurationSet {
    let complex = query.signature().inputs.first().is_some_and(|input| {
        let dtype = input.dtype;
        dtype == C64_DTYPE.identity() || dtype == C128_DTYPE.identity()
    });
    let integer = query
        .signature()
        .inputs
        .first()
        .is_some_and(|input| IntLane::of(input.dtype).is_some());

    if OP >= REMAINDER || complex || integer {
        return direct_serial(query, crate::kernel::IsaLane::Scalar);
    }

    crate::ops::shared::cpu::unary_configs(query, isa_lane(lane_of(LANE)))
}

const fn lane_of(lane: u8) -> Option<Isa> {
    match lane {
        1 => Some(Isa::Sse),
        2 => Some(Isa::Avx2),
        3 => Some(Isa::Avx512),
        _ => None,
    }
}

fn complex_lane<const BAND: u8>(signature: KernelSignature<'_>) -> bool {
    let ([output], [input]) = (signature.outputs, signature.inputs) else {
        return false;
    };
    let dtype = if BAND == 0 { &C64_DTYPE } else { &C128_DTYPE };
    input.dtype == dtype.identity()
        && output.dtype == dtype.identity()
        && input.device == CPU_DEVICE
        && output.device == CPU_DEVICE
        && output.layout.is_contiguous()
        && output.layout.byte_offset() == 0
        && output.layout.element_stride() == dtype.element_stride()
        && input.layout.element_stride() == dtype.element_stride()
        && input.shape() == output.shape()
}

fn execute<const OP: u8, const LANE: u8>(
    bits: &ScalarBits,
    mut call: KernelCall<'_>,
) -> Result<KernelOutcome, TensorError> {
    let dtype = call.inputs()[0].spec().dtype;
    if let Some(lane) = IntLane::of(dtype) {
        return integer::run::<OP>(bits, lane, &mut call);
    }
    if OP < REMAINDER && dtype == C64_DTYPE.identity() {
        return complex::run::<OP, C64>(&mut call, c64_scalar(bits));
    }
    if OP < REMAINDER && dtype == C128_DTYPE.identity() {
        return complex::run::<OP, C128>(&mut call, c128_scalar(bits));
    }
    if OP >= REMAINDER {
        return walk_mod::<OP>(bits, dtype, &mut call);
    }

    let isa = lane_of(LANE);
    if dtype == F64_DTYPE.identity() {
        return splat_f64::<OP>(f64::from_bits(bits.real), isa, &mut call);
    }

    splat_f32::<OP>(
        widened_f32(bits, dtype),
        FloatLaunch { dtype, isa },
        &mut call,
    )
}

fn c64_scalar(bits: &ScalarBits) -> C64 {
    C64::new(
        f32::from_bits(bits.real as u32),
        f32::from_bits(bits.imag as u32),
    )
}

fn c128_scalar(bits: &ScalarBits) -> C128 {
    C128::new(f64::from_bits(bits.real), f64::from_bits(bits.imag))
}

fn widened_f32(bits: &ScalarBits, dtype: DtypeIdentity) -> f32 {
    if dtype == F16_DTYPE.identity() {
        F16::from_bits(bits.real as u16).to_f32()
    } else if dtype == BF16_DTYPE.identity() {
        Bf16::from_bits(bits.real as u16).to_f32()
    } else {
        f32::from_bits(bits.real as u32)
    }
}

struct FloatLaunch {
    dtype: DtypeIdentity,
    isa: Option<Isa>,
}

fn splat_f32<const OP: u8>(
    value: f32,
    launch: FloatLaunch,
    call: &mut KernelCall<'_>,
) -> Result<KernelOutcome, TensorError> {
    match OP {
        0 => dispatch_f32(
            SplatF32 {
                body: AddBody,
                value,
            },
            launch,
            call,
        ),
        1 => dispatch_f32(
            SplatF32 {
                body: SubBody,
                value,
            },
            launch,
            call,
        ),
        2 => dispatch_f32(
            SplatF32 {
                body: MulBody,
                value,
            },
            launch,
            call,
        ),
        _ => dispatch_f32(
            SplatF32 {
                body: DivBody,
                value,
            },
            launch,
            call,
        ),
    }
}

fn dispatch_f32<B: BinaryBody>(
    splat: SplatF32<B>,
    launch: FloatLaunch,
    call: &mut KernelCall<'_>,
) -> Result<KernelOutcome, TensorError> {
    if launch.dtype == F16_DTYPE.identity() {
        run_unary_body_of::<_, F16>(splat, launch.isa, call)
    } else if launch.dtype == BF16_DTYPE.identity() {
        run_unary_body_of::<_, Bf16>(splat, launch.isa, call)
    } else {
        run_unary_body(splat, launch.isa, call)
    }
}

fn splat_f64<const OP: u8>(
    value: f64,
    isa: Option<Isa>,
    call: &mut KernelCall<'_>,
) -> Result<KernelOutcome, TensorError> {
    match OP {
        0 => run_unary_body_of::<_, f64>(
            SplatF64 {
                body: AddBody,
                value,
            },
            isa,
            call,
        ),
        1 => run_unary_body_of::<_, f64>(
            SplatF64 {
                body: SubBody,
                value,
            },
            isa,
            call,
        ),
        2 => run_unary_body_of::<_, f64>(
            SplatF64 {
                body: MulBody,
                value,
            },
            isa,
            call,
        ),
        _ => run_unary_body_of::<_, f64>(
            SplatF64 {
                body: DivBody,
                value,
            },
            isa,
            call,
        ),
    }
}

fn walk_mod<const OP: u8>(
    bits: &ScalarBits,
    dtype: DtypeIdentity,
    call: &mut KernelCall<'_>,
) -> Result<KernelOutcome, TensorError> {
    if dtype == F64_DTYPE.identity() {
        let scalar = f64::from_bits(bits.real);
        return if OP == FMOD {
            walk(call, scalar, |dividend, divisor| dividend % divisor)
        } else {
            walk(call, scalar, f64::floor_remainder)
        };
    }
    if dtype == F16_DTYPE.identity() {
        let scalar = F16::from_bits(bits.real as u16);
        return if OP == FMOD {
            walk(call, scalar, fmod_half::<F16>)
        } else {
            walk(call, scalar, remainder_half::<F16>)
        };
    }
    if dtype == BF16_DTYPE.identity() {
        let scalar = Bf16::from_bits(bits.real as u16);
        return if OP == FMOD {
            walk(call, scalar, fmod_half::<Bf16>)
        } else {
            walk(call, scalar, remainder_half::<Bf16>)
        };
    }

    let scalar = f32::from_bits(bits.real as u32);
    if OP == FMOD {
        walk(call, scalar, |dividend, divisor| dividend % divisor)
    } else {
        walk(call, scalar, f32::floor_remainder)
    }
}

fn remainder_half<H: Half>(dividend: H, divisor: H) -> H {
    H::narrow(f32::floor_remainder(dividend.widen(), divisor.widen()))
}

fn fmod_half<H: Half>(dividend: H, divisor: H) -> H {
    H::narrow(dividend.widen() % divisor.widen())
}

fn walk<T: Copy>(
    call: &mut KernelCall<'_>,
    scalar: T,
    op: impl Copy + Fn(T, T) -> T,
) -> Result<KernelOutcome, TensorError> {
    let input = call.inputs()[0];
    let in_layout = input.spec().layout;
    let out_layout = call.outputs()[0].spec().layout;
    let numel = out_layout.numel();

    if numel == 0 {
        return Ok(KernelOutcome::Ready);
    }

    let in_ptr = input.as_ptr();
    let out_ptr = call.outputs()[0].as_mut_ptr();
    let in_off = in_layout.byte_offset();
    let out_off = out_layout.byte_offset();

    if packed_unary(in_layout, out_layout) {
        let step = PackedStep {
            input: in_ptr,
            output: out_ptr,
            offsets: (in_off, out_off),
            stride: out_layout.element_stride(),
            numel,
            scalar,
        };
        // SAFETY: packed layouts cover `numel` initialized `T` elements and an exclusive output.
        unsafe { packed(step, &op) };
        return Ok(KernelOutcome::Ready);
    }

    let step = StridedStep {
        input: in_ptr,
        output: out_ptr,
        offsets: (in_off, out_off),
        scalar,
    };
    // SAFETY: strided offsets stay on layout-proven element spans. Rank above the inline cap
    // owns its stride scratch for this call only.
    unsafe { strided(step, (in_layout, out_layout), &op) };

    Ok(KernelOutcome::Ready)
}

struct PackedStep<T> {
    input: *const u8,
    output: *mut u8,
    offsets: (usize, usize),
    stride: usize,
    numel: usize,
    scalar: T,
}

struct StridedStep<T> {
    input: *const u8,
    output: *mut u8,
    offsets: (usize, usize),
    scalar: T,
}

/// # Safety
/// `step` addresses `numel` initialized and exclusive `T` slots, stepped by `stride`.
unsafe fn packed<T: Copy>(step: PackedStep<T>, op: &impl Fn(T, T) -> T) {
    let mut src = step.input.wrapping_add(step.offsets.0);
    let mut dst = step.output.wrapping_add(step.offsets.1);

    for _ in 0..step.numel {
        // SAFETY: each step is one in-bounds element. View offsets may be unaligned.
        unsafe {
            let value = op(src.cast::<T>().read_unaligned(), step.scalar);
            dst.cast::<T>().write_unaligned(value);
            src = src.add(step.stride);
            dst = dst.add(step.stride);
        }
    }
}

/// # Safety
/// Layouts describe reachable initialized inputs and exclusive outputs for every logical element.
unsafe fn strided<T: Copy>(
    step: StridedStep<T>,
    layouts: (&crate::layout::Layout, &crate::layout::Layout),
    op: &impl Fn(T, T) -> T,
) {
    let (in_layout, out_layout) = layouts;
    let rank = out_layout.rank();

    let mut inline_input = [0isize; INLINE_RANK];
    let mut inline_coords = [0usize; INLINE_RANK];
    let (mut heap_input, mut heap_coords);
    let (input_strides, coords) = if rank <= INLINE_RANK {
        (&mut inline_input[..rank], &mut inline_coords[..rank])
    } else {
        heap_input = vec![0; rank];
        heap_coords = vec![0; rank];
        (&mut heap_input[..], &mut heap_coords[..])
    };

    fill_input_strides(in_layout, out_layout.shape(), input_strides);
    let mut cursor = UnaryOffsets {
        input: step.offsets.0,
        out: step.offsets.1,
    };
    let mut walk = UnaryStridedAxes {
        shape: out_layout.shape(),
        input_strides,
        out_strides: out_layout.byte_strides(),
        coords,
    };
    let numel = out_layout.numel();

    for index in 0..numel {
        // SAFETY: the odometer stays on initialized element byte spans.
        unsafe {
            let value = op(
                step.input.add(cursor.input).cast::<T>().read_unaligned(),
                step.scalar,
            );
            step.output
                .add(cursor.out)
                .cast::<T>()
                .write_unaligned(value);
        }

        if index + 1 == numel {
            break;
        }
        advance_unary_offsets(&mut cursor, &mut walk);
    }
}
