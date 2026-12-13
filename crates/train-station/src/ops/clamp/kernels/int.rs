//! Integer `clamp`, `clamp_min` and `clamp_max` on all ten integer dtypes (ATen
//! `clamp_scalar` semantics): `min(max(x, low), high)` in the element type, portable and
//! force-only SIMD kernels. A bound outside the dtype's range is refused (LibTorch 2.14's checked Scalar conversion,
//! which also refuses it on the side where it could not bind); a negative bound on `u8` is refused
//! too, where 2.14 silently wraps it (fixed upstream after 2.14). An open side is dropped.

use crate::dtype::{
    BF16_DTYPE, DtypeIdentity, F16_DTYPE, F32_DTYPE, F64_DTYPE, I8_DTYPE, I16_DTYPE, I32_DTYPE,
    I64_DTYPE, I128_DTYPE, U8_DTYPE, U16_DTYPE, U32_DTYPE, U64_DTYPE, U128_DTYPE,
};
use crate::error::{ErrorKind, TensorError};
use crate::ops::clamp::{CLAMP, ClampBounds, ClampScalar, Sides};
use crate::ops::shared::int::dispatch::{
    IntLane, admitted_lane, admitted_vector_lane, configurations, run_call_with,
};
use crate::ops::shared::int::engine::{IntArgs, IntBody, IntElement, IntOp, OutputKind};
use crate::ops::shared::int::vector::candidate_configurations;
use crate::runtime::RuntimeBuilder;

/// The operation domain after method-boundary promotion (Bool becomes I64 or F32).
pub(in crate::ops::clamp) const DTYPES: &[DtypeIdentity] = &[
    F32_DTYPE.identity(),
    F64_DTYPE.identity(),
    F16_DTYPE.identity(),
    BF16_DTYPE.identity(),
    I64_DTYPE.identity(),
    I32_DTYPE.identity(),
    I16_DTYPE.identity(),
    I8_DTYPE.identity(),
    U8_DTYPE.identity(),
    U16_DTYPE.identity(),
    U32_DTYPE.identity(),
    U64_DTYPE.identity(),
    I128_DTYPE.identity(),
    U128_DTYPE.identity(),
];

/// The accepted integer range, intersected with I128 (Scalar bounds are signed 64-bit).
pub(in crate::ops::clamp) fn range(identity: DtypeIdentity) -> Option<(i128, i128)> {
    Some(match IntLane::of(identity)? {
        IntLane::U8 => (0, i128::from(u8::MAX)),
        IntLane::I8 => (i128::from(i8::MIN), i128::from(i8::MAX)),
        IntLane::U16 => (0, i128::from(u16::MAX)),
        IntLane::I16 => (i128::from(i16::MIN), i128::from(i16::MAX)),
        IntLane::U32 => (0, i128::from(u32::MAX)),
        IntLane::I32 => (i128::from(i32::MIN), i128::from(i32::MAX)),
        IntLane::U64 => (0, i128::from(u64::MAX)),
        IntLane::I64 => (i128::from(i64::MIN), i128::from(i64::MAX)),
        IntLane::U128 => (0, i128::MAX),
        IntLane::I128 => (i128::MIN, i128::MAX),
    })
}

/// The exact bounds the integer kernel applies for an integer dtype; an open side is the extreme
/// of `i128`. The body treats the upper sentinel as open, including for U128.
///
/// # Errors
///
/// [`ErrorKind::Dtype`] for an applied bound outside the dtype's range, or a floating Scalar (an
/// integer tensor is promoted to F32 before it, so only a direct operation call can reach this).
pub(in crate::ops::clamp) fn integer_args(
    identity: DtypeIdentity,
    bounds: ClampBounds,
) -> Result<IntArgs, TensorError> {
    let (floor, ceiling) = range(identity).unwrap_or((i128::MIN, i128::MAX));
    let checked = |bound: ClampScalar| {
        let ClampScalar::Int(value) = bound else {
            return Err(TensorError::new(
                ErrorKind::Dtype,
                "clamp on an integer tensor needs integer Scalar bounds",
            ));
        };
        let value = i128::from(value);
        if (floor..=ceiling).contains(&value) {
            Ok(value)
        } else {
            Err(TensorError::new(
                ErrorKind::Dtype,
                "clamp bound is outside the representable range of the integer dtype",
            ))
        }
    };
    let low = match bounds.sides {
        Sides::Both | Sides::Above => checked(bounds.min)?,
        Sides::Below => i128::MIN,
    };
    let high = match bounds.sides {
        Sides::Both | Sides::Below => checked(bounds.max)?,
        Sides::Above => i128::MAX,
    };
    Ok(IntArgs { low, high })
}

#[derive(Clone, Copy, Debug, Eq, Hash, PartialEq)]
pub(in crate::ops::clamp) struct ClampIntBody {
    low: i128,
    high: i128,
}

impl Default for ClampIntBody {
    fn default() -> Self {
        Self {
            low: IntArgs::NONE.low,
            high: IntArgs::NONE.high,
        }
    }
}

impl IntBody for ClampIntBody {
    const OP: IntOp = IntOp::Clamp;
    const OUTPUT: OutputKind = OutputKind::Input;
    type Output<T: IntElement> = T;
    const UNARY: bool = true;

    #[inline(always)]
    fn for_call(_bool_input: bool, args: IntArgs) -> Self {
        Self {
            low: args.low,
            high: args.high,
        }
    }

    #[inline(always)]
    fn apply<T: IntElement>(self, value: T, _unused: T) -> T {
        let raised = value.max(T::saturating_from(self.low));

        // No integer Scalar equals this sentinel. Saturating it to U128 would truncate an
        // open upper side at I128::MAX instead of preserving the complete U128 range.
        if self.high == i128::MAX {
            raised
        } else {
            raised.min(T::saturating_from(self.high))
        }
    }
}

#[derive(Clone, Copy, Debug, Default, Eq, Hash, PartialEq)]
struct ClampSseIntBody(ClampIntBody);

impl IntBody for ClampSseIntBody {
    const OP: IntOp = IntOp::Clamp;
    const OUTPUT: OutputKind = OutputKind::Input;
    type Output<T: IntElement> = T;
    const UNARY: bool = true;

    #[inline(always)]
    fn for_call(bool_input: bool, args: IntArgs) -> Self {
        Self(ClampIntBody::for_call(bool_input, args))
    }

    #[inline(always)]
    fn apply<T: IntElement>(self, value: T, unused: T) -> T {
        self.0.apply(value, unused)
    }

    #[inline(always)]
    unsafe fn packed_prefix<T: IntElement>(
        self,
        pointers: (*const T, *mut T),
        length: usize,
    ) -> usize {
        #[cfg(target_arch = "x86_64")]
        if size_of::<T>() == 8 {
            let bounds = (
                T::saturating_from(self.0.low),
                T::saturating_from(self.0.high),
            );
            // SAFETY: the admitted SSE2 body supplies a complete native64 packed row.
            return unsafe { super::int_lanes::packed64::<T>(pointers, bounds, length) };
        }
        let _ = (pointers, length);
        0
    }
}

/// The portable integer kernel: plain Rust at the crate's baseline target.
#[derive(Clone, Copy, Debug, Default, Eq, Hash, PartialEq)]
pub struct ClampIntCpuPortableKernel;

// SAFETY: `supports` admits the dtype, layouts and packed fresh output; the body is total and
// writes every slot; every worker writes a disjoint range.
unsafe impl crate::kernel::Kernel for ClampIntCpuPortableKernel {
    type Attributes = ClampBounds;
    const DOMAIN: crate::kernel::KernelDomain = crate::kernel::KernelDomain::Integral;

    fn supports(
        &self,
        _attributes: &ClampBounds,
        signature: crate::kernel::KernelSignature<'_>,
    ) -> bool {
        admitted_lane::<ClampIntBody>(signature).is_some()
            && range(signature.inputs[0].dtype).is_some()
    }

    fn configurations(
        &self,
        _attributes: &ClampBounds,
        query: crate::kernel::ConfigurationQuery<'_>,
    ) -> crate::kernel::ConfigurationSet {
        configurations::<ClampIntBody>(query, crate::kernel::IsaLane::Scalar)
    }

    fn run(
        &self,
        attributes: &ClampBounds,
        mut call: crate::kernel::KernelCall<'_>,
    ) -> Result<crate::kernel::KernelOutcome, TensorError> {
        let args = integer_args(call.inputs()[0].spec().dtype, *attributes)?;
        run_call_with::<ClampIntBody>(false, &mut call, args)
    }
}

macro_rules! candidate {
    ($kernel:ident, $isa:ident, $vector:literal, $body:ty) => {
        /// Integer clamp SIMD kernel, selected only by an explicit configuration.
        #[derive(Clone, Copy, Debug, Default, Eq, Hash, PartialEq)]
        pub struct $kernel;

        // SAFETY: admission proves integer encodings and fresh output; the engine writes
        // disjoint worker ranges, and registration gates the complete ISA.
        unsafe impl crate::kernel::Kernel for $kernel {
            type Attributes = ClampBounds;
            const DOMAIN: crate::kernel::KernelDomain = crate::kernel::KernelDomain::Integral;

            fn supports(
                &self,
                _: &ClampBounds,
                signature: crate::kernel::KernelSignature<'_>,
            ) -> bool {
                cfg!(target_arch = "x86_64")
                    && crate::ops::shared::simd::Isa::$isa.host_available()
                    && admitted_vector_lane::<$body>(signature)
                    && range(signature.inputs[0].dtype).is_some()
            }

            fn configurations(
                &self,
                _: &ClampBounds,
                query: crate::kernel::ConfigurationQuery<'_>,
            ) -> crate::kernel::ConfigurationSet {
                candidate_configurations::<$body>(query, crate::kernel::IsaLane::$isa)
            }

            fn run(
                &self,
                attributes: &ClampBounds,
                mut call: crate::kernel::KernelCall<'_>,
            ) -> Result<crate::kernel::KernelOutcome, TensorError> {
                let args = integer_args(call.inputs()[0].spec().dtype, *attributes)?;
                run_call_with::<$body>($vector, &mut call, args)
            }
        }
    };
}

candidate!(ClampIntCpuSseKernel, Sse, false, ClampSseIntBody);
candidate!(ClampIntCpuAvx2Kernel, Avx2, true, ClampIntBody);

pub(in crate::ops::clamp) fn install_int_kernels(
    builder: &mut RuntimeBuilder,
) -> Result<(), TensorError> {
    use crate::ops::shared::drivers::register::{PrioritySlot, register_cpu_kernel};
    use crate::ops::shared::simd::Isa;

    crate::ops::shared::int::ops::register_integer_portable(
        builder,
        CLAMP,
        ("clamp_int_cpu_portable", ClampIntCpuPortableKernel),
    )?;
    register_cpu_kernel(
        builder,
        CLAMP,
        ("clamp_int_cpu_sse", "1.0.0"),
        (Some(Isa::Sse), PrioritySlot::Integral),
        ClampIntCpuSseKernel,
    )?;
    register_cpu_kernel(
        builder,
        CLAMP,
        ("clamp_int_cpu_avx2", "1.0.0"),
        (Some(Isa::Avx2), PrioritySlot::Integral),
        ClampIntCpuAvx2Kernel,
    )
}
