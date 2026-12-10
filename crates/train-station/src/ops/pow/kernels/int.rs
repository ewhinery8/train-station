//! Integer `pow` on the ten integer dtypes (ATen `powi`): exponentiation by squaring in the
//! element type, wrapping modulo 2^bits, one portable kernel each for the tensor and the scalar
//! overload.
//!
//! Tensor exponents follow `pow_tensor_tensor_kernel`: a negative exponent on a signed type
//! truncates (`1` gives `1`, `-1` gives `+-1` by the exponent's parity, anything else `0`) and
//! never fails. The scalar overload follows `pow.Tensor_Scalar`: a negative integral exponent is
//! refused ("Integers to negative integer powers are not allowed"), which the check in
//! [`check_exponent`] reproduces at inference. Bool tensor pairs are refused; Bool scalar
//! exponents fill one or copy the Bool base. `u16`, `u32`, `u64`, `i128` and `u128` run the
//! same algorithm as workspace supersets. Exponentiation by squaring is latency bound for
//! large exponents, so no vector lane is registered.
//!
//! The bodies carry [`IntOp::Pow`]. The lane table reports that tag as having no vector form:
//! exponentiation by squaring was not measured against a vector lane.

use crate::dtype::{BOOL_DTYPE, DtypeIdentity};
use crate::error::{ErrorKind, TensorError};
use crate::kernel::{
    ConfigurationQuery, ConfigurationSet, IsaLane, Kernel, KernelCall, KernelDomain, KernelOutcome,
    KernelSignature,
};
use crate::ops::pow::{POW, POW_SCALAR};
use crate::ops::shared::int::dispatch::{IntLane, admitted_lane, configurations, run_call_with};
use crate::ops::shared::int::engine::{IntArgs, IntBody, IntElement, IntOp, OutputKind};
use crate::ops::shared::int::ops::{integer_portable_only, register_integer_portable};
use crate::runtime::RuntimeBuilder;
use crate::tensor::ScalarRhs;

/// `base ^ exponent` by squaring, wrapping on overflow.
///
/// A negative exponent can only reach the first branch for a signed type. `exponent / 2` of a
/// non-negative exponent is the arithmetic shift, and the parity of a negative exponent is its
/// low bit in two's complement, so no signed overflow can occur anywhere.
#[inline(always)]
fn integer_power<T: IntElement>(base: T, exponent: T) -> T {
    if exponent < T::ZERO {
        let minus_one = !T::ZERO;
        return if base == T::ONE {
            T::ONE
        } else if base == minus_one {
            if exponent & T::ONE != T::ZERO {
                minus_one
            } else {
                T::ONE
            }
        } else {
            T::ZERO
        };
    }

    let (mut base, mut exponent, mut result) = (base, exponent, T::ONE);
    while exponent != T::ZERO {
        if exponent & T::ONE != T::ZERO {
            result = result.wrapping_mul(base);
        }

        exponent = exponent.shift_right_by(T::ONE);
        base = base.wrapping_mul(base);
    }

    result
}

/// Tensor-tensor integer power.
#[derive(Clone, Copy, Debug, Default, Eq, Hash, PartialEq)]
pub(in crate::ops::pow) struct PowIntBody;

impl IntBody for PowIntBody {
    const OP: IntOp = IntOp::Pow;
    const OUTPUT: OutputKind = OutputKind::Input;
    type Output<T: IntElement> = T;

    #[inline(always)]
    fn apply<T: IntElement>(self, base: T, exponent: T) -> T {
        integer_power(base, exponent)
    }
}

integer_portable_only!(PowIntBody, POW, "pow", PowIntCpuPortableKernel);

/// Tensor-scalar integer power: the exponent is a per-call argument held exactly in 128 bits.
#[derive(Clone, Copy, Debug, Default, Eq, Hash, PartialEq)]
pub(in crate::ops::pow) struct PowScalarIntBody {
    exponent: i128,
}

impl IntBody for PowScalarIntBody {
    const OP: IntOp = IntOp::Pow;
    const OUTPUT: OutputKind = OutputKind::Input;
    type Output<T: IntElement> = T;
    const UNARY: bool = true;

    #[inline(always)]
    fn for_call(_bool_input: bool, args: IntArgs) -> Self {
        Self { exponent: args.low }
    }

    #[inline(always)]
    fn apply<T: IntElement>(self, base: T, _unused: T) -> T {
        // `check_exponent` admitted an exponent inside the dtype's range, so this is exact.
        integer_power(base, T::saturating_from(self.exponent))
    }
}

/// The largest exponent an integer dtype accepts, the intersection of its range with the signed
/// 64-bit range of an integer `Scalar`; `None` for a dtype that is not an integer or is Bool.
fn exponent_limit(identity: DtypeIdentity) -> Option<i128> {
    if identity == BOOL_DTYPE.identity() {
        return None;
    }

    Some(match IntLane::of(identity)? {
        IntLane::U8 => i128::from(u8::MAX),
        IntLane::I8 => i128::from(i8::MAX),
        IntLane::U16 => i128::from(u16::MAX),
        IntLane::I16 => i128::from(i16::MAX),
        IntLane::U32 => i128::from(u32::MAX),
        IntLane::I32 => i128::from(i32::MAX),
        IntLane::I64 | IntLane::U64 | IntLane::I128 | IntLane::U128 => i128::from(i64::MAX),
    })
}

/// Admits the exponent of `pow_scalar` on an integer tensor.
///
/// The exponent stays in its source integer class through range checking and execution.
///
/// # Errors
///
/// [`ErrorKind::Dtype`] for a non-Bool exponent on Bool, a non-integral or negative exponent
/// (LibTorch: "Integers to negative integer powers are not allowed.") or one outside the dtype's
/// range (LibTorch's checked `Scalar` conversion).
pub(in crate::ops::pow) fn check_exponent(
    identity: DtypeIdentity,
    exponent: ScalarRhs,
) -> Result<(), TensorError> {
    if identity == BOOL_DTYPE.identity() {
        return if matches!(exponent, ScalarRhs::Bool(_)) {
            Ok(())
        } else {
            Err(TensorError::new(
                ErrorKind::Dtype,
                "pow_scalar on Bool requires a Bool exponent",
            ))
        };
    }

    let Some(limit) = exponent_limit(identity) else {
        return Err(TensorError::new(
            ErrorKind::Dtype,
            "pow_scalar requires an integral dtype",
        ));
    };

    let exact = match exponent {
        ScalarRhs::Int(value) => i128::from(value),
        ScalarRhs::Bool(value) => i128::from(value),
        _ => {
            return Err(TensorError::new(
                ErrorKind::Dtype,
                "pow_scalar on an integer tensor needs an integral exponent",
            ));
        }
    };

    if exact < 0 {
        return Err(TensorError::new(
            ErrorKind::Dtype,
            "Integers to negative integer powers are not allowed.",
        ));
    }
    if exact > limit {
        return Err(TensorError::new(
            ErrorKind::Dtype,
            "pow_scalar exponent is outside the representable range of the integer dtype",
        ));
    }

    Ok(())
}

/// The portable integer kernel of `pow_scalar`: plain Rust at the crate's baseline target.
#[derive(Clone, Copy, Debug, Default, Eq, Hash, PartialEq)]
pub struct PowScalarIntCpuPortableKernel;

// SAFETY: `supports` admits the dtype, layouts and packed fresh output; the body is total and
// writes every slot; every worker writes a disjoint range.
unsafe impl Kernel for PowScalarIntCpuPortableKernel {
    type Attributes = ScalarRhs;
    const DOMAIN: KernelDomain = KernelDomain::Integral;

    fn supports(&self, exponent: &ScalarRhs, signature: KernelSignature<'_>) -> bool {
        admitted_lane::<PowScalarIntBody>(signature).is_some()
            && check_exponent(signature.inputs[0].dtype, *exponent).is_ok()
    }

    fn configurations(
        &self,
        _exponent: &ScalarRhs,
        query: ConfigurationQuery<'_>,
    ) -> ConfigurationSet {
        configurations::<PowScalarIntBody>(query, IsaLane::Scalar)
    }

    fn run(
        &self,
        exponent: &ScalarRhs,
        mut call: KernelCall<'_>,
    ) -> Result<KernelOutcome, TensorError> {
        let exact = match *exponent {
            ScalarRhs::Int(value) => i128::from(value),
            ScalarRhs::Bool(value) => i128::from(value),
            _ => unreachable!("integer scalar exponent admitted by inference"),
        };

        run_call_with::<PowScalarIntBody>(
            false,
            &mut call,
            IntArgs {
                low: exact,
                high: exact,
            },
        )
    }
}

pub(in crate::ops::pow) fn install_scalar_kernel(
    builder: &mut RuntimeBuilder,
) -> Result<(), TensorError> {
    register_integer_portable(
        builder,
        POW_SCALAR,
        ("pow_scalar_int_cpu_portable", PowScalarIntCpuPortableKernel),
    )
}
