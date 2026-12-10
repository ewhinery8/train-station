//! Shared unary registration: inference, install, and VJP entry.

use crate::dtype::DtypeIdentity;
use crate::error::{ErrorKind, TensorError};
use crate::gradtrack::{Differentiation, SavedValue};
use crate::layout::Layout;
use crate::operation::{
    Arity, DeviceDomain, DtypeDomain, EffectSet, InferredOutputs, OperationDomain,
    OperationIdentity, OperationSpec, OutputAlias, RankConstraint, TensorSpec,
};
use crate::ops::shared::adjoint::pointwise::binary_vjp_dtyped;
use crate::ops::shared::bodies::BinaryBody;
use crate::ops::shared::broadcast::real_float_dtype;
use crate::ops::shared::complex;
use crate::ops::shared::int::dispatch::IntLane;
use crate::ops::shared::int::engine::OutputKind;
use crate::ops::shared::int::infer::output_dtype;
use crate::ops::shared::predicate::CPU_DEVICES;
use crate::ops::shared::sum::adjoint::sum_to_neg;
use crate::runtime::{CPU_DEVICE, RuntimeBuilder};
use crate::tensor::Tensor;

/// Static inference text. Each string is the same literal the op used to spell.
#[derive(Clone, Copy, Debug, Eq, Hash, PartialEq)]
pub(crate) struct UnaryMessages {
    pub shape: &'static str,
    pub dtype: &'static str,
    pub device: &'static str,
}

/// Inference over `dtypes`, the real floats and some integers: a float or an integer or Bool
/// keeps its dtype. `dtypes` is the operation's whole domain, so every other dtype is a `Dtype`
/// error. A complex input in the domain keeps its dtype, except under `abs` (`complex_tag` is
/// [`complex::ABS`]), which gives the real counterpart.
#[inline]
pub(crate) fn infer_unary_float_integer(
    messages: UnaryMessages,
    domain: (&[DtypeIdentity], u8),
    inputs: &[TensorSpec<&Layout>],
) -> Result<InferredOutputs, TensorError> {
    infer_unary_integer_output((OutputKind::Input, messages), domain, inputs)
}

/// [`infer_unary_float_integer`] for a floating-point function that converts a Bool or an
/// integer to F32 in the load (`promote_integers: [in_load ..]`): the output of an integer input
/// is F32.
#[inline]
pub(crate) fn infer_unary_integer_to_f32(
    messages: UnaryMessages,
    domain: (&[DtypeIdentity], u8),
    inputs: &[TensorSpec<&Layout>],
) -> Result<InferredOutputs, TensorError> {
    infer_unary_integer_output((OutputKind::F32, messages), domain, inputs)
}

#[inline]
fn infer_unary_integer_output(
    (integer_output, messages): (OutputKind, UnaryMessages),
    (dtypes, complex_tag): (&[DtypeIdentity], u8),
    inputs: &[TensorSpec<&Layout>],
) -> Result<InferredOutputs, TensorError> {
    let [input] = inputs else {
        return Err(TensorError::new(ErrorKind::Shape, messages.shape));
    };

    let dtype = match real_float_dtype(input.dtype) {
        Some(dtype) if dtypes.contains(&input.dtype) => dtype,
        _ => match IntLane::of(input.dtype) {
            Some(lane) if dtypes.contains(&input.dtype) => {
                output_dtype(integer_output, input.dtype, lane)
            }
            _ => match complex::dtype(input.dtype) {
                Some(dtype) if dtypes.contains(&input.dtype) => {
                    if complex_tag == complex::ABS {
                        real_float_dtype(complex::real_counterpart(input.dtype)).unwrap_or(dtype)
                    } else {
                        dtype
                    }
                }
                _ => return Err(TensorError::new(ErrorKind::Dtype, messages.dtype)),
            },
        },
    };

    if input.device != CPU_DEVICE {
        return Err(TensorError::new(ErrorKind::Device, messages.device));
    }

    let layout = Layout::from_shape(input.shape(), dtype.element_stride())?;
    Ok(InferredOutputs::one(TensorSpec::new(
        dtype.identity(),
        layout,
        CPU_DEVICE,
    )))
}

/// Installs a differentiable unary operation and its kernels over `dtypes`.
#[inline]
pub(crate) fn install_registered_over<Op: Differentiation>(
    builder: &mut RuntimeBuilder,
    (identity, dtypes): (OperationIdentity, &'static [DtypeIdentity]),
    install_kernels: fn(&mut RuntimeBuilder) -> Result<(), TensorError>,
) -> Result<(), TensorError> {
    register_unary_operation::<Op>(builder, identity, DtypeDomain::OneOf(dtypes))?;
    install_kernels(builder)?;
    builder.register_differentiation::<Op>()
}

/// Registers the one-input, fresh-output, pure CPU operation `Op` over `dtypes` under
/// `identity`; the failure behaviour is `Op::FAILURE`.
#[inline]
pub(crate) fn register_unary_operation<Op: Differentiation>(
    builder: &mut RuntimeBuilder,
    identity: OperationIdentity,
    dtypes: DtypeDomain,
) -> Result<(), TensorError> {
    builder.register_operation::<Op>(OperationSpec {
        identity,
        domain: OperationDomain {
            dtypes,
            devices: DeviceDomain::OneOf(CPU_DEVICES),
            ranks: RankConstraint::Any,
        },
        effects: EffectSet::PURE,
        failure: Op::FAILURE,
        input_arity: Arity::Exact(1),
        aliases: &[OutputAlias::Fresh],
    })?;
    Ok(())
}

#[derive(Clone, Copy)]
pub(crate) struct VjpSides<'a> {
    missing: &'static str,
    saved: &'a [SavedValue],
    cotangents: &'a [Tensor],
}

#[inline]
pub(crate) const fn vjp_sides<'a>(
    missing: &'static str,
    saved: &'a [SavedValue],
    cotangents: &'a [Tensor],
) -> VjpSides<'a> {
    VjpSides {
        missing,
        saved,
        cotangents,
    }
}

/// The gradient `body(gy, output)` in the dtype of the cotangent; the body needs an F64 form.
#[inline]
pub(crate) fn vjp_saved_output_dtyped<B: BinaryBody>(
    body: B,
    sides: VjpSides<'_>,
) -> Result<Vec<Tensor>, TensorError> {
    let gy = missing_cotangent(sides.missing, sides.cotangents)?;
    let y = saved_output(sides.saved)?;

    if y.dtype().caps().complex {
        return Ok(vec![complex_vjp(B::COMPLEX, gy, &y)?]);
    }

    Ok(vec![binary_vjp_dtyped(body, gy, &y)?])
}

/// The complex gradient `body(gy, saved)` of a unary operation. A real cotangent (the output
/// of `abs`) is widened to complex first, as LibTorch's promoted product.
fn complex_vjp(tag: u8, gy: &Tensor, saved: &Tensor) -> Result<Tensor, TensorError> {
    if tag == 0 {
        return Err(TensorError::new(
            ErrorKind::Gradient,
            "the operation has no complex gradient",
        ));
    }

    let gy = if gy.dtype().caps().complex {
        gy.clone()
    } else {
        gy.cast(saved.dtype())?
    };

    crate::ops::shared::complex::map::apply(&gy, &[saved], tag)
}

/// The saved output: the last saved value that holds a tensor.
#[inline]
fn saved_output(saved: &[SavedValue]) -> Result<Tensor, TensorError> {
    saved
        .iter()
        .rev()
        .find_map(|value| value.tensor().ok())
        .ok_or_else(|| TensorError::new(ErrorKind::Gradient, "saved output buffer is missing"))
}

/// Registers the complex kernel of the unary body `tag` (`UnaryBody::COMPLEX`) on `operation`;
/// zero registers nothing.
pub(crate) fn install_complex(
    builder: &mut RuntimeBuilder,
    operation: OperationIdentity,
    tag: u8,
) -> Result<(), TensorError> {
    match tag {
        0 => Ok(()),
        8 => complex::install_unary::<8>(builder, operation, "neg_complex_cpu"),
        11 => complex::install_unary::<11>(builder, operation, "exp_complex_cpu"),
        12 => complex::install_unary::<12>(builder, operation, "exp2_complex_cpu"),
        13 => complex::install_unary::<13>(builder, operation, "expm1_complex_cpu"),
        14 => complex::install_unary::<14>(builder, operation, "log_complex_cpu"),
        15 => complex::install_unary::<15>(builder, operation, "log2_complex_cpu"),
        16 => complex::install_unary::<16>(builder, operation, "log10_complex_cpu"),
        17 => complex::install_unary::<17>(builder, operation, "log1p_complex_cpu"),
        complex::ABS => {
            complex::install_unary::<{ complex::ABS }>(builder, operation, "abs_complex_cpu")
        }
        32 => complex::install_unary::<32>(builder, operation, "sqrt_complex_cpu"),
        33 => complex::install_unary::<33>(builder, operation, "rsqrt_complex_cpu"),
        34 => complex::install_unary::<34>(builder, operation, "reciprocal_complex_cpu"),
        35 => complex::install_unary::<35>(builder, operation, "sin_complex_cpu"),
        36 => complex::install_unary::<36>(builder, operation, "cos_complex_cpu"),
        37 => complex::install_unary::<37>(builder, operation, "tan_complex_cpu"),
        47 => complex::install_unary::<47>(builder, operation, "asin_complex_cpu"),
        48 => complex::install_unary::<48>(builder, operation, "acos_complex_cpu"),
        49 => complex::install_unary::<49>(builder, operation, "atan_complex_cpu"),
        50 => complex::install_unary::<50>(builder, operation, "sinh_complex_cpu"),
        51 => complex::install_unary::<51>(builder, operation, "cosh_complex_cpu"),
        52 => complex::install_unary::<52>(builder, operation, "tanh_complex_cpu"),
        53 => complex::install_unary::<53>(builder, operation, "asinh_complex_cpu"),
        54 => complex::install_unary::<54>(builder, operation, "acosh_complex_cpu"),
        55 => complex::install_unary::<55>(builder, operation, "atanh_complex_cpu"),
        57 => complex::install_unary::<57>(builder, operation, "sigmoid_complex_cpu"),
        58 => complex::install_unary::<58>(builder, operation, "silu_complex_cpu"),
        _ => unreachable!("fixed complex body tag"),
    }
}

/// The gradient `body(gy, input)` in the dtype of the cotangent; the body needs an F64 form.
#[inline]
pub(crate) fn vjp_saved_input_dtyped<B: BinaryBody>(
    body: B,
    sides: VjpSides<'_>,
) -> Result<Vec<Tensor>, TensorError> {
    let gy = missing_cotangent(sides.missing, sides.cotangents)?;
    let x = sides.saved[0].tensor()?;

    if x.dtype().caps().complex {
        return Ok(vec![complex_vjp(B::COMPLEX, gy, &x)?]);
    }

    Ok(vec![binary_vjp_dtyped(body, gy, &x)?])
}

#[inline]
pub(crate) fn vjp_zeros(
    missing: &'static str,
    cotangents: &[Tensor],
) -> Result<Vec<Tensor>, TensorError> {
    let gy = missing_cotangent(missing, cotangents)?;
    Ok(vec![Tensor::zeros_for(gy.shape(), gy.dtype())?])
}

#[inline]
pub(crate) fn vjp_negate(
    missing: &'static str,
    cotangents: &[Tensor],
) -> Result<Vec<Tensor>, TensorError> {
    let gy = missing_cotangent(missing, cotangents)?;
    Ok(vec![sum_to_neg(gy, gy.shape())?])
}

#[inline]
fn missing_cotangent<'a>(
    missing: &'static str,
    cotangents: &'a [Tensor],
) -> Result<&'a Tensor, TensorError> {
    cotangents
        .first()
        .ok_or_else(|| TensorError::new(ErrorKind::Gradient, missing))
}
