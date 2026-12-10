//! Scalar right-hand side of add, sub, mul, div, remainder and fmod.
//!
//! Same-dtype calls check out one output snapshot and no rank-0 operand. A tensor-rhs `+=` of a
//! prebuilt operand checks out the same one output. Building that operand with `Tensor::scalar`
//! checked out an extra rank-0 block; this path does not. Both paths still box one `OperationKey`
//! (16 key bytes here, 17 for mul/div's scalar class, empty for tensor `add`). A promoting call
//! casts the whole operand first. An in-place call whose result dtype would change returns before `pilot` and checks
//! nothing out.

use crate::dtype::{
    C64_DTYPE, C128_DTYPE, Dtype, DtypeIdentity, F32_DTYPE, HALF_FLOAT_INTEGER_DTYPES,
};
use crate::error::{ErrorKind, TensorError};
use crate::gradtrack::{Differentiation, SaveRequirements, SaveSet};
use crate::layout::Layout;
use crate::operation::{
    FailureBehavior, InferredOutputs, Operation, OperationIdentity, OperationKey, TensorSpec,
};
use crate::ops::shared::attr_unary::{UnaryAttrNames, register_unary_attr_in};
use crate::ops::shared::drivers::run::PrioritySlot;
use crate::ops::shared::predicate::NUMERIC_DTYPES;
use crate::ops::shared::unary::owner::{
    UnaryMessages, infer_unary_float_integer, register_unary_operation,
};
use crate::runtime::{CPU_DEVICE, RuntimeBuilder};
use crate::tensor::Tensor;
use crate::tensor::scalar_rhs::{BoundScalar, ScalarRhs, bind_scalar, static_dtype};

use super::kernels::scalar_kernel::ScalarKernel;

pub(super) const REMAINDER: u8 = 4;
pub(super) const FMOD: u8 = 5;
const MUL: u8 = 2;
const DIV: u8 = 3;

/// Scalar already converted to the computation dtype. Real dtypes leave `imag` zero.
#[derive(Clone, Copy, Debug, Eq, PartialEq, Hash)]
pub(crate) struct ScalarBits {
    pub(crate) real: u64,
    pub(crate) imag: u64,
    pub(crate) complex_scalar: bool,
    pub(crate) scalar_class: u8,
}

/// One unary scalar-rhs operation. `OP` is add, sub, mul, div, remainder, fmod.
#[derive(Clone, Copy, Debug, Eq, PartialEq, Hash)]
pub(crate) struct Rhs<const OP: u8> {
    bits: ScalarBits,
}

const ADD_SCALAR: OperationIdentity = OperationIdentity {
    name: "add_scalar",
    version: "1.0.0",
};
const SUB_SCALAR: OperationIdentity = OperationIdentity {
    name: "sub_scalar",
    version: "1.0.0",
};
const MUL_SCALAR: OperationIdentity = OperationIdentity {
    name: "mul_scalar",
    version: "1.0.0",
};
const DIV_SCALAR: OperationIdentity = OperationIdentity {
    name: "div_scalar",
    version: "1.0.0",
};
const REMAINDER_SCALAR: OperationIdentity = OperationIdentity {
    name: "remainder_scalar",
    version: "1.0.0",
};
const FMOD_SCALAR: OperationIdentity = OperationIdentity {
    name: "fmod_scalar",
    version: "1.0.0",
};

impl<const OP: u8> Operation for Rhs<OP> {
    const FAILURE: FailureBehavior = if OP >= REMAINDER {
        FailureBehavior::ContentFallible
    } else {
        FailureBehavior::ContentTotal
    };
    type Attributes = ScalarBits;
    type Output = Tensor;

    #[inline]
    fn attributes(&self) -> &Self::Attributes {
        &self.bits
    }

    fn infer(
        _attributes: &Self::Attributes,
        inputs: &[TensorSpec<&Layout>],
    ) -> Result<InferredOutputs, TensorError> {
        infer_unary_float_integer(messages::<OP>(), (domain::<OP>(), 0), inputs)
    }

    fn key(attributes: &Self::Attributes) -> Option<OperationKey> {
        let mut bytes = [0u8; 17];
        bytes[..8].copy_from_slice(&attributes.real.to_le_bytes());
        bytes[8..16].copy_from_slice(&attributes.imag.to_le_bytes());
        bytes[16] = attributes.scalar_class;

        let length = if OP == MUL || OP == DIV { 17 } else { 16 };
        Some(OperationKey::new(&bytes[..length]))
    }
}

impl<const OP: u8> Differentiation for Rhs<OP> {
    const SAVE: SaveRequirements = SaveRequirements::new(SaveSet::none(1), SaveSet::none(1));
    const EDGES: SaveSet = SaveSet::all(1);

    fn vjp(
        attributes: &Self::Attributes,
        _saved: &[crate::gradtrack::SavedValue],
        cotangents: &[Tensor],
    ) -> Result<Vec<Tensor>, TensorError> {
        scalar_vjp::<OP>(attributes, cotangents)
    }
}

/// Out-of-place scalar op. Promotes by casting, then splats in the result dtype.
pub(crate) fn forward<const OP: u8>(
    tensor: &Tensor,
    rhs: ScalarRhs,
) -> Result<Tensor, TensorError> {
    let bound = bind::<OP>(tensor.dtype(), rhs)?;
    let promoted = promoted(tensor, &bound)?;
    let input = promoted.as_ref().unwrap_or(tensor);

    if !accepts::<OP>(input.dtype()) {
        return Err(TensorError::new(ErrorKind::Dtype, dtype_message::<OP>()));
    }

    input.apply(Rhs::<OP> {
        bits: bits_of(&bound),
    })
}

/// Snapshot in-place scalar op. A dtype change is refused before `pilot`.
pub(crate) fn inplace<const OP: u8>(
    tensor: &mut Tensor,
    rhs: ScalarRhs,
) -> Result<(), TensorError> {
    let bound = bind::<OP>(tensor.dtype(), rhs)?;

    let operation = match OP {
        0 => "add_scalar_",
        1 => "sub_scalar_",
        2 => "mul_scalar_",
        3 => "div_scalar_",
        4 => "remainder_scalar_",
        _ => "fmod_scalar_",
    };

    if bound.dtype != tensor.dtype().identity() {
        return Err(TensorError::new(
            ErrorKind::Dtype,
            format!(
                "{operation}(): target shape {:?}, dtype {}; scalar {rhs:?}; computed dtype {}; in-place update cannot change dtype",
                tensor.shape(),
                tensor.dtype().name(),
                bound.dtype.name
            ),
        ));
    }
    if !accepts::<OP>(tensor.dtype()) {
        return Err(TensorError::new(ErrorKind::Dtype, dtype_message::<OP>()));
    }

    crate::gradtrack::pilot(tensor)?;
    let result = tensor.apply(Rhs::<OP> {
        bits: bits_of(&bound),
    })?;
    tensor.commit_snapshot(operation, result)
}

pub(crate) fn install<const OP: u8>(builder: &mut RuntimeBuilder) -> Result<(), TensorError> {
    let (identity, narrow, wide) = catalog::<OP>();
    register_unary_operation::<Rhs<OP>>(
        builder,
        identity,
        crate::operation::DtypeDomain::OneOf(domain::<OP>()),
    )?;
    register_band::<OP, 0>(
        builder,
        Band {
            identity,
            names: narrow,
            slot: PrioritySlot::F32,
        },
    )?;
    register_band::<OP, 1>(
        builder,
        Band {
            identity,
            names: wide,
            slot: PrioritySlot::F64,
        },
    )?;
    builder.register_differentiation::<Rhs<OP>>()
}

fn bind<const OP: u8>(dtype: &Dtype, rhs: ScalarRhs) -> Result<BoundScalar, TensorError> {
    if OP == 1 && (dtype.caps().boolean || matches!(rhs, ScalarRhs::Bool(_))) {
        return Err(TensorError::new(
            ErrorKind::Dtype,
            "sub_scalar does not accept Bool operands",
        ));
    }

    let bound = bind_scalar(dtype, rhs)?;
    if OP == DIV
        && (dtype.caps().integer || dtype.caps().boolean)
        && matches!(rhs, ScalarRhs::Int(_) | ScalarRhs::Bool(_))
    {
        return bind_scalar(&F32_DTYPE, rhs);
    }

    Ok(bound)
}

fn promoted(tensor: &Tensor, bound: &BoundScalar) -> Result<Option<Tensor>, TensorError> {
    if bound.dtype == tensor.dtype().identity() {
        return Ok(None);
    }
    Ok(Some(tensor.cast(static_dtype(bound.dtype)?)?))
}

fn bits_of(bound: &BoundScalar) -> ScalarBits {
    ScalarBits {
        real: bound.real,
        imag: bound.imag,
        complex_scalar: bound.complex_scalar,
        scalar_class: bound.scalar_class,
    }
}

fn accepts<const OP: u8>(dtype: &Dtype) -> bool {
    let identity = dtype.identity();
    if OP >= REMAINDER {
        return HALF_FLOAT_INTEGER_DTYPES.contains(&identity);
    }
    NUMERIC_DTYPES.contains(&identity)
}

fn domain<const OP: u8>() -> &'static [DtypeIdentity] {
    if OP >= REMAINDER {
        HALF_FLOAT_INTEGER_DTYPES
    } else {
        NUMERIC_DTYPES
    }
}

fn scalar_vjp<const OP: u8>(
    attributes: &ScalarBits,
    cotangents: &[Tensor],
) -> Result<Vec<Tensor>, TensorError> {
    let Some(cotangent) = cotangents.first() else {
        return Err(TensorError::new(
            ErrorKind::Gradient,
            gradient_message::<OP>(),
        ));
    };

    if cotangent.device().identity() != CPU_DEVICE {
        return Err(TensorError::new(
            ErrorKind::Device,
            "scalar gradient requires cpu",
        ));
    }
    let cotangent = cotangent.detach();
    // Wirtinger: mul and div multiply by the conjugate of the scalar. A real scalar is unchanged.
    if OP == MUL || OP == DIV {
        let bits = conjugate(attributes, cotangent.dtype());
        let gradient = if OP == MUL {
            cotangent.apply(Rhs::<MUL> { bits })?
        } else {
            cotangent.apply(Rhs::<DIV> { bits })?
        };
        return Ok(vec![gradient]);
    }

    Ok(vec![cotangent])
}

fn conjugate(bits: &ScalarBits, dtype: &Dtype) -> ScalarBits {
    if !bits.complex_scalar {
        return *bits;
    }
    if dtype.identity() == C64_DTYPE.identity() {
        let imag = f32::from_bits(bits.imag as u32);
        return ScalarBits {
            real: bits.real,
            imag: u64::from((-imag).to_bits()),
            complex_scalar: true,
            scalar_class: bits.scalar_class,
        };
    }
    if dtype.identity() == C128_DTYPE.identity() {
        let imag = f64::from_bits(bits.imag);
        return ScalarBits {
            real: bits.real,
            imag: (-imag).to_bits(),
            complex_scalar: true,
            scalar_class: bits.scalar_class,
        };
    }
    *bits
}

const fn messages<const OP: u8>() -> UnaryMessages {
    match OP {
        0 => UnaryMessages {
            shape: "add_scalar requires one input",
            dtype: "add_scalar requires a numeric dtype",
            device: "add_scalar requires cpu",
        },
        1 => UnaryMessages {
            shape: "sub_scalar requires one input",
            dtype: "sub_scalar requires a numeric dtype",
            device: "sub_scalar requires cpu",
        },
        2 => UnaryMessages {
            shape: "mul_scalar requires one input",
            dtype: "mul_scalar requires a numeric dtype",
            device: "mul_scalar requires cpu",
        },
        3 => UnaryMessages {
            shape: "div_scalar requires one input",
            dtype: "div_scalar requires a numeric dtype",
            device: "div_scalar requires cpu",
        },
        4 => UnaryMessages {
            shape: "remainder_scalar requires one input",
            dtype: "remainder_scalar requires a real floating or integer dtype",
            device: "remainder_scalar requires cpu",
        },
        _ => UnaryMessages {
            shape: "fmod_scalar requires one input",
            dtype: "fmod_scalar requires a real floating or integer dtype",
            device: "fmod_scalar requires cpu",
        },
    }
}

const fn dtype_message<const OP: u8>() -> &'static str {
    match OP {
        0 => "add_scalar requires a numeric dtype",
        1 => "sub_scalar requires a numeric dtype",
        2 => "mul_scalar requires a numeric dtype",
        3 => "div_scalar requires a numeric dtype",
        4 => "remainder_scalar requires a real floating or integer dtype",
        _ => "fmod_scalar requires a real floating or integer dtype",
    }
}

const fn gradient_message<const OP: u8>() -> &'static str {
    match OP {
        0 => "add_scalar cotangent is missing",
        1 => "sub_scalar cotangent is missing",
        2 => "mul_scalar cotangent is missing",
        3 => "div_scalar cotangent is missing",
        4 => "remainder_scalar cotangent is missing",
        _ => "fmod_scalar cotangent is missing",
    }
}

struct Band {
    identity: OperationIdentity,
    names: [&'static str; 4],
    slot: PrioritySlot,
}

fn register_band<const OP: u8, const BAND: u8>(
    builder: &mut RuntimeBuilder,
    band: Band,
) -> Result<(), TensorError> {
    register_unary_attr_in(
        builder,
        band.identity,
        UnaryAttrNames {
            scalar: band.names[0],
            sse: band.names[1],
            avx2: band.names[2],
            avx512: band.names[3],
            version: "1.0.0",
        },
        band.slot,
        (
            ScalarKernel::<OP, 0, BAND>,
            ScalarKernel::<OP, 1, BAND>,
            ScalarKernel::<OP, 2, BAND>,
            ScalarKernel::<OP, 3, BAND>,
        ),
    )
}

const fn catalog<const OP: u8>() -> (OperationIdentity, [&'static str; 4], [&'static str; 4]) {
    match OP {
        0 => (
            ADD_SCALAR,
            [
                "add_scalar_cpu_scalar",
                "add_scalar_cpu_sse",
                "add_scalar_cpu_avx2",
                "add_scalar_cpu_avx512",
            ],
            [
                "add_scalar_f64_cpu_scalar",
                "add_scalar_f64_cpu_sse",
                "add_scalar_f64_cpu_avx2",
                "add_scalar_f64_cpu_avx512",
            ],
        ),
        1 => (
            SUB_SCALAR,
            [
                "sub_scalar_cpu_scalar",
                "sub_scalar_cpu_sse",
                "sub_scalar_cpu_avx2",
                "sub_scalar_cpu_avx512",
            ],
            [
                "sub_scalar_f64_cpu_scalar",
                "sub_scalar_f64_cpu_sse",
                "sub_scalar_f64_cpu_avx2",
                "sub_scalar_f64_cpu_avx512",
            ],
        ),
        2 => (
            MUL_SCALAR,
            [
                "mul_scalar_cpu_scalar",
                "mul_scalar_cpu_sse",
                "mul_scalar_cpu_avx2",
                "mul_scalar_cpu_avx512",
            ],
            [
                "mul_scalar_f64_cpu_scalar",
                "mul_scalar_f64_cpu_sse",
                "mul_scalar_f64_cpu_avx2",
                "mul_scalar_f64_cpu_avx512",
            ],
        ),
        3 => (
            DIV_SCALAR,
            [
                "div_scalar_cpu_scalar",
                "div_scalar_cpu_sse",
                "div_scalar_cpu_avx2",
                "div_scalar_cpu_avx512",
            ],
            [
                "div_scalar_f64_cpu_scalar",
                "div_scalar_f64_cpu_sse",
                "div_scalar_f64_cpu_avx2",
                "div_scalar_f64_cpu_avx512",
            ],
        ),
        4 => (
            REMAINDER_SCALAR,
            [
                "remainder_scalar_cpu_scalar",
                "remainder_scalar_cpu_sse",
                "remainder_scalar_cpu_avx2",
                "remainder_scalar_cpu_avx512",
            ],
            [
                "remainder_scalar_f64_cpu_scalar",
                "remainder_scalar_f64_cpu_sse",
                "remainder_scalar_f64_cpu_avx2",
                "remainder_scalar_f64_cpu_avx512",
            ],
        ),
        _ => (
            FMOD_SCALAR,
            [
                "fmod_scalar_cpu_scalar",
                "fmod_scalar_cpu_sse",
                "fmod_scalar_cpu_avx2",
                "fmod_scalar_cpu_avx512",
            ],
            [
                "fmod_scalar_f64_cpu_scalar",
                "fmod_scalar_f64_cpu_sse",
                "fmod_scalar_f64_cpu_avx2",
                "fmod_scalar_f64_cpu_avx512",
            ],
        ),
    }
}

pub(crate) use crate::tensor::scalar_methods::scalar_methods;
