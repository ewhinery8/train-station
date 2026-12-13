//! Seed arithmetic contracts on broadcast F32 operands, plus `remainder` on the four float dtypes.

use train_station::Tensor;
use train_station::operation::{FailureBehavior, Numerics};

use crate::contract::{CPU, F32, OperationContract, ValidationOperation, single_output};
use crate::{ValidationError, ValidationErrorKind};

const F32_F64_HALF: &[&str] = &["f32", "f64", "f16", "bf16"];

/// Seed add contract. Reference recipe is a string identity only.
#[derive(Clone, Copy, Debug, Default, Eq, Hash, PartialEq)]
pub struct AddValidation;

impl ValidationOperation for AddValidation {
    type Attributes = ();

    fn contract() -> OperationContract {
        OperationContract::new("add", "1.0.0")
            .reference("torch.add.native@2.14.0")
            .shape_grammar("numpy_broadcast")
            .output_arity(1)
            .dtypes(F32)
            .devices(CPU)
            .derivative_order(1)
            .failure(FailureBehavior::ContentTotal)
            .numerics(Numerics::STRICT)
    }

    fn candidate(
        _attributes: &Self::Attributes,
        inputs: &[Tensor],
    ) -> Result<Vec<Tensor>, ValidationError> {
        let [left, right] = inputs else {
            return Err(ValidationError::new(
                ValidationErrorKind::Setup,
                "add requires two inputs",
            ));
        };
        single_output(left.add(right))
    }
}

/// Seed mul contract. Reference recipe is a string identity only.
#[derive(Clone, Copy, Debug, Default, Eq, Hash, PartialEq)]
pub struct MulValidation;

impl ValidationOperation for MulValidation {
    type Attributes = ();

    fn contract() -> OperationContract {
        OperationContract::new("mul", "1.0.0")
            .reference("torch.mul.native@2.14.0")
            .shape_grammar("numpy_broadcast")
            .output_arity(1)
            .dtypes(F32)
            .devices(CPU)
            .derivative_order(1)
            .failure(FailureBehavior::ContentTotal)
            .numerics(Numerics::STRICT)
    }

    fn candidate(
        _attributes: &Self::Attributes,
        inputs: &[Tensor],
    ) -> Result<Vec<Tensor>, ValidationError> {
        let [left, right] = inputs else {
            return Err(ValidationError::new(
                ValidationErrorKind::Setup,
                "mul requires two inputs",
            ));
        };
        single_output(left.mul(right))
    }
}

/// Seed square contract. Reference recipe is a string identity only.
#[derive(Clone, Copy, Debug, Default, Eq, Hash, PartialEq)]
pub struct SquareValidation;

impl ValidationOperation for SquareValidation {
    type Attributes = ();

    fn contract() -> OperationContract {
        OperationContract::new("square", "1.0.0")
            .reference("torch.square.native@2.14.0")
            .shape_grammar("same_shape")
            .output_arity(1)
            .dtypes(F32)
            .devices(CPU)
            .derivative_order(1)
            .failure(FailureBehavior::ContentTotal)
            .numerics(Numerics::STRICT)
    }

    fn candidate(
        _attributes: &Self::Attributes,
        inputs: &[Tensor],
    ) -> Result<Vec<Tensor>, ValidationError> {
        let [input] = inputs else {
            return Err(ValidationError::new(
                ValidationErrorKind::Setup,
                "square requires one input",
            ));
        };
        single_output(input.square())
    }
}

/// Seed sub contract. Reference recipe is a string identity only.
#[derive(Clone, Copy, Debug, Default, Eq, Hash, PartialEq)]
pub struct SubValidation;

impl ValidationOperation for SubValidation {
    type Attributes = ();

    fn contract() -> OperationContract {
        OperationContract::new("sub", "1.0.0")
            .reference("torch.sub.native@2.14.0")
            .shape_grammar("numpy_broadcast")
            .output_arity(1)
            .dtypes(F32)
            .devices(CPU)
            .derivative_order(1)
            .failure(FailureBehavior::ContentTotal)
            .numerics(Numerics::STRICT)
    }

    fn candidate(
        _attributes: &Self::Attributes,
        inputs: &[Tensor],
    ) -> Result<Vec<Tensor>, ValidationError> {
        let [left, right] = inputs else {
            return Err(ValidationError::new(
                ValidationErrorKind::Setup,
                "sub requires two inputs",
            ));
        };
        single_output(left.sub(right))
    }
}

/// Broadcast true division with IEEE zero-divisor results.
#[derive(Clone, Copy, Debug, Default, Eq, Hash, PartialEq)]
pub struct DivValidation;

impl ValidationOperation for DivValidation {
    type Attributes = ();

    fn contract() -> OperationContract {
        OperationContract::new("div", "1.0.0")
            .reference("torch.div.native@2.14.0")
            .shape_grammar("numpy_broadcast")
            .output_arity(1)
            .dtypes(F32)
            .devices(CPU)
            .derivative_order(1)
            .failure(FailureBehavior::ContentTotal)
            .numerics(Numerics::STRICT)
    }

    fn candidate(
        _attributes: &Self::Attributes,
        inputs: &[Tensor],
    ) -> Result<Vec<Tensor>, ValidationError> {
        let [left, right] = inputs else {
            return Err(ValidationError::new(
                ValidationErrorKind::Setup,
                "div requires two inputs",
            ));
        };
        single_output(left.div(right))
    }
}

/// Broadcast `pow` on real floating, integer and complex CPU tensors.
/// Half VJPs use F32 arithmetic rounded at each ATen tensor primitive, then at publication.
#[derive(Clone, Copy, Debug, Default, Eq, Hash, PartialEq)]
pub struct PowValidation;

impl ValidationOperation for PowValidation {
    type Attributes = ();

    fn contract() -> OperationContract {
        OperationContract::new("pow", "1.0.0")
            .reference("torch.pow.Tensor_Tensor@2.14.0")
            .shape_grammar("numpy_broadcast")
            .output_arity(1)
            .dtypes(&[
                "f32", "f64", "f16", "bf16", "i8", "i16", "i32", "i64", "u8", "u16", "u32", "u64",
                "i128", "u128", "c64", "c128",
            ])
            .devices(CPU)
            .derivative_order(1)
            .failure(FailureBehavior::ContentTotal)
            .numerics(Numerics::STRICT)
    }

    fn candidate(
        _attributes: &Self::Attributes,
        inputs: &[Tensor],
    ) -> Result<Vec<Tensor>, ValidationError> {
        let [left, right] = inputs else {
            return Err(ValidationError::new(
                ValidationErrorKind::Setup,
                "pow requires two inputs",
            ));
        };
        single_output(left.pow(right))
    }
}

/// Same-shape `pow_scalar` on real floating, integer and complex CPU tensors.
/// Exponent is 4 or 8 little-endian floating bytes.
/// Half VJPs retain the original F32 scalar multiplier and the rounded half power/factor.
#[derive(Clone, Copy, Debug, Default, Eq, Hash, PartialEq)]
pub struct PowScalarValidation;

impl ValidationOperation for PowScalarValidation {
    type Attributes = f64;

    fn contract() -> OperationContract {
        OperationContract::new("pow_scalar", "1.0.0")
            .reference("torch.pow.Tensor_Scalar@2.14.0")
            .shape_grammar("same_shape")
            .output_arity(1)
            .dtypes(&[
                "f32", "f64", "f16", "bf16", "i8", "i16", "i32", "i64", "u8", "u16", "u32", "u64",
                "i128", "u128", "c64", "c128",
            ])
            .devices(CPU)
            .derivative_order(1)
            .failure(FailureBehavior::ContentTotal)
            .numerics(Numerics::STRICT)
    }

    fn candidate(
        attributes: &Self::Attributes,
        inputs: &[Tensor],
    ) -> Result<Vec<Tensor>, ValidationError> {
        let [input] = inputs else {
            return Err(ValidationError::new(
                ValidationErrorKind::Setup,
                "pow_scalar requires one input",
            ));
        };
        single_output(input.pow_scalar(*attributes))
    }
}

/// Truncating-quotient fmod. Matches `torch.fmod`, not `torch.remainder`.
#[derive(Clone, Copy, Debug, Default, Eq, Hash, PartialEq)]
pub struct FmodValidation;

impl ValidationOperation for FmodValidation {
    type Attributes = ();

    fn contract() -> OperationContract {
        OperationContract::new("fmod", "1.0.0")
            .reference("torch.fmod.Tensor@2.14.0")
            .shape_grammar("numpy_broadcast")
            .output_arity(1)
            .dtypes(F32)
            .devices(CPU)
            .derivative_order(1)
            .failure(FailureBehavior::ContentFallible)
            .numerics(Numerics::STRICT)
    }

    fn candidate(
        _attributes: &Self::Attributes,
        inputs: &[Tensor],
    ) -> Result<Vec<Tensor>, ValidationError> {
        let [left, right] = inputs else {
            return Err(ValidationError::new(
                ValidationErrorKind::Setup,
                "fmod requires two inputs",
            ));
        };
        single_output(left.fmod(right))
    }
}

/// Floor remainder. Matches `torch.remainder`: the sign of the divisor; `F32`, `F64`, `F16` and `BF16`.
#[derive(Clone, Copy, Debug, Default, Eq, Hash, PartialEq)]
pub struct RemainderValidation;

impl ValidationOperation for RemainderValidation {
    type Attributes = ();

    fn contract() -> OperationContract {
        OperationContract::new("remainder", "1.0.0")
            .reference("torch.remainder.Tensor@2.14.0")
            .shape_grammar("numpy_broadcast")
            .output_arity(1)
            .dtypes(F32_F64_HALF)
            .devices(CPU)
            .derivative_order(1)
            .failure(FailureBehavior::ContentTotal)
            .numerics(Numerics::STRICT)
    }

    fn candidate(
        _attributes: &Self::Attributes,
        inputs: &[Tensor],
    ) -> Result<Vec<Tensor>, ValidationError> {
        let [left, right] = inputs else {
            return Err(ValidationError::new(
                ValidationErrorKind::Setup,
                "remainder requires two inputs",
            ));
        };
        single_output(left.remainder(right))
    }
}
