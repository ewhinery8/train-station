//! Stable binary pointwise candidate adapters.
use train_station::Tensor;
use train_station::operation::{FailureBehavior, Numerics};

use crate::contract::{CPU, OperationContract, ValidationOperation, single_output};
use crate::{ValidationError, ValidationErrorKind};
/// Stable `logaddexp`. Matches `torch.logaddexp`.
#[derive(Clone, Copy, Debug, Default, Eq, Hash, PartialEq)]
pub struct LogAddExpValidation;

impl ValidationOperation for LogAddExpValidation {
    type Attributes = ();

    fn contract() -> OperationContract {
        OperationContract::new("logaddexp", "1.0.0")
            .reference("torch.logaddexp@2.14.0")
            .shape_grammar("numpy_broadcast")
            .output_arity(1)
            .dtypes(&[
                "f16", "bf16", "f32", "f64", "bool", "i8", "u8", "i16", "u16", "i32", "u32", "i64",
                "u64", "i128", "u128",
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
                "logaddexp requires two inputs",
            ));
        };
        single_output(left.logaddexp(right))
    }
}

/// Elementwise `maximum`. Matches `torch.maximum`.
#[derive(Clone, Copy, Debug, Default, Eq, Hash, PartialEq)]
pub struct MaximumValidation;

impl ValidationOperation for MaximumValidation {
    type Attributes = ();

    fn contract() -> OperationContract {
        OperationContract::new("maximum", "1.0.0")
            .reference("torch.maximum@2.14.0")
            .shape_grammar("numpy_broadcast")
            .output_arity(1)
            .dtypes(&[
                "f32", "f64", "f16", "bf16", "bool", "i8", "u8", "i16", "u16", "i32", "u32", "i64",
                "u64", "i128", "u128",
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
                "maximum requires two inputs",
            ));
        };
        single_output(left.maximum(right))
    }
}

/// Elementwise `minimum`. Matches `torch.minimum`.
#[derive(Clone, Copy, Debug, Default, Eq, Hash, PartialEq)]
pub struct MinimumValidation;

impl ValidationOperation for MinimumValidation {
    type Attributes = ();

    fn contract() -> OperationContract {
        OperationContract::new("minimum", "1.0.0")
            .reference("torch.minimum@2.14.0")
            .shape_grammar("numpy_broadcast")
            .output_arity(1)
            .dtypes(&[
                "f32", "f64", "f16", "bf16", "bool", "i8", "u8", "i16", "u16", "i32", "u32", "i64",
                "u64", "i128", "u128",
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
                "minimum requires two inputs",
            ));
        };
        single_output(left.minimum(right))
    }
}

/// Broadcast `atan2`. `self` is y and `other` is x, matching `torch.atan2`.
#[derive(Clone, Copy, Debug, Default, Eq, Hash, PartialEq)]
pub struct Atan2Validation;

impl ValidationOperation for Atan2Validation {
    type Attributes = ();

    fn contract() -> OperationContract {
        OperationContract::new("atan2", "1.0.0")
            .reference("torch.atan2@2.14.0")
            .shape_grammar("numpy_broadcast")
            .output_arity(1)
            .dtypes(&[
                "f16", "bf16", "f32", "f64", "bool", "i8", "u8", "i16", "u16", "i32", "u32", "i64",
                "u64", "i128", "u128",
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
                "atan2 requires two inputs",
            ));
        };
        single_output(left.atan2(right))
    }
}

/// Floor division with present-zero input gradients. Matches `torch.div` with floor mode; F32/F64, half and integer inputs.
#[derive(Clone, Copy, Debug, Default, Eq, Hash, PartialEq)]
pub struct DivFloorValidation;

impl ValidationOperation for DivFloorValidation {
    type Attributes = ();

    fn contract() -> OperationContract {
        OperationContract::new("div_floor", "1.0.0")
            .reference("torch.div.Tensor_mode.floor@2.14.0")
            .shape_grammar("numpy_broadcast")
            .output_arity(1)
            .dtypes(super::super::int_arith::FLOAT_QUOTIENT_DTYPES)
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
                "div_floor requires two inputs",
            ));
        };
        single_output(left.div_floor(right))
    }
}
