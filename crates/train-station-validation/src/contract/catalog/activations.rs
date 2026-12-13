//! Activations, clamp, and where. Attributes carry slope, approximation, bounds, or dim.

use train_station::operation::{FailureBehavior, Numerics};
use train_station::ops::ClampBounds;
use train_station::{GeluApproximation, Tensor};

use crate::contract::{CPU, F32};
use crate::contract::{OperationContract, ValidationOperation, single_output};
use crate::{ValidationError, ValidationErrorKind};

/// Validation adapter for `leaky_relu`.
#[derive(Clone, Copy, Debug, Default, Eq, Hash, PartialEq)]
pub struct LeakyReluValidation;

impl ValidationOperation for LeakyReluValidation {
    type Attributes = f64;

    fn contract() -> OperationContract {
        OperationContract::new("leaky_relu", "1.0.0")
            .reference("torch.nn.functional.leaky_relu@2.14.0")
            .shape_grammar("same_shape")
            .output_arity(1)
            .dtypes(F32)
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
            return Err(one("leaky_relu"));
        };
        single_output(input.leaky_relu(*attributes))
    }
}

/// Validation adapter for `gelu`.
#[derive(Clone, Copy, Debug, Default, Eq, Hash, PartialEq)]
pub struct GeluValidation;

impl ValidationOperation for GeluValidation {
    type Attributes = GeluApproximation;

    fn contract() -> OperationContract {
        OperationContract::new("gelu", "1.0.0")
            .reference("torch.nn.functional.gelu@2.14.0")
            .shape_grammar("same_shape")
            .output_arity(1)
            .dtypes(F32)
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
            return Err(one("gelu"));
        };
        single_output(input.gelu(*attributes))
    }
}

/// Validation adapter for `clamp`.
#[derive(Clone, Copy, Debug, Default, Eq, Hash, PartialEq)]
pub struct ClampValidation;

impl ValidationOperation for ClampValidation {
    type Attributes = ClampBounds;

    fn contract() -> OperationContract {
        OperationContract::new("clamp", "1.0.0")
            .reference("torch.clamp@2.14.0")
            .shape_grammar("same_shape")
            .output_arity(1)
            .dtypes(F32)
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
            return Err(one("clamp"));
        };
        single_output(attributes.apply(input))
    }
}

/// Validation adapter for `softmax`.
#[derive(Clone, Copy, Debug, Default, Eq, Hash, PartialEq)]
pub struct SoftmaxValidation;

impl ValidationOperation for SoftmaxValidation {
    type Attributes = train_station::AxisOptions;

    fn contract() -> OperationContract {
        OperationContract::new("softmax", "1.0.0")
            .reference("torch.softmax@2.14.0")
            .shape_grammar("same_shape")
            .output_arity(1)
            .dtypes(&["f32", "f64", "f16", "bf16"])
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
            return Err(one("softmax"));
        };
        single_output(input.softmax_with(attributes))
    }
}

/// Validation adapter for `where_cond`.
#[derive(Clone, Copy, Debug, Default, Eq, Hash, PartialEq)]
pub struct WhereCondValidation;

impl ValidationOperation for WhereCondValidation {
    type Attributes = ();

    fn contract() -> OperationContract {
        OperationContract::new("where_cond", "1.0.0")
            .reference("torch.where@2.14.0")
            .shape_grammar("numpy_broadcast")
            .output_arity(1)
            .dtypes(&[
                "bool", "i8", "u8", "i16", "u16", "i32", "u32", "i64", "u64", "i128", "u128",
                "f16", "bf16", "f32", "f64", "c64", "c128",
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
        let [taken, condition, other] = inputs else {
            return Err(ValidationError::new(
                ValidationErrorKind::Setup,
                "where_cond requires three inputs",
            ));
        };
        single_output(taken.where_cond(condition, other))
    }
}

fn one(name: &str) -> ValidationError {
    ValidationError::new(
        ValidationErrorKind::Setup,
        format!("{name} requires one input"),
    )
}
