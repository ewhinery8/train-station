//! Forward-only Bool-output comparison and logical validation adapters.

use train_station::Tensor;
use train_station::operation::{FailureBehavior, Numerics};

use crate::contract::{CPU, F32};
use crate::contract::{OperationContract, ValidationOperation, single_output};
use crate::{ValidationError, ValidationErrorKind};

const LOGICAL: &[&str] = &[
    "bool", "i8", "u8", "i16", "u16", "i32", "u32", "i64", "u64", "i128", "u128", "f16", "bf16",
    "f32", "f64", "c64", "c128",
];
const CLASS: &[&str] = &["f32", "bool", "i64"];

macro_rules! binary_pred {
    ($ty:ident, $name:literal, $reference:literal, $dtypes:expr, $method:ident, $need:literal) => {
        #[derive(Clone, Copy, Debug, Default, Eq, Hash, PartialEq)]
        pub struct $ty;

        impl ValidationOperation for $ty {
            type Attributes = ();

            fn contract() -> OperationContract {
                OperationContract::new($name, "1.0.0")
                    .reference($reference)
                    .shape_grammar("numpy_broadcast")
                    .output_arity(1)
                    .dtypes($dtypes)
                    .devices(CPU)
                    .derivative_order(0)
                    .failure(FailureBehavior::ContentTotal)
                    .numerics(Numerics::STRICT)
            }

            fn candidate(
                _attributes: &Self::Attributes,
                inputs: &[Tensor],
            ) -> Result<Vec<Tensor>, ValidationError> {
                let [left, right] = inputs else {
                    return Err(ValidationError::new(ValidationErrorKind::Setup, $need));
                };
                single_output(left.$method(right))
            }
        }
    };
}

binary_pred!(
    EqValidation,
    "eq",
    "torch.eq.native@2.14.0",
    F32,
    eq,
    "eq requires two inputs"
);
binary_pred!(
    NeValidation,
    "ne",
    "torch.ne.native@2.14.0",
    F32,
    ne,
    "ne requires two inputs"
);
binary_pred!(
    LtValidation,
    "lt",
    "torch.lt.native@2.14.0",
    F32,
    lt,
    "lt requires two inputs"
);
binary_pred!(
    LeValidation,
    "le",
    "torch.le.native@2.14.0",
    F32,
    le,
    "le requires two inputs"
);
binary_pred!(
    GtValidation,
    "gt",
    "torch.gt.native@2.14.0",
    F32,
    gt,
    "gt requires two inputs"
);
binary_pred!(
    GeValidation,
    "ge",
    "torch.ge.native@2.14.0",
    F32,
    ge,
    "ge requires two inputs"
);
binary_pred!(
    LogicalAndValidation,
    "logical_and",
    "torch.logical_and.native@2.14.0",
    LOGICAL,
    logical_and,
    "logical_and requires two inputs"
);
binary_pred!(
    LogicalOrValidation,
    "logical_or",
    "torch.logical_or.native@2.14.0",
    LOGICAL,
    logical_or,
    "logical_or requires two inputs"
);

/// Any built-in dtype in, Bool out. Forward only.
#[derive(Clone, Copy, Debug, Default, Eq, Hash, PartialEq)]
pub struct LogicalNotValidation;

impl ValidationOperation for LogicalNotValidation {
    type Attributes = ();

    fn contract() -> OperationContract {
        OperationContract::new("logical_not", "1.0.0")
            .reference("torch.logical_not.native@2.14.0")
            .shape_grammar("same_shape")
            .output_arity(1)
            .dtypes(LOGICAL)
            .devices(CPU)
            .derivative_order(0)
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
                "logical_not requires one input",
            ));
        };
        single_output(input.logical_not())
    }
}

macro_rules! classify_pred {
    ($ty:ident, $name:literal, $reference:literal, $method:ident, $message:literal) => {
        /// Classification predicate. F32, Bool, and I64. Forward only.
        #[derive(Clone, Copy, Debug, Default, Eq, Hash, PartialEq)]
        pub struct $ty;

        impl ValidationOperation for $ty {
            type Attributes = ();

            fn contract() -> OperationContract {
                OperationContract::new($name, "1.0.0")
                    .reference($reference)
                    .shape_grammar("same_shape")
                    .output_arity(1)
                    .dtypes(CLASS)
                    .devices(CPU)
                    .derivative_order(0)
                    .failure(FailureBehavior::ContentTotal)
                    .numerics(Numerics::STRICT)
            }

            fn candidate(
                _attributes: &Self::Attributes,
                inputs: &[Tensor],
            ) -> Result<Vec<Tensor>, ValidationError> {
                let [input] = inputs else {
                    return Err(ValidationError::new(ValidationErrorKind::Setup, $message));
                };
                single_output(input.$method())
            }
        }
    };
}

classify_pred!(
    IsFiniteValidation,
    "isfinite",
    "torch.isfinite@2.14.0",
    isfinite,
    "isfinite requires one input"
);
classify_pred!(
    IsNanValidation,
    "isnan",
    "torch.isnan@2.14.0",
    isnan,
    "isnan requires one input"
);
classify_pred!(
    IsInfValidation,
    "isinf",
    "torch.isinf@2.14.0",
    isinf,
    "isinf requires one input"
);

#[cfg(test)]
mod tests;
