//! Wrapped-number scalar overloads; the scalar class and bits are attributes, never an operand.
//! Complex division by a finite nonzero real scalar retains the pinned c10 signs/classes
//! of zero components; other components keep their existing rounded division.

use train_station::Tensor;
use train_station::operation::{FailureBehavior, Numerics};
use train_station::tensor::ScalarRhs;

use crate::contract::single_output;
use crate::{OperationContract, ValidationError, ValidationOperation};

const DTYPES: &[&str] = &[
    "bool", "i8", "u8", "i16", "u16", "i32", "u32", "i64", "u64", "i128", "u128", "f16", "bf16",
    "f32", "f64", "c64", "c128",
];

macro_rules! scalar {
    ($type:ident, $name:literal, $reference:literal, $method:ident) => {
        #[derive(Clone, Copy, Debug, Default, Eq, Hash, PartialEq)]
        pub struct $type;

        impl ValidationOperation for $type {
            type Attributes = ScalarRhs;

            fn contract() -> OperationContract {
                OperationContract::new($name, "1.0.0")
                    .reference($reference)
                    .shape_grammar("one_input_scalar_rhs")
                    .output_arity(1)
                    .dtypes(DTYPES)
                    .devices(&["cpu"])
                    .derivative_order(1)
                    .failure(if matches!($name, "remainder_scalar" | "fmod_scalar") {
                        FailureBehavior::ContentFallible
                    } else {
                        FailureBehavior::ContentTotal
                    })
                    .numerics(Numerics::STRICT)
            }

            fn candidate(
                rhs: &ScalarRhs,
                inputs: &[Tensor],
            ) -> Result<Vec<Tensor>, ValidationError> {
                let [input] = inputs else {
                    return Err(ValidationError::setup("scalar overload requires one input"));
                };
                single_output(input.$method(*rhs))
            }
        }
    };
}

scalar!(
    AddScalarValidation,
    "add_scalar",
    "torch.add.Scalar@2.14.0",
    add_scalar
);
scalar!(
    SubScalarValidation,
    "sub_scalar",
    "torch.sub.Scalar@2.14.0",
    sub_scalar
);
scalar!(
    MulScalarValidation,
    "mul_scalar",
    "torch.mul.Scalar@2.14.0",
    mul_scalar
);
scalar!(
    DivScalarValidation,
    "div_scalar",
    "torch.div.Scalar@2.14.0",
    div_scalar
);
scalar!(
    RemainderScalarValidation,
    "remainder_scalar",
    "torch.remainder.Scalar@2.14.0",
    remainder_scalar
);
scalar!(
    FmodScalarValidation,
    "fmod_scalar",
    "torch.fmod.Scalar@2.14.0",
    fmod_scalar
);

/// Scalar-class refusals after wrapped-number promotion, without conflating tensor overloads.
pub(crate) fn libtorch_scalar_refuses(
    operation: &str,
    (dtype, scalar): (&str, ScalarRhs),
    backward: bool,
) -> bool {
    use crate::contract::libtorch_refusals::{can_require_grad, libtorch_refuses};

    if matches!(dtype, "i128" | "u128")
        || (backward && !can_require_grad(dtype))
        || (operation == "sub_scalar" && (dtype == "bool" || matches!(scalar, ScalarRhs::Bool(_))))
        || (matches!(operation, "remainder_scalar" | "fmod_scalar")
            && matches!(dtype, "c64" | "c128"))
    {
        return true;
    }

    let integral_dispatch = matches!(scalar, ScalarRhs::Int(_) | ScalarRhs::Bool(_))
        && !matches!(dtype, "f16" | "bf16" | "f32" | "f64" | "c64" | "c128")
        && !(dtype == "bool" && matches!(scalar, ScalarRhs::Int(_)))
        && operation != "div_scalar";

    integral_dispatch && libtorch_refuses(operation.trim_end_matches("_scalar"), dtype, backward)
}

// Existing eight-byte F64 attributes retain their wire representation. New classes carry a
// trailing tag, so an integral value is never reconstructed through a floating conversion.
impl crate::worker::CandidateAttributes for ScalarRhs {
    fn decode(bytes: &[u8]) -> Result<Self, ValidationError> {
        match bytes {
            [word @ .., 1] if word.len() == 8 => {
                Ok(Self::Int(i64::from_le_bytes(word.try_into().unwrap())))
            }
            [value @ 0..=1, 2] => Ok(Self::Bool(*value != 0)),
            word if word.len() == 8 => Ok(Self::F64(u64::from_le_bytes(word.try_into().unwrap()))),
            _ => Err(ValidationError::setup(
                "invalid wrapped-number scalar attributes",
            )),
        }
    }
}

#[cfg(test)]
mod tests;
