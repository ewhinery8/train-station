//! Integer and Bool extrema contracts, separate from the established floating ledgers.

use train_station::operation::{FailureBehavior, Numerics};
use train_station::{ErrorKind, ReduceOptions, Tensor};

use crate::contract::{OperationContract, ValidationOperation, single_output};
use crate::{ValidationError, ValidationErrorKind};

const INTEGERS: &[&str] = &[
    "bool", "i8", "u8", "i16", "u16", "i32", "u32", "i64", "u64", "i128", "u128",
];

fn contract(
    name: &'static str,
    reference: &'static str,
    derivative_order: u32,
) -> OperationContract {
    OperationContract::new(name, "1.0.0")
        .reference(reference)
        .shape_grammar("reduce_axes")
        .output_arity(1)
        .dtypes(INTEGERS)
        .devices(&["cpu"])
        .derivative_order(derivative_order)
        .failure(FailureBehavior::ContentTotal)
        .numerics(Numerics::STRICT)
}

fn one(inputs: &[Tensor]) -> Result<&Tensor, ValidationError> {
    if let [input] = inputs {
        Ok(input)
    } else {
        Err(ValidationError::new(
            ValidationErrorKind::Setup,
            "integer extrema require one input",
        ))
    }
}

/// The optional axis of an arg reduction: no axis is the flattened overload.
fn optional_axis(options: &ReduceOptions) -> Result<Option<isize>, ValidationError> {
    match options.dims() {
        [] => Ok(None),
        [dim] => Ok(Some(*dim)),
        _ => Err(ValidationError::operation(
            ErrorKind::Shape,
            "arg reduction seed must name at most one axis",
        )),
    }
}

macro_rules! value_extremum {
    ($ty:ident, $name:literal, $reference:literal, $method:ident) => {
        /// Exact extremum of an integer or Bool tensor, in the input dtype.
        #[derive(Clone, Copy, Debug, Default, Eq, Hash, PartialEq)]
        pub struct $ty;

        impl ValidationOperation for $ty {
            type Attributes = ReduceOptions;

            fn contract() -> OperationContract {
                contract($name, $reference, 0)
            }

            fn candidate(
                options: &ReduceOptions,
                inputs: &[Tensor],
            ) -> Result<Vec<Tensor>, ValidationError> {
                single_output(one(inputs)?.$method(options))
            }
        }
    };
}

macro_rules! index_extremum {
    ($ty:ident, $name:literal, $reference:literal, $method:ident) => {
        /// First-winner I64 index of an integer or Bool tensor; no axis flattens the input.
        #[derive(Clone, Copy, Debug, Default, Eq, Hash, PartialEq)]
        pub struct $ty;

        impl ValidationOperation for $ty {
            type Attributes = ReduceOptions;

            fn contract() -> OperationContract {
                contract($name, $reference, 0)
            }

            fn candidate(
                options: &ReduceOptions,
                inputs: &[Tensor],
            ) -> Result<Vec<Tensor>, ValidationError> {
                let dim = optional_axis(options)?;
                single_output(one(inputs)?.$method(dim, options.keepdim()))
            }
        }
    };
}

value_extremum!(MinIntValidation, "min_int", "torch.amin@2.14.0", min_dims);
value_extremum!(MaxIntValidation, "max_int", "torch.amax@2.14.0", max_dims);
index_extremum!(
    ArgMinIntValidation,
    "argmin_int",
    "torch.argmin@2.14.0",
    argmin
);
index_extremum!(
    ArgMaxIntValidation,
    "argmax_int",
    "torch.argmax@2.14.0",
    argmax
);
