//! Integer reduction contracts, separate from the established floating ledgers.
use train_station::operation::{FailureBehavior, Numerics};
use train_station::{ReduceOptions, Tensor};

use crate::contract::{OperationContract, ValidationOperation, single_output};
use crate::{ValidationError, ValidationErrorKind};
const INTEGERS: &[&str] = &[
    "bool", "i8", "u8", "i16", "u16", "i32", "u32", "i64", "u64", "i128", "u128",
];
fn contract(name: &'static str) -> OperationContract {
    let contract = OperationContract::new(name, "1.0.0")
        .shape_grammar("reduce_axes")
        .output_arity(1)
        .dtypes(INTEGERS)
        .devices(&["cpu"])
        .derivative_order(0)
        .failure(FailureBehavior::ContentTotal)
        .numerics(Numerics::STRICT);

    match name {
        "sum_int" => contract.reference("torch.sum@2.14.0"),
        "sum_dims_int" => contract.reference("torch.sum.dim_IntList@2.14.0"),
        "product_int" => contract.reference("torch.prod@2.14.0"),
        "logsumexp_int" => contract.reference("torch.logsumexp@2.14.0"),
        _ => contract,
    }
}

fn one(inputs: &[Tensor]) -> Result<&Tensor, ValidationError> {
    if let [input] = inputs {
        Ok(input)
    } else {
        Err(ValidationError::new(
            ValidationErrorKind::Setup,
            "integer reduction requires one input",
        ))
    }
}

macro_rules! reduction {
    ($ty:ident, $name:literal, $method:ident) => {
        /// Reduction of an integer or Bool tensor with the workspace accumulator dtype.
        #[derive(Clone, Copy, Debug, Default, Eq, Hash, PartialEq)]
        pub struct $ty;
        impl ValidationOperation for $ty {
            type Attributes = ReduceOptions;
            fn contract() -> OperationContract {
                contract($name)
            }

            fn candidate(
                options: &ReduceOptions,
                inputs: &[Tensor],
            ) -> Result<Vec<Tensor>, ValidationError> {
                let input = one(inputs)?;
                let result = if $name == "sum_dims_int" {
                    input.apply(train_station::ops::SumDims::new(options.clone()))
                } else {
                    input.$method(options)
                };
                single_output(result)
            }
        }
    };
}
reduction!(SumDimsIntValidation, "sum_dims_int", sum_dims);
reduction!(ProductIntValidation, "product_int", product_dims);
reduction!(MeanIntValidation, "mean_int", mean_dims);
reduction!(LogSumExpIntValidation, "logsumexp_int", logsumexp_dims);
/// Full integer sum, with no attribute bytes.
#[derive(Clone, Copy, Debug, Default, Eq, Hash, PartialEq)]
pub struct SumIntValidation;
impl ValidationOperation for SumIntValidation {
    type Attributes = ();
    fn contract() -> OperationContract {
        contract("sum_int")
    }

    fn candidate(_: &(), inputs: &[Tensor]) -> Result<Vec<Tensor>, ValidationError> {
        single_output(one(inputs)?.sum())
    }
}
