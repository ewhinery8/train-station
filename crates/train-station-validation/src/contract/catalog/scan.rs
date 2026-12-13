//! Typed scan families use the unchanged axis ABI and dtype-agnostic native recipes.

use train_station::Tensor;
use train_station::operation::{FailureBehavior, Numerics};

use crate::ValidationError;
use crate::contract::{CPU, OperationContract, ValidationOperation, arity, single_output};

macro_rules! scan_validation {
    ($name:ident, $family:literal, $dtype:literal, $method:ident, $reference:literal) => {
        #[derive(Clone, Copy, Debug, Default, Eq, Hash, PartialEq)]
        pub struct $name;

        impl ValidationOperation for $name {
            type Attributes = i64;

            fn contract() -> OperationContract {
                OperationContract::new($family, "1.0.0")
                    .reference($reference)
                    .shape_grammar("scan_axis")
                    .output_arity(1)
                    .dtypes(&[$dtype])
                    .devices(CPU)
                    .derivative_order(1)
                    .failure(FailureBehavior::ContentTotal)
                    .numerics(Numerics::STRICT)
            }

            fn candidate(
                dim: &Self::Attributes,
                inputs: &[Tensor],
            ) -> Result<Vec<Tensor>, ValidationError> {
                let [input] = inputs else {
                    return Err(arity($family, "one input"));
                };
                single_output(input.$method(*dim as isize))
            }
        }
    };
}

scan_validation!(
    CumSumF64Validation,
    "cumsum_f64",
    "f64",
    cumsum,
    "torch.cumsum@2.14.0"
);
scan_validation!(
    CumSumF16Validation,
    "cumsum_f16",
    "f16",
    cumsum,
    "torch.cumsum@2.14.0"
);
scan_validation!(
    CumSumBf16Validation,
    "cumsum_bf16",
    "bf16",
    cumsum,
    "torch.cumsum@2.14.0"
);
scan_validation!(
    CumProdF64Validation,
    "cumprod_f64",
    "f64",
    cumprod,
    "torch.cumprod@2.14.0"
);
scan_validation!(
    CumProdF16Validation,
    "cumprod_f16",
    "f16",
    cumprod,
    "torch.cumprod@2.14.0"
);
scan_validation!(
    CumProdBf16Validation,
    "cumprod_bf16",
    "bf16",
    cumprod,
    "torch.cumprod@2.14.0"
);

const INTEGERS: &[&str] = &[
    "bool", "i8", "u8", "i16", "u16", "i32", "u32", "i64", "u64", "i128", "u128",
];

fn integer_contract(name: &'static str, reference: &'static str) -> OperationContract {
    OperationContract::new(name, "1.0.0")
        .reference(reference)
        .shape_grammar("scan_axis")
        .output_arity(1)
        .dtypes(INTEGERS)
        .devices(CPU)
        .derivative_order(0)
        .failure(FailureBehavior::ContentTotal)
        .numerics(Numerics::STRICT)
}

/// Bool and integer `cumsum`. The native recipe leaves dtype unset so LibTorch promotes to `kLong`.
#[derive(Clone, Copy, Debug, Default, Eq, Hash, PartialEq)]
pub struct CumSumIntValidation;

impl ValidationOperation for CumSumIntValidation {
    type Attributes = i64;

    fn contract() -> OperationContract {
        integer_contract("cumsum_int", "torch.cumsum@2.14.0")
    }

    fn candidate(
        dim: &Self::Attributes,
        inputs: &[Tensor],
    ) -> Result<Vec<Tensor>, ValidationError> {
        let [input] = inputs else {
            return Err(arity("cumsum_int", "one input"));
        };
        single_output(input.cumsum(*dim as isize))
    }
}

/// Bool and integer `cumprod`. The native recipe leaves dtype unset so LibTorch promotes to `kLong`.
#[derive(Clone, Copy, Debug, Default, Eq, Hash, PartialEq)]
pub struct CumProdIntValidation;

impl ValidationOperation for CumProdIntValidation {
    type Attributes = i64;

    fn contract() -> OperationContract {
        integer_contract("cumprod_int", "torch.cumprod@2.14.0")
    }

    fn candidate(
        dim: &Self::Attributes,
        inputs: &[Tensor],
    ) -> Result<Vec<Tensor>, ValidationError> {
        let [input] = inputs else {
            return Err(arity("cumprod_int", "one input"));
        };
        single_output(input.cumprod(*dim as isize))
    }
}
