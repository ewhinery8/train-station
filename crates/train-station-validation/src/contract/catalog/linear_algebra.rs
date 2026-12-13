//! Seed matrix-product contracts: `matmul`, `bmm` and `linear`.

use train_station::Tensor;
use train_station::operation::{FailureBehavior, Numerics};

use crate::contract::{CPU, F32, OperationContract, ValidationOperation, single_output};
use crate::{ValidationError, ValidationErrorKind};

/// Seed matmul contract. Reference recipe is a string identity only.
#[derive(Clone, Copy, Debug, Default, Eq, Hash, PartialEq)]
pub struct MatmulValidation;

impl ValidationOperation for MatmulValidation {
    type Attributes = ();

    fn contract() -> OperationContract {
        OperationContract::new("matmul", "1.0.0")
            .reference("torch.matmul.native@2.14.0")
            .shape_grammar("matmul_batch_broadcast")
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
                "matmul requires two inputs",
            ));
        };
        single_output(left.matmul(right))
    }
}

/// Seed `bmm` contract. Reference recipe is `torch.bmm`.
#[derive(Clone, Copy, Debug, Default, Eq, Hash, PartialEq)]
pub struct BmmValidation;

impl ValidationOperation for BmmValidation {
    type Attributes = ();

    fn contract() -> OperationContract {
        OperationContract::new("bmm", "1.0.0")
            .reference("torch.bmm.native@2.14.0")
            .shape_grammar("bmm_equal_batch")
            .output_arity(1)
            .dtypes(&["f32", "f64", "f16", "bf16"])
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
                "bmm requires two inputs",
            ));
        };
        single_output(left.bmm(right))
    }
}

/// Seed `linear` contract. Reference recipe is `torch.nn.functional.linear`.
#[derive(Clone, Copy, Debug, Default, Eq, Hash, PartialEq)]
pub struct LinearValidation;

impl ValidationOperation for LinearValidation {
    type Attributes = ();

    fn contract() -> OperationContract {
        OperationContract::new("linear", "1.0.0")
            .reference("torch.nn.functional.linear@2.14.0")
            .shape_grammar("linear_projection")
            .output_arity(1)
            .dtypes(&["f32", "f64", "f16", "bf16"])
            .devices(CPU)
            .derivative_order(1)
            .failure(FailureBehavior::ContentTotal)
            .numerics(Numerics::STRICT)
    }

    fn candidate(
        _attributes: &Self::Attributes,
        inputs: &[Tensor],
    ) -> Result<Vec<Tensor>, ValidationError> {
        let (input, weight, bias) = match inputs {
            [input, weight] => (input, weight, None),
            [input, weight, bias] => (input, weight, Some(bias)),
            _ => {
                return Err(ValidationError::new(
                    ValidationErrorKind::Setup,
                    "linear requires input, weight, and an optional bias",
                ));
            }
        };
        single_output(crate::experiment::linear::apply(input, weight, bias))
    }
}

macro_rules! projection_f64 {
    ($type:ident, $base:ident, $name:literal) => {
        #[doc = concat!("F64 `", $name, "` validation with the dtype-agnostic native recipe.")]
        #[derive(Clone, Copy, Debug, Default, Eq, Hash, PartialEq)]
        pub struct $type;

        impl ValidationOperation for $type {
            type Attributes = ();

            fn contract() -> OperationContract {
                let base = $base::contract();
                OperationContract::new($name, "1.0.0")
                    .reference(base.reference_recipe().expect("projection native recipe"))
                    .shape_grammar(base.shape_grammar_id())
                    .output_arity(1)
                    .dtypes(&["f64"])
                    .devices(CPU)
                    .derivative_order(1)
                    .failure(FailureBehavior::ContentTotal)
                    .numerics(Numerics::STRICT)
            }

            fn candidate(_: &(), inputs: &[Tensor]) -> Result<Vec<Tensor>, ValidationError> {
                $base::candidate(&(), inputs)
            }
        }
    };
}

projection_f64!(BmmF64Validation, BmmValidation, "bmm_f64");
projection_f64!(LinearF64Validation, LinearValidation, "linear_f64");

const INTEGERS: &[&str] = &[
    "i8", "u8", "i16", "u16", "i32", "u32", "i64", "u64", "i128", "u128",
];

macro_rules! projection_int {
    ($type:ident, $base:ident, $name:literal, $reference:literal, $grammar:literal) => {
        #[doc = concat!("Integer `", $name, "` validation. No gradient.")]
        #[derive(Clone, Copy, Debug, Default, Eq, Hash, PartialEq)]
        pub struct $type;

        impl ValidationOperation for $type {
            type Attributes = ();

            fn contract() -> OperationContract {
                OperationContract::new($name, "1.0.0")
                    .reference($reference)
                    .shape_grammar($grammar)
                    .output_arity(1)
                    .dtypes(INTEGERS)
                    .devices(CPU)
                    .derivative_order(0)
                    .failure(FailureBehavior::ContentTotal)
                    .numerics(Numerics::STRICT)
            }

            fn candidate(_: &(), inputs: &[Tensor]) -> Result<Vec<Tensor>, ValidationError> {
                $base::candidate(&(), inputs)
            }
        }
    };
}

projection_int!(
    MatmulIntValidation,
    MatmulValidation,
    "matmul_int",
    "torch.matmul.native@2.14.0",
    "matmul_batch_broadcast"
);
projection_int!(
    BmmIntValidation,
    BmmValidation,
    "bmm_int",
    "torch.bmm.native@2.14.0",
    "bmm_equal_batch"
);
projection_int!(
    LinearIntValidation,
    LinearValidation,
    "linear_int",
    "torch.nn.functional.linear@2.14.0",
    "linear_projection"
);
