//! Integer arithmetic, comparison and classification contracts, and the causal-mask path.
//!
//! The family names carry the dtype class so the F32 matrix stays untouched; the reference
//! recipe is the dtype-agnostic LibTorch recipe of the base operation
//! (`RecipeId::from_contract`).

use train_station::Tensor;
use train_station::operation::{FailureBehavior, Numerics};

use crate::contract::CPU;
use crate::contract::{OperationContract, ValidationOperation, arity, single_output};
use crate::{ValidationError, ValidationErrorKind};

pub(super) const NUMERIC: &[&str] = &[
    "f32", "bool", "i64", "f64", "i8", "u8", "i16", "u16", "i32", "u32", "u64", "i128", "u128",
];

macro_rules! binary_int {
    ($ty:ident, $name:literal, $method:ident, $reference:literal) => {
        binary_int!($ty, $name, $method, $reference, ContentTotal);
    };
    ($ty:ident, $name:literal, $method:ident, $reference:literal, $failure:ident) => {
        #[doc = concat!("Integer and mixed-integer `", $name, "` (the base operation on integer operands).")]
        #[derive(Clone, Copy, Debug, Default, Eq, Hash, PartialEq)]
        pub struct $ty;

        impl ValidationOperation for $ty {
            type Attributes = ();

            fn contract() -> OperationContract {
                OperationContract::new($name, "1.0.0")
                    .reference($reference)
                    .shape_grammar("numpy_broadcast")
                    .output_arity(1)
                    .dtypes(NUMERIC)
                    .devices(CPU)
                    .derivative_order(0)
                    .failure(FailureBehavior::$failure)
                    .numerics(Numerics::STRICT)
            }

            fn candidate(
                _attributes: &Self::Attributes,
                inputs: &[Tensor],
            ) -> Result<Vec<Tensor>, ValidationError> {
                let [left, right] = inputs else {
                    return Err(arity($name, "two inputs"));
                };
                single_output(left.$method(right))
            }
        }
    };
}

binary_int!(
    MaximumIntValidation,
    "maximum_int",
    maximum,
    "torch.maximum@2.14.0"
);
binary_int!(
    MinimumIntValidation,
    "minimum_int",
    minimum,
    "torch.minimum@2.14.0"
);
binary_int!(AddIntValidation, "add_int", add, "torch.add.native@2.14.0");
binary_int!(SubIntValidation, "sub_int", sub, "torch.sub.native@2.14.0");
binary_int!(MulIntValidation, "mul_int", mul, "torch.mul.native@2.14.0");
binary_int!(EqIntValidation, "eq_int", eq, "torch.eq.native@2.14.0");
binary_int!(NeIntValidation, "ne_int", ne, "torch.ne.native@2.14.0");
binary_int!(LtIntValidation, "lt_int", lt, "torch.lt.native@2.14.0");
binary_int!(LeIntValidation, "le_int", le, "torch.le.native@2.14.0");
binary_int!(GtIntValidation, "gt_int", gt, "torch.gt.native@2.14.0");
binary_int!(GeIntValidation, "ge_int", ge, "torch.ge.native@2.14.0");
binary_int!(
    DivIntValidation,
    "div_int",
    div,
    "torch.div.native@2.14.0",
    ContentTotal
);
binary_int!(
    DivTruncIntValidation,
    "div_trunc_int",
    div_trunc,
    "torch.div.trunc@2.14.0",
    ContentFallible
);
binary_int!(
    DivFloorIntValidation,
    "div_floor_int",
    div_floor,
    "torch.div.Tensor_mode.floor@2.14.0",
    ContentFallible
);
pub(super) const FLOAT_QUOTIENT_DTYPES: &[&str] = &[
    "f32", "bool", "i64", "f64", "i8", "u8", "i16", "u16", "i32", "u32", "u64", "i128", "u128",
    "f16", "bf16",
];

/// Float, half and mixed `div_trunc` under its own name: the exact two-input timing identity,
/// whose floating inputs receive present positive-zero gradients.
///
/// The candidate body is the generic `left.div_trunc(right)` call that `div_trunc_int` already
/// makes, so no second implementation exists. The distinct name lets the literal timing intake
/// (`worker::is_exact_literal_binary`) separate this identity from the generated-fixture I32 row.
/// Case and ledger registration are left to the capability that implements the half dtypes.
#[derive(Clone, Copy, Debug, Default, Eq, Hash, PartialEq)]
pub struct DivTruncValidation;

impl ValidationOperation for DivTruncValidation {
    type Attributes = ();

    fn contract() -> OperationContract {
        OperationContract::new("div_trunc", "1.0.0")
            .reference("torch.div.trunc@2.14.0")
            .shape_grammar("numpy_broadcast")
            .output_arity(1)
            .dtypes(FLOAT_QUOTIENT_DTYPES)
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
            return Err(arity("div_trunc", "two inputs"));
        };
        single_output(left.div_trunc(right))
    }
}

binary_int!(
    FmodIntValidation,
    "fmod_int",
    fmod,
    "torch.fmod.native@2.14.0",
    ContentFallible
);
binary_int!(
    RemainderIntValidation,
    "remainder_int",
    remainder,
    "torch.remainder.native@2.14.0",
    ContentFallible
);
binary_int!(
    BitwiseAndIntValidation,
    "bitwise_and_int",
    bitwise_and,
    "torch.bitwise_and.native@2.14.0"
);
binary_int!(
    BitwiseOrIntValidation,
    "bitwise_or_int",
    bitwise_or,
    "torch.bitwise_or.native@2.14.0"
);
binary_int!(
    BitwiseXorIntValidation,
    "bitwise_xor_int",
    bitwise_xor,
    "torch.bitwise_xor.native@2.14.0"
);
binary_int!(
    ShiftLeftIntValidation,
    "shift_left_int",
    shift_left,
    "torch.bitwise_left_shift.native@2.14.0"
);
binary_int!(
    ShiftRightIntValidation,
    "shift_right_int",
    shift_right,
    "torch.bitwise_right_shift.native@2.14.0"
);

macro_rules! classify_int {
    ($ty:ident, $name:literal, $method:ident, $reference:literal) => {
        #[doc = concat!("Integer and Bool `", $name, "`: one input, the public method's result dtype (Bool square yields I64), never a float cast.")]
        #[derive(Clone, Copy, Debug, Default, Eq, Hash, PartialEq)]
        pub struct $ty;

        impl ValidationOperation for $ty {
            type Attributes = ();

            fn contract() -> OperationContract {
                OperationContract::new($name, "1.0.0")
                    .reference($reference)
                    .shape_grammar("same_shape")
                    .output_arity(1)
                    .dtypes(NUMERIC)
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
                    return Err(arity($name, "one input"));
                };
                single_output(input
                    .$method())
            }
        }
    };
}

classify_int!(
    IsNanIntValidation,
    "isnan_int",
    isnan,
    "torch.isnan.native@2.14.0"
);
classify_int!(
    IsInfIntValidation,
    "isinf_int",
    isinf,
    "torch.isinf.native@2.14.0"
);
classify_int!(
    BitwiseNotIntValidation,
    "bitwise_not_int",
    bitwise_not,
    "torch.bitwise_not.native@2.14.0"
);
classify_int!(AbsIntValidation, "abs_int", abs, "torch.abs.native@2.14.0");
classify_int!(NegIntValidation, "neg_int", neg, "torch.neg.native@2.14.0");
classify_int!(
    SignIntValidation,
    "sign_int",
    sign,
    "torch.sign.native@2.14.0"
);
classify_int!(
    ReluIntValidation,
    "relu_int",
    relu,
    "torch.relu.native@2.14.0"
);
classify_int!(
    SquareIntValidation,
    "square_int",
    square,
    "torch.square.native@2.14.0"
);
classify_int!(
    IsFiniteIntValidation,
    "isfinite_int",
    isfinite,
    "torch.isfinite.native@2.14.0"
);

/// Integer and Bool `reciprocal`: one input converted to F32 in the load, the F32 reciprocal out.
#[derive(Clone, Copy, Debug, Default, Eq, Hash, PartialEq)]
pub struct ReciprocalIntValidation;

impl ValidationOperation for ReciprocalIntValidation {
    type Attributes = ();

    fn contract() -> OperationContract {
        OperationContract::new("reciprocal_int", "1.0.0")
            .reference("torch.reciprocal.native@2.14.0")
            .shape_grammar("same_shape")
            .output_arity(1)
            .dtypes(NUMERIC)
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
            return Err(arity("reciprocal_int", "one input"));
        };
        single_output(input.reciprocal())
    }
}

/// What the causal-mask contract returns: the Bool visibility mask or the filled F32 scores.
#[derive(Clone, Copy, Debug, Eq, Hash, PartialEq)]
pub enum MaskOutput {
    Visible,
    Filled,
}

impl MaskOutput {
    /// Decodes the single attribute byte: 0 is the mask, 1 the masked scores.
    pub fn decode(bytes: &[u8]) -> Result<Self, ValidationError> {
        match bytes {
            [0] => Ok(Self::Visible),
            [1] => Ok(Self::Filled),
            _ => Err(ValidationError::new(
                ValidationErrorKind::Setup,
                "causal mask output must be 0 (mask) or 1 (filled scores)",
            )),
        }
    }
}

/// Causal mask from I64 position vectors: query `i` sees key `j` when `j <= i`, built by a
/// broadcast `le` of an `[n, 1]` against a `[1, m]` position vector, then used by
/// `masked_fill_` (which fills where the mask is true, so the hidden positions are the mask's
/// logical complement).
#[derive(Clone, Copy, Debug, Default, Eq, Hash, PartialEq)]
pub struct CausalMaskValidation;

impl ValidationOperation for CausalMaskValidation {
    type Attributes = MaskOutput;

    fn contract() -> OperationContract {
        OperationContract::new("causal_mask_int", "1.0.0")
            .shape_grammar("causal_mask")
            .output_arity(1)
            .dtypes(NUMERIC)
            .devices(CPU)
            .derivative_order(0)
            .failure(FailureBehavior::ContentTotal)
            .numerics(Numerics::STRICT)
    }

    fn candidate(output: &MaskOutput, inputs: &[Tensor]) -> Result<Vec<Tensor>, ValidationError> {
        let [rows, columns, scores] = inputs else {
            return Err(arity(
                "causal_mask_int",
                "positions of rows and columns and scores",
            ));
        };

        let operation = crate::contract::operation_error;
        let (row_count, column_count) = (rows.numel(), columns.numel());
        let visible = columns
            .reshape(&[1, column_count])
            .and_then(|columns| columns.le(&rows.reshape(&[row_count, 1])?))
            .map_err(operation)?;

        if *output == MaskOutput::Visible {
            return Ok(vec![visible]);
        }

        let hidden = visible.logical_not().map_err(operation)?;
        let mut filled = scores.clone();
        filled
            .masked_fill_(&hidden, f32::NEG_INFINITY)
            .map_err(operation)?;

        Ok(vec![filled])
    }
}

const POW_INTEGERS: &[&str] = &[
    "i8", "i16", "i32", "i64", "u8", "u16", "u32", "u64", "i128", "u128",
];
const POW_SCALAR_DTYPES: &[&str] = &[
    "bool", "i8", "i16", "i32", "i64", "u8", "u16", "u32", "u64", "i128", "u128",
];

/// Same-dtype integer `pow` (wrapping exponentiation; Bool is refused).
#[derive(Clone, Copy, Debug, Default, Eq, Hash, PartialEq)]
pub struct PowIntValidation;

impl ValidationOperation for PowIntValidation {
    type Attributes = ();

    fn contract() -> OperationContract {
        OperationContract::new("pow_int", "1.0.0")
            .reference("torch.pow.Tensor_Tensor@2.14.0")
            .shape_grammar("numpy_broadcast")
            .output_arity(1)
            .dtypes(POW_INTEGERS)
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
            return Err(arity("pow_int", "two inputs"));
        };
        single_output(left.pow(right))
    }
}

/// Wrapped-scalar power of an integer tensor; the wire attributes retain the scalar class.
#[derive(Clone, Copy, Debug, Default, Eq, Hash, PartialEq)]
pub struct PowScalarIntValidation;

impl ValidationOperation for PowScalarIntValidation {
    type Attributes = train_station::tensor::ScalarRhs;

    fn contract() -> OperationContract {
        OperationContract::new("pow_scalar_int", "1.0.0")
            .reference("torch.pow.Tensor_Scalar@2.14.0")
            .shape_grammar("same_shape")
            .output_arity(1)
            .dtypes(POW_SCALAR_DTYPES)
            .devices(CPU)
            .derivative_order(0)
            .failure(FailureBehavior::ContentTotal)
            .numerics(Numerics::STRICT)
    }

    fn candidate(
        attributes: &Self::Attributes,
        inputs: &[Tensor],
    ) -> Result<Vec<Tensor>, ValidationError> {
        let [base] = inputs else {
            return Err(arity("pow_scalar_int", "one input"));
        };
        single_output(base.pow_scalar(*attributes))
    }
}
