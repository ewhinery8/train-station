//! F64 family contracts: the same candidate calls as the F32 seeds on F64 (and mixed) operands.
//!
//! The family names carry the dtype so the F32 matrix stays untouched. The reference recipe
//! is the dtype-agnostic LibTorch recipe of the base operation (`RecipeId::from_contract`).

use train_station::operation::{FailureBehavior, Numerics};
use train_station::ops::ClampBounds;
use train_station::{F64_DTYPE, GeluApproximation, Tensor};

use crate::ValidationError;
use crate::contract::{CPU, arity, single_output};
use crate::contract::{OperationContract, ValidationOperation};

const FLOATS: &[&str] = &["f32", "f64"];

macro_rules! binary_f64 {
    ($ty:ident, $name:literal, $method:ident, $reference:literal, $failure:expr) => {
        #[doc = concat!("F64 and mixed F32/F64 `", $name, "` (the F32 seed contract on wider operands).")]
        #[derive(Clone, Copy, Debug, Default, Eq, Hash, PartialEq)]
        pub struct $ty;

        impl ValidationOperation for $ty {
            type Attributes = ();

            fn contract() -> OperationContract {
                OperationContract::new($name, "1.0.0")
                    .reference($reference)
                    .shape_grammar("numpy_broadcast")
                    .output_arity(1)
                    .dtypes(FLOATS)
                    .devices(CPU)
                    .derivative_order(1)
                    .failure($failure)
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

binary_f64!(
    AddF64Validation,
    "add_f64",
    add,
    "torch.add.native@2.14.0",
    FailureBehavior::ContentTotal
);
binary_f64!(
    SubF64Validation,
    "sub_f64",
    sub,
    "torch.sub.native@2.14.0",
    FailureBehavior::ContentTotal
);
binary_f64!(
    MulF64Validation,
    "mul_f64",
    mul,
    "torch.mul.native@2.14.0",
    FailureBehavior::ContentTotal
);
binary_f64!(
    DivF64Validation,
    "div_f64",
    div,
    "torch.div.native@2.14.0",
    FailureBehavior::ContentTotal
);
binary_f64!(
    Atan2F64Validation,
    "atan2_f64",
    atan2,
    "torch.atan2@2.14.0",
    FailureBehavior::ContentTotal
);
binary_f64!(
    LogAddExpF64Validation,
    "logaddexp_f64",
    logaddexp,
    "torch.logaddexp@2.14.0",
    FailureBehavior::ContentTotal
);

binary_f64!(
    MaximumF64Validation,
    "maximum_f64",
    maximum,
    "torch.maximum@2.14.0",
    FailureBehavior::ContentTotal
);
binary_f64!(
    MinimumF64Validation,
    "minimum_f64",
    minimum,
    "torch.minimum@2.14.0",
    FailureBehavior::ContentTotal
);

/// Broadcast power of two matching F64 operands.
#[derive(Clone, Copy, Debug, Default, Eq, Hash, PartialEq)]
pub struct PowF64Validation;

impl ValidationOperation for PowF64Validation {
    type Attributes = ();

    fn contract() -> OperationContract {
        OperationContract::new("pow_f64", "1.0.0")
            .reference("torch.pow.native@2.14.0")
            .shape_grammar("numpy_broadcast")
            .output_arity(1)
            .dtypes(&["f64"])
            .devices(CPU)
            .derivative_order(1)
            .failure(FailureBehavior::ContentTotal)
            .numerics(Numerics::STRICT)
    }

    fn candidate(_: &(), inputs: &[Tensor]) -> Result<Vec<Tensor>, ValidationError> {
        let [base, exponent] = inputs else {
            return Err(arity("pow_f64", "two inputs"));
        };
        single_output(base.pow(exponent))
    }
}

/// F64 `square`.
#[derive(Clone, Copy, Debug, Default, Eq, Hash, PartialEq)]
pub struct SquareF64Validation;

impl ValidationOperation for SquareF64Validation {
    type Attributes = ();

    fn contract() -> OperationContract {
        OperationContract::new("square_f64", "1.0.0")
            .reference("torch.square.native@2.14.0")
            .shape_grammar("same_shape")
            .output_arity(1)
            .dtypes(FLOATS)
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
            return Err(arity("square_f64", "one input"));
        };
        single_output(input.square())
    }
}

macro_rules! unary_f64 {
    ($ty:ident, $name:literal, $method:ident, $reference:literal) => {
        #[doc = concat!("F64 `", $name, "` (the F32 seed contract on F64 operands).")]
        #[derive(Clone, Copy, Debug, Default, Eq, Hash, PartialEq)]
        pub struct $ty;

        impl ValidationOperation for $ty {
            type Attributes = ();

            fn contract() -> OperationContract {
                OperationContract::new($name, "1.0.0")
                    .reference($reference)
                    .shape_grammar("same_shape")
                    .output_arity(1)
                    .dtypes(FLOATS)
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
                    return Err(arity($name, "one input"));
                };
                single_output(input.$method())
            }
        }
    };
}

macro_rules! attribute_f64 {
    ($ty:ident, $name:literal, $attributes:ty, $reference:literal, |$input:ident, $attr:ident| $call:expr) => {
        #[doc = concat!("F64 `", $name, "` (the F32 seed contract on F64 operands, attributes as the F32 family).")]
        #[derive(Clone, Copy, Debug, Default, Eq, Hash, PartialEq)]
        pub struct $ty;

        impl ValidationOperation for $ty {
            type Attributes = $attributes;

            fn contract() -> OperationContract {
                OperationContract::new($name, "1.0.0")
                    .reference($reference)
                    .shape_grammar("same_shape")
                    .output_arity(1)
                    .dtypes(FLOATS)
                    .devices(CPU)
                    .derivative_order(1)
                    .failure(FailureBehavior::ContentTotal)
                    .numerics(Numerics::STRICT)
            }

            fn candidate(
                $attr: &Self::Attributes,
                inputs: &[Tensor],
            ) -> Result<Vec<Tensor>, ValidationError> {
                let [$input] = inputs else {
                    return Err(arity($name, "one input"));
                };
                single_output($call)
            }
        }
    };
}

attribute_f64!(
    GeluF64Validation,
    "gelu_f64",
    GeluApproximation,
    "torch.nn.functional.gelu@2.14.0",
    |input, attributes| input.gelu(*attributes)
);
attribute_f64!(
    LeakyReluF64Validation,
    "leaky_relu_f64",
    f64,
    "torch.nn.functional.leaky_relu@2.14.0",
    |input, attributes| input.leaky_relu(*attributes)
);
attribute_f64!(
    ClampF64Validation,
    "clamp_f64",
    ClampBounds,
    "torch.clamp@2.14.0",
    |input, attributes| attributes.apply(input)
);
attribute_f64!(
    PowScalarF64Validation,
    "pow_scalar_f64",
    f64,
    "torch.pow.native@2.14.0",
    |input, attributes| input.pow_scalar(*attributes)
);

unary_f64!(AbsF64Validation, "abs_f64", abs, "torch.abs@2.14.0");
unary_f64!(NegF64Validation, "neg_f64", neg, "torch.neg@2.14.0");
unary_f64!(SignF64Validation, "sign_f64", sign, "torch.sign@2.14.0");
unary_f64!(ExpF64Validation, "exp_f64", exp, "torch.exp@2.14.0");
unary_f64!(Exp2F64Validation, "exp2_f64", exp2, "torch.exp2@2.14.0");
unary_f64!(Expm1F64Validation, "expm1_f64", expm1, "torch.expm1@2.14.0");
unary_f64!(LogF64Validation, "log_f64", log, "torch.log@2.14.0");
unary_f64!(Log2F64Validation, "log2_f64", log2, "torch.log2@2.14.0");
unary_f64!(Log10F64Validation, "log10_f64", log10, "torch.log10@2.14.0");
unary_f64!(Log1pF64Validation, "log1p_f64", log1p, "torch.log1p@2.14.0");
unary_f64!(SqrtF64Validation, "sqrt_f64", sqrt, "torch.sqrt@2.14.0");
unary_f64!(RsqrtF64Validation, "rsqrt_f64", rsqrt, "torch.rsqrt@2.14.0");
unary_f64!(
    ReciprocalF64Validation,
    "reciprocal_f64",
    reciprocal,
    "torch.reciprocal@2.14.0"
);
unary_f64!(SinF64Validation, "sin_f64", sin, "torch.sin@2.14.0");
unary_f64!(CosF64Validation, "cos_f64", cos, "torch.cos@2.14.0");
unary_f64!(TanF64Validation, "tan_f64", tan, "torch.tan@2.14.0");
unary_f64!(AsinF64Validation, "asin_f64", asin, "torch.asin@2.14.0");
unary_f64!(AcosF64Validation, "acos_f64", acos, "torch.acos@2.14.0");
unary_f64!(AtanF64Validation, "atan_f64", atan, "torch.atan@2.14.0");
unary_f64!(SinhF64Validation, "sinh_f64", sinh, "torch.sinh@2.14.0");
unary_f64!(CoshF64Validation, "cosh_f64", cosh, "torch.cosh@2.14.0");
unary_f64!(TanhF64Validation, "tanh_f64", tanh, "torch.tanh@2.14.0");
unary_f64!(AsinhF64Validation, "asinh_f64", asinh, "torch.asinh@2.14.0");
unary_f64!(AcoshF64Validation, "acosh_f64", acosh, "torch.acosh@2.14.0");
unary_f64!(AtanhF64Validation, "atanh_f64", atanh, "torch.atanh@2.14.0");
unary_f64!(ErfF64Validation, "erf_f64", erf, "torch.erf@2.14.0");
unary_f64!(ErfcF64Validation, "erfc_f64", erfc, "torch.erfc@2.14.0");
unary_f64!(
    SigmoidF64Validation,
    "sigmoid_f64",
    sigmoid,
    "torch.sigmoid@2.14.0"
);
unary_f64!(SiluF64Validation, "silu_f64", silu, "torch.silu@2.14.0");
unary_f64!(ReluF64Validation, "relu_f64", relu, "torch.relu@2.14.0");

/// F64 full-reduce `sum` (canonical tree with `W = 32`, `B = 512`).
#[derive(Clone, Copy, Debug, Default, Eq, Hash, PartialEq)]
pub struct SumF64Validation;

impl ValidationOperation for SumF64Validation {
    type Attributes = ();

    fn contract() -> OperationContract {
        OperationContract::new("sum_f64", "1.0.0")
            .reference("torch.sum@2.14.0")
            .shape_grammar("full_reduce")
            .output_arity(1)
            .dtypes(FLOATS)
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
            return Err(arity("sum_f64", "one input"));
        };
        single_output(input.sum())
    }
}

/// F64 `matmul` (ascending-K FMA chain). Mixed operands are a Dtype error: matmul has no promotion.
#[derive(Clone, Copy, Debug, Default, Eq, Hash, PartialEq)]
pub struct MatmulF64Validation;

impl ValidationOperation for MatmulF64Validation {
    type Attributes = ();

    fn contract() -> OperationContract {
        OperationContract::new("matmul_f64", "1.0.0")
            .reference("torch.matmul.native@2.14.0")
            .shape_grammar("matmul_batch_broadcast")
            .output_arity(1)
            .dtypes(FLOATS)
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
            return Err(arity("matmul_f64", "two inputs"));
        };
        single_output(left.matmul(right))
    }
}

/// F64 `contiguous`: the logical content of the second operand in a fresh packed tensor.
/// The reference recipe is `clone` of that operand, as for the F32 `copy` contract.
#[derive(Clone, Copy, Debug, Default, Eq, Hash, PartialEq)]
pub struct CopyF64Validation;

impl ValidationOperation for CopyF64Validation {
    type Attributes = ();

    fn contract() -> OperationContract {
        OperationContract::new("copy_f64", "1.0.0")
            .reference("torch.Tensor.contiguous.native@2.14.0")
            .shape_grammar("same_shape")
            .output_arity(1)
            .dtypes(FLOATS)
            .devices(CPU)
            .derivative_order(1)
            .failure(FailureBehavior::ContentTotal)
            .numerics(Numerics::STRICT)
    }

    fn candidate(
        _attributes: &Self::Attributes,
        inputs: &[Tensor],
    ) -> Result<Vec<Tensor>, ValidationError> {
        let [_, source] = inputs else {
            return Err(arity("copy_f64", "a destination and a source"));
        };
        single_output(source.contiguous())
    }
}

/// `cast` F32 to F64: exact widening.
#[derive(Clone, Copy, Debug, Default, Eq, Hash, PartialEq)]
pub struct CastF32ToF64Validation;

impl ValidationOperation for CastF32ToF64Validation {
    type Attributes = ();

    fn contract() -> OperationContract {
        OperationContract::new("cast_f32_to_f64", "1.0.0")
            .reference("torch.Tensor.to.float64@2.14.0")
            .shape_grammar("same_shape")
            .output_arity(1)
            .dtypes(FLOATS)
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
            return Err(arity("cast_f32_to_f64", "one input"));
        };
        single_output(input.cast(&F64_DTYPE))
    }
}

/// `cast` F64 to F32: round to nearest even, overflow to infinity.
#[derive(Clone, Copy, Debug, Default, Eq, Hash, PartialEq)]
pub struct CastF64ToF32Validation;

impl ValidationOperation for CastF64ToF32Validation {
    type Attributes = ();

    fn contract() -> OperationContract {
        OperationContract::new("cast_f64_to_f32", "1.0.0")
            .reference("torch.Tensor.to.float32@2.14.0")
            .shape_grammar("same_shape")
            .output_arity(1)
            .dtypes(FLOATS)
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
            return Err(arity("cast_f64_to_f32", "one input"));
        };
        single_output(input.cast(&train_station::F32_DTYPE))
    }
}

macro_rules! reduction_f64 {
    ($type:ident, $family:literal, $method:ident, $attributes:ty, $reference:literal) => {
        #[doc = concat!("F64 `", stringify!($method), "` with the existing reduction options.")]
        #[derive(Clone, Copy, Debug, Default, Eq, Hash, PartialEq)]
        pub struct $type;

        impl ValidationOperation for $type {
            type Attributes = $attributes;

            fn contract() -> OperationContract {
                OperationContract::new($family, "1.0.0")
                    .reference($reference)
                    .shape_grammar("reduce_axes")
                    .output_arity(1)
                    .dtypes(&["f64"])
                    .devices(CPU)
                    .derivative_order(1)
                    .failure(FailureBehavior::ContentTotal)
                    .numerics(Numerics::STRICT)
            }

            fn candidate(
                options: &Self::Attributes,
                inputs: &[Tensor],
            ) -> Result<Vec<Tensor>, ValidationError> {
                let [input] = inputs else {
                    return Err(arity($family, "one input"));
                };
                single_output(input.$method(options))
            }
        }
    };
}

reduction_f64!(
    VarF64Validation,
    "var_f64",
    var_dims,
    train_station::VarOptions,
    "torch.var.correction@2.14.0"
);
reduction_f64!(
    StdF64Validation,
    "std_f64",
    std_dims,
    train_station::VarOptions,
    "torch.std.correction@2.14.0"
);

reduction_f64!(
    NormF64Validation,
    "norm_f64",
    norm_dims,
    train_station::NormOptions,
    "torch.norm.ScalarOpt_dim@2.14.0"
);

reduction_f64!(
    LogSumExpF64Validation,
    "logsumexp_f64",
    logsumexp_dims,
    train_station::ReduceOptions,
    "torch.logsumexp@2.14.0"
);
