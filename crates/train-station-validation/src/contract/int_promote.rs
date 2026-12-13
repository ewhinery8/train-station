//! Integer and Bool promotion to F32 for real math families.

use train_station::Tensor;
use train_station::operation::{FailureBehavior, Numerics};

use crate::ValidationError;
use crate::contract::{CPU, OperationContract, ValidationOperation, arity, single_output};

const INPUT_DTYPES: &[&str] = &[
    "bool", "i8", "u8", "i16", "u16", "i32", "u32", "i64", "u64", "i128", "u128",
];

macro_rules! promoted_unary {
    ($ty:ident, $name:literal, $method:ident) => {
        #[doc = concat!("Integer and Bool `", stringify!($method), "`, promoted to F32 in the load.")]
        #[derive(Clone, Copy, Debug, Default, Eq, Hash, PartialEq)]
        pub struct $ty;

        impl ValidationOperation for $ty {
            type Attributes = ();

            fn contract() -> OperationContract {
                OperationContract::new($name, "1.0.0")
                    .reference(concat!("torch.", stringify!($method), ".native@2.14.0"))
                    .shape_grammar("same_shape")
                    .output_arity(1)
                    .dtypes(INPUT_DTYPES)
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
                single_output(input.$method())
            }
        }
    };
}

promoted_unary!(SqrtIntValidation, "sqrt_int", sqrt);
promoted_unary!(RsqrtIntValidation, "rsqrt_int", rsqrt);
promoted_unary!(ExpIntValidation, "exp_int", exp);
promoted_unary!(Exp2IntValidation, "exp2_int", exp2);
promoted_unary!(Expm1IntValidation, "expm1_int", expm1);
promoted_unary!(LogIntValidation, "log_int", log);
promoted_unary!(Log2IntValidation, "log2_int", log2);
promoted_unary!(Log10IntValidation, "log10_int", log10);
promoted_unary!(Log1pIntValidation, "log1p_int", log1p);

promoted_unary!(SinIntValidation, "sin_int", sin);
promoted_unary!(CosIntValidation, "cos_int", cos);
promoted_unary!(TanIntValidation, "tan_int", tan);
promoted_unary!(AsinIntValidation, "asin_int", asin);
promoted_unary!(AcosIntValidation, "acos_int", acos);
promoted_unary!(AtanIntValidation, "atan_int", atan);
promoted_unary!(SinhIntValidation, "sinh_int", sinh);
promoted_unary!(CoshIntValidation, "cosh_int", cosh);
promoted_unary!(TanhIntValidation, "tanh_int", tanh);
promoted_unary!(AsinhIntValidation, "asinh_int", asinh);
promoted_unary!(AcoshIntValidation, "acosh_int", acosh);
promoted_unary!(AtanhIntValidation, "atanh_int", atanh);
promoted_unary!(ErfIntValidation, "erf_int", erf);
promoted_unary!(ErfcIntValidation, "erfc_int", erfc);
promoted_unary!(SigmoidIntValidation, "sigmoid_int", sigmoid);

macro_rules! promoted_binary {
    ($ty:ident, $name:literal, $method:ident) => {
        #[doc = concat!("Integer and Bool `", stringify!($method), "`, promoted to F32 in the load.")]
        #[derive(Clone, Copy, Debug, Default, Eq, Hash, PartialEq)]
        pub struct $ty;

        impl ValidationOperation for $ty {
            type Attributes = ();

            fn contract() -> OperationContract {
                OperationContract::new($name, "1.0.0")
                    .reference(concat!("torch.", stringify!($method), ".native@2.14.0"))
                    .shape_grammar("numpy_broadcast")
                    .output_arity(1)
                    .dtypes(INPUT_DTYPES)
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
                    return Err(arity($name, "two inputs"));
                };
                single_output(left.$method(right))
            }
        }
    };
}

promoted_binary!(Atan2IntValidation, "atan2_int", atan2);
promoted_binary!(LogAddExpIntValidation, "logaddexp_int", logaddexp);
