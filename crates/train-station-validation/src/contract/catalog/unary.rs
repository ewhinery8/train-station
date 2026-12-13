//! F32 unary math contracts. Content-fallible families reject out-of-domain elements.

use train_station::Tensor;
use train_station::operation::{FailureBehavior, Numerics};

use crate::contract::{CPU, F32};
use crate::contract::{OperationContract, ValidationOperation, single_output};
use crate::{ValidationError, ValidationErrorKind};

macro_rules! unary_validation {
    ($ty:ident, $name:literal, $method:ident, $torch:literal, $fail:ident) => {
        #[derive(Clone, Copy, Debug, Default, Eq, Hash, PartialEq)]
        pub struct $ty;
        impl ValidationOperation for $ty {
            type Attributes = ();
            fn contract() -> OperationContract {
                OperationContract::new($name, "1.0.0")
                    .reference($torch)
                    .shape_grammar("same_shape")
                    .output_arity(1)
                    .dtypes(F32)
                    .devices(CPU)
                    .derivative_order(1)
                    .failure(FailureBehavior::$fail)
                    .numerics(Numerics::STRICT)
            }

            fn candidate(
                _attributes: &Self::Attributes,
                inputs: &[Tensor],
            ) -> Result<Vec<Tensor>, ValidationError> {
                let [input] = inputs else {
                    return Err(ValidationError::new(
                        ValidationErrorKind::Setup,
                        concat!($name, " requires one input"),
                    ));
                };
                single_output(input.$method())
            }
        }
    };
}

unary_validation!(ExpValidation, "exp", exp, "torch.exp@2.14.0", ContentTotal);
unary_validation!(
    Exp2Validation,
    "exp2",
    exp2,
    "torch.exp2@2.14.0",
    ContentTotal
);
unary_validation!(
    Expm1Validation,
    "expm1",
    expm1,
    "torch.expm1@2.14.0",
    ContentTotal
);
unary_validation!(LogValidation, "log", log, "torch.log@2.14.0", ContentTotal);
unary_validation!(
    Log2Validation,
    "log2",
    log2,
    "torch.log2@2.14.0",
    ContentTotal
);
unary_validation!(
    Log10Validation,
    "log10",
    log10,
    "torch.log10@2.14.0",
    ContentTotal
);
unary_validation!(
    Log1pValidation,
    "log1p",
    log1p,
    "torch.log1p@2.14.0",
    ContentTotal
);
unary_validation!(
    SqrtValidation,
    "sqrt",
    sqrt,
    "torch.sqrt@2.14.0",
    ContentTotal
);
unary_validation!(
    RsqrtValidation,
    "rsqrt",
    rsqrt,
    "torch.rsqrt@2.14.0",
    ContentTotal
);
unary_validation!(
    ReciprocalValidation,
    "reciprocal",
    reciprocal,
    "torch.reciprocal@2.14.0",
    ContentTotal
);
unary_validation!(AbsValidation, "abs", abs, "torch.abs@2.14.0", ContentTotal);
unary_validation!(NegValidation, "neg", neg, "torch.neg@2.14.0", ContentTotal);
unary_validation!(
    SignValidation,
    "sign",
    sign,
    "torch.sign@2.14.0",
    ContentTotal
);

unary_validation!(SinValidation, "sin", sin, "torch.sin@2.14.0", ContentTotal);
unary_validation!(CosValidation, "cos", cos, "torch.cos@2.14.0", ContentTotal);
unary_validation!(TanValidation, "tan", tan, "torch.tan@2.14.0", ContentTotal);
unary_validation!(
    AsinValidation,
    "asin",
    asin,
    "torch.asin@2.14.0",
    ContentTotal
);
unary_validation!(
    AcosValidation,
    "acos",
    acos,
    "torch.acos@2.14.0",
    ContentTotal
);
unary_validation!(
    AtanValidation,
    "atan",
    atan,
    "torch.atan@2.14.0",
    ContentTotal
);
unary_validation!(
    SinhValidation,
    "sinh",
    sinh,
    "torch.sinh@2.14.0",
    ContentTotal
);
unary_validation!(
    CoshValidation,
    "cosh",
    cosh,
    "torch.cosh@2.14.0",
    ContentTotal
);
unary_validation!(
    TanhValidation,
    "tanh",
    tanh,
    "torch.tanh@2.14.0",
    ContentTotal
);
unary_validation!(
    AsinhValidation,
    "asinh",
    asinh,
    "torch.asinh@2.14.0",
    ContentTotal
);
unary_validation!(
    AcoshValidation,
    "acosh",
    acosh,
    "torch.acosh@2.14.0",
    ContentTotal
);
unary_validation!(
    AtanhValidation,
    "atanh",
    atanh,
    "torch.atanh@2.14.0",
    ContentTotal
);
unary_validation!(
    ReluValidation,
    "relu",
    relu,
    "torch.relu@2.14.0",
    ContentTotal
);
unary_validation!(
    SigmoidValidation,
    "sigmoid",
    sigmoid,
    "torch.sigmoid@2.14.0",
    ContentTotal
);
unary_validation!(
    SiluValidation,
    "silu",
    silu,
    "torch.nn.functional.silu@2.14.0",
    ContentTotal
);
unary_validation!(ErfValidation, "erf", erf, "torch.erf@2.14.0", ContentTotal);
unary_validation!(
    ErfcValidation,
    "erfc",
    erfc,
    "torch.erfc@2.14.0",
    ContentTotal
);
