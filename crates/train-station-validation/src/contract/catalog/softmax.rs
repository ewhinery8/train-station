//! F64 row-normalization contracts using the unchanged signed-axis ABI.

use train_station::Tensor;
use train_station::operation::{FailureBehavior, Numerics};

use crate::ValidationError;
use crate::contract::{CPU, OperationContract, ValidationOperation, arity, single_output};

macro_rules! row_validation {
    ($type:ident, $family:literal, $method:ident, $reference:literal) => {
        #[doc = concat!("F64 `", stringify!($method), "` with a signed axis.")]
        #[derive(Clone, Copy, Debug, Default, Eq, Hash, PartialEq)]
        pub struct $type;

        impl ValidationOperation for $type {
            type Attributes = i64;

            fn contract() -> OperationContract {
                OperationContract::new($family, "1.0.0")
                    .reference($reference)
                    .shape_grammar("same_shape")
                    .output_arity(1)
                    .dtypes(&["f64"])
                    .devices(CPU)
                    .derivative_order(1)
                    .failure(FailureBehavior::ContentTotal)
                    .numerics(Numerics::STRICT)
            }

            fn candidate(axis: &i64, inputs: &[Tensor]) -> Result<Vec<Tensor>, ValidationError> {
                let [input] = inputs else {
                    return Err(arity($family, "one input"));
                };
                let axis = isize::try_from(*axis)
                    .map_err(|_| ValidationError::setup("softmax axis does not fit isize"))?;
                single_output(input.$method(axis))
            }
        }
    };
}

row_validation!(
    SoftmaxF64Validation,
    "softmax_f64",
    softmax,
    "torch.softmax@2.14.0"
);
row_validation!(
    LogSoftmaxF64Validation,
    "log_softmax_f64",
    log_softmax,
    "torch.log_softmax@2.14.0"
);
