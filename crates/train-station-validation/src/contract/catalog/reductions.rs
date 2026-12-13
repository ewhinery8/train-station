//! Dim reductions. Attributes are [`train_station::ReduceOptions`] bytes.

use train_station::operation::{FailureBehavior, Numerics};
use train_station::ops::{All, Any};
use train_station::{ReduceOptions, Tensor};

use crate::contract::{CPU, F32};
use crate::contract::{OperationContract, ValidationOperation, operation_error, single_output};
use crate::{ValidationError, ValidationErrorKind};

const COMPLEX_REDUCTIONS: &[&str] = &["f32", "c64", "c128"];
const REAL_FLOATS: &[&str] = &["f32", "f64", "f16", "bf16"];

/// Every ordered dtype: the four real floats, Bool and the ten integers.
const ORDERED_DTYPES: &[&str] = &[
    "f32", "f64", "f16", "bf16", "bool", "i8", "u8", "i16", "u16", "i32", "u32", "i64", "u64",
    "i128", "u128",
];

fn one<'a>(name: &str, inputs: &'a [Tensor]) -> Result<&'a Tensor, ValidationError> {
    let [input] = inputs else {
        return Err(ValidationError::new(
            ValidationErrorKind::Setup,
            format!("{name} requires one input"),
        ));
    };
    Ok(input)
}

fn contract(name: &'static str, reference: &'static str) -> OperationContract {
    OperationContract::new(name, "1.0.0")
        .reference(reference)
        .shape_grammar("reduce_axes")
        .output_arity(1)
        .dtypes(if matches!(name, "product" | "mean") {
            COMPLEX_REDUCTIONS
        } else if matches!(name, "min" | "max") {
            ORDERED_DTYPES
        } else if matches!(
            name,
            "cumsum" | "cumprod" | "var" | "std" | "norm" | "logsumexp" | "log_softmax"
        ) {
            REAL_FLOATS
        } else {
            F32
        })
        .devices(CPU)
        .derivative_order(1)
        .failure(FailureBehavior::ContentTotal)
        .numerics(Numerics::STRICT)
}

macro_rules! reduction_validation {
    ($name:ident, $op:literal, $reference:literal, $call:ident) => {
        #[derive(Clone, Copy, Debug, Default, Eq, Hash, PartialEq)]
        pub struct $name;

        impl ValidationOperation for $name {
            type Attributes = ReduceOptions;

            fn contract() -> OperationContract {
                contract($op, $reference)
            }

            fn candidate(
                attributes: &Self::Attributes,
                inputs: &[Tensor],
            ) -> Result<Vec<Tensor>, ValidationError> {
                single_output(one($op, inputs)?.$call(attributes))
            }
        }
    };
}

reduction_validation!(
    SumDimsValidation,
    "sum_dims",
    "torch.sum.dim_IntList@2.14.0",
    sum_dims
);
reduction_validation!(
    ProductValidation,
    "product",
    "torch.prod.dim_int@2.14.0",
    product_dims
);
reduction_validation!(MeanValidation, "mean", "torch.mean.dim@2.14.0", mean_dims);
reduction_validation!(MinValidation, "min", "torch.amin@2.14.0", min_dims);
reduction_validation!(MaxValidation, "max", "torch.amax@2.14.0", max_dims);

const MASK_DTYPES: &[&str] = &[
    "bool", "i8", "u8", "i16", "u16", "i32", "u32", "i64", "u64", "i128", "u128", "f16", "bf16",
    "f32", "f64", "c64", "c128",
];

fn index_contract(name: &'static str, reference: &'static str) -> OperationContract {
    OperationContract::new(name, "1.0.0")
        .reference(reference)
        .shape_grammar("reduce_axes")
        .output_arity(1)
        .dtypes(ORDERED_DTYPES)
        .devices(CPU)
        .derivative_order(0)
        .failure(FailureBehavior::ContentTotal)
        .numerics(Numerics::STRICT)
}

fn mask_contract(name: &'static str, reference: &'static str) -> OperationContract {
    OperationContract::new(name, "1.0.0")
        .reference(reference)
        .shape_grammar("reduce_axes")
        .output_arity(1)
        .dtypes(MASK_DTYPES)
        .devices(CPU)
        .derivative_order(0)
        .failure(FailureBehavior::ContentTotal)
        .numerics(Numerics::STRICT)
}

/// The optional axis of an arg reduction: no axis is the flattened overload.
fn optional_axis(name: &str, options: &ReduceOptions) -> Result<Option<isize>, ValidationError> {
    match options.dims() {
        [] => Ok(None),
        [dim] => Ok(Some(*dim)),
        _ => Err(ValidationError::new(
            ValidationErrorKind::Setup,
            format!("{name} seed must name at most one axis"),
        )),
    }
}

fn one_axis(name: &str, options: &ReduceOptions) -> Result<isize, ValidationError> {
    optional_axis(name, options)?.ok_or_else(|| {
        ValidationError::new(
            ValidationErrorKind::Setup,
            format!("{name} seed must name one axis"),
        )
    })
}

macro_rules! index_validation {
    ($name:ident, $op:literal, $reference:literal, $call:ident) => {
        #[derive(Clone, Copy, Debug, Default, Eq, Hash, PartialEq)]
        pub struct $name;

        impl ValidationOperation for $name {
            type Attributes = ReduceOptions;

            fn contract() -> OperationContract {
                index_contract($op, $reference)
            }

            fn candidate(
                attributes: &Self::Attributes,
                inputs: &[Tensor],
            ) -> Result<Vec<Tensor>, ValidationError> {
                let dim = optional_axis($op, attributes)?;
                single_output(one($op, inputs)?.$call(dim, attributes.keepdim()))
            }
        }
    };
}

macro_rules! mask_validation {
    ($name:ident, $op:literal, $reference:literal, $call:ident) => {
        #[derive(Clone, Copy, Debug, Default, Eq, Hash, PartialEq)]
        pub struct $name;

        impl ValidationOperation for $name {
            type Attributes = ReduceOptions;

            fn contract() -> OperationContract {
                mask_contract($op, $reference)
            }

            fn candidate(
                attributes: &Self::Attributes,
                inputs: &[Tensor],
            ) -> Result<Vec<Tensor>, ValidationError> {
                single_output(one($op, inputs)?.apply($call::new(attributes.clone())))
            }
        }
    };
}

index_validation!(ArgMinValidation, "argmin", "torch.argmin@2.14.0", argmin);
index_validation!(ArgMaxValidation, "argmax", "torch.argmax@2.14.0", argmax);
fn overload_contract(
    name: &'static str,
    reference: &'static str,
    output_arity: usize,
) -> OperationContract {
    OperationContract::new(name, "1.0.0")
        .reference(reference)
        .shape_grammar("reduce_axes")
        .output_arity(output_arity)
        .dtypes(ORDERED_DTYPES)
        .devices(CPU)
        .derivative_order(1)
        .failure(FailureBehavior::ContentTotal)
        .numerics(Numerics::STRICT)
}

macro_rules! paired_validation {
    ($name:ident, $op:literal, $reference:literal, $call:ident) => {
        /// `torch.min(dim)` / `torch.max(dim)`: values then detached first-winner I64 indices.
        #[derive(Clone, Copy, Debug, Default, Eq, Hash, PartialEq)]
        pub struct $name;

        impl ValidationOperation for $name {
            type Attributes = ReduceOptions;

            fn contract() -> OperationContract {
                overload_contract($op, $reference, 2)
            }

            fn candidate(
                attributes: &Self::Attributes,
                inputs: &[Tensor],
            ) -> Result<Vec<Tensor>, ValidationError> {
                let dim = one_axis($op, attributes)?;
                let (values, indices) = one($op, inputs)?
                    .$call(dim, attributes.keepdim())
                    .map_err(operation_error)?;
                Ok(vec![values, indices])
            }
        }
    };
}

macro_rules! full_validation {
    ($name:ident, $op:literal, $reference:literal, $call:ident) => {
        /// Full `torch.min()` / `torch.max()`: ties share the cotangent, unlike `amin`/`amax`.
        /// The mixed-zero forward fixtures keep DIV-full-extrema-zero-sign.
        #[derive(Clone, Copy, Debug, Default, Eq, Hash, PartialEq)]
        pub struct $name;

        impl ValidationOperation for $name {
            type Attributes = ();

            fn contract() -> OperationContract {
                overload_contract($op, $reference, 1)
            }

            fn candidate(_: &(), inputs: &[Tensor]) -> Result<Vec<Tensor>, ValidationError> {
                single_output(one($op, inputs)?.$call())
            }
        }
    };
}

paired_validation!(MinDimValidation, "min_dim", "torch.min.dim@2.14.0", min_dim);
paired_validation!(MaxDimValidation, "max_dim", "torch.max.dim@2.14.0", max_dim);
full_validation!(MinAllValidation, "min_all", "torch.min@2.14.0", min);
full_validation!(MaxAllValidation, "max_all", "torch.max@2.14.0", max);
mask_validation!(AnyValidation, "any", "torch.any@2.14.0", Any);
mask_validation!(AllValidation, "all", "torch.all@2.14.0", All);

macro_rules! typed_validation {
    ($name:ident, $op:literal, $reference:literal, $attr:ty, $body:expr) => {
        #[derive(Clone, Copy, Debug, Default, Eq, Hash, PartialEq)]
        pub struct $name;

        impl ValidationOperation for $name {
            type Attributes = $attr;

            fn contract() -> OperationContract {
                contract($op, $reference)
            }

            fn candidate(
                attributes: &Self::Attributes,
                inputs: &[Tensor],
            ) -> Result<Vec<Tensor>, ValidationError> {
                let input = one($op, inputs)?;
                let call: fn(
                    &Tensor,
                    &Self::Attributes,
                ) -> Result<Tensor, train_station::TensorError> = $body;
                single_output(call(input, attributes))
            }
        }
    };
}

typed_validation!(
    NormValidation,
    "norm",
    "torch.linalg.vector_norm@2.14.0",
    train_station::NormOptions,
    |input, options| input.norm_dims(options)
);
typed_validation!(
    VarValidation,
    "var",
    "torch.var.correction@2.14.0",
    train_station::VarOptions,
    |input, options| input.var_dims(options)
);
typed_validation!(
    StdValidation,
    "std",
    "torch.std.correction@2.14.0",
    train_station::VarOptions,
    |input, options| input.std_dims(options)
);
/// Reduction attributes accepting the original one-axis wire as well as axis lists.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct LogSumExpAttributes(ReduceOptions);

impl LogSumExpAttributes {
    pub fn decode(bytes: &[u8]) -> Result<Self, ValidationError> {
        let options = if bytes.len() == 9 {
            train_station::ops::AxisKeep::decode(bytes)
                .map(|axis| ReduceOptions::new([axis.dim()], axis.keepdim()))
        } else {
            ReduceOptions::decode(bytes)
        };

        options
            .map(Self)
            .map_err(|error| ValidationError::setup(error.to_string()))
    }

    #[inline]
    pub const fn options(&self) -> &ReduceOptions {
        &self.0
    }
}

typed_validation!(
    LogSumExpValidation,
    "logsumexp",
    "torch.logsumexp@2.14.0",
    LogSumExpAttributes,
    |input, attributes| input.logsumexp_dims(attributes.options())
);
typed_validation!(
    LogSoftmaxValidation,
    "log_softmax",
    "torch.log_softmax@2.14.0",
    train_station::AxisOptions,
    |input, axis| input.log_softmax_with(axis)
);
typed_validation!(
    CumSumValidation,
    "cumsum",
    "torch.cumsum@2.14.0",
    train_station::AxisOptions,
    |input, axis| input.cumsum_with(axis)
);
typed_validation!(
    CumProdValidation,
    "cumprod",
    "torch.cumprod@2.14.0",
    train_station::AxisOptions,
    |input, axis| input.cumprod_with(axis)
);

/// Seed full-reduce sum contract. Reference recipe is a string identity only.
#[derive(Clone, Copy, Debug, Default, Eq, Hash, PartialEq)]
pub struct SumValidation;

impl ValidationOperation for SumValidation {
    type Attributes = ();

    fn contract() -> OperationContract {
        OperationContract::new("sum", "1.0.0")
            .reference("torch.sum@2.14.0")
            .shape_grammar("full_reduce")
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
        let [input] = inputs else {
            return Err(ValidationError::new(
                ValidationErrorKind::Setup,
                "sum requires one input",
            ));
        };
        single_output(input.sum())
    }
}
