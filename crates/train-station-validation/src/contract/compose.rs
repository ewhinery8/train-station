//! Stack, concatenate, select, unfold, compact, and basic-index adapters.

use train_station::operation::{FailureBehavior, Numerics};
use train_station::{IndexSpec, Tensor, Unfold};

use crate::contract::CPU;
use crate::contract::{OperationContract, ValidationOperation, single_output};
use crate::{ValidationError, ValidationErrorKind};

fn axis_dim(dim: i64) -> Result<isize, ValidationError> {
    isize::try_from(dim)
        .map_err(|_| ValidationError::new(ValidationErrorKind::Setup, "axis does not fit isize"))
}

const JOIN_DTYPES: &[&str] = &[
    "f32", "bool", "i64", "i8", "u8", "i16", "u16", "i32", "u32", "u64", "i128", "u128", "f64",
    "f16", "bf16", "c64", "c128",
];

/// `Tensor::stack`. Equal shapes; a new axis. No broadcast.
#[derive(Clone, Copy, Debug, Default, Eq, Hash, PartialEq)]
pub struct StackValidation;

impl ValidationOperation for StackValidation {
    type Attributes = i64;

    fn contract() -> OperationContract {
        OperationContract::new("stack", "1.0.0")
            .reference("torch.stack@2.14.0")
            .shape_grammar("equal_shapes")
            .output_arity(1)
            .dtypes(JOIN_DTYPES)
            .devices(CPU)
            .derivative_order(1)
            .failure(FailureBehavior::ContentTotal)
            .numerics(Numerics::STRICT)
    }

    fn candidate(dim: &i64, inputs: &[Tensor]) -> Result<Vec<Tensor>, ValidationError> {
        let borrowed: Vec<&Tensor> = inputs.iter().collect();
        let dim = isize::try_from(*dim).map_err(|_| {
            ValidationError::new(ValidationErrorKind::Setup, "stack dim does not fit isize")
        })?;
        single_output(Tensor::stack(&borrowed, dim))
    }
}

/// `Tensor::concatenate`. Ranks match; only the joined axis may differ.
#[derive(Clone, Copy, Debug, Default, Eq, Hash, PartialEq)]
pub struct ConcatenateValidation;

impl ValidationOperation for ConcatenateValidation {
    type Attributes = i64;

    fn contract() -> OperationContract {
        OperationContract::new("concatenate", "1.0.0")
            .reference("torch.cat@2.14.0")
            .shape_grammar("equal_rank_except_axis")
            .output_arity(1)
            .dtypes(JOIN_DTYPES)
            .devices(CPU)
            .derivative_order(1)
            .failure(FailureBehavior::ContentTotal)
            .numerics(Numerics::STRICT)
    }

    fn candidate(dim: &i64, inputs: &[Tensor]) -> Result<Vec<Tensor>, ValidationError> {
        let borrowed: Vec<&Tensor> = inputs.iter().collect();
        let dim = isize::try_from(*dim).map_err(|_| {
            ValidationError::new(
                ValidationErrorKind::Setup,
                "concatenate dim does not fit isize",
            )
        })?;
        single_output(Tensor::concatenate(&borrowed, dim))
    }
}

/// Axis and index for [`SelectValidation`].
#[derive(Clone, Copy, Debug, Eq, Hash, PartialEq)]
pub struct SelectWords {
    pub dim: i64,
    pub index: i64,
}

/// `Tensor::select`. A view that drops one axis.
#[derive(Clone, Copy, Debug, Default, Eq, Hash, PartialEq)]
pub struct SelectValidation;

impl ValidationOperation for SelectValidation {
    type Attributes = SelectWords;

    fn contract() -> OperationContract {
        OperationContract::new("select", "1.0.0")
            .reference("torch.select@2.14.0")
            .shape_grammar("drop_axis")
            .output_arity(1)
            .dtypes(JOIN_DTYPES)
            .devices(CPU)
            .derivative_order(1)
            .failure(FailureBehavior::ContentTotal)
            .numerics(Numerics::STRICT)
    }

    fn candidate(words: &SelectWords, inputs: &[Tensor]) -> Result<Vec<Tensor>, ValidationError> {
        let [input] = inputs else {
            return Err(ValidationError::new(
                ValidationErrorKind::Setup,
                "select requires one input",
            ));
        };
        single_output(input.select(axis_dim(words.dim)?, words.index))
    }
}

/// Window spec for [`UnfoldValidation`].
#[derive(Clone, Copy, Debug, Eq, Hash, PartialEq)]
pub struct UnfoldWords {
    pub dim: i64,
    pub size: i64,
    pub step: i64,
}

/// `Tensor::unfold`. Overlapping windows; the adjoint scatter-adds.
#[derive(Clone, Copy, Debug, Default, Eq, Hash, PartialEq)]
pub struct UnfoldValidation;

impl ValidationOperation for UnfoldValidation {
    type Attributes = UnfoldWords;

    fn contract() -> OperationContract {
        OperationContract::new("unfold", "1.0.0")
            .reference("torch.Tensor.unfold@2.14.0")
            .shape_grammar("strided_windows")
            .output_arity(1)
            .dtypes(JOIN_DTYPES)
            .devices(CPU)
            .derivative_order(1)
            .failure(FailureBehavior::ContentTotal)
            .numerics(Numerics::STRICT)
    }

    fn candidate(words: &UnfoldWords, inputs: &[Tensor]) -> Result<Vec<Tensor>, ValidationError> {
        let [input] = inputs else {
            return Err(ValidationError::new(
                ValidationErrorKind::Setup,
                "unfold requires one input",
            ));
        };

        let size = usize::try_from(words.size).map_err(|_| {
            ValidationError::new(ValidationErrorKind::Setup, "unfold size is negative")
        })?;
        let step = usize::try_from(words.step).map_err(|_| {
            ValidationError::new(ValidationErrorKind::Setup, "unfold step is negative")
        })?;

        single_output(input.unfold(Unfold::new(axis_dim(words.dim)?, size, step)))
    }
}

/// `Tensor::compact`. Fresh exact-size packed copy. No LibTorch twin.
#[derive(Clone, Copy, Debug, Default, Eq, Hash, PartialEq)]
pub struct CompactValidation;

impl ValidationOperation for CompactValidation {
    type Attributes = ();

    fn contract() -> OperationContract {
        OperationContract::new("compact", "1.0.0")
            .shape_grammar("same_shape")
            .output_arity(1)
            .dtypes(JOIN_DTYPES)
            .devices(CPU)
            .derivative_order(1)
            .failure(FailureBehavior::ContentTotal)
            .numerics(Numerics::STRICT)
    }

    fn candidate(_attributes: &(), inputs: &[Tensor]) -> Result<Vec<Tensor>, ValidationError> {
        let [input] = inputs else {
            return Err(ValidationError::new(
                ValidationErrorKind::Setup,
                "compact requires one input",
            ));
        };
        single_output(input.compact())
    }
}

/// Basic index specs. `i64::MIN` in a slice endpoint means the endpoint was omitted.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct IndexWords {
    pub specs: Vec<IndexSpec>,
}

/// `Tensor::index`. Integer, slice, ellipsis, and newaxis. No mask or tensor gather.
#[derive(Clone, Copy, Debug, Default, Eq, Hash, PartialEq)]
pub struct IndexValidation;

impl ValidationOperation for IndexValidation {
    type Attributes = IndexWords;

    fn contract() -> OperationContract {
        OperationContract::new("index", "1.0.0")
            .reference("torch.Tensor.__getitem__@2.14.0")
            .shape_grammar("basic_index")
            .output_arity(1)
            .dtypes(JOIN_DTYPES)
            .devices(CPU)
            .derivative_order(1)
            .failure(FailureBehavior::ContentTotal)
            .numerics(Numerics::STRICT)
    }

    fn candidate(words: &IndexWords, inputs: &[Tensor]) -> Result<Vec<Tensor>, ValidationError> {
        let [input] = inputs else {
            return Err(ValidationError::new(
                ValidationErrorKind::Setup,
                "index requires one input",
            ));
        };
        single_output(input.index(&words.specs))
    }
}

/// `Tensor::set_index_`. Snapshot assignment over every dtype. F32 leaves are lifted by an
/// identity add; every other dtype is packed by `compact()`, which keeps a tracked destination
/// in the graph so the base and value gradients are observed.
#[derive(Clone, Copy, Debug, Default, Eq, Hash, PartialEq)]
pub struct SetIndexValidation;

impl ValidationOperation for SetIndexValidation {
    type Attributes = IndexWords;

    fn contract() -> OperationContract {
        OperationContract::new("set_index", "1.0.0")
            .reference("torch.Tensor.__setitem__@2.14.0")
            .shape_grammar("indexed_assignment")
            .output_arity(1)
            .dtypes(JOIN_DTYPES)
            .devices(CPU)
            .derivative_order(1)
            .failure(FailureBehavior::ContentTotal)
            .numerics(Numerics::STRICT)
    }

    fn candidate(words: &IndexWords, inputs: &[Tensor]) -> Result<Vec<Tensor>, ValidationError> {
        let [dest, value] = inputs else {
            return Err(ValidationError::new(
                ValidationErrorKind::Setup,
                "set_index requires dest and value",
            ));
        };

        let mut dest = if dest.dtype().name() == "f32" {
            let zeros = Tensor::zeros(dest.shape()).map_err(crate::contract::operation_error)?;
            dest.add(&zeros).map_err(crate::contract::operation_error)?
        } else {
            dest.compact().map_err(crate::contract::operation_error)?
        };

        dest.set_index_(&words.specs, value)
            .map_err(crate::contract::operation_error)?;

        Ok(vec![dest])
    }
}
