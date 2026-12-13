//! `gather`, `index_select`, `masked_select` and `masked_fill_` adapters.
//!
//! Indices are I32/I64 and masks are Bool, without gradient edges. Gather and
//! index-select and the masked operations preserve all 17 value dtypes.

use train_station::Tensor;
use train_station::operation::{FailureBehavior, Numerics};
use train_station::ops::MaskedFill;

use crate::contract::CPU;
use crate::contract::{OperationContract, ValidationOperation, single_output};
use crate::{ValidationError, ValidationErrorKind};

use crate::contract::int::NUMERIC;

fn axis_dim(dim: i64) -> Result<isize, ValidationError> {
    isize::try_from(dim)
        .map_err(|_| ValidationError::new(ValidationErrorKind::Setup, "axis does not fit isize"))
}

fn pair<'a>(
    inputs: &'a [Tensor],
    name: &'static str,
) -> Result<(&'a Tensor, &'a Tensor), ValidationError> {
    let [source, data] = inputs else {
        return Err(ValidationError::new(
            ValidationErrorKind::Setup,
            format!("{name} requires a source and its index or mask"),
        ));
    };
    Ok((source, data))
}

/// `Tensor::gather`. The index has its own shape; the result takes it.
#[derive(Clone, Copy, Debug, Default, Eq, Hash, PartialEq)]
pub struct GatherValidation;

impl ValidationOperation for GatherValidation {
    type Attributes = i64;

    fn contract() -> OperationContract {
        OperationContract::new("gather", "1.0.0")
            .reference("torch.gather@2.14.0")
            .shape_grammar("index_shaped")
            .output_arity(1)
            .dtypes(NUMERIC)
            .devices(CPU)
            .derivative_order(1)
            .failure(FailureBehavior::ContentFallible)
            .numerics(Numerics::STRICT)
    }

    fn candidate(dim: &i64, inputs: &[Tensor]) -> Result<Vec<Tensor>, ValidationError> {
        let (source, index) = pair(inputs, "gather")?;
        single_output(source.gather(axis_dim(*dim)?, index))
    }
}

/// `Tensor::index_select`. A vector index along one axis.
#[derive(Clone, Copy, Debug, Default, Eq, Hash, PartialEq)]
pub struct IndexSelectValidation;

impl ValidationOperation for IndexSelectValidation {
    type Attributes = i64;

    fn contract() -> OperationContract {
        OperationContract::new("index_select", "1.0.0")
            .reference("torch.index_select@2.14.0")
            .shape_grammar("axis_resized")
            .output_arity(1)
            .dtypes(NUMERIC)
            .devices(CPU)
            .derivative_order(1)
            .failure(FailureBehavior::ContentFallible)
            .numerics(Numerics::STRICT)
    }

    fn candidate(dim: &i64, inputs: &[Tensor]) -> Result<Vec<Tensor>, ValidationError> {
        let (source, index) = pair(inputs, "index_select")?;
        single_output(source.index_select(axis_dim(*dim)?, index))
    }
}

/// `Tensor::masked_select`. The count of true elements fixes a rank-1 length.
#[derive(Clone, Copy, Debug, Default, Eq, Hash, PartialEq)]
pub struct MaskedSelectValidation;

impl ValidationOperation for MaskedSelectValidation {
    type Attributes = ();

    fn contract() -> OperationContract {
        OperationContract::new("masked_select", "1.0.0")
            .reference("torch.masked_select@2.14.0")
            .shape_grammar("data_dependent_vector")
            .output_arity(1)
            .dtypes(NUMERIC)
            .devices(CPU)
            .derivative_order(1)
            .failure(FailureBehavior::ContentFallible)
            .numerics(Numerics::STRICT)
    }

    fn candidate(_attributes: &(), inputs: &[Tensor]) -> Result<Vec<Tensor>, ValidationError> {
        let (source, mask) = pair(inputs, "masked_select")?;
        single_output(source.masked_select(mask))
    }
}

/// The functional `masked_fill_`: `Tensor::masked_fill_` rebinds a handle to this
/// operation's result, and a requires-grad leaf cannot be rebound, so the
/// harness applies the operation itself, as `FillValidation` does for `fill_`.
/// The in-place wrapper (snapshot, aliases, atomicity, the leaf error) is checked
/// by the library's own tests.
#[derive(Clone, Copy, Debug, Default, Eq, Hash, PartialEq)]
pub struct MaskedFillValidation;

impl ValidationOperation for MaskedFillValidation {
    type Attributes = f32;

    fn contract() -> OperationContract {
        OperationContract::new("masked_fill", "1.0.0")
            .reference("torch.Tensor.masked_fill_@2.14.0")
            .shape_grammar("mask_expands_to_self")
            .output_arity(1)
            .dtypes(NUMERIC)
            .devices(CPU)
            .derivative_order(1)
            .failure(FailureBehavior::ContentTotal)
            .numerics(Numerics::STRICT)
    }

    fn candidate(value: &f32, inputs: &[Tensor]) -> Result<Vec<Tensor>, ValidationError> {
        let (dest, mask) = pair(inputs, "masked_fill")?;
        single_output(dest.apply_inputs(MaskedFill::new(*value), &[mask]))
    }
}
