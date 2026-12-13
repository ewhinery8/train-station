//! `scatter`, `scatter_add` and `masked_scatter_` adapters.
//!
//! The index and the mask are data inputs (an I32 or I64 index and a Bool mask with
//! no gradient edge); the target and the source are the differentiable inputs.
//! `scatter` and `scatter_add` call the functional `Tensor` methods: the in-place
//! forms rebind a handle to the same result, and a requires-grad leaf cannot be
//! rebound, so the harness applies the operation itself, as `MaskedFillValidation`
//! does. The in-place wrappers (snapshot, aliases, atomicity, the leaf error) are
//! checked by the library's own tests.

use train_station::operation::{FailureBehavior, Numerics};
use train_station::ops::MaskedScatter;
use train_station::{Scatter, Tensor};

use crate::contract::CPU;
use crate::contract::{OperationContract, ValidationOperation, single_output};
use crate::{ValidationError, ValidationErrorKind};

fn triple<'a>(
    inputs: &'a [Tensor],
    name: &'static str,
) -> Result<(&'a Tensor, &'a Tensor, &'a Tensor), ValidationError> {
    let [target, data, source] = inputs else {
        return Err(ValidationError::new(
            ValidationErrorKind::Setup,
            format!("{name} requires a target, its index or mask, and a source"),
        ));
    };

    Ok((target, data, source))
}

fn axis_dim(dim: i64) -> Result<isize, ValidationError> {
    isize::try_from(dim)
        .map_err(|_| ValidationError::new(ValidationErrorKind::Setup, "axis does not fit isize"))
}

/// `Tensor::scatter`. The last logical write to a slot wins.
#[derive(Clone, Copy, Debug, Default, Eq, Hash, PartialEq)]
pub struct ScatterValidation;

impl ValidationOperation for ScatterValidation {
    type Attributes = i64;

    fn contract() -> OperationContract {
        OperationContract::new("scatter", "1.0.0")
            .reference("torch.scatter@2.14.0")
            .shape_grammar("target_shaped")
            .output_arity(1)
            .dtypes(crate::contract::int::NUMERIC)
            .devices(CPU)
            .derivative_order(1)
            .failure(FailureBehavior::ContentFallible)
            .numerics(Numerics::STRICT)
    }

    fn candidate(dim: &i64, inputs: &[Tensor]) -> Result<Vec<Tensor>, ValidationError> {
        let (target, index, src) = triple(inputs, "scatter")?;
        single_output(target.scatter(Scatter {
            dim: axis_dim(*dim)?,
            index,
            source: src,
        }))
    }
}

/// `Tensor::scatter_add`. Every write adds, in ascending logical order.
#[derive(Clone, Copy, Debug, Default, Eq, Hash, PartialEq)]
pub struct ScatterAddValidation;

impl ValidationOperation for ScatterAddValidation {
    type Attributes = i64;

    fn contract() -> OperationContract {
        OperationContract::new("scatter_add", "1.0.0")
            .reference("torch.scatter_add@2.14.0")
            .shape_grammar("target_shaped")
            .output_arity(1)
            .dtypes(crate::contract::int::NUMERIC)
            .devices(CPU)
            .derivative_order(1)
            .failure(FailureBehavior::ContentFallible)
            .numerics(Numerics::STRICT)
    }

    fn candidate(dim: &i64, inputs: &[Tensor]) -> Result<Vec<Tensor>, ValidationError> {
        let (target, index, src) = triple(inputs, "scatter_add")?;
        single_output(target.scatter_add(Scatter {
            dim: axis_dim(*dim)?,
            index,
            source: src,
        }))
    }
}

/// The functional `masked_scatter_`: the true positions take consecutive source
/// elements. Like `MaskedFillValidation`, the harness applies the operation
/// itself because the in-place method cannot rebind a requires-grad leaf.
#[derive(Clone, Copy, Debug, Default, Eq, Hash, PartialEq)]
pub struct MaskedScatterValidation;

impl ValidationOperation for MaskedScatterValidation {
    type Attributes = ();

    fn contract() -> OperationContract {
        OperationContract::new("masked_scatter", "1.0.0")
            .reference("torch.Tensor.masked_scatter_@2.14.0")
            .shape_grammar("mask_expands_to_self")
            .output_arity(1)
            .dtypes(crate::contract::int::NUMERIC)
            .devices(CPU)
            .derivative_order(1)
            .failure(FailureBehavior::ContentFallible)
            .numerics(Numerics::STRICT)
    }

    fn candidate(_attributes: &(), inputs: &[Tensor]) -> Result<Vec<Tensor>, ValidationError> {
        let (target, mask, source) = triple(inputs, "masked_scatter")?;
        single_output(target.apply_inputs(MaskedScatter::new(), &[mask, source]))
    }
}
