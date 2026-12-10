//! One selected unbind output, compared with the existing native select recipe.

use train_station::{ErrorKind, Tensor};

use crate::contract::{SelectValidation, SelectWords, ValidationOperation};
use crate::{OperationContract, ValidationError};

#[cfg(test)]
mod tests;

/// A selected `Tensor::iter_axis` item. The attributes match the native select recipe.
#[derive(Clone, Copy, Debug, Default, Eq, PartialEq, Hash)]
pub(crate) struct IterAxisValidation;

impl ValidationOperation for IterAxisValidation {
    type Attributes = SelectWords;

    fn contract() -> OperationContract {
        let select = SelectValidation::contract();
        OperationContract::new("iter_axis", "1.0.0")
            .reference("torch.unbind@2.14.0/selected-output")
            .shape_grammar("drop_axis")
            .output_arity(1)
            .dtypes(select.dtype_names())
            .devices(select.device_names())
            .derivative_order(1)
            .failure(select.failure_behavior())
            .numerics(select.numerics_policy())
    }

    fn candidate(words: &SelectWords, inputs: &[Tensor]) -> Result<Vec<Tensor>, ValidationError> {
        let [input] = inputs else {
            return Err(ValidationError::setup("iter_axis requires one input"));
        };

        let axis = isize::try_from(words.dim)
            .map_err(|_| ValidationError::setup("iter_axis dimension does not fit isize"))?;
        let mut items = input
            .iter_axis(axis)
            .map_err(crate::contract::operation_error)?;

        let index = if words.index < 0 {
            items.len() as i128 + i128::from(words.index)
        } else {
            i128::from(words.index)
        };
        let selected = usize::try_from(index)
            .ok()
            .and_then(|index| items.nth(index))
            .ok_or_else(|| {
                ValidationError::operation(ErrorKind::Index, "iter_axis item index is out of range")
            })?;

        Ok(vec![selected])
    }
}
