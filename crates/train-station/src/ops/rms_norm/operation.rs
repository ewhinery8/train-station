//! Real normalization retains its existing inference and VJP; complex saves native statistics.

use super::{RmsNorm, backward, kernels::complex};
use crate::gradtrack::{
    Differentiation, RequestedDifferentiation, SaveRequirements, SaveSet, SavedValue,
};
use crate::operation::{InferredOutputs, Operation, OperationKey, TensorSpec};
use crate::ops::shared::normalization::Normalization;
use crate::tensor::Layout;
use crate::{Tensor, TensorError};

impl Operation for RmsNorm {
    const FAILURE: crate::operation::FailureBehavior =
        crate::operation::FailureBehavior::ContentTotal;
    type Attributes = Normalization;
    type Output = (Tensor, Tensor);

    #[inline]
    fn attributes(&self) -> &Normalization {
        &self.0
    }

    fn infer(
        attributes: &Normalization,
        inputs: &[TensorSpec<&Layout>],
    ) -> Result<InferredOutputs, TensorError> {
        if inputs
            .first()
            .is_some_and(|input| complex::is_complex(input.dtype))
        {
            complex::infer(attributes, inputs)
        } else {
            crate::ops::layer_norm::kernels::typed::infer(attributes, inputs)
        }
    }

    fn key(attributes: &Normalization) -> Option<OperationKey> {
        Some(attributes.key())
    }
}

impl Differentiation for RmsNorm {
    const SAVE: SaveRequirements = SaveRequirements::new(SaveSet::all(3), SaveSet::from_bits(2, 2));
    const EDGES: SaveSet = SaveSet::all(3);
    const REQUESTED: Option<RequestedDifferentiation<Normalization>> =
        Some(RequestedDifferentiation {
            save: crate::ops::shared::normalization::save,
            vjp: backward::requested,
        });

    fn vjp(
        attributes: &Normalization,
        saved: &[SavedValue],
        cotangents: &[Tensor],
    ) -> Result<Vec<Tensor>, TensorError> {
        if cotangents
            .first()
            .is_some_and(|seed| complex::is_complex(seed.dtype().identity()))
        {
            let ordinals = [0, 1];
            let request = crate::gradtrack::RequestedVjp::new(
                crate::gradtrack::RequestedInputs::from_ordinals(
                    &ordinals[..1 + usize::from(attributes.weight)],
                ),
                saved,
                cotangents,
            );
            Ok(backward::requested(attributes, request)?
                .into_iter()
                .map(|gradient| gradient.gradient)
                .collect())
        } else {
            crate::ops::layer_norm::backward::legacy(attributes, saved, cotangents)
        }
    }
}
