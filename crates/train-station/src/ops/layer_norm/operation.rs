//! Normalization declarations that retain the existing F32 inference and VJP paths.

macro_rules! normalization_operation {
    ($owner:ty) => {
        impl crate::operation::Operation for $owner {
            const FAILURE: crate::operation::FailureBehavior =
                crate::operation::FailureBehavior::ContentTotal;
            type Attributes = crate::ops::shared::normalization::Normalization;
            type Output = (crate::Tensor, crate::Tensor);

            #[inline]
            fn attributes(&self) -> &Self::Attributes {
                &self.0
            }

            fn infer(
                attributes: &Self::Attributes,
                inputs: &[crate::operation::TensorSpec<&crate::tensor::Layout>],
            ) -> Result<crate::operation::InferredOutputs, crate::TensorError> {
                crate::ops::layer_norm::kernels::typed::infer(attributes, inputs)
            }

            fn key(attributes: &Self::Attributes) -> Option<crate::operation::OperationKey> {
                Some(attributes.key())
            }
        }

        impl crate::gradtrack::Differentiation for $owner {
            const SAVE: crate::gradtrack::SaveRequirements =
                crate::gradtrack::SaveRequirements::new(
                    crate::gradtrack::SaveSet::all(3),
                    crate::gradtrack::SaveSet::from_bits(2, 2),
                );
            const EDGES: crate::gradtrack::SaveSet = crate::gradtrack::SaveSet::all(3);
            const REQUESTED: Option<crate::gradtrack::RequestedDifferentiation<Self::Attributes>> =
                Some(crate::gradtrack::RequestedDifferentiation {
                    save: crate::ops::shared::normalization::save,
                    vjp: crate::ops::layer_norm::backward::requested,
                });

            fn vjp(
                attributes: &Self::Attributes,
                saved: &[crate::gradtrack::SavedValue],
                cotangents: &[crate::Tensor],
            ) -> Result<Vec<crate::Tensor>, crate::TensorError> {
                crate::ops::layer_norm::backward::legacy(attributes, saved, cotangents)
            }
        }
    };
}

pub(crate) use normalization_operation;
