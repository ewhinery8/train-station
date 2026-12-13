//! Selective saves and seeded input/weight implicit contractions.

use super::kernels::pack::Kind;
use super::shape::INVALID_GEOMETRY;
use super::{Conv, Geometry, check_operands, geometry_key};
use crate::gradtrack::{
    Differentiation, InputGradient, RequestedDifferentiation, RequestedInputs, RequestedVjp,
    SaveKind, SaveRequirements, SaveSet, SavedOrigin, SavedOriginKind, SavedValue,
};
use crate::operation::{InferredOutputs, Operation, OperationKey, TensorSpec};
use crate::tensor::Layout;
use crate::{ReduceOptions, Tensor, TensorError};

/// An input or weight cotangent contraction with shape-bound forward geometry.
#[derive(Clone, Copy, Debug, Eq, PartialEq, Hash)]
pub(super) struct ConvGradient<const D: usize> {
    pub geometry: Geometry,
    pub kind: Kind,
}

impl<const D: usize> Operation for ConvGradient<D> {
    const FAILURE: crate::operation::FailureBehavior =
        crate::operation::FailureBehavior::ContentTotal;
    type Attributes = Self;
    type Output = Tensor;
    #[inline]
    fn attributes(&self) -> &Self {
        self
    }

    fn infer(
        attributes: &Self,
        inputs: &[TensorSpec<&Layout>],
    ) -> Result<InferredOutputs, TensorError> {
        if inputs.len() != 2 {
            return Err(TensorError::shape(INVALID_GEOMETRY));
        }
        if inputs
            .first()
            .is_some_and(|input| super::kernels::int::is_integer(input.dtype))
        {
            return Err(TensorError::new(
                crate::ErrorKind::Dtype,
                "convolution adjoint requires a floating dtype",
            ));
        }

        check_operands(inputs)?;
        let which = match attributes.kind {
            Kind::Input => 1,
            Kind::Weight => 2,
            Kind::Forward => return Err(TensorError::shape(INVALID_GEOMETRY)),
        };

        let expected = if which == 1 { [0, 2] } else { [1, 0] };
        for (input, index) in inputs.iter().zip(expected) {
            let (shape, rank) = attributes.geometry.logical::<D>(index);
            if input.shape() != &shape[..rank] {
                return Err(TensorError::shape(INVALID_GEOMETRY));
            }
        }

        Ok(InferredOutputs::one(TensorSpec::new(
            inputs[0].dtype,
            attributes
                .geometry
                .layout::<D>(which, inputs[0].layout.element_stride())?,
            crate::runtime::CPU_DEVICE,
        )))
    }

    fn key(attributes: &Self) -> Option<OperationKey> {
        Some(geometry_key(attributes.geometry, attributes.kind as usize))
    }
}

impl<const D: usize> Differentiation for Conv<D> {
    const SAVE: SaveRequirements = SaveRequirements::new(SaveSet::all(3), SaveSet::none(1));
    const EDGES: SaveSet = SaveSet::all(3);
    const REQUESTED: Option<RequestedDifferentiation<Self>> = Some(RequestedDifferentiation {
        save: save::<D>,
        vjp: requested::<D>,
    });

    fn vjp(
        attributes: &Self,
        saved: &[SavedValue],
        cotangents: &[Tensor],
    ) -> Result<Vec<Tensor>, TensorError> {
        let input = saved[0].tensor()?;
        let weight = saved[1].tensor()?;
        let gy = &cotangents[0];

        let mut gradients = vec![
            gy.apply_inputs(
                ConvGradient::<D> {
                    geometry: attributes.geometry,
                    kind: Kind::Input,
                },
                &[&weight],
            )?,
            input.apply_inputs(
                ConvGradient::<D> {
                    geometry: attributes.geometry,
                    kind: Kind::Weight,
                },
                &[gy],
            )?,
        ];

        if attributes.bias {
            gradients.push(bias::<D>(gy, attributes.geometry.weight[0])?);
        }

        Ok(gradients)
    }
}

fn save<const D: usize>(_: &Conv<D>, demand: RequestedInputs<'_>, origin: SavedOrigin) -> SaveKind {
    if origin.kind() == SavedOriginKind::Input
        && ((origin.ordinal() == 0 && demand.contains(1))
            || (origin.ordinal() == 1 && demand.contains(0)))
    {
        SaveKind::Tensor
    } else {
        SaveKind::None
    }
}

fn requested<const D: usize>(
    attributes: &Conv<D>,
    request: RequestedVjp<'_>,
) -> Result<Vec<InputGradient>, TensorError> {
    let gy = &request.cotangents()[0];
    let mut gradients = Vec::with_capacity(request.demand().len());

    for ordinal in request.demand().ordinals() {
        let gradient = match ordinal {
            0 => {
                let weight = request
                    .saved(SavedOrigin::input(1))
                    .expect("input gradient retains weight")
                    .tensor()?;
                gy.apply_inputs(
                    ConvGradient::<D> {
                        geometry: attributes.geometry,
                        kind: Kind::Input,
                    },
                    &[&weight],
                )?
            }
            1 => {
                let input = request
                    .saved(SavedOrigin::input(0))
                    .expect("weight gradient retains input")
                    .tensor()?;
                input.apply_inputs(
                    ConvGradient::<D> {
                        geometry: attributes.geometry,
                        kind: Kind::Weight,
                    },
                    &[gy],
                )?
            }
            _ => bias::<D>(gy, attributes.geometry.weight[0])?,
        };

        gradients.push(InputGradient {
            input_ordinal: ordinal,
            gradient,
        });
    }

    Ok(gradients)
}

fn bias<const D: usize>(gy: &Tensor, channels: usize) -> Result<Tensor, TensorError> {
    if super::kernels::complex::is_complex(Some(gy.dtype().identity())) {
        return super::kernels::complex::bias::<D>(gy, channels);
    }

    let channel = gy.rank() - D - 1;
    if gy.shape()[channel] == 0 {
        return gy.sum()?.cast(gy.dtype())?.expand(&[channels]);
    }

    let mut axes = [0isize; 3];
    let mut count = 0;
    for axis in 0..gy.rank() {
        if axis != channel {
            axes[count] = axis as isize;
            count += 1;
        }
    }

    gy.sum_dims(&ReduceOptions::new(&axes[..count], false))?
        .cast(gy.dtype())
}
