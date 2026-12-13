//! Persist the exact operands and cotangent produced by the owning timing recipe.
use super::{
    Call, CandidateRegistry, CaseRequest, Operand, ValidationError, build_graph, candidate_fixture,
    materialize, operands_from, runtime_for_providers,
};
use crate::{Fixture, FixtureTensor, StorageBase, TensorIdentity, TensorLayout, ViewRecipe};

pub(crate) fn fixture_snapshot(
    request: &CaseRequest,
    seeded: bool,
) -> Result<(crate::Fixture, Option<Vec<u8>>), ValidationError> {
    let registry = CandidateRegistry::seed()?;
    let ticket = request
        .timing()
        .ok_or_else(|| ValidationError::setup("snapshot requires timing identity"))?;

    if let Some(fixture) = candidate_fixture(request, ticket)? {
        if seeded {
            let seed = request.seed().ok_or_else(|| {
                ValidationError::setup("literal timing snapshot has no derivative seed")
            })?;
            return Ok((fixture, Some(seed.bytes().to_vec())));
        }
        return Ok((fixture, None));
    }

    let mut operands = operands_from(&registry, request, ticket)?;
    let runtime = runtime_for_providers(
        ticket.workers(),
        (
            crate::developer::fusion::request(request.operation_name(), request.attributes()),
            crate::developer::optimizer::request(request.operation_name(), request.attributes())
                .map(|request| request.0),
            crate::developer::fusion::compiled_request(
                request.operation_name(),
                request.attributes(),
            )
            .map(|(_, path)| path)
            .or_else(|| crate::developer::cuda::request(request))
            .or_else(|| {
                crate::developer::device::request(request.operation_name(), request.attributes())
                    .then_some(crate::developer::device::PATH)
            }),
        ),
        request.force_path(),
    )?;

    runtime.enter(|| {
        let fixture = self::operands(&mut operands, ticket.tracking())?;
        let seed = if seeded {
            Some(self::seed(Call {
                registry: &registry,
                request,
                runtime: &runtime,
                operands: &operands,
                literal: None,
            })?)
        } else {
            None
        };
        Ok((fixture, seed))
    })
}

pub(super) fn operands(operands: &mut [Operand], tracking: u8) -> Result<Fixture, ValidationError> {
    let mut bases = Vec::with_capacity(operands.len());
    let mut tensors = Vec::with_capacity(operands.len());

    for (ordinal, operand) in operands.iter_mut().enumerate() {
        let (transposed, channels_last) = (operand.transposed, operand.channels_last);
        operand.transposed = false;
        operand.channels_last = false;
        let base = materialize(std::slice::from_ref(operand))?.remove(0);
        operand.transposed = transposed;
        operand.channels_last = channels_last;

        let bytes = crate::worker::process::encode_tensor_bytes(&base)?;
        let name = format!("input-{ordinal}");
        bases.push(StorageBase::typed(
            &name,
            base.dtype().name(),
            (base.shape().to_vec(), bytes),
        ));

        let mut shape = base.shape().to_vec();
        let mut strides = base.layout().byte_strides().to_vec();
        let recipe = if channels_last {
            shape = [shape[2], shape[0], shape[1]].to_vec();
            strides = [strides[2], strides[0], strides[1]].to_vec();
            ViewRecipe::Permute {
                dims: vec![2, 0, 1],
            }
        } else if transposed {
            shape.swap(0, 1);
            strides.swap(0, 1);
            ViewRecipe::Transpose { dim0: 0, dim1: 1 }
        } else {
            ViewRecipe::Identity
        };

        tensors.push(FixtureTensor::new(
            name.clone(),
            TensorLayout {
                shape,
                byte_strides: strides,
                byte_offset: 0,
            },
            TensorIdentity {
                base_id: name.clone(),
                leaf_id: (tracking & (1u8.checked_shl(ordinal as u32).unwrap_or(0)) != 0)
                    .then_some(name),
                view_recipe: recipe,
            },
        ));
    }

    Ok(Fixture::new(bases, tensors))
}

pub(super) fn seed(call: Call<'_>) -> Result<Vec<u8>, ValidationError> {
    let graph = build_graph(call, &[])?;
    crate::worker::process::encode_tensor_bytes(&graph.seed)
}

/// Bind the owning recipe's bytes, leaf demand and typed cotangent once for every engine.
pub(crate) fn stage_snapshot(
    request: &crate::worker::CaseRequest,
) -> Result<super::stages::Stage, ValidationError> {
    use crate::worker::TimingScope;

    let ticket = request
        .timing()
        .ok_or_else(|| ValidationError::setup("stage snapshot requires a lifecycle ticket"))?;

    let backward = matches!(
        ticket.scope(),
        TimingScope::ForwardBackward | TimingScope::BackwardOnly | TimingScope::RetainedBackward
    );

    let (source, _) = super::fixture_snapshot(request, false)?;
    let tensors = source
        .tensors()
        .iter()
        .enumerate()
        .map(|(ordinal, tensor)| {
            FixtureTensor::new(
                tensor.name(),
                TensorLayout {
                    shape: tensor.shape().to_vec(),
                    byte_strides: tensor.byte_strides().to_vec(),
                    byte_offset: tensor.byte_offset(),
                },
                TensorIdentity {
                    base_id: tensor.base_id().to_string(),
                    leaf_id: (backward && ticket.tracks(ordinal))
                        .then(|| tensor.base_id().to_string()),
                    view_recipe: tensor.view_recipe().clone(),
                },
            )
        })
        .collect();

    let fixture = Fixture::new(source.bases().to_vec(), tensors);

    let seed = if backward {
        let registry = super::CandidateRegistry::seed()?;
        let runtime = super::runtime::runtime_for_request(request, (false, None, None))?;
        Some(runtime.enter(|| {
            let graph = build_graph(
                Call {
                    registry: &registry,
                    request,
                    runtime: &runtime,
                    operands: &[],
                    literal: Some(&fixture),
                },
                &[],
            )?;

            let tensor = graph.seed;
            let bytes = crate::worker::process::encode_tensor_bytes(&tensor)?;
            let mut stride = tensor.dtype().width() as isize;
            let mut strides = vec![0; tensor.rank()];
            for (index, extent) in tensor.shape().iter().enumerate().rev() {
                strides[index] = stride;
                stride *= *extent as isize;
            }

            Ok::<_, ValidationError>(Fixture::new(
                vec![StorageBase::typed(
                    "cotangent",
                    tensor.dtype().name(),
                    (tensor.shape().to_vec(), bytes),
                )],
                vec![FixtureTensor::new(
                    "cotangent",
                    TensorLayout {
                        shape: tensor.shape().to_vec(),
                        byte_strides: strides,
                        byte_offset: 0,
                    },
                    TensorIdentity {
                        base_id: "cotangent".to_string(),
                        leaf_id: None,
                        view_recipe: ViewRecipe::Identity,
                    },
                )],
            ))
        })?)
    } else {
        None
    };

    Ok(super::stages::Stage::new(
        request.attributes().to_vec(),
        fixture,
        seed,
    ))
}

#[cfg(test)]
mod tests;
