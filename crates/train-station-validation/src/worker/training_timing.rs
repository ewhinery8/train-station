//! Shared frozen input populations for candidate and native training-operation timing.
use super::{CaseRequest, TimingPattern, TimingTicket};
use crate::contract::{AttentionWords, CrossEntropyWords, NormalizationWords};
use crate::{
    Fixture, FixtureTensor, StorageBase, TensorIdentity, TensorLayout, ValidationError, ViewRecipe,
};

pub(crate) fn handles(operation: &str) -> bool {
    matches!(
        base_operation(operation),
        "layer_norm" | "rms_norm" | "cross_entropy" | "scaled_dot_product_attention"
    )
}

pub(crate) fn base_operation(operation: &str) -> &str {
    operation.strip_suffix("_primitives").unwrap_or(operation)
}

pub(crate) fn leaves(
    operation: &str,
    attributes: &[u8],
    ticket: TimingTicket,
) -> Result<Vec<(Vec<usize>, &'static str)>, ValidationError> {
    let shape: Vec<_> = ticket.dims_a()[..usize::from(ticket.rank_a())]
        .iter()
        .map(|&value| value as usize)
        .collect();
    let mut leaves = vec![(shape.clone(), "f32")];

    if base_operation(operation) == "scaled_dot_product_attention" {
        let words = AttentionWords::decode(attributes)?.0;
        let keys = ticket.dims_b()[0] as usize;
        let depth = *shape
            .last()
            .ok_or_else(|| ValidationError::setup("attention timing needs rank two query"))?;
        let value_depth = ticket.dims_b()[1] as usize;
        if shape.len() != 2 {
            return Err(ValidationError::setup(
                "attention timing currently uses rank two query",
            ));
        }
        leaves.push((vec![keys, depth], "f32"));
        leaves.push((vec![keys, value_depth], "f32"));
        if words[1] != 0 {
            leaves.push((
                vec![shape[0], keys],
                if words[1] == 1 { "bool" } else { "f32" },
            ));
        }
    } else if base_operation(operation) == "cross_entropy" {
        CrossEntropyWords::decode(attributes)?;
        let mut target = shape.clone();
        target.remove(usize::from(shape.len() > 1));
        leaves.push((target, "i64"));
    } else {
        let words = NormalizationWords::decode(attributes)?.0;
        let start = shape
            .len()
            .checked_sub(words[0] as usize)
            .filter(|_| words[0] != 0)
            .ok_or_else(|| ValidationError::setup("timing normalized rank is outside input"))?;
        let normalized = shape[start..].to_vec();
        for bit in [1, 2] {
            if words[1] & bit != 0 {
                leaves.push((normalized.clone(), "f32"));
            }
        }
    }

    Ok(leaves)
}

/// Candidate and native use these exact physical bytes and logical layouts outside the clock.
pub(super) fn fixture(
    request: &CaseRequest,
    ticket: TimingTicket,
) -> Result<Fixture, ValidationError> {
    if !request.fixture().is_empty() {
        let fixture = Fixture::decode(request.fixture())?;
        let expected = leaves(request.operation_name(), request.attributes(), ticket)?;
        if fixture.bases().len() != expected.len()
            || fixture.tensors().len() != expected.len()
            || fixture.tensors().iter().zip(&expected).enumerate().any(
                |(ordinal, (tensor, (shape, dtype)))| {
                    let base = &fixture.bases()[ordinal];
                    let transposed = ordinal == 0
                        && ticket.pattern() == TimingPattern::Transposed
                        && shape.len() == 2;

                    let mut physical = shape.clone();
                    if transposed {
                        physical.swap(0, 1);
                    }

                    let width = if *dtype == "i64" {
                        8
                    } else if *dtype == "bool" {
                        1
                    } else {
                        4
                    };

                    let mut stride = width;
                    let mut strides = vec![width; physical.len()];
                    for axis in (0..physical.len()).rev() {
                        strides[axis] = stride;
                        stride *= physical[axis] as isize;
                    }

                    if transposed {
                        strides.swap(0, 1);
                    }

                    let recipe = if transposed {
                        ViewRecipe::Transpose { dim0: 0, dim1: 1 }
                    } else {
                        ViewRecipe::Identity
                    };

                    tensor.base_id() != base.id()
                        || tensor.shape() != shape
                        || base.dtype() != *dtype
                        || tensor.byte_offset() != 0
                        || base.shape() != physical
                        || tensor.byte_strides() != strides
                        || tensor.view_recipe() != &recipe
                },
            )
        {
            return Err(ValidationError::setup(
                "training literal does not match the frozen leaf grammar",
            ));
        }

        return Ok(fixture);
    }
    fixture_epoch(request, ticket, 0)
}

/// Two finite non-translation-equivalent dyadic populations, outside the clock.
pub(crate) fn fixture_epoch(
    request: &CaseRequest,
    ticket: TimingTicket,
    epoch: u8,
) -> Result<Fixture, ValidationError> {
    if epoch > 1 {
        return Err(ValidationError::setup("training fixture epoch must be0or1"));
    }

    let leaves = leaves(request.operation_name(), request.attributes(), ticket)?;
    let shape = leaves[0].0.clone();

    let mut bases = Vec::new();
    let mut tensors = Vec::new();
    for (ordinal, (logical, dtype)) in leaves.into_iter().enumerate() {
        let transposed =
            ordinal == 0 && ticket.pattern() == TimingPattern::Transposed && logical.len() == 2;

        let mut physical = logical.clone();
        if transposed {
            physical.swap(0, 1);
        }
        let count = physical.iter().product::<usize>();
        let id = format!("training-timing-{ordinal}");

        let bytes = if dtype == "bool" {
            (0..count)
                .map(|index| u8::from((index + usize::from(epoch)) % 7 != 0))
                .collect()
        } else if dtype == "i64" {
            let classes = shape[usize::from(shape.len() > 1)].max(1);
            (0..count)
                .flat_map(|index| (((index + usize::from(epoch)) % classes) as i64).to_le_bytes())
                .collect()
        } else {
            (0..count)
                .flat_map(|index| {
                    let value = if ordinal == 0 {
                        ((index * 7 % 31) as f32 - 15.0) * 0.0625
                    } else if ordinal == 1 {
                        0.75 + (index % 5) as f32 * 0.125
                    } else {
                        (index % 7) as f32 * 0.03125 - 0.125
                    };

                    let value = if epoch == 0 {
                        value
                    } else if ordinal == 1
                        && matches!(
                            base_operation(request.operation_name()),
                            "layer_norm" | "rms_norm"
                        )
                    {
                        1.25 - 0.25 * value
                    } else {
                        -0.75 * value + ((index + ordinal) % 5) as f32 * 0.03125 - 0.0625
                    };
                    value.to_le_bytes()
                })
                .collect()
        };

        let width = if dtype == "i64" {
            8
        } else if dtype == "bool" {
            1
        } else {
            4
        };

        let mut stride = width;
        let mut strides = vec![width; physical.len()];
        for axis in (0..physical.len()).rev() {
            strides[axis] = stride;
            stride *= physical[axis] as isize;
        }

        if transposed {
            strides.swap(0, 1);
        }

        bases.push(StorageBase::typed(&id, dtype, (physical, bytes)));
        tensors.push(FixtureTensor::new(
            &id,
            TensorLayout {
                shape: logical,
                byte_strides: strides,
                byte_offset: 0,
            },
            TensorIdentity {
                base_id: id.clone(),
                leaf_id: None,
                view_recipe: if transposed {
                    ViewRecipe::Transpose { dim0: 0, dim1: 1 }
                } else {
                    ViewRecipe::Identity
                },
            },
        ));
    }

    Ok(Fixture::new(bases, tensors))
}
