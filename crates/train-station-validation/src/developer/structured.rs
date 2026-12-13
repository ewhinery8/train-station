//! Public-API structured fusion probes, matched to the eager native graph recipe.
use train_station::operation::TensorSpec;
use train_station::ops::{Add, LogSoftmax, Matmul, Mul, Relu, Softmax, Sum};
use train_station::plan::{CompileOptions, Fusion};
use train_station::{Runtime, Tensor, TensorError};

/// Opcode 10: pattern (0 product/sum, 1 matmul/Add/Relu, 2 two multiplies), path (0 source,
/// 1 Fusion, 2 compiled), retained outputs, and selected source stage.
pub fn request(operation: &str, attributes: &[u8]) -> Option<[u32; 4]> {
    if operation != "graph_probe"
        || attributes.len() != 20
        || attributes[..4] != 10u32.to_le_bytes()
    {
        return None;
    }
    Some(std::array::from_fn(|index| {
        u32::from_le_bytes(
            attributes[(index + 1) * 4..(index + 2) * 4]
                .try_into()
                .expect("word"),
        )
    }))
}

/// Whether a probe pattern word names a row-producer fixture pattern (3 through 6).
pub(crate) fn is_row_fixture_pattern(word: u32) -> bool {
    matches!(word, 3..=6)
}

/// Timing operand shapes for a probe: pattern 0 is two vectors of `left[0]`; pattern 1 is
/// `[left[0], left[1], left[2]]` times a broadcast `[1, right[0], right[1]]` plus a `[right[1]]` bias.
pub fn leaves(pattern: u32, left: [u32; 3], right: [u32; 3]) -> Vec<Vec<usize>> {
    let size = |dim: u32| usize::try_from(dim).unwrap_or(1);

    if is_row_fixture_pattern(pattern) {
        return vec![vec![size(left[0]), size(left[1])], vec![1, size(left[1])]];
    }
    if pattern != 1 {
        if pattern == 2 && left[1] > 1 {
            return vec![vec![size(left[0]), size(left[1])]; 2];
        }
        return vec![vec![size(left[0])]; 2];
    }

    vec![
        left.map(size).to_vec(),
        vec![1, size(right[0]), size(right[1])],
        vec![size(right[1])],
    ]
}

/// Contiguous ones for every timing leaf, shared by the native reference worker.
pub fn timing_fixture(shapes: &[Vec<usize>], transposed: bool) -> crate::Fixture {
    fixture_values(shapes, transposed, None)
}

/// Signed changing lane values for new row producer patterns; legacy fixtures stay ones.
pub fn row_timing_fixture(shapes: &[Vec<usize>], transposed: bool) -> crate::Fixture {
    fixture_values(shapes, transposed, Some(0))
}

/// Two bounded non-translation-equivalent dyadic populations for between-request epochs.
pub fn row_epoch_fixture(shapes: &[Vec<usize>], transposed: bool, epoch: usize) -> crate::Fixture {
    fixture_values(shapes, transposed, Some(epoch % 2))
}

fn fixture_values(shapes: &[Vec<usize>], transposed: bool, epoch: Option<usize>) -> crate::Fixture {
    let mut bases = Vec::with_capacity(shapes.len());
    let mut tensors = Vec::with_capacity(shapes.len());
    for (ordinal, shape) in shapes.iter().enumerate() {
        let id = format!("structured-timing-{ordinal}");
        let permuted = transposed && shape.len() == 2;
        let mut storage_shape = shape.clone();

        if permuted {
            storage_shape.swap(0, 1);
        }

        let count = shape.iter().product::<usize>();
        let bytes = (0..count)
            .map(|index| {
                if let Some(epoch) = epoch {
                    let phase = (index * (ordinal * 2 + 7) + epoch * (ordinal + 3)) % 31;
                    let logical_row = match shape.as_slice() {
                        [rows, columns] if *rows != 0 && *columns != 0 => {
                            if permuted {
                                index % *rows
                            } else {
                                index / *columns
                            }
                        }
                        _ => 0,
                    };
                    // A logical-row dyadic prevents axis0 uniformity when width
                    // is divisible by31, including the1023 boundary control.
                    (phase as f32 - 15.0) * if epoch == 0 { 0.0625 } else { -0.125 }
                        + logical_row as f32 * if epoch == 0 { 0.03125 } else { -0.0625 }
                } else {
                    1.0
                }
            })
            .flat_map(f32::to_le_bytes)
            .collect();

        let mut strides = vec![4isize; storage_shape.len()];
        let mut next = 4;
        for axis in (0..storage_shape.len()).rev() {
            strides[axis] = next;
            next *= storage_shape[axis] as isize;
        }

        if permuted {
            strides.swap(0, 1);
        }

        bases.push(crate::StorageBase::new(&id, storage_shape, bytes));
        tensors.push(crate::FixtureTensor::new(
            &id,
            crate::TensorLayout {
                shape: shape.clone(),
                byte_strides: strides,
                byte_offset: 0,
            },
            crate::TensorIdentity {
                base_id: id.clone(),
                leaf_id: None,
                view_recipe: if permuted {
                    crate::ViewRecipe::Permute { dims: vec![1, 0] }
                } else {
                    crate::ViewRecipe::Identity
                },
            },
        ));
    }

    crate::Fixture::new(bases, tensors)
}

pub fn definition(
    runtime: &Runtime,
    inputs: &[Tensor],
    words: [u32; 4],
) -> Result<Fusion, TensorError> {
    let [pattern, _, retained, stage] = words;
    let mut builder = Fusion::builder(runtime);
    let slots = inputs
        .iter()
        .map(|input| {
            builder.input(TensorSpec::new(
                input.dtype().identity(),
                input.layout().clone(),
                input.device().identity(),
            ))
        })
        .collect::<Result<Vec<_>, _>>()?;

    let stages = match (pattern, slots.as_slice()) {
        (0, [left, right]) => {
            let product = builder.operation(Mul, &[*left, *right])?[0];
            let sum = builder.operation(Sum, &[product])?[0];
            vec![product, sum]
        }
        (2, [left, right]) => {
            let product = builder.operation(Mul, &[*left, *right])?[0];
            let chain = builder.operation(Mul, &[product, *right])?[0];
            vec![product, chain]
        }
        (3..=6, [left, right]) => {
            let add = builder.operation(Add, &[*left, *right])?[0];
            let axis = if pattern >= 5 { 0 } else { -1 };
            let row = if pattern == 3 || pattern == 5 {
                builder.operation(Softmax::new(axis), &[add])?[0]
            } else {
                builder.operation(LogSoftmax::new(axis), &[add])?[0]
            };
            vec![add, row]
        }
        (1, [left, right, bias]) => {
            let matmul = builder.operation(Matmul::new(false, false), &[*left, *right])?[0];
            let add = builder.operation(Add, &[matmul, *bias])?[0];
            let relu = builder.operation(Relu, &[add])?[0];
            vec![matmul, add, relu]
        }
        _ => {
            return Err(TensorError::new(
                train_station::ErrorKind::Shape,
                format!(
                    "unknown structured probe pattern {pattern} with {} inputs",
                    slots.len()
                ),
            ));
        }
    };

    if stage as usize >= stages.len() {
        return Err(TensorError::new(
            train_station::ErrorKind::Shape,
            "unknown structured output stage",
        ));
    }

    builder.finish(if retained != 0 {
        &stages
    } else {
        &stages[stage as usize..=stage as usize]
    })
}

/// New row timing keeps every projected output alive through completion/drop.
/// Existing patterns keep their selected-output clocks.
pub(crate) fn timed_outputs(outputs: Vec<Tensor>, words: [u32; 4]) -> Vec<Tensor> {
    if is_row_fixture_pattern(words[0]) && words[2] != 0 {
        outputs
    } else {
        vec![select(outputs, words)]
    }
}

pub(crate) fn timed_terminal(operation: &str, attributes: &[u8]) -> usize {
    request(operation, attributes)
        .filter(|words| is_row_fixture_pattern(words[0]) && words[2] != 0)
        .map_or(0, |words| words[3] as usize)
}

pub fn select(mut outputs: Vec<Tensor>, words: [u32; 4]) -> Tensor {
    outputs.remove(if words[2] != 0 { words[3] as usize } else { 0 })
}

pub(crate) fn apply_outputs(
    runtime: &Runtime,
    inputs: &[Tensor],
    words: [u32; 4],
) -> Result<Vec<Tensor>, TensorError> {
    let fusion = definition(runtime, inputs, words)?;
    let references: Vec<_> = inputs.iter().collect();

    let outputs = match words[1] {
        0 => fusion.apply_unfused(runtime, &references)?,
        1 => fusion.apply(runtime, &references)?,
        2 => runtime
            .compile(&fusion, CompileOptions::new())?
            .apply(&references)?,
        _ => {
            return Err(TensorError::new(
                train_station::ErrorKind::Shape,
                "unknown structured probe path",
            ));
        }
    };

    Ok(outputs)
}

pub fn apply(runtime: &Runtime, inputs: &[Tensor], words: [u32; 4]) -> Result<Tensor, TensorError> {
    Ok(select(apply_outputs(runtime, inputs, words)?, words))
}

/// Exact fixture reuse for changing-value row profiles; older patterns ignore literals.
pub(crate) fn row_fixture(
    request: &crate::CaseRequest,
    ticket: crate::worker::TimingTicket,
) -> Result<crate::Fixture, crate::ValidationError> {
    if request.fixture().is_empty() {
        let words =
            self::request(request.operation_name(), request.attributes()).expect("row pattern");
        return Ok(row_timing_fixture(
            &leaves(words[0], ticket.dims_a(), ticket.dims_b()),
            ticket.pattern() == crate::worker::TimingPattern::Transposed,
        ));
    }

    let fixture = crate::Fixture::decode(request.fixture())?;

    if fixture.tensors().len() != 2
        || fixture.bases().len() != 2
        || fixture
            .tensors()
            .iter()
            .enumerate()
            .any(|(ordinal, tensor)| {
                let base = &fixture.bases()[ordinal];
                base.id() != tensor.base_id()
                    || base.dtype() != "f32"
                    || tensor.byte_offset() != 0
                    || !(matches!(
                        tensor.view_recipe(),
                        crate::ViewRecipe::Identity
                            | crate::ViewRecipe::Transpose { dim0: 0, dim1: 1 }
                    ) || matches!(tensor.view_recipe(), crate::ViewRecipe::Permute { dims } if dims.as_slice() == [1, 0]))
            })
    {
        return Err(crate::ValidationError::new(
            crate::ValidationErrorKind::Setup,
            "row timing needs two distinct dense/transpose F32 physical bases",
        ));
    }

    Ok(fixture)
}
