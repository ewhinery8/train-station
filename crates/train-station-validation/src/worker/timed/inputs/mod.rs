//! Untimed input materialization for the existing timing scopes.

use train_station::{Bool, Tensor};

use super::{CandidateRegistry, CaseRequest, TimingTicket};
use crate::contract::operation_error;
use crate::worker::select_leaves::{Leaf, index_at, indexed_extent, mask_at, operand_shapes};
use crate::{ValidationError, worker::TimingPattern};

/// The F64 matrix times F64 operands (`cast_f32_to_f64` reads F32, `cast_f64_to_f32` reads F64).
pub(in crate::worker) fn wide_operands(operation: &str) -> bool {
    operation == "cast_f64_to_f32"
        || (operation.ends_with("_f64") && operation != "cast_f32_to_f64")
}

#[derive(Clone)]
pub(super) struct Operand {
    /// Leaf values; an F64 operand widens them exactly.
    pub(super) wide: bool,
    pub(super) half: Option<bool>,
    pub(super) complex: Option<bool>,
    pub(super) integer: bool,
    pub(super) values: Vec<f32>,
    pub(super) shape: Vec<usize>,
    pub(super) boolean: bool,
    pub(super) transposed: bool,
    pub(super) channels_last: bool,
    /// An I64 operand. Its values are exact integers below 2^24, stored as F32 until materialized.
    pub(super) index: bool,
}

pub(super) fn materialize(operands: &[Operand]) -> Result<Vec<Tensor>, ValidationError> {
    let mut inputs = Vec::with_capacity(operands.len());

    for operand in operands {
        let tensor = if let Some(narrow) = operand.complex {
            if narrow {
                Tensor::from_iter(
                    operand
                        .values
                        .iter()
                        .map(|&value| train_station::C64::new(value, value * 0.25 - 0.125)),
                    &operand.shape,
                )
            } else {
                Tensor::from_iter(
                    operand.values.iter().map(|&value| {
                        train_station::C128::new(f64::from(value), f64::from(value * 0.25 - 0.125))
                    }),
                    &operand.shape,
                )
            }
        } else if let Some(brain) = operand.half {
            if brain {
                Tensor::from_iter(
                    operand
                        .values
                        .iter()
                        .copied()
                        .map(train_station::Bf16::from_f32),
                    &operand.shape,
                )
            } else {
                Tensor::from_iter(
                    operand
                        .values
                        .iter()
                        .copied()
                        .map(train_station::F16::from_f32),
                    &operand.shape,
                )
            }
        } else if operand.integer {
            Tensor::from_iter(
                operand.values.iter().map(|value| *value as i32),
                &operand.shape,
            )
        } else if operand.index {
            let values = operand.values.iter().map(|value| *value as i64);
            Tensor::from_iter(values, &operand.shape)
        } else if operand.boolean {
            let values = operand
                .values
                .iter()
                .map(|value| Bool(u8::from(*value != 0.0)));
            Tensor::from_iter(values, &operand.shape)
        } else if operand.wide {
            Tensor::from_iter(
                operand.values.iter().map(|value| f64::from(*value)),
                &operand.shape,
            )
        } else {
            Tensor::from_iter(operand.values.iter().copied(), &operand.shape)
        };

        let tensor = tensor.map_err(operation_error)?;
        inputs.push(if operand.channels_last {
            tensor.permute(&[2, 0, 1]).map_err(operation_error)?
        } else if operand.transposed {
            tensor.transpose(0, 1).map_err(operation_error)?
        } else {
            tensor
        });
    }

    Ok(inputs)
}

/// True when the operation's contract takes Boolean inputs.
pub(in crate::worker) fn bool_operands(
    registry: &CandidateRegistry,
    operation: &str,
) -> Result<bool, ValidationError> {
    // This capability has only literal clocks; registration must not admit generated rows.
    if operation == "div_floor" {
        return Err(ValidationError::setup(
            "div_floor timing requires literal operands",
        ));
    }
    registry
        .contracts()
        .find(|contract| contract.name() == operation)
        .map(|contract| contract.dtype_names() == ["bool"])
        .ok_or_else(|| ValidationError::setup("timed operation has no contract"))
}

/// Literal F32 Matmul inputs use the existing fixture wire format, outside the clock.
pub(in crate::worker) fn literal_matmul_fixture(
    request: &CaseRequest,
    ticket: TimingTicket,
) -> Result<Option<crate::Fixture>, ValidationError> {
    if request.operation_name() != "matmul" || request.fixture().is_empty() {
        return Ok(None);
    }

    let fixture = crate::Fixture::decode(request.fixture())?;
    if fixture.tensors().is_empty() || !fixture.bases().iter().any(|base| base.dtype() == "f32") {
        return Ok(None);
    }

    let tensors = fixture.tensors();
    if ticket.pattern() != TimingPattern::Repeated
        || ticket.rank_a() != 2
        || ticket.rank_b() != 2
        || tensors.len() != 2
        || fixture.bases().len() != 2
    {
        return Err(ValidationError::setup(
            "literal F32 Matmul timing requires two repeated rank-two inputs",
        ));
    }

    if tensors[0].base_id() == tensors[1].base_id()
        || tensors[0].leaf_id().is_some() && tensors[0].leaf_id() == tensors[1].leaf_id()
    {
        return Err(ValidationError::setup(
            "literal Matmul timing requires distinct bases and leaves",
        ));
    }

    for (tensor, dimensions) in tensors.iter().zip([ticket.dims_a(), ticket.dims_b()]) {
        let base = fixture
            .bases()
            .iter()
            .find(|base| base.id() == tensor.base_id())
            .ok_or_else(|| {
                ValidationError::setup("literal Matmul timing references unknown storage")
            })?;
        let shape = [dimensions[0] as usize, dimensions[1] as usize];
        if base.dtype() != "f32"
            || base.device() != "cpu"
            || base.shape() != shape
            || tensor.shape() != shape
            || !matches!(tensor.view_recipe(), crate::ViewRecipe::Identity)
            || tensor.byte_offset() != 0
            || tensor.byte_strides() != [shape[1] as isize * 4, 4]
        {
            return Err(ValidationError::setup(
                "literal F32 Matmul timing needs identity contiguous inputs matching ticket shapes",
            ));
        }
    }

    Ok(Some(fixture))
}

pub(super) fn operands_from(
    registry: &CandidateRegistry,
    request: &CaseRequest,
    ticket: TimingTicket,
) -> Result<Vec<Operand>, ValidationError> {
    if let Some(fixture) = fixture::literal_leaf_lifecycle_fixture(request, ticket)? {
        return fixture_operands(&fixture);
    }
    if let Some(fixture) = literal_workload_fixture(request, ticket)? {
        return fixture_operands(&fixture);
    }
    if let Some(fixture) = literal_matmul_fixture(request, ticket)? {
        return Ok(fixture
            .tensors()
            .iter()
            .map(|tensor| {
                let base = fixture
                    .bases()
                    .iter()
                    .find(|base| base.id() == tensor.base_id())
                    .expect("validated literal base");
                Operand {
                    wide: false,
                    half: None,
                    complex: None,
                    integer: false,
                    values: base
                        .bytes()
                        .as_chunks::<4>()
                        .0
                        .iter()
                        .map(|bytes| f32::from_le_bytes(*bytes))
                        .collect(),
                    shape: tensor.shape().to_vec(),
                    boolean: false,
                    transposed: false,
                    channels_last: false,
                    index: false,
                }
            })
            .collect());
    }

    if super::super::training_timing::handles(request.operation_name()) {
        let fixture = super::super::training_timing::fixture(request, ticket)?;
        return fixture_operands(&fixture);
    }
    if crate::contract::is_typed_arange(request.operation_name(), request.semantic_version()) {
        return Err(ValidationError::setup("typed arange has no timed path"));
    }
    if crate::contract::construction::is_construction(request.operation_name()) {
        if ticket.pattern() != TimingPattern::Repeated {
            return Err(ValidationError::setup(
                "construction timing supports repeated calls only",
            ));
        }
        return Ok(Vec::new());
    }
    if !ticket
        .pattern()
        .supports_operation(request.operation_name())
    {
        return Err(ValidationError::setup(
            "timing value pattern does not match the operation",
        ));
    }
    if ticket.pattern().is_select() {
        return select_operands(request, ticket);
    }
    if let Some((optimizer, _)) =
        crate::developer::optimizer::request(request.operation_name(), request.attributes())
    {
        return Ok(
            crate::developer::optimizer::leaves(optimizer, ticket.dims_a()[0] as usize)
                .into_iter()
                .map(|(shape, values)| {
                    let mut result = operand((1, [1, 1, 1]), false, false);
                    result.shape = shape;
                    result.values = values;
                    result
                })
                .collect(),
        );
    }
    if let Some(words) =
        crate::developer::structured::request(request.operation_name(), request.attributes())
    {
        if crate::developer::structured::is_row_fixture_pattern(words[0]) {
            return fixture_operands(&crate::developer::structured::row_fixture(request, ticket)?);
        }
        return Ok(crate::developer::structured::leaves(
            words[0],
            ticket.dims_a(),
            ticket.dims_b(),
        )
        .into_iter()
        .map(|mut shape| {
            let transposed = ticket.pattern() == TimingPattern::Transposed && shape.len() == 2;
            if transposed {
                shape.swap(0, 1);
            }
            let mut result = operand((1, [1, 1, 1]), false, transposed);
            result.values = vec![1.0; shape.iter().product()];
            result.shape = shape;
            result
        })
        .collect());
    }
    // Timing grammar for conv2d: unbatched CHW input and (Co,Ci,K) weight
    // descriptor for the square (Co,Ci,K,K) kernel. Both workers use this builder.
    if request.operation_name() == "conv2d" {
        let shapes = convolution_shapes(ticket.dims_a(), ticket.dims_b());
        let mut left = operand((3, ticket.dims_a()), false, false);
        let mut right = operand((3, ticket.dims_b()), false, false);
        left.shape = shapes[0].clone();
        if ticket.pattern() == TimingPattern::ConvChannelsLast {
            left.shape = vec![shapes[0][1], shapes[0][2], shapes[0][0]];
            left.channels_last = true;
        }
        right.shape = shapes[1].clone();
        right.values = vec![1.; right.shape.iter().product()];
        return Ok(vec![left, right]);
    }

    let boolean = bool_operands(registry, request.operation_name())?;
    let transposed = matches!(
        ticket.pattern(),
        TimingPattern::Transposed | TimingPattern::PlannedTransposed
    );

    let wide = wide_operands(request.operation_name());
    let mut items = vec![operand(
        (ticket.rank_a(), ticket.dims_a()),
        boolean,
        transposed,
    )];

    if ticket.rank_b() > 0 {
        items.push(operand(
            (ticket.rank_b(), ticket.dims_b()),
            boolean,
            transposed,
        ));
    }

    if crate::developer::cuda::chain_request(request) {
        items.push(items[0].clone());
    }

    for (operand_index, item) in items.iter_mut().enumerate() {
        item.wide = wide;
        item.half = half_fixture(request)?;
        item.complex = complex_fixture(request)?;
        item.integer = integer_operands(request.operation_name());
        if item.integer {
            for (index, value) in item.values.iter_mut().enumerate() {
                *value =
                    super::super::timed_values::integer_input_value(operand_index, index) as f32;
            }
        }
    }

    if ticket.pattern().has_value_pattern() {
        for (operand_index, item) in items.iter_mut().enumerate() {
            for (index, value) in item.values.iter_mut().enumerate() {
                *value = ticket.pattern().input_value(operand_index, index);
            }
        }
    }

    Ok(items)
}

fn operand(shape_spec: (u8, [u32; 3]), boolean: bool, transposed: bool) -> Operand {
    let (rank, dims) = shape_spec;
    let shape = shape_of(rank, dims);
    let count = shape.iter().product::<usize>();
    Operand {
        wide: false,
        half: None,
        complex: None,
        integer: false,
        values: vec![1.0; count],
        shape,
        boolean,
        transposed,
        channels_last: false,
        index: false,
    }
}

/// Target of ones plus the frozen I64 index or Bool mask of the selection patterns,
/// and the F32 ones source of a scatter.
fn select_operands(
    request: &CaseRequest,
    ticket: TimingTicket,
) -> Result<Vec<Operand>, ValidationError> {
    let pattern = ticket.pattern();
    let operation = request.operation_name();

    let leaves = pattern
        .select_leaves(operation)
        .ok_or_else(|| ValidationError::setup("selection pattern needs a selection operation"))?;

    if ticket.rank_b() == 0 {
        return Err(ValidationError::setup(
            "selection timing needs an index or mask operand",
        ));
    }

    let shapes = operand_shapes(
        operation,
        (ticket.rank_a(), ticket.dims_a()),
        (ticket.rank_b(), ticket.dims_b()),
    );

    let mut operands = Vec::with_capacity(shapes.len());
    for (position, (leaf, shape)) in leaves.iter().zip(shapes).enumerate() {
        let mut item = operand(shape, false, false);
        item.transposed = position == 0 && pattern.source_transposed();
        match leaf {
            Leaf::F32 => {}
            Leaf::Bool => {
                item.boolean = true;
                let percent = pattern.mask_percent();
                for (at, value) in item.values.iter_mut().enumerate() {
                    *value = f32::from(mask_at(at, percent));
                }
            }
            Leaf::I64 => {
                item.index = true;
                let extent = indexed_extent(request.attributes(), ticket.rank_a(), ticket.dims_a())
                    .filter(|extent| *extent <= 1 << 24)
                    .ok_or_else(|| {
                        ValidationError::setup("selection timing needs an exact axis extent")
                    })?;
                for (at, value) in item.values.iter_mut().enumerate() {
                    *value = index_at(at, extent) as f32;
                }
            }
        }
        operands.push(item);
    }

    Ok(operands)
}

fn shape_of(rank: u8, dims: [u32; 3]) -> Vec<usize> {
    let rank = usize::from(rank.max(1)).min(3);
    dims.into_iter()
        .take(rank)
        .map(|dim| usize::try_from(dim).unwrap_or(1))
        .collect()
}

/// Timing rows of the integer matrix use I32 operands; fixture correctness covers all widths.
pub(in crate::worker) fn integer_operands(operation: &str) -> bool {
    operation == "cast"
        || (operation.ends_with("_int") && !matches!(operation, "causal_mask_int" | "promote_int"))
}

/// Timed half storage is declared by the ordinary fixture, never inferred from byte width.
pub(in crate::worker) fn half_fixture(
    request: &CaseRequest,
) -> Result<Option<bool>, ValidationError> {
    if request.fixture().is_empty() {
        return Ok(None);
    }
    let fixture = crate::Fixture::decode(request.fixture())?;
    Ok(fixture.bases().first().and_then(|base| match base.dtype() {
        "f16" => Some(false),
        "bf16" => Some(true),
        _ => None,
    }))
}

/// Complex timing dtype is explicit fixture metadata: C64 and F64 have the same byte width.
pub(in crate::worker) fn complex_fixture(
    request: &CaseRequest,
) -> Result<Option<bool>, ValidationError> {
    if request.fixture().is_empty() {
        return Ok(None);
    }
    let fixture = crate::Fixture::decode(request.fixture())?;
    Ok(fixture.bases().first().and_then(|base| match base.dtype() {
        "c64" => Some(true),
        "c128" => Some(false),
        _ => None,
    }))
}

/// Timing descriptors represent an unbatched CHW input and a square OIkk weight.
pub(in crate::worker) fn convolution_shapes(left: [u32; 3], right: [u32; 3]) -> [Vec<usize>; 2] {
    [
        left.into_iter().map(|dim| dim as usize).collect(),
        vec![
            right[0] as usize,
            right[1] as usize,
            right[2] as usize,
            right[2] as usize,
        ],
    ]
}

#[cfg(test)]
mod tests;
#[cfg(test)]
pub(in crate::worker) use tests::literal::literal_mlp_request;
#[cfg(all(test, feature = "libtorch-reference"))]
pub(in crate::worker) use tests::literal::literal_test_request;

mod fixture;
use fixture::fixture_operands;
pub(in crate::worker) use fixture::literal_workload_fixture;

mod typed;
pub(in crate::worker::timed) use typed::{is_typed_exact, typed_fixture};
