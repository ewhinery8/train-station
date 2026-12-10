//! Shared physical-byte decoding for matched timing fixtures.
use super::{Operand, ValidationError};

/// Opcode19 runs its own backward and updates (or stops at the wire's forward or
/// forward+backward scope); the outer timing scope stays untracked.
pub(in crate::worker) fn literal_workload_fixture(
    request: &crate::worker::CaseRequest,
    ticket: crate::worker::TimingTicket,
) -> Result<Option<crate::Fixture>, ValidationError> {
    use crate::ml_workload::{ElementType, OPCODE, Precision, Request, Scope, Workload};
    use crate::worker::{TimingPattern, TimingScope};

    if is_leaf_lifecycle(request) {
        // Candidate intake handles this before reaching here. The unchanged native
        // timing owner calls this gate before imports, context preparation or execution.
        return Err(ValidationError::setup(
            "leaf lifecycle timing is candidate-only",
        ));
    }

    if request.operation_name() != "graph_probe"
        || request.attributes().get(..4) != Some(OPCODE.to_le_bytes().as_slice())
    {
        return Ok(None);
    }

    let words = crate::contract::GraphWords::decode(request.attributes())?;
    let (spec, scope) = match Request::decode(&words)? {
        Request::Run(spec) => (spec, Scope::Update),
        Request::Scoped(spec, scope) => (spec, scope),
        Request::Ping => {
            return Err(ValidationError::setup(
                "workload ping is not a timed training run",
            ));
        }
    };

    if spec.precision != Precision::F32
        || !matches!(
            spec.workload,
            Workload::Mlp(_) | Workload::Cnn(_) | Workload::Transformer(_)
        )
        || spec.steps != 4
        || ticket.scope() != TimingScope::ForwardWarm
        || ticket.pattern() != TimingPattern::Repeated
        || ticket.tracking() != 0
        || ticket.owners() > 1
        || !matches!(
            request.run_kind(),
            crate::worker::RunKind::Forward | crate::worker::RunKind::DispatchProof
        )
        || request.seed().is_some()
        || request.force_path().is_some()
    {
        return Err(ValidationError::setup(
            "MLP/CNN/transformer timing requires four F32 updates, repeated warm forward and no outer tracking",
        ));
    }

    if scope != Scope::Update && !matches!(spec.workload, Workload::Mlp(_)) {
        return Err(ValidationError::setup(
            "forward and forward+backward timing scopes are available for the MLP only",
        ));
    }

    let fixture = crate::Fixture::decode(request.fixture())?;
    let expected = spec.input_specs();
    if fixture.tensors().len() != expected.len()
        || fixture.bases().len() != expected.len()
        || fixture.output_ordinals() != [0]
    {
        return Err(ValidationError::setup(
            "training timing input count differs from the workload",
        ));
    }

    for ((tensor, base), expected) in fixture.tensors().iter().zip(fixture.bases()).zip(&expected) {
        let (dtype, width) = match expected.element {
            ElementType::F32 => ("f32", 4),
            ElementType::I64 => ("i64", 8),
            ElementType::Bool => ("bool", 1),
        };

        let mut strides = vec![width; expected.shape.len()];
        for axis in (1..strides.len()).rev() {
            strides[axis - 1] = strides[axis] * expected.shape[axis] as isize;
        }

        if base.dtype() != dtype
            || base.device() != "cpu"
            || base.shape() != expected.shape
            || tensor.base_id() != base.id()
            || tensor.shape() != expected.shape
            || tensor.byte_strides() != strides
            || tensor.byte_offset() != 0
            || tensor.leaf_id().is_some()
            || tensor.view_recipe() != &crate::ViewRecipe::Identity
        {
            return Err(ValidationError::setup(
                "training timing requires distinct identity CPU inputs matching every workload dtype and shape",
            ));
        }
    }

    Ok(Some(fixture))
}

fn is_leaf_lifecycle(request: &crate::worker::CaseRequest) -> bool {
    request.operation_name() == "graph_probe"
        && request.attributes().get(..4)
            == Some(
                crate::contract::leaf_lifecycle::OPCODE
                    .to_le_bytes()
                    .as_slice(),
            )
}

pub(super) fn literal_leaf_lifecycle_fixture(
    request: &crate::worker::CaseRequest,
    ticket: crate::worker::TimingTicket,
) -> Result<Option<crate::Fixture>, ValidationError> {
    use crate::worker::{RunKind, TimingMutant, TimingPattern, TimingScope};

    if !is_leaf_lifecycle(request) {
        return Ok(None);
    }

    crate::contract::leaf_lifecycle::Recipe::decode(&crate::contract::GraphWords::decode(
        request.attributes(),
    )?)?;

    if !matches!(
        ticket.scope(),
        TimingScope::ForwardCold | TimingScope::ForwardWarm
    ) || ticket.pattern() != TimingPattern::Repeated
        || ticket.tracking() != 0
        || ticket.owners() > 1
        || !matches!(
            ticket.mutant(),
            TimingMutant::None | TimingMutant::SkipWork | TimingMutant::OmitFence
        )
        || !matches!(
            request.run_kind(),
            RunKind::Forward | RunKind::DispatchProof
        )
        || request.seed().is_some()
        || request.force_path().is_some()
        || ticket.rank_a() != 1
        || ticket.rank_b() != 0
        || (ticket.scope() == TimingScope::ForwardCold && ticket.warmup() != 0)
    {
        return Err(ValidationError::setup(
            "leaf lifecycle timing requires repeated candidate cold/warm forward without outer tracking",
        ));
    }

    let fixture = crate::Fixture::decode(request.fixture())?;
    let shape = [ticket.dims_a()[0] as usize];
    if fixture.tensors().len() != 3
        || fixture.bases().len() != 3
        || fixture.output_ordinals() != [0]
    {
        return Err(ValidationError::setup(
            "leaf lifecycle timing requires three identity inputs",
        ));
    }

    for (tensor, base) in fixture.tensors().iter().zip(fixture.bases()) {
        if base.dtype() != "f32"
            || base.device() != "cpu"
            || base.shape() != shape
            || tensor.base_id() != base.id()
            || tensor.shape() != shape
            || tensor.byte_strides() != [4]
            || tensor.byte_offset() != 0
            || tensor.leaf_id().is_some()
            || tensor.view_recipe() != &crate::ViewRecipe::Identity
        {
            return Err(ValidationError::setup(
                "leaf lifecycle timing requires distinct identity CPU/F32 inputs matching the ticket",
            ));
        }
    }

    Ok(Some(fixture))
}

pub(super) fn fixture_operands(fixture: &crate::Fixture) -> Result<Vec<Operand>, ValidationError> {
    Ok(fixture
        .tensors()
        .iter()
        .enumerate()
        .map(|(ordinal, tensor)| {
            let base = &fixture.bases()[ordinal];
            let index = base.dtype() == "i64";
            let boolean = base.dtype() == "bool";

            let values = if boolean {
                base.bytes().iter().map(|&value| f32::from(value)).collect()
            } else if index {
                base.bytes()
                    .as_chunks::<8>()
                    .0
                    .iter()
                    .map(|bytes| i64::from_le_bytes(*bytes) as f32)
                    .collect()
            } else {
                base.bytes()
                    .as_chunks::<4>()
                    .0
                    .iter()
                    .map(|bytes| f32::from_le_bytes(*bytes))
                    .collect()
            };

            Operand {
                wide: false,
                half: None,
                complex: None,
                integer: false,
                values,
                shape: base.shape().to_vec(),
                boolean,
                transposed: tensor.view_recipe() != &crate::ViewRecipe::Identity,
                channels_last: false,
                index,
            }
        })
        .collect())
}
