//! Recipe resolution, immutable input metadata and lifecycle eligibility without execution.

use super::{Admission, FixtureMetadata, StageMetadata, invalid};
use crate::ValidationError;
use crate::worker::{
    CandidateRegistry, RecipeId, RunKind, TimingMutant, TimingPattern, TimingScope, WorkerRole,
};

pub(super) fn run(
    admission: &Admission,
    registry: &CandidateRegistry,
    role: WorkerRole,
) -> Result<u32, ValidationError> {
    let request = &admission.request;
    let ticket = request
        .timing()
        .ok_or_else(|| invalid("admission requires a lifecycle"))?;

    if !matches!(
        request.run_kind(),
        RunKind::Forward | RunKind::Vjp | RunKind::DispatchProof
    ) || ticket.mutant() != TimingMutant::None
        || ticket.iterations() == 0
    {
        return Err(invalid(
            "admission rejects numerical probes, empty work and planted faults",
        ));
    }

    let backward = matches!(
        ticket.scope(),
        TimingScope::ForwardBackward | TimingScope::BackwardOnly | TimingScope::RetainedBackward
    );

    if admission.outer_seed.is_some() && (request.run_kind() != RunKind::Vjp || !backward)
        || (request.run_kind() == RunKind::Vjp && !backward)
    {
        return Err(invalid("explicit seed requires a VJP backward lifecycle"));
    }

    let operation = (request.operation_name(), request.semantic_version());
    let recipe = RecipeId::from_contract(operation.0, operation.1)
        .ok_or_else(|| invalid("no matched native recipe identity"))?;
    registry.admit(operation, request.attributes())?;

    let expected_stages = match ticket.pattern() {
        TimingPattern::AlternatingShape | TimingPattern::AlternatingEqualShape => 2,
        _ => 1,
    };

    if !admission.stages.is_empty() && admission.stages.len() != expected_stages {
        return Err(invalid("admission stage count differs from lifecycle"));
    }

    if let Some(stage) = admission.stages.first() {
        if stage.attributes != request.attributes() {
            return Err(invalid("admission stage attributes differ"));
        }

        for stage in &admission.stages {
            registry.admit(operation, &stage.attributes)?;
            fixture(&stage.inputs)?;
            if let Some(seed) = &stage.seed {
                fixture(seed)?;
            }

            lifecycle(admission, stage)?;
            super::shapes::validate(recipe, stage, admission.outer_seed.as_ref())?;

            if role == WorkerRole::Reference {
                native(
                    recipe,
                    &stage.attributes,
                    crate::developer::cuda::is_device(request),
                )?;
            }
        }
    } else {
        // Generated requests bind their generator through the unchanged ticket and pattern.
        // Resolving metadata does not materialize their potentially very large tensor values.
        if !ticket.pattern().supports_operation(operation.0) {
            return Err(invalid("generated value pattern has no operation owner"));
        }
        if recipe == RecipeId::GraphProbe {
            super::graph::generated(request)?;
        }
        if admission.outer_seed.is_some() {
            return Err(invalid("explicit seed requires immutable operand metadata"));
        }
        if role == WorkerRole::Reference {
            native(
                recipe,
                request.attributes(),
                crate::developer::cuda::is_device(request),
            )?;
        }
    }

    if role == WorkerRole::Candidate {
        candidate_path(request)?;
    }

    Ok(if admission.permission == 1 {
        1
    } else {
        crate::worker::granted_workers(ticket.workers())
    })
}

fn candidate_path(request: &crate::worker::CaseRequest) -> Result<(), ValidationError> {
    if crate::developer::cuda::is_device(request) {
        // Provider construction checks the actual driver/device without a tensor or launch.
        let _runtime = crate::worker::serve::candidate_runtime(request)?;
    }

    if let Some(force) = request.force_path() {
        if crate::developer::cuda::is_selector_name(force.name())
            && !crate::developer::cuda::is_device(request)
        {
            return Err(invalid("CUDA selector operation or version differs"));
        }
        if crate::worker::experiment_controls::Control::parse(Some(force))?.is_none()
            && !crate::developer::cuda::is_selector_name(force.name())
        {
            if force.configuration().is_some() {
                return Err(invalid(
                    "explicit schedule admission requires its kernel-owned configuration proof",
                ));
            }

            let runtime = crate::worker::serve::candidate_runtime(request)?;
            let operation = request
                .operation_name()
                .strip_suffix("_f64")
                .or_else(|| request.operation_name().strip_suffix("_int"))
                .unwrap_or(request.operation_name());

            if !runtime.catalog().kernels().iter().any(|kernel| {
                kernel.identity().name == force.name()
                    && kernel.identity().version == force.version()
                    && kernel.operation().name == operation
            }) {
                return Err(invalid(
                    "forced kernel identity is not installed on this host",
                ));
            }
        }
    }

    Ok(())
}

fn fixture(fixture: &FixtureMetadata) -> Result<(), ValidationError> {
    for tensor in &fixture.tensors {
        let width = crate::fixture::FixtureDtype::named(&tensor.dtype)
            .ok_or_else(|| invalid("unknown admission dtype"))?
            .width;
        let bytes = tensor
            .base_shape
            .iter()
            .try_fold(width, |count, extent| count.checked_mul(*extent))
            .ok_or_else(|| invalid("admission storage size overflow"))?;

        if bytes != tensor.byte_count
            || tensor.device != "cpu"
            || tensor.base_id.is_empty()
            || tensor.strides.len() != tensor.shape.len()
        {
            return Err(invalid(
                "admission storage shape, dtype, device or byte length differs",
            ));
        }

        crate::ViewRecipe::parse(&tensor.recipe)?;
        let mut low = tensor.offset as i128;
        let mut high = low;

        for (&extent, &stride) in tensor.shape.iter().zip(&tensor.strides) {
            let span = extent.saturating_sub(1) as i128 * stride as i128;
            low += span.min(0);
            high += span.max(0);
        }

        if !tensor.shape.contains(&0)
            && (low < 0 || high + width as i128 > tensor.byte_count as i128)
        {
            return Err(invalid("admission view exceeds its hash-bound storage"));
        }
    }

    Ok(())
}

fn lifecycle(admission: &Admission, stage: &StageMetadata) -> Result<(), ValidationError> {
    let request = &admission.request;
    let ticket = request.timing().expect("admitted ticket");
    let backward = matches!(
        ticket.scope(),
        TimingScope::ForwardBackward | TimingScope::BackwardOnly | TimingScope::RetainedBackward
    );
    let opcode = (request.operation_name() == "graph_probe")
        .then(|| crate::contract::GraphWords::decode(&stage.attributes))
        .transpose()?;
    let opcode = opcode.as_ref().map(|words| words.get(0)).transpose()?;

    if let Some(opcode) = opcode {
        super::graph::validate(opcode, stage)?;

        if opcode == 36
            && (ticket.scope() != TimingScope::ForwardWarm
                || ticket.pattern() != TimingPattern::Repeated
                || ticket.tracking() != 0
                || ticket.workers() != 1
                || ticket.owners() > 1
                || admission.permission != 1
                || request.force_path().is_some()
                || stage.seed.is_some())
        {
            return Err(invalid(
                "functional item VJP requires its retained caller-only warm lifecycle",
            ));
        }

        if matches!(opcode, 19 | 26 | 27 | 31..=34)
            && (backward
                || ticket.tracking() != 0
                || ticket.owners() > 1
                || ticket.pattern() != TimingPattern::Repeated
                || stage.seed.is_some())
        {
            return Err(invalid(
                "prepared graph recipe rejects outer gradients and changed lifecycle",
            ));
        }

        if matches!(opcode, 29 | 30)
            && (ticket.scope() != TimingScope::ForwardCold
                || ticket.tracking() != 0
                || ticket.owners() > 1
                || ticket.pattern() != TimingPattern::Repeated
                || admission.permission != 2)
        {
            return Err(invalid("memory and handoff require their cold lifecycle"));
        }
    }

    let fmod = opcode == Some(23);
    if !fmod {
        if stage.seed.is_some() != backward && request.run_kind() == RunKind::DispatchProof {
            return Err(invalid(
                "admission cotangent presence differs from requested lifecycle",
            ));
        }

        for (ordinal, tensor) in stage.inputs.tensors.iter().enumerate() {
            // Legacy literal tickets may retain tracking bits in forward-only requests.
            if request.run_kind() == RunKind::DispatchProof
                && tensor.leaf_id.is_some() != (backward && ticket.tracks(ordinal))
            {
                return Err(invalid(
                    "admission leaf identities differ from requested gradients",
                ));
            }
        }
    }

    if let Some(seed) = &stage.seed
        && (seed.tensors.len() != 1 || seed.ordinals != [0] || seed.tensors[0].leaf_id.is_some())
    {
        return Err(invalid("admission cotangent must be one untracked tensor"));
    }
    Ok(())
}

fn native(recipe: RecipeId, attributes: &[u8], cuda: bool) -> Result<(), ValidationError> {
    #[cfg(feature = "libtorch-reference")]
    {
        crate::worker::ffi::admit_recipe(recipe, attributes, cuda)
    }
    #[cfg(not(feature = "libtorch-reference"))]
    {
        let _ = (recipe, attributes, cuda);
        Err(invalid("native admission requires libtorch-reference"))
    }
}
