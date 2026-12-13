//! Strict Add producers feeding the existing canonical softmax row domain.

use std::sync::Arc;

use crate::kernel::{ConfigurationQuery, KernelConfiguration, KernelSignature, WorkFacts};
use crate::ops::{
    shared::axis_rows::{ReducedAxis, reduced_axis},
    softmax::producer::Kind,
};
use crate::plan::{
    Extension, Plan, Region,
    reduction::{Structured, StructuredDomain, TEAM_SCRATCH_BYTES},
};
use crate::tensor::Layout;
use crate::{Runtime, TensorError};

/// The caller established the common structured-region eligibility contract.
pub(super) fn compile_row(
    runtime: &Runtime,
    region: Region<'_>,
) -> Result<Option<Plan>, TensorError> {
    let Some(kind) = match_kind(runtime, region) else {
        return Ok(None);
    };

    let nodes = region.nodes();
    let mut projections = Vec::with_capacity(region.outputs().len());
    for slot in region.outputs() {
        let Some(stage) = nodes.iter().position(|node| node.outputs()[0] == *slot) else {
            return Ok(None);
        };
        if projections.contains(&stage) {
            return Ok(None);
        }
        projections.push(stage);
    }

    if !projections.contains(&1) {
        return Ok(None);
    }

    let producer = &region.specs()[nodes[0].outputs()[0].index()];

    if producer.layout.numel() == 0 {
        return Ok(None);
    }

    let dim = *nodes[1]
        .attributes::<i64>()
        .expect("softmax axis attributes");
    let axis = reduced_axis(producer.shape(), dim as isize)?;

    // SAFETY: both source operations have immutable axis attributes and no discovery.
    let mut plan = unsafe {
        match kind {
            Kind::Softmax => Plan::operation_for(
                runtime,
                crate::ops::Softmax::new(dim as isize),
                std::slice::from_ref(producer),
            )?,
            Kind::LogSoftmax => Plan::operation_for(
                runtime,
                crate::ops::LogSoftmax::new(dim as isize),
                std::slice::from_ref(producer),
            )?,
        }
    };

    let operands = [nodes[0].inputs()[0].index(), nodes[0].inputs()[1].index()];
    let mappings = [
        region.inputs()[operands[0]]
            .layout
            .expand(producer.shape())?,
        region.inputs()[operands[1]]
            .layout
            .expand(producer.shape())?,
    ];

    let configurations =
        configurations(runtime, &plan, (&mappings, axis, projections.contains(&0)));
    let preferred = plan.configuration;

    let Some(selected) = configurations
        .iter()
        .find(|candidate| candidate.parameters() == preferred.parameters())
        .or_else(|| {
            configurations
                .iter()
                .filter(|candidate| {
                    !candidate.force_only() && candidate.workers() <= preferred.workers()
                })
                .max_by_key(|candidate| candidate.workers())
        })
    else {
        return Ok(None);
    };

    plan.configuration = *selected;
    plan.cost = crate::kernel::estimate_cost(crate::kernel::CostInput::from_work(
        selected.workers(),
        selected.work(),
        true,
    ));

    plan.inputs = region.inputs().into();
    plan.outputs = region
        .outputs()
        .iter()
        .map(|slot| region.specs()[slot.index()].clone())
        .collect();
    plan.aliases = region.aliases().into();
    plan.failure = region.failure();
    plan.source = Some(Arc::new(super::layout::snapshot(runtime, region)));
    plan.extension = Extension::Structured(Box::new(Structured {
        domain: StructuredDomain::Row {
            operands,
            mappings,
            axis,
            kind,
        },
        projections: projections.into_boxed_slice(),
        configurations,
    }));

    Ok(Some(plan))
}

fn match_kind(runtime: &Runtime, region: Region<'_>) -> Option<Kind> {
    let nodes = region.nodes();
    let catalog = runtime.catalog();

    if nodes.len() != 2
        || !catalog
            .operation_for::<crate::ops::Add>()
            .is_some_and(|op| op.id() == nodes[0].operation_id())
        || nodes.iter().any(|node| node.outputs().len() != 1)
        || nodes[0].inputs().len() != 2
        || nodes[0]
            .inputs()
            .iter()
            .any(|slot| slot.index() >= region.inputs().len())
        || nodes[1].inputs() != nodes[0].outputs()
    {
        return None;
    }

    let terminal = nodes[1].operation_id();
    let kind = if catalog
        .operation_for::<crate::ops::Softmax>()
        .is_some_and(|op| op.id() == terminal)
    {
        Kind::Softmax
    } else if catalog
        .operation_for::<crate::ops::LogSoftmax>()
        .is_some_and(|op| op.id() == terminal)
    {
        Kind::LogSoftmax
    } else {
        return None;
    };

    Some(kind)
}

fn configurations(
    runtime: &Runtime,
    plan: &Plan,
    (mappings, axis, retained_output): (&[Layout; 2], ReducedAxis, bool),
) -> Box<[KernelConfiguration]> {
    let catalog = runtime.catalog();
    let inputs: Vec<_> = plan
        .inputs
        .iter()
        .map(crate::operation::TensorSpec::as_borrowed)
        .collect();
    let outputs: Vec<_> = plan
        .outputs
        .iter()
        .map(crate::operation::TensorSpec::as_borrowed)
        .collect();
    let hardware = runtime.cpu_hardware();
    let source = catalog.kernels()[plan.kernel_index].configurations(
        plan.attributes.as_any(),
        ConfigurationQuery::new(
            KernelSignature {
                inputs: &inputs,
                outputs: &outputs,
                numerics: plan.numerics,
            },
            Some(&hardware),
            plan.worker_limit,
        ),
    );

    let elements = mappings[0].numel() as u64;
    let retained = elements
        .saturating_mul(4)
        .saturating_mul(u64::from(retained_output));
    let passes = if retained == 0 { 2 } else { 1 };
    let gathers = mappings
        .iter()
        .filter(|mapping| mapping.byte_strides().get(axis.axis).copied().unwrap_or(0) != 4)
        .count() as u64;

    let issued = elements
        .saturating_mul(if retained == 0 { 40 } else { 32 })
        .saturating_add(
            elements
                .saturating_mul(8)
                .saturating_mul(gathers)
                .saturating_mul(passes),
        );

    let configurations: Box<[_]> = source
        .as_slice()
        .iter()
        .filter(|configuration| {
            configuration.workers() <= axis.rows.min(u32::MAX as usize).max(1) as u32
        })
        .map(|configuration| {
            let work = configuration.work();
            configuration.with_work(WorkFacts::analytical(
                (
                    work.flops().saturating_add(elements.saturating_mul(passes)),
                    elements.saturating_mul(12).saturating_add(retained),
                    issued,
                    work.cache_bytes()
                        .saturating_add(elements.saturating_mul(4).saturating_add(retained))
                        .saturating_add(TEAM_SCRATCH_BYTES * u64::from(configuration.workers())),
                ),
                (4, 1, work.lane_width()),
                false,
            ))
        })
        .collect();

    configurations
}
