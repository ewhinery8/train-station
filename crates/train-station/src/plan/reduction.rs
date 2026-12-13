//! Bounded structured regions; axes and rounding belong to the source operations.
use std::sync::Arc;

use crate::kernel::{
    ConfigurationQuery, CostInput, KernelCall, KernelConfiguration, KernelIdentity,
    KernelSignature, WorkFacts, estimate_cost,
};
use crate::operation::OperationDescriptor;
use crate::ops::{Add, Matmul, Mul, Relu, Sum, shared::axis_rows::ReducedAxis};
use crate::plan::{Extension, Plan, Region, RegionNode, Slot};
use crate::runtime::Catalog;
use crate::tensor::Layout;
use crate::{Runtime, TensorError};

/// Products per worker below which a team's launch and join cost more than the split saves.
const PRODUCT_TEAM_GRAIN: usize = 1 << 18;
/// Scratch bytes each team worker adds to a structured plan's cache footprint.
pub(super) const TEAM_SCRATCH_BYTES: u64 = 12288;

/// Source pattern with external operand slots and a packed logical iteration domain.
#[derive(Debug)]
pub(crate) enum StructuredDomain {
    Product {
        operands: [usize; 2],
        layout: Layout,
        mappings: [Layout; 2],
    },
    Row {
        operands: [usize; 2],
        mappings: [Layout; 2],
        axis: ReducedAxis,
        kind: crate::ops::softmax::producer::Kind,
    },
    Epilogue {
        operands: [usize; 3],
        layout: Layout,
        bias_mapping: Layout,
        bias_first: bool,
    },
}

/// Output projections name source stages, preserving explicitly retained intermediates.
#[derive(Debug)]
pub(crate) struct Structured {
    pub(crate) domain: StructuredDomain,
    pub(crate) projections: Box<[usize]>,
    pub(crate) configurations: Box<[KernelConfiguration]>,
}

/// Fixed facts of the first source node shared by the product and epilogue patterns.
struct Anchor<'a> {
    first: Slot,
    layout: &'a Layout,
    operands: [usize; 2],
}

/// Source facts the analytical work model reads for every candidate configuration.
struct WorkModel<'a> {
    product: bool,
    layout: &'a Layout,
    domain: &'a StructuredDomain,
    projections: &'a [usize],
}

/// A selected plan with the structured extension that replaces its single-operation form.
struct Assembly {
    plan: Plan,
    structured: Structured,
}

type DomainPlan = (Plan, StructuredDomain);

pub(super) fn compile_structured(
    runtime: &Runtime,
    region: Region<'_>,
) -> Result<Option<Plan>, TensorError> {
    if !structured_admitted(runtime, region) {
        return Ok(None);
    }

    let nodes = region.nodes();
    let catalog = runtime.catalog();
    let (product, epilogue) = classify(nodes, catalog);

    if !product && !epilogue {
        return super::row_fusion::compile_row(runtime, region);
    }

    let external = |index: usize| index < region.inputs().len();
    if nodes[0].inputs().len() != 2 || nodes[0].inputs().iter().any(|slot| !external(slot.index()))
    {
        return Ok(None);
    }

    let first = nodes[0].outputs()[0];
    let layout = &region.specs()[first.index()].layout;
    let operands = [nodes[0].inputs()[0].index(), nodes[0].inputs()[1].index()];
    let anchor = Anchor {
        first,
        layout,
        operands,
    };

    let selected = if product {
        product_domain(runtime, region, &anchor)?
    } else {
        epilogue_domain(runtime, region, &anchor)?
    };
    let Some((mut plan, domain)) = selected else {
        return Ok(None);
    };

    let Some(projections) = projections_for(region) else {
        return Ok(None);
    };

    let model = WorkModel {
        product,
        layout,
        domain: &domain,
        projections: &projections,
    };

    let configurations = analytical_configurations(runtime, &plan, &model);
    let preferred = plan.configuration.parameters();
    plan.configuration = *configurations
        .iter()
        .find(|configuration| configuration.parameters() == preferred)
        .expect("selected configuration");

    // A fused product is never tuned on the direct apply path, so its analytical team must
    // not exceed the work that repays a launch: measured on the 4-core host, a team of four
    // trails the serial tree up to 262,145 products and wins 1.5x at 1,048,579.
    if product && plan.configuration.workers() as usize * PRODUCT_TEAM_GRAIN > layout.numel() {
        plan.configuration = affordable_team(&configurations, layout.numel());
    }

    let structured = Structured {
        domain,
        projections: projections.into_boxed_slice(),
        configurations,
    };

    Ok(Some(finish(runtime, region, Assembly { plan, structured })))
}

fn structured_admitted(runtime: &Runtime, region: Region<'_>) -> bool {
    runtime.dispatch_mode().is_automatic()
        && region.admits_fresh_f32_cpu(runtime)
        && !(!region.numerics().is_strict()
            || !region.failure().is_content_total()
            || region.inputs().len() > 3
            || region
                .specs()
                .iter()
                .any(|spec| spec.rank() > super::FusionLimits::DEFAULT.rank))
}

/// Reports whether the source nodes are a product-sum or a matmul-add-relu epilogue.
fn classify(nodes: &[RegionNode], catalog: &Catalog) -> (bool, bool) {
    let known = |ordinal: usize, descriptor: Option<&OperationDescriptor>| {
        descriptor.is_some_and(|descriptor| {
            nodes.get(ordinal).is_some_and(|node| {
                node.operation_id() == descriptor.id() && node.outputs().len() == 1
            })
        })
    };
    let product = nodes.len() == 2
        && known(0, catalog.operation_for::<Mul>())
        && known(1, catalog.operation_for::<Sum>());
    let epilogue = nodes.len() == 3
        && known(0, catalog.operation_for::<Matmul>())
        && known(1, catalog.operation_for::<Add>())
        && known(2, catalog.operation_for::<Relu>());

    (product, epilogue)
}

fn product_domain(
    runtime: &Runtime,
    region: Region<'_>,
    anchor: &Anchor<'_>,
) -> Result<Option<DomainPlan>, TensorError> {
    let Anchor {
        first,
        layout,
        operands,
    } = *anchor;
    let nodes = region.nodes();

    if nodes[1].inputs() != [first] {
        return Ok(None);
    }

    // SAFETY: Sum has immutable unit attributes and no discovery semantics.
    let plan =
        unsafe { Plan::operation_for(runtime, Sum, &[region.specs()[first.index()].clone()])? };

    let domain = StructuredDomain::Product {
        operands,
        layout: layout.clone(),
        mappings: [
            region.inputs()[operands[0]].layout.expand(layout.shape())?,
            region.inputs()[operands[1]].layout.expand(layout.shape())?,
        ],
    };

    Ok(Some((plan, domain)))
}

fn epilogue_domain(
    runtime: &Runtime,
    region: Region<'_>,
    anchor: &Anchor<'_>,
) -> Result<Option<DomainPlan>, TensorError> {
    let Anchor {
        first,
        layout,
        operands,
    } = *anchor;
    let nodes = region.nodes();
    let external = |index: usize| index < region.inputs().len();
    let add = &nodes[1];

    if add.inputs().len() != 2
        || nodes[2].inputs() != add.outputs()
        || region.specs()[add.outputs()[0].index()].shape() != layout.shape()
        || operands
            .iter()
            .any(|index| region.inputs()[*index].rank() < 2)
    {
        return Ok(None);
    }

    let bias_first = add.inputs()[1] == first;
    let producer_position = usize::from(bias_first);

    if add.inputs()[producer_position] != first
        || !external(add.inputs()[1 - producer_position].index())
    {
        return Ok(None);
    }

    // SAFETY: Matmul has immutable unit attributes and no discovery semantics.
    let plan = unsafe {
        Plan::operation_for(
            runtime,
            *nodes[0].attributes::<Matmul>().expect("matmul attributes"),
            &[
                region.inputs()[operands[0]].clone(),
                region.inputs()[operands[1]].clone(),
            ],
        )?
    };

    let domain = StructuredDomain::Epilogue {
        operands: [
            operands[0],
            operands[1],
            add.inputs()[1 - producer_position].index(),
        ],
        layout: layout.clone(),
        bias_mapping: region.inputs()[add.inputs()[1 - producer_position].index()]
            .layout
            .expand(layout.shape())?,
        bias_first,
    };

    Ok(Some((plan, domain)))
}

/// Maps each output slot to its source stage; duplicates and foreign slots decline.
fn projections_for(region: Region<'_>) -> Option<Vec<usize>> {
    let nodes = region.nodes();
    let mut projections = Vec::with_capacity(region.outputs().len());

    for slot in region.outputs() {
        let stage = nodes.iter().position(|node| node.outputs()[0] == *slot)?;
        // Duplicate source slots retain ordinary Tensor identity through the full fallback.
        if projections.contains(&stage) {
            return None;
        }
        projections.push(stage);
    }

    Some(projections)
}

fn analytical_configurations(
    runtime: &Runtime,
    plan: &Plan,
    model: &WorkModel<'_>,
) -> Box<[KernelConfiguration]> {
    let WorkModel {
        product,
        layout,
        domain,
        projections,
    } = *model;
    let kernel = &runtime.catalog().kernels()[plan.kernel_index];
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
    let configurations = kernel.configurations(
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

    configurations
        .as_slice()
        .iter()
        .map(|configuration| {
            let work = configuration.work();
            let elements = layout.numel() as u64;
            let (flops, logical, issued, cache) = if product {
                let retained = u64::from(projections.contains(&0)) * elements * 4;
                let scalar = u64::from(projections.contains(&1)) * 4;
                (
                    elements * 2,
                    elements * 8 + retained + scalar,
                    elements * 16
                        + retained * 2
                        + scalar
                        + elements
                            * 8
                            * match domain {
                                StructuredDomain::Product { mappings, .. } => mappings
                                    .iter()
                                    .filter(|layout| {
                                        !layout.is_contiguous() || layout.element_stride() != 4
                                    })
                                    .count()
                                    as u64,
                                _ => 0,
                            },
                    work.cache_bytes()
                        .saturating_add(elements * 4)
                        .saturating_add(TEAM_SCRATCH_BYTES * u64::from(configuration.workers())),
                )
            } else {
                let additional = projections.len().saturating_sub(1) as u64 * elements * 4;
                (
                    work.flops() + elements * 2,
                    work.logical_bytes() + elements * 4 + additional,
                    work.issued_bytes() + elements * 4 + additional,
                    work.cache_bytes() + elements * 4 + additional,
                )
            };

            configuration.with_work(WorkFacts::analytical(
                (flops, logical, issued, cache),
                (4, work.useful_lanes(), work.lane_width()),
                false,
            ))
        })
        .collect()
}

/// Largest non-forced team whose launch the product's work repays.
fn affordable_team(configurations: &[KernelConfiguration], products: usize) -> KernelConfiguration {
    let affordable = (products / PRODUCT_TEAM_GRAIN).max(1) as u32;

    *configurations
        .iter()
        .filter(|configuration| {
            !configuration.force_only() && configuration.workers() <= affordable
        })
        .max_by_key(|configuration| configuration.workers())
        .expect("serial reduction configuration")
}

fn finish(runtime: &Runtime, region: Region<'_>, assembly: Assembly) -> Plan {
    let Assembly {
        mut plan,
        structured,
    } = assembly;

    plan.cost = estimate_cost(CostInput::from_work(
        plan.configuration.workers(),
        plan.configuration.work(),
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
    plan.extension = Extension::Structured(Box::new(structured));

    plan
}

impl Structured {
    #[inline]
    pub(crate) const fn identity(&self) -> KernelIdentity {
        KernelIdentity {
            name: match self.domain {
                StructuredDomain::Product { .. } => "structured_product_sum",
                StructuredDomain::Epilogue { .. } => "structured_matmul_relu",
                StructuredDomain::Row { kind, .. } => kind.identity(),
            },
            version: "1.0.0",
        }
    }

    pub(crate) fn run(&self, call: &mut KernelCall<'_>) -> Result<(), TensorError> {
        let projected = |stage| {
            self.projections
                .iter()
                .position(|candidate| *candidate == stage)
        };

        let result = match &self.domain {
            StructuredDomain::Row {
                operands,
                mappings,
                axis,
                kind,
            } => crate::ops::softmax::producer::run(
                call,
                crate::ops::softmax::producer::Region {
                    operands: *operands,
                    mappings,
                    axis: *axis,
                    kind: *kind,
                },
                [projected(0), projected(1)],
            ),
            StructuredDomain::Product {
                operands, mappings, ..
            } => crate::ops::sum::producer::run(
                call,
                (mappings, *operands),
                [projected(0), projected(1)],
            ),
            StructuredDomain::Epilogue {
                operands,
                bias_mapping,
                bias_first,
                ..
            } => crate::ops::matmul::epilogue::run(
                call,
                (*operands, bias_mapping, *bias_first),
                [projected(0), projected(1), projected(2)],
            ),
        };

        result?;

        #[cfg(test)]
        if FAIL_AFTER_WORK.with(std::cell::Cell::get) {
            return Err(TensorError::new(
                crate::ErrorKind::Execution,
                "injected structured publication failure",
            ));
        }

        Ok(())
    }
}

pub(super) use super::structured_discovery::discover_structured;

#[cfg(test)]
std::thread_local! { pub(crate) static FAIL_AFTER_WORK: std::cell::Cell<bool> = const { std::cell::Cell::new(false) }; }
