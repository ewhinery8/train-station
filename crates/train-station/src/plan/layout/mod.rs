//! Data-free physical bindings. Public specifications remain the publication contract.
use std::sync::Arc;

use crate::kernel::{CostInput, KernelConfiguration, WorkFacts, estimate_cost};
use crate::plan::capture::CapturedOperation;
use crate::plan::compile::work::RegionWork;
use crate::plan::definition::InputDeclaration;
use crate::plan::{Extension, Fusion, Plan, Region, RegionNode};
use crate::{OutputAlias, Runtime, TensorError, TensorSpec};

mod represent;
mod select;

pub(super) use select::{maps_elementwise, select_node};

use represent::{SlotContext, represent_slots};

/// Most nodes in a region admitted to physical layout.
const MAX_REGION_NODES: usize = 64;
/// Most tensor specs in a region admitted to physical layout.
const MAX_REGION_SPECS: usize = 193;
/// Largest rank of a spec in a region admitted to physical layout.
const MAX_RANK: usize = 64;
/// Most node input edges summed over a region admitted to physical layout.
const MAX_REGION_INPUT_EDGES: usize = 128;

pub(crate) const FORMAT: &[u8] =
    b"physical-row-pitch-f32/v1;logical-k;unaligned-live;ready-inputs;ordered-source;coalesced/v1";

/// Selected representation supply; borrowed values require no preparation buffer.
#[derive(Clone, Copy, Debug, Eq, PartialEq, Hash)]
pub(crate) enum Preparation {
    Direct,
    Pack,
    Producer,
}

/// One whole-buffer request and its serialized producer/last-reader dependencies.
#[derive(Clone, Debug)]
pub(crate) struct Representation {
    pub(crate) spec: TensorSpec,
    pub(crate) bytes: usize,
    pub(crate) producer: Option<usize>,
    pub(crate) first: usize,
    pub(crate) last: usize,
    pub(crate) preparation: Preparation,
    pub(crate) alternatives: [u64; 3],
}

pub(crate) use super::iteration::Walk;

/// Existing per-operation schedules refer to the source DAG's unchanged slots.
#[derive(Debug)]
pub(crate) struct PhysicalSchedule {
    pub(crate) nodes: Box<[Plan]>,
    pub(crate) specs: Box<[TensorSpec]>,
    pub(crate) representations: Box<[Option<Representation>]>,
    pub(crate) walks: Box<[Option<Walk>]>,
    pub(crate) last: Box<[usize]>,
}

/// Plans and walks of every node in region order.
type Rebuilt = (Vec<Plan>, Vec<Option<Walk>>);

pub(super) fn compile_physical(
    runtime: &Runtime,
    region: Region<'_>,
) -> Result<Option<Plan>, TensorError> {
    if !region_admitted(runtime, region) {
        return Ok(None);
    }

    let Some(originals) = select_originals(runtime, region)? else {
        return Ok(None);
    };

    let mut last = last_readers(region, region.specs().len());
    let context = SlotContext {
        region,
        originals: &originals,
    };
    let representations = represent_slots(&context, &mut last)?;

    if !represent::producer_teams_admitted(&context, &representations) {
        return Ok(None);
    }

    let Some((nodes, walks)) = rebuild_nodes(runtime, region, (originals, &representations))?
    else {
        return Ok(None);
    };

    // A producer-written choice is valid only for a tiled elementwise producer.
    if representations.iter().flatten().any(|representation| {
        representation.preparation == Preparation::Producer
            && representation
                .producer
                .is_some_and(|producer| walks[producer].is_none())
    }) {
        return Ok(None);
    }

    Ok(Some(assemble(
        runtime,
        region,
        PhysicalSchedule {
            nodes: nodes.into_boxed_slice(),
            specs: region.specs().into(),
            representations: representations.into_boxed_slice(),
            walks: walks.into_boxed_slice(),
            last: last.into_boxed_slice(),
        },
    )))
}

fn region_admitted(runtime: &Runtime, region: Region<'_>) -> bool {
    represent::dispatch_admitted(runtime, region)
        && region.admits_fresh_f32_cpu(runtime)
        && !(region.limits().candidates < 3
            || !runtime.cpu_executor().client_prepares(runtime.cpu_client())
            || region.nodes().is_empty()
            || region.nodes().len() > MAX_REGION_NODES
            || region.specs().len() > MAX_REGION_SPECS
            || region.specs().iter().any(|spec| spec.rank() > MAX_RANK)
            || region
                .nodes()
                .iter()
                .map(|node| node.inputs().len())
                .sum::<usize>()
                > MAX_REGION_INPUT_EDGES
            || region
                .outputs()
                .iter()
                .enumerate()
                .any(|(ordinal, slot)| region.outputs()[..ordinal].contains(slot))
            || region.nodes().iter().any(|node| {
                node.outputs().len() != 1
                    || runtime
                        .catalog()
                        .operation(node.operation_id())
                        .expect("source")
                        .aliases()
                        != [OutputAlias::Fresh]
            })
            || !region
                .nodes()
                .iter()
                .any(|node| node.identity().name == "matmul")
            || region
                .nodes()
                .iter()
                .any(|node| !is_physical_operation(runtime, node)))
}

/// Each node's plan selected on its own, in region order.
fn select_originals(
    runtime: &Runtime,
    region: Region<'_>,
) -> Result<Option<Vec<Plan>>, TensorError> {
    let specs = region.specs();
    let mut originals = Vec::with_capacity(region.nodes().len());

    for node in region.nodes() {
        let inputs = node
            .inputs()
            .iter()
            .map(|slot| specs[slot.index()].clone())
            .collect();
        let output = specs[node.outputs()[0].index()].clone();

        let Some(original) = select_node(runtime, node, (inputs, output, false))? else {
            return Ok(None);
        };

        originals.push(original);
    }

    Ok(Some(originals))
}

/// Ordinal of the last node that reads each slot; region outputs live past the last node.
fn last_readers(region: Region<'_>, count: usize) -> Vec<usize> {
    let mut last = vec![0; count];

    for (ordinal, node) in region.nodes().iter().enumerate() {
        for input in node.inputs() {
            last[input.index()] = ordinal;
        }
    }

    for output in region.outputs() {
        last[output.index()] = region.nodes().len();
    }

    last
}

/// Every node's plan and walk, reselected where a represented slot changes its inputs or output.
fn rebuild_nodes(
    runtime: &Runtime,
    region: Region<'_>,
    (originals, representations): (Vec<Plan>, &[Option<Representation>]),
) -> Result<Option<Rebuilt>, TensorError> {
    let specs = region.specs();
    let mut nodes = Vec::with_capacity(region.nodes().len());
    let mut walks = Vec::with_capacity(region.nodes().len());

    for (node, original) in region.nodes().iter().zip(originals) {
        let matmul = node.identity().name == "matmul";
        let prepared = matmul && representations[node.inputs()[1].index()].is_some();
        let slot = node.outputs()[0].index();

        let output_representation = representations[slot]
            .as_ref()
            .filter(|representation| representation.preparation == Preparation::Producer);

        let plan = if !prepared && output_representation.is_none() {
            original
        } else {
            let mut inputs = original.inputs.into_vec();

            if prepared {
                inputs[1] = representations[node.inputs()[1].index()]
                    .as_ref()
                    .expect("prepared")
                    .spec
                    .clone();
            }

            let output = output_representation.map_or_else(
                || specs[slot].clone(),
                |representation| representation.spec.clone(),
            );

            let Some(plan) = select_node(runtime, node, (inputs, output, prepared))? else {
                return Ok(None);
            };
            plan
        };

        let walk = (!matmul).then(|| Walk::new(&plan.inputs, &plan.outputs[0]));

        nodes.push(plan);
        walks.push(walk);
    }

    Ok(Some((nodes, walks)))
}

/// The region's plan: the last node's plan emptied and bound to the whole-region schedule.
fn assemble(runtime: &Runtime, region: Region<'_>, schedule: PhysicalSchedule) -> Plan {
    let scratch =
        super::scratch::ScratchPlan::physical(region, (&schedule.representations, &schedule.last));
    let source = snapshot(runtime, region);
    let mut plan = schedule.nodes.last().expect("nonempty").empty_clone();
    plan.inputs = region.inputs().into();
    plan.outputs = region
        .outputs()
        .iter()
        .map(|slot| schedule.specs[slot.index()].clone())
        .collect();
    plan.aliases = region.aliases().into();
    plan.failure = region.failure();
    plan.source = Some(Arc::new(source));
    plan.scratch = scratch.into_iter().collect();

    let mut issued = schedule
        .nodes
        .iter()
        .fold(0u64, |total, node| total.saturating_add(node.cost.bytes()));

    for (slot, representation) in schedule.representations.iter().enumerate() {
        let Some(representation) = representation else {
            continue;
        };

        let logical = (schedule.specs[slot].layout.numel() as u64).saturating_mul(4);
        issued = issued.saturating_add(match representation.preparation {
            Preparation::Pack => logical.saturating_add(representation.bytes as u64),
            Preparation::Producer => (representation.bytes as u64).saturating_sub(logical),
            Preparation::Direct => 0,
        });
    }

    let source_work = RegionWork::new(region).facts;
    let issued_known = schedule.nodes.iter().all(|node| {
        node.configuration.identity() != KernelConfiguration::OPAQUE.identity()
            && node.configuration.work().dtype_bytes() != 0
    });

    // An undeclared node retains a source-stream proxy for ranking, never a
    // partial sum presented as the whole region's issued traffic.
    if !issued_known {
        issued = source_work.logical_bytes();
    }

    let work = WorkFacts::analytical(
        (source_work.flops(), source_work.logical_bytes(), issued, 0),
        (if issued_known { 4 } else { 0 }, 1, 1),
        false,
    );

    plan.configuration = plan.configuration.with_work(work);
    plan.cost = estimate_cost(CostInput::from_work(
        schedule
            .nodes
            .iter()
            .map(|node| node.configuration.workers())
            .max()
            .unwrap_or(1),
        work,
        false,
    ));

    plan.physical = Some(Box::new(schedule));
    plan
}

fn is_physical_operation(runtime: &Runtime, node: &RegionNode) -> bool {
    let catalog = runtime.catalog();
    [
        catalog.operation_for::<crate::ops::Matmul>(),
        catalog.operation_for::<crate::ops::Add>(),
        catalog.operation_for::<crate::ops::Sub>(),
        catalog.operation_for::<crate::ops::Mul>(),
        catalog.operation_for::<crate::ops::Square>(),
    ]
    .into_iter()
    .flatten()
    .any(|descriptor| descriptor.id() == node.operation_id())
}

pub(super) fn snapshot(runtime: &Runtime, region: Region<'_>) -> Fusion {
    Fusion {
        training: None,
        catalog: Arc::clone(runtime.catalog()),
        limits: region.limits(),
        inputs: region
            .inputs()
            .iter()
            .map(|spec| InputDeclaration {
                spec: spec.clone(),
                dimensions: None,
            })
            .collect(),
        nodes: region
            .nodes()
            .iter()
            .map(|node| RegionNode {
                descriptor: node.operation_id(),
                identity: node.identity(),
                inputs: node.inputs().into(),
                outputs: node.outputs().into(),
                key: node.key().cloned(),
                operation: Box::new(CapturedOperation {
                    descriptor: node.operation_id(),
                    attributes: node.operation.snapshot(),
                }),
            })
            .collect(),
        outputs: region.outputs().into(),
        identity: region.identity().cloned(),
    }
}

impl Plan {
    fn empty_clone(&self) -> Self {
        Self {
            source: None,
            tiled: None,
            physical: None,
            scratch: Box::new([]),
            operation: self.operation,
            attributes: self.attributes.clone(),
            inputs: Box::new([]),
            outputs: Box::new([]),
            numerics: self.numerics,
            failure: self.failure,
            aliases: Box::new([]),
            kernel: self.kernel,
            kernel_index: self.kernel_index,
            configuration: self.configuration,
            hardware_epoch: self.hardware_epoch,
            worker_limit: self.worker_limit,
            cost: self.cost,
            fallback: self.fallback,
            extension: Extension::None,
        }
    }
}

#[cfg(test)]
mod tests;
