//! Source arithmetic and schedule traffic, without rate or address assumptions.
use crate::kernel::{KernelConfiguration, WorkFacts};
use crate::plan::compile::device::{configuration, elements};
use crate::plan::compile::report::Operands;
use crate::plan::compile::select::Selected;
use crate::plan::compile::variants::VariantSet;
use crate::plan::layout::Preparation;
use crate::plan::tile_schedule::{issued_per_element, staging_bytes};
use crate::plan::{Extension, Plan, Region, RegionNode};
use crate::{
    Add, Catalog, CatalogOpId, F32_DTYPE, F64_DTYPE, Layout, Matmul, Mul, OutputAlias, Square, Sub,
    Tensor, TensorSpec,
};

/// Compile-time source work; the owning plan caches the facts and knownness.
#[derive(Clone, Copy, Debug, Eq, PartialEq, Hash)]
pub(in crate::plan) struct RegionWork {
    pub(in crate::plan) facts: WorkFacts,
    pub(in crate::plan) operations: Option<u64>,
}

impl RegionWork {
    pub(in crate::plan) fn new(region: Region<'_>) -> Self {
        let catalog = &region.fusion.catalog;
        let pointwise = pointwise_ids(catalog);
        let matmul = catalog.operation_for::<Matmul>();
        let mut operations = Some(0u64);
        let mut logical = 0u64;

        for node in region.nodes() {
            let Some(output) = node
                .outputs()
                .first()
                .map(|slot| &region.specs()[slot.index()])
            else {
                operations = None;
                logical = logical.saturating_add(storage_streams(region, node));
                continue;
            };

            let numel = output.layout.numel() as u64;
            let width = output.layout.element_stride() as u64;
            let real = [F32_DTYPE.identity(), F64_DTYPE.identity()].contains(&output.dtype);

            if real && pointwise.contains(&Some(node.operation_id())) {
                operations = operations.map(|total| total.saturating_add(numel));
                logical = logical.saturating_add(
                    numel
                        .saturating_mul(width)
                        .saturating_mul(node.inputs().len() as u64 + 1),
                );
            } else if real && matmul.is_some_and(|entry| entry.id() == node.operation_id()) {
                let left = &region.specs()[node.inputs()[0].index()];
                let right = &region.specs()[node.inputs()[1].index()];
                let (flops, bytes) = matmul_work(left, right, output);
                operations = operations.map(|total| total.saturating_add(flops));
                logical = logical.saturating_add(bytes);
            } else {
                operations = None;
                logical = logical.saturating_add(storage_streams(region, node));
            }
        }

        let boundary = region
            .inputs()
            .iter()
            .chain(
                region
                    .outputs()
                    .iter()
                    .map(|slot| &region.specs()[slot.index()]),
            )
            .fold(0u64, |total, spec| {
                total.saturating_add(
                    (spec.layout.numel() as u64)
                        .saturating_mul(spec.layout.element_stride() as u64),
                )
            });

        Self {
            facts: WorkFacts::analytical(
                (operations.unwrap_or(0), logical, boundary, boundary),
                (
                    region.inputs()[0]
                        .layout
                        .element_stride()
                        .min(u16::MAX as usize) as u16,
                    1,
                    1,
                ),
                false,
            ),
            operations,
        }
    }
}

/// Storage-stream proxy for unmodeled operations; aliases do not invent output writes.
fn storage_streams(region: Region<'_>, node: &RegionNode) -> u64 {
    let descriptor = region
        .fusion
        .catalog
        .operation(node.operation_id())
        .expect("source operation");
    node.inputs()
        .iter()
        .chain(
            node.outputs()
                .iter()
                .zip(descriptor.aliases())
                .filter(|(_, alias)| **alias == OutputAlias::Fresh)
                .map(|(slot, _)| slot),
        )
        .fold(0u64, |total, slot| {
            let layout = &region.specs()[slot.index()].layout;
            total.saturating_add(
                (layout.numel() as u64).saturating_mul(layout.element_stride() as u64),
            )
        })
}

/// Shape variants admit a common output extent for every node; exact variants use
/// the frozen facts. The owning plan already caches its source work and output extent.
#[inline]
fn scale(plan: &Plan, value: u64, numel: usize) -> u64 {
    let elements = plan
        .outputs
        .first()
        .map_or(0, |output| output.layout.numel() as u64);

    if elements == numel as u64 {
        value
    } else {
        (value / elements.max(1)).saturating_mul(numel as u64)
    }
}

fn pointwise_ids(catalog: &Catalog) -> [Option<CatalogOpId>; 4] {
    [
        catalog.operation_for::<Add>(),
        catalog.operation_for::<Sub>(),
        catalog.operation_for::<Mul>(),
        catalog.operation_for::<Square>(),
    ]
    .map(|descriptor| descriptor.map(|entry| entry.id()))
}

fn pointwise_operations(plan: &Plan, numel: usize) -> Option<u64> {
    let source = plan.source.as_ref().expect("compiled tile source");
    let pointwise = pointwise_ids(&source.catalog);
    source
        .nodes
        .iter()
        .all(|node| pointwise.contains(&Some(node.operation_id())))
        .then(|| (source.nodes.len() as u64).saturating_mul(numel as u64))
}

fn matmul_work(left: &TensorSpec, right: &TensorSpec, output: &TensorSpec) -> (u64, u64) {
    let k = *left.shape().last().expect("matmul operand") as u64;
    let rows = if left.rank() > 1 {
        left.shape()[left.rank() - 2] as u64
    } else {
        1
    };
    let columns = if right.rank() > 1 {
        *right.shape().last().expect("matrix") as u64
    } else {
        1
    };

    let batch_rank = output.rank() - usize::from(left.rank() > 1) - usize::from(right.rank() > 1);
    let batch = output.shape()[..batch_rank]
        .iter()
        .fold(1u64, |total, &extent| total.saturating_mul(extent as u64));
    let operations = (output.layout.numel() as u64)
        .saturating_mul(k)
        .saturating_mul(2);

    let logical = batch
        .saturating_mul(output.layout.element_stride() as u64)
        .saturating_mul(
            rows.saturating_mul(k)
                .saturating_add(k.saturating_mul(columns))
                .saturating_add(rows.saturating_mul(columns)),
        );

    (operations, logical)
}

/// Invocation estimates. `None` means the provider/binding does not establish the fact.
#[derive(Clone, Copy, Debug, Eq, PartialEq, Hash)]
pub(in crate::plan) struct Work {
    pub(in crate::plan) operations: Option<u64>,
    pub(in crate::plan) logical: u64,
    pub(in crate::plan) logical_known: bool,
    pub(in crate::plan) issued: Option<u64>,
    pub(in crate::plan) scratch: Option<u64>,
    pub(in crate::plan) launches: Option<u64>,
    pub(in crate::plan) resident_launches: Option<u64>,
    pub(in crate::plan) cold_preparation: Option<u64>,
    pub(in crate::plan) resident_preparation: Option<u64>,
    pub(in crate::plan) transfers: Option<u64>,
    pub(in crate::plan) staging: u64,
    pub(in crate::plan) binding_pending: bool,
}

impl Work {
    pub(in crate::plan) const NONE: Self = Self {
        operations: None,
        logical: 0,
        logical_known: false,
        issued: None,
        scratch: None,
        launches: None,
        resident_launches: None,
        cold_preparation: None,
        resident_preparation: None,
        transfers: None,
        staging: 0,
        binding_pending: false,
    };
}

pub(in crate::plan) fn bound(set: &VariantSet, selected: &Selected) -> Work {
    let plan = &set.variants[selected.index].executable.plan;
    let numel = elements(&set.variants[selected.index].executable, selected);
    let configuration = configuration(set, selected);

    let generated = match &plan.extension {
        Extension::Native(native) => Some(native.work_known),
        Extension::Device(device) => Some(device.work_known),
        _ => None,
    };

    if let Some(known) = generated {
        let provider = configuration.work();

        // Listed provider facts are absolute facts of an exact schedule. The entry API
        // has no runtime-extent cost query and does not describe internal launches.
        let issued = (matches!(plan.extension, Extension::Device(_))
            && selected.layout.is_none()
            && provider.dtype_bytes() != 0)
            .then_some(provider.issued_bytes());

        return Work {
            operations: known.then(|| scale(plan, plan.cost.flops(), numel)),
            logical: scale(plan, plan.cost.logical_bytes(), numel),
            logical_known: known,
            issued,
            binding_pending: true,
            ..Work::NONE
        };
    }

    let known = plan.physical.is_some()
        || configuration.identity() != KernelConfiguration::OPAQUE.identity();
    let mut work = Work {
        operations: known.then_some(plan.cost.flops()),
        logical: plan.cost.logical_bytes(),
        logical_known: known,
        issued: known.then_some(plan.cost.bytes()),
        scratch: Some(configuration.resources().scratch_bytes()),
        launches: Some(1),
        resident_launches: Some(1),
        cold_preparation: Some(0),
        resident_preparation: Some(0),
        transfers: Some(0),
        staging: 0,
        binding_pending: false,
    };

    if plan.tiled.is_some() {
        tiled_work(plan, (numel, selected.gathered), &mut work);
    } else if plan.physical.is_some() {
        physical_work(plan, &mut work);
    }

    work
}

fn tiled_work(plan: &Plan, (numel, gathered): (usize, usize), work: &mut Work) {
    let tiled = plan.tiled.as_ref().expect("tiled work");
    let configuration = plan.configuration;
    let bytes = (numel as u64).saturating_mul(4);

    work.logical = bytes.saturating_mul(
        tiled
            .nodes
            .iter()
            .map(|node| node.inputs.len() as u64 + 1)
            .sum(),
    );

    work.operations = pointwise_operations(plan, numel);
    work.logical_known = work.operations.is_some();
    work.staging = staging_bytes(numel, gathered);
    work.issued = Some(
        bytes
            .saturating_mul(issued_per_element(&tiled.nodes))
            .saturating_add(work.staging),
    );

    work.scratch = Some(
        u64::from(configuration.tile_n())
            .saturating_mul(4)
            .saturating_mul((tiled.scratch_slots + gathered) as u64)
            .saturating_mul(u64::from(configuration.workers())),
    );
    work.launches = Some(
        (numel.div_ceil(usize::from(configuration.tile_n())) as u64)
            .saturating_mul(tiled.nodes.iter().filter(|node| !node.paired).count() as u64),
    );
    work.resident_launches = work.launches;

    // Gather::fill may bypass staging for an aligned unit-stride tile; the estimate
    // above is its upper bound until addresses and tile windows bind.
    work.binding_pending = true;
}

fn physical_work(plan: &Plan, work: &mut Work) {
    let schedule = plan.physical.as_ref().expect("physical work");
    let declared = plan.configuration.work().dtype_bytes() != 0;

    if !declared {
        work.issued = None;
    }

    let mut cold = 0u64;
    let mut repeated = 0u64;
    let mut external_pack = false;
    let mut cold_launches = schedule.nodes.len() as u64;
    let mut resident_launches = cold_launches;

    for (slot, representation) in schedule.representations.iter().enumerate() {
        let Some(representation) = representation else {
            continue;
        };

        if representation.preparation != Preparation::Pack {
            continue;
        }

        let source = &schedule.specs[slot];
        let traffic = (source.layout.numel() as u64)
            .saturating_mul(4)
            .saturating_add(representation.bytes as u64);
        cold = cold.saturating_add(traffic);
        cold_launches += 1;

        if slot >= plan.inputs.len() {
            repeated = repeated.saturating_add(traffic);
            resident_launches += 1;
        } else {
            external_pack = true;
        }
    }

    work.cold_preparation = Some(cold);
    work.resident_preparation = Some(repeated);
    work.launches = Some(cold_launches);
    work.resident_launches = Some(resident_launches);

    work.scratch = if external_pack || !declared {
        None
    } else {
        plan.scratch
            .first()
            .map(|scratch| scratch.bytes() as u64)
            .map(|bytes| {
                bytes.saturating_add(
                    schedule
                        .nodes
                        .iter()
                        .map(|node| node.configuration.resources().scratch_bytes())
                        .max()
                        .unwrap_or(0),
                )
            })
    };

    // Input-pack retention, node admission grants and aligned vector bodies bind later.
    work.binding_pending = true;
}

/// Gate facts from the selected source/schedule. Undeclared generated traffic uses a
/// boundary-stream proxy; physical schedules use source streams when a node is opaque.
/// Both proxies are cached at compilation, not claims about issued loads.
pub(in crate::plan) fn gate(set: &VariantSet, selected: &Selected) -> (u64, u64, u32) {
    let variant = &set.variants[selected.index].executable;
    let plan = &variant.plan;
    let numel = elements(variant, selected);
    let configuration = configuration(set, selected);

    let source = match &plan.extension {
        Extension::Native(native) => Some(native.work_known),
        Extension::Device(device) => Some(device.work_known),
        _ => None,
    };

    if let Some(known) = source {
        let provider = configuration.work();
        let issued = if matches!(plan.extension, Extension::Device(_))
            && selected.layout.is_none()
            && provider.dtype_bytes() != 0
        {
            provider.issued_bytes()
        } else {
            scale(plan, plan.cost.bytes(), numel)
        };

        return (
            issued,
            if known {
                scale(plan, plan.cost.flops(), numel)
            } else {
                0
            },
            configuration.workers(),
        );
    }

    if let Some(tiled) = &plan.tiled {
        return (
            (numel as u64)
                .saturating_mul(4)
                .saturating_mul(issued_per_element(&tiled.nodes))
                .saturating_add(staging_bytes(numel, selected.gathered)),
            pointwise_operations(plan, numel).unwrap_or(0),
            configuration.workers(),
        );
    }

    (
        plan.cost.bytes(),
        plan.cost.flops(),
        plan.physical
            .as_ref()
            .map_or(configuration.workers(), |schedule| {
                schedule
                    .nodes
                    .iter()
                    .map(|node| node.configuration.workers())
                    .max()
                    .unwrap_or(1)
            }),
    )
}

pub(in crate::plan) fn operands(plan: &Plan, inputs: &[&Tensor], output: &Layout) -> Operands {
    let nonpacked = inputs
        .iter()
        .filter(|input| {
            (plan.tiled.is_some() && input.shape() != output.shape())
                || !input.layout().is_contiguous()
        })
        .count();

    if let Some(schedule) = &plan.physical {
        let prepared = schedule.representations[..inputs.len()]
            .iter()
            .flatten()
            .filter(|representation| representation.preparation == Preparation::Pack)
            .count();
        if prepared > 0 {
            return Operands::Prepared(prepared);
        }
    }

    if nonpacked == 0 {
        Operands::Packed
    } else if plan.tiled.is_some() {
        Operands::Gathered(nonpacked)
    } else if matches!(plan.extension, Extension::Native(_) | Extension::Device(_)) {
        Operands::ProviderDefined(nonpacked)
    } else {
        Operands::StridedDirect(nonpacked)
    }
}
