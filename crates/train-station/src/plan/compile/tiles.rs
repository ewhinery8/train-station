//! Interpreted tile plans for compiled variants, built from a bound region.
//!
//! The same discovery rules as automatic fusion, applied to a declared definition:
//! a linear chain of tile-capable elementwise nodes whose every output has the final
//! shape. Operands need not be packed; they are classified and gathered at execution.
use std::sync::Arc;

use crate::execution::{GATHER_MAX, MAX_EXTERNAL};
use crate::kernel::{
    KernelSignature,
    team_budget::{BANDWIDTH_TEAM, wide_teams},
};
use crate::operation::{Numerics, OutputAlias, TensorSpec};
use crate::plan::{
    Fusion, Plan, Region, clamped_worker_limit,
    layout::{maps_elementwise, select_node},
    scratch::ScratchPlan,
    tile_schedule::{ScheduleFacts, class_floor, configure},
    tiled::{TileInput, TileNode, TiledSchedule, pair_nodes},
};
use crate::tensor::Layout;
use crate::{F32_DTYPE, Runtime, TensorError};

/// Rebinds the retained body to actual inferred metadata. Probe agreement is not a
/// proof of an extension's shape, representation or tile domain at another extent.
pub(in crate::plan) fn admits_binding(
    region: Region<'_>,
    (plan, layout): (&Plan, &Layout),
) -> bool {
    let expected = TensorSpec::new(plan.outputs[0].dtype, layout, plan.outputs[0].device);

    if region
        .nodes()
        .iter()
        .any(|node| region.specs()[node.outputs()[0].index()].as_borrowed() != expected)
    {
        return false;
    }

    let Some(tiled) = &plan.tiled else {
        return true;
    };

    // The retained chain and input admission establish F32 on the same CPU device.
    // Gathering offers each unary/binary input in the actual packed output layout.
    let inputs = [expected; 2];
    let output = [expected];

    for (node, tile) in region.nodes().iter().zip(tiled.nodes.iter()) {
        if node
            .inputs()
            .iter()
            .any(|slot| !maps_elementwise(&region.specs()[slot.index()].layout, layout))
        {
            return false;
        }

        let signature = KernelSignature {
            inputs: &inputs[..node.inputs().len()],
            outputs: &output,
            numerics: plan.numerics,
        };
        let kernel = &region.fusion.catalog.kernels()[tile.kernel];
        if !kernel.supports(tile.attributes.as_any(), signature)
            || !kernel.supports_tile(tile.attributes.as_any(), signature)
        {
            return false;
        }
    }

    true
}

/// Selected kernels of a linear chain and the plan of its terminal node.
pub(in crate::plan) struct Chain {
    pub(in crate::plan) nodes: Vec<TileNode>,
    pub(in crate::plan) base: Plan,
}

/// What a tile plan is built for.
#[derive(Clone, Copy)]
pub(in crate::plan) struct TileTarget<'a> {
    pub(in crate::plan) definition: &'a Arc<Fusion>,
    /// Exact layouts are frozen, so the traversal is computed once.
    pub(in crate::plan) exact: bool,
    /// Largest team of the class this plan serves.
    pub(in crate::plan) workers: u32,
}

/// Returns the chain when every node is a single-use unary/binary F32 tile kernel
/// and every declared external input is read.
pub(in crate::plan) fn chain(
    runtime: &Runtime,
    region: Region<'_>,
) -> Result<Option<Chain>, TensorError> {
    let Some(device) = runtime.cpu_device() else {
        return Ok(None);
    };

    let (nodes, specs) = (region.nodes(), region.specs());
    let external = region.inputs().len();
    let [output] = region.outputs() else {
        return Ok(None);
    };

    // Walks and gather reservations are indexed by every declared external slot.
    // An unused input need not map to the result, so leave this definition to its
    // complete source before selecting nodes or constructing any traversal.
    if region.uses()[..external].contains(&0) {
        return Ok(None);
    }

    if nodes.is_empty()
        || nodes.len() > 64
        || external > MAX_EXTERNAL
        || !region.effects().is_pure()
        || region.numerics() != Numerics::STRICT
        || region.aliases() != [OutputAlias::Fresh]
        || nodes.last().map(|node| node.outputs()) != Some(std::slice::from_ref(output))
        || specs
            .iter()
            .any(|spec| spec.dtype != F32_DTYPE.identity() || spec.device != device.identity())
    {
        return Ok(None);
    }

    let shape = specs[output.index()].shape();
    if shape.is_empty() || specs[output.index()].layout.numel() == 0 {
        return Ok(None);
    }

    let mut tile_nodes = Vec::with_capacity(nodes.len());
    let mut base = None;

    for (ordinal, node) in nodes.iter().enumerate() {
        let out = node.outputs().first().map(|slot| slot.index());
        let previous = ordinal
            .checked_sub(1)
            .map(|index| nodes[index].outputs()[0].index());

        let mut inputs = Vec::with_capacity(2);
        let mut chained = 0;

        for slot in node.inputs() {
            if Some(slot.index()) == previous {
                chained += 1;
                inputs.push(TileInput::Previous);
            } else if slot.index() < external {
                inputs.push(TileInput::External(slot.index()));
            } else {
                return Ok(None);
            }
        }

        let Some(out) = out.filter(|&out| {
            node.outputs().len() == 1
                && (1..=2).contains(&inputs.len())
                && chained == usize::from(ordinal > 0)
                && region.uses()[out] == 1
                && node.identity().name != "matmul"
                && specs[out].shape() == shape
                && specs[out].layout.is_contiguous()
                && specs[out].layout.byte_offset() == 0
        }) else {
            return Ok(None);
        };

        let operands = node
            .inputs()
            .iter()
            .map(|slot| specs[slot.index()].clone())
            .collect();
        let Some(plan) = select_node(runtime, node, (operands, specs[out].clone(), false))? else {
            return Ok(None);
        };

        tile_nodes.push(TileNode {
            operation: node.operation_id(),
            attributes: plan.attributes.clone(),
            inputs: inputs.into_boxed_slice(),
            kernel: plan.kernel_index,
            configuration: plan.configuration,
            paired: false,
        });

        base = Some(plan);
    }

    Ok(base.map(|base| Chain {
        nodes: tile_nodes,
        base,
    }))
}

/// Issued traffic class floors for the worker counts a chain can use, ascending.
pub(in crate::plan) fn class_floors(
    chain: &Chain,
    runtime: &Runtime,
    minimum: usize,
) -> Vec<(u32, usize)> {
    let mut nodes = chain.nodes.clone();
    pair_nodes(runtime, &mut nodes);
    let limit = clamped_worker_limit(runtime);
    let mut floors = vec![(1, minimum)];

    let wide = wide_teams(limit).filter(|&workers| workers <= BANDWIDTH_TEAM);
    for workers in [2u32, 4].into_iter().chain(wide) {
        if workers <= limit {
            floors.push((workers, class_floor(&nodes, workers).max(minimum)));
        }
    }

    floors
}

/// Interpreted tile schedule for the bound region's output, or `None` when no
/// candidate is cheaper than the source operations.
pub(in crate::plan) fn tile_plan(
    runtime: &Runtime,
    region: Region<'_>,
    target: TileTarget<'_>,
) -> Result<Option<Plan>, TensorError> {
    if !runtime.catalog().fusion || !runtime.dispatch_mode().is_automatic() {
        return Ok(None);
    }

    let Some(Chain { mut nodes, base }) = chain(runtime, region)? else {
        return Ok(None);
    };

    pair_nodes(runtime, &mut nodes);
    let external = region.inputs().len();
    let gather_slots = external.min(GATHER_MAX);
    let output = region.specs()[region.outputs()[0].index()].clone();
    let mut plan = base;
    plan.inputs = region.inputs().into();
    plan.outputs = Box::from([output.clone()]);
    plan.aliases = region.aliases().into();
    plan.failure = region.failure();

    let l1_budget = runtime
        .cpu_hardware()
        .cache_groups()
        .iter()
        .filter(|group| group.level() == 1)
        .filter_map(|group| group.size_bytes())
        .min()
        .unwrap_or(32 * 1024);

    let Some((configurations, scratch_slots)) = configure(
        &mut plan,
        &nodes,
        ScheduleFacts {
            numel: output.layout.numel(),
            external_inputs: external,
            l1_budget,
            // Input classification binds the actual gather resources at invocation.
            gather_slots: 0,
            workers: target.workers,
            // A compiled variant is tuned as part of its application, never alone.
            ladder: None,
        },
    ) else {
        return Ok(None);
    };

    let Some(scratch) = ScratchPlan::tiled_variants(&configurations, (scratch_slots, gather_slots))
    else {
        return Ok(None);
    };

    plan.scratch = scratch;
    let walk = target
        .exact
        .then(|| crate::plan::iteration::Walk::new(region.inputs(), &output));

    plan.tiled = Some(Box::new(TiledSchedule {
        nodes: nodes.into_boxed_slice(),
        configurations,
        scratch_slots,
        gather_slots,
        guarded: true,
        walk,
    }));

    plan.source = Some(Arc::clone(target.definition));
    Ok(Some(plan))
}
