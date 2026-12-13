//! Padded representation choice for matmul right operands read by two or more nodes.

use crate::kernel::{PackingChoice, layout_access};
use crate::operation::TensorSpec;
use crate::plan::{Plan, Region, RegionNode};
use crate::tensor::Layout;
use crate::{Runtime, TensorError};

use super::{Preparation, Representation};

/// Additional bytes one represented slot, and all represented slots together, may occupy.
const REPRESENTATION_BYTES_LIMIT: usize = 64 * 1024 * 1024;

pub(super) fn dispatch_admitted(runtime: &Runtime, region: Region<'_>) -> bool {
    runtime.dispatch_mode().is_automatic()
        || region
            .nodes()
            .iter()
            .any(|node| forced_square_team(runtime, node))
}

pub(super) fn forced_square_team(runtime: &Runtime, node: &RegionNode) -> bool {
    let mode = runtime.dispatch_mode();
    if mode.forced_workers().unwrap_or(1) <= 1 {
        return false;
    }

    let catalog = runtime.catalog();
    let Some(square) = catalog.operation_for::<crate::ops::Square>() else {
        return false;
    };

    square.id() == node.operation_id()
        && square.all_candidates().iter().any(|&index| {
            let kernel = &catalog.kernels()[index as usize];
            mode.forced_name() == Some(kernel.identity().name)
                && mode.forced_version() == Some(kernel.identity().version)
                && mode
                    .forced_provider()
                    .is_none_or(|provider| kernel.provider() == provider)
        })
}

/// Borrowed inputs every slot's representation decision reads.
pub(super) struct SlotContext<'a> {
    pub(super) region: Region<'a>,
    pub(super) originals: &'a [Plan],
}

pub(super) fn producer_teams_admitted(
    context: &SlotContext<'_>,
    representations: &[Option<Representation>],
) -> bool {
    context
        .region
        .nodes()
        .iter()
        .zip(context.originals)
        .all(|(node, plan)| {
            node.identity().name == "matmul"
                || plan.configuration.workers() == 1
                || representations[node.outputs()[0].index()]
                    .as_ref()
                    .is_some_and(|representation| {
                        representation.preparation == Preparation::Producer
                    })
        })
}

/// Budget and last-reader state carried from one slot to the next.
struct SlotBudget<'a> {
    representation_bytes: usize,
    last: &'a mut [usize],
}

/// The padded representation chosen for each slot, if any, in slot order.
pub(super) fn represent_slots(
    context: &SlotContext<'_>,
    last: &mut [usize],
) -> Result<Vec<Option<Representation>>, TensorError> {
    let mut budget = SlotBudget {
        representation_bytes: 0,
        last,
    };
    let mut representations = vec![None; context.region.specs().len()];

    for (slot, representation) in representations.iter_mut().enumerate() {
        *representation = represent_slot(context, slot, &mut budget)?;
    }

    Ok(representations)
}

/// Ordinals of the matmul nodes that read `slot` as their right operand.
fn readers_of(region: Region<'_>, slot: usize) -> Vec<usize> {
    region
        .nodes()
        .iter()
        .enumerate()
        .filter(|(_, node)| {
            node.identity().name == "matmul"
                && node
                    .inputs()
                    .get(1)
                    .is_some_and(|input| input.index() == slot)
        })
        .map(|(ordinal, _)| ordinal)
        .collect()
}

/// Row pitch and total bytes of the spec with its N rows padded to 64 bytes.
fn padded_pitch(spec: &TensorSpec) -> Option<(usize, usize)> {
    // Padding is N row pitch only; logical K never changes.
    let pitch = spec.shape()[1]
        .checked_mul(4)
        .and_then(|bytes| bytes.checked_add(63))
        .map(|bytes| bytes & !63);
    let pitch = pitch?;
    let bytes = spec.shape()[0].checked_mul(pitch)?;

    if pitch > isize::MAX as usize {
        return None;
    }

    Some((pitch, bytes))
}

fn represent_slot(
    context: &SlotContext<'_>,
    slot: usize,
    budget: &mut SlotBudget<'_>,
) -> Result<Option<Representation>, TensorError> {
    let SlotContext { region, originals } = *context;
    let spec = &region.specs()[slot];

    if spec.rank() != 2 || spec.layout.numel() == 0 {
        return Ok(None);
    }

    let readers = readers_of(region, slot);

    if readers.len() < 2 {
        return Ok(None);
    }

    let producer = region
        .nodes()
        .iter()
        .position(|node| node.outputs()[0].index() == slot);
    let escaping = region.outputs().iter().any(|output| output.index() == slot);

    let Some((pitch, bytes)) = padded_pitch(spec) else {
        return Ok(None);
    };

    let (logical, _, issued) = layout_access(&spec.layout, spec.layout.numel() as u64);
    let prepared = bytes as u64;
    let producer_write = if producer.is_some() { logical } else { 0 };

    let direct = readers.iter().fold(producer_write, |total, &reader| {
        // A reader that packs, on a shared panel or on its workers' own, prepares the slot.
        let preparation = if originals[reader].configuration.packing() == PackingChoice::Direct {
            0
        } else {
            logical.saturating_mul(2)
        };
        total.saturating_add(issued).saturating_add(preparation)
    });

    let represented_reads = logical.saturating_mul(readers.len() as u64);
    let separate = producer_write
        .saturating_add(issued)
        .saturating_add(prepared)
        .saturating_add(represented_reads);
    let producer_cost = prepared.saturating_add(represented_reads);

    // Every selected non-matmul node has already proved its tile domain and mapping.
    let eligible_producer = producer
        .is_some_and(|ordinal| region.nodes()[ordinal].identity().name != "matmul")
        && !escaping
        && region.uses()[slot] == readers.len();
    let written_by_producer =
        eligible_producer && producer_cost < direct && producer_cost <= separate;

    if !written_by_producer && (direct <= separate || logical < 256) {
        return Ok(None);
    }

    let compatible = !written_by_producer
        && spec.layout.byte_offset() == 0
        && spec.layout.byte_strides() == [pitch as isize, 4];

    let preparation = if written_by_producer {
        Preparation::Producer
    } else if compatible {
        Preparation::Direct
    } else {
        Preparation::Pack
    };

    let bytes = if compatible { 0 } else { bytes };

    if budget.representation_bytes.saturating_add(bytes) > REPRESENTATION_BYTES_LIMIT {
        return Ok(None);
    }
    budget.representation_bytes += bytes;

    if producer.is_some()
        && preparation == Preparation::Pack
        && !escaping
        && region.uses()[slot] == readers.len()
    {
        budget.last[slot] = readers[0];
    }

    Ok(Some(Representation {
        spec: if compatible {
            spec.clone()
        } else {
            let layout = Layout::with_offset_strides(spec.shape(), 0, &[pitch as isize, 4], 4)?;
            TensorSpec::new(spec.dtype, layout, spec.device)
        },
        bytes,
        producer,
        first: readers[0],
        last: *readers.last().expect("two readers"),
        preparation,
        alternatives: [
            if compatible {
                producer_write.saturating_add(issued.saturating_mul(readers.len() as u64))
            } else {
                direct
            },
            separate,
            if eligible_producer {
                producer_cost
            } else {
                u64::MAX
            },
        ],
    }))
}
