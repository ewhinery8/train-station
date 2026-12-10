//! Completed repeated calls retire the final result before the clock is stopped.

use super::{NativeCase, RunDescriptor, measure_completed};
use crate::ValidationError;
use crate::fixture::FixtureDtype;
use crate::worker::TimingTicket;
use crate::worker::ffi::{ExportQuery, NativeResult, PART_METADATA};
use crate::worker::native::{OwnedInputs, decode_shape};

/// Recipe100 exports fixed input ordinals, including undefined unrequested slots.
pub(super) fn trunc_backward(
    prepared: NativeResult,
    (case, owned, ticket): (&NativeCase, &OwnedInputs, TimingTicket),
    clock: super::Clock,
) -> Result<(u64, u64), ValidationError> {
    let output = prepared.export(ExportQuery {
        ordinal: 0,
        part: PART_METADATA,
    })?;
    drop(prepared);

    let descriptor = RunDescriptor::div_trunc_completed();
    let probe = case.run(&descriptor)?;

    let mut metadata = Vec::with_capacity(3);
    for ordinal in 0..3 {
        metadata.push(probe.export(ExportQuery {
            ordinal,
            part: PART_METADATA,
        })?);
    }

    let bytes = trunc_bytes(&metadata, (&output, owned, ticket))?;
    drop(probe);

    let elapsed = measure_with_clock(
        || case.run(&descriptor),
        (ticket.warmup(), ticket.iterations()),
        clock,
    )?;

    Ok((elapsed, bytes))
}

fn trunc_bytes(
    metadata: &[Vec<u8>],
    (output, owned, ticket): (&[u8], &OwnedInputs, TimingTicket),
) -> Result<u64, ValidationError> {
    if metadata.len() != 3 || metadata[0] != output {
        return Err(ValidationError::process(
            "completed trunc output metadata differs",
        ));
    }

    let shapes = [
        (ticket.rank_a(), ticket.dims_a()),
        (ticket.rank_b(), ticket.dims_b()),
    ];
    let mut bytes = 0;
    for (ordinal, meta) in metadata.iter().enumerate() {
        let dtype = meta
            .get(..4)
            .map(|code| u32::from_le_bytes(code.try_into().expect("dtype")))
            .ok_or_else(|| ValidationError::process("completed trunc metadata is truncated"))?;

        let shape = decode_shape(meta)?;

        if ordinal != 0 {
            let input = &owned.descriptors[ordinal - 1];
            if input.requires_grad == 0 {
                if meta != &[0; 8] {
                    return Err(ValidationError::process(
                        "completed trunc published an unrequested gradient",
                    ));
                }
                continue;
            }

            let (rank, dimensions) = shapes[ordinal - 1];
            if dtype != input.dtype
                || shape
                    != dimensions[..usize::from(rank)]
                        .iter()
                        .map(|&dim| u64::from(dim))
                        .collect::<Vec<_>>()
            {
                return Err(ValidationError::process(
                    "completed trunc gradient metadata differs from input",
                ));
            }
        }

        let width = FixtureDtype::coded(dtype)
            .ok_or_else(|| ValidationError::process("completed trunc omitted a published tensor"))?
            .width as u64;
        bytes += shape.iter().product::<u64>() * width;
    }

    Ok(bytes)
}

#[cfg(test)]
pub(super) fn measure<T>(
    invoke: impl FnMut() -> Result<T, ValidationError>,
    counts: (u16, u32),
) -> Result<u64, ValidationError> {
    measure_with_clock(invoke, counts, super::Clock::Collect)
}

pub(super) fn measure_with_clock<T>(
    mut invoke: impl FnMut() -> Result<T, ValidationError>,
    counts: (u16, u32),
    clock: super::Clock,
) -> Result<u64, ValidationError> {
    let (elapsed, ()) = super::measure_repeated_with_clock::<false, _>(
        || {
            drop(invoke()?);
            Ok(())
        },
        counts,
        clock,
    )?;
    Ok(elapsed)
}

/// The seven operations that retire every row of the recipe. `Add`, `Sub`, `Mul` and `Div`
/// are absent on purpose: those recipes also serve the frozen generated rows, so retirement
/// is the literal-row flag from `native_fixture`, not this list.
pub(super) fn handles_recipe(recipe: crate::worker::RecipeId) -> bool {
    matches!(
        recipe,
        crate::worker::RecipeId::Eq
            | crate::worker::RecipeId::Ne
            | crate::worker::RecipeId::Lt
            | crate::worker::RecipeId::Le
            | crate::worker::RecipeId::Gt
            | crate::worker::RecipeId::Ge
            | crate::worker::RecipeId::DivTrunc
    )
}

/// The forward and backward clock of a literal row. The candidate times the output and the
/// requested leaf gradients; here the output handle and every gradient, which the call publishes
/// no further, drop inside the clock, final iteration included. The seed is `ones_like` of the
/// output, so a half result carries a half cotangent, and each gradient has its operand's shape
/// and dtype.
pub(super) fn literal_backward(
    prepared: NativeResult,
    (case, owned, ticket): (&NativeCase, &OwnedInputs, TimingTicket),
    (completed_mixed, clock): (bool, super::Clock),
) -> Result<(u64, u64), ValidationError> {
    if completed_mixed {
        let output = prepared.export(ExportQuery {
            ordinal: 0,
            part: PART_METADATA,
        })?;
        drop(prepared);

        let descriptor = RunDescriptor::mixed_floor_completed();
        let probe = case.run(&descriptor)?;

        let requested = owned
            .descriptors
            .iter()
            .filter(|input| input.requires_grad != 0)
            .count() as u32;

        let mut metadata = Vec::with_capacity(1 + requested as usize);
        for ordinal in 0..=requested {
            metadata.push(probe.export(ExportQuery {
                ordinal,
                part: PART_METADATA,
            })?);
        }

        let bytes = floor_bytes(&metadata, (&output, owned, ticket))?;
        drop(probe);
        let elapsed = measure_with_clock(
            || case.run(&descriptor),
            (ticket.warmup(), ticket.iterations()),
            clock,
        )?;

        return Ok((elapsed, bytes));
    }

    drop(prepared);
    let (elapsed, output_bytes) = measure_completed(
        case,
        (RunDescriptor::forward_backward_timed(), 1),
        ((ticket.warmup(), ticket.iterations()), clock),
    )?;

    Ok((elapsed, output_bytes + gradient_bytes(owned, ticket)))
}

/// The completed floor bytes from the actual exports: the output must be the prepared output and
/// each requested leaf slot, in input order, carries that operand's dtype and shape. A missing,
/// swapped, wrong-width, unrequested or unknown-dtype slot is a refusal, never a default width.
fn floor_bytes(
    metadata: &[Vec<u8>],
    (output, owned, ticket): (&[u8], &OwnedInputs, TimingTicket),
) -> Result<u64, ValidationError> {
    let shapes = [
        (ticket.rank_a(), ticket.dims_a()),
        (ticket.rank_b(), ticket.dims_b()),
    ];

    let requested: Vec<_> = owned
        .descriptors
        .iter()
        .zip(shapes)
        .filter(|(input, _)| input.requires_grad != 0)
        .collect();

    if metadata.len() != 1 + requested.len() || metadata[0] != output {
        return Err(ValidationError::process(
            "completed floor publication differs from the prepared output or requested slots",
        ));
    }

    let width = |meta: &[u8]| {
        meta.get(..4)
            .map(|code| u32::from_le_bytes(code.try_into().expect("dtype")))
            .and_then(FixtureDtype::coded)
            .map(|dtype| dtype.width as u64)
            .ok_or_else(|| ValidationError::process("completed floor omitted a published tensor"))
    };

    let mut bytes = decode_shape(output)?.iter().product::<u64>() * width(output)?;
    for (meta, (input, (rank, dimensions))) in metadata[1..].iter().zip(requested) {
        let expected: Vec<u64> = dimensions[..usize::from(rank)]
            .iter()
            .map(|&dimension| u64::from(dimension))
            .collect();

        let published = FixtureDtype::coded(input.dtype)
            .ok_or_else(|| ValidationError::process("completed floor input dtype is unknown"))?
            .width as u64;

        if meta.get(..4) != Some(&input.dtype.to_le_bytes()[..]) || decode_shape(meta)? != expected
        {
            return Err(ValidationError::process(
                "completed floor gradient metadata differs from input",
            ));
        }
        bytes += expected.iter().product::<u64>() * published;
    }

    Ok(bytes)
}

fn gradient_bytes(owned: &OwnedInputs, ticket: TimingTicket) -> u64 {
    let shapes = [
        (ticket.rank_a(), ticket.dims_a()),
        (ticket.rank_b(), ticket.dims_b()),
    ];

    owned
        .descriptors
        .iter()
        .zip(shapes)
        .filter(|(descriptor, _)| descriptor.requires_grad != 0)
        .map(|(descriptor, (rank, dimensions))| {
            let width = FixtureDtype::coded(descriptor.dtype).map_or(4, |dtype| dtype.width as u64);
            dimensions[..usize::from(rank)]
                .iter()
                .fold(width, |bytes, &dimension| bytes * u64::from(dimension))
        })
        .sum()
}

pub(super) fn output_bytes(result: &NativeResult) -> Result<u64, ValidationError> {
    output_bytes_at(result, 0)
}

pub(super) fn output_bytes_at(result: &NativeResult, ordinal: u32) -> Result<u64, ValidationError> {
    let meta = result.export(ExportQuery {
        ordinal,
        part: PART_METADATA,
    })?;

    let tag = meta
        .get(..4)
        .map(|bytes| u32::from_le_bytes(bytes.try_into().expect("dtype")));
    let width = tag
        .and_then(FixtureDtype::coded)
        .map_or(4, |dtype| dtype.width as u64);

    Ok(decode_shape(&meta)?.iter().product::<u64>() * width)
}

#[cfg(test)]
mod tests;
