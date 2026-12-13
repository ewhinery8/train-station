//! Gradients of basic indexing: the `index` view and the `set_index_` snapshot.
//!
//! The region map is injective (`IndexAxes`), so every gradient sample lands at
//! most once and is stored, never added: a `-0` seed stays `-0`, as in
//! `zeros().slice().copy_(grad)`.

use crate::error::TensorError;
use crate::execution::Value;
use crate::gradtrack::{
    Differentiation, InputGradient, RequestedDifferentiation, RequestedInputs, RequestedVjp,
    SaveKind, SaveRequirements, SaveSet, SavedOrigin, SavedOriginKind, SavedValue,
};
use crate::layout::{LogicalCopy, copy_logical};
use crate::ops::shared::adjoint::schedule::{checkout_dense, publish_checked};
use crate::ops::shared::sum::adjoint::sum_to;
use crate::tensor::Tensor;

use super::assign::{AssignIndex, strip_leading_ones};
use super::forward::walk::{Walk, copy_region, zero_region};
use super::plan::{self, IndexAxes};
use super::region_tiles::{RegionCopy, RegionLane};

#[cfg(test)]
thread_local! {
    /// Base and value gradients this thread has built, for the demand tests.
    static BUILT: std::cell::Cell<(usize, usize)> = const { std::cell::Cell::new((0, 0)) };
}

#[cfg(test)]
pub(super) fn built_gradients() -> (usize, usize) {
    BUILT.with(std::cell::Cell::get)
}

/// Scatter `cotangent` into zeros of the parent shape at the positions `axes` select.
pub(crate) fn index_adjoint(
    cotangent: &Tensor,
    parent_shape: &[usize],
    axes: &IndexAxes,
) -> Result<Tensor, TensorError> {
    let axes = axes.axes();
    let runtime = cotangent.value().runtime();
    let width = cotangent.dtype().width();
    let mut checked = checkout_dense(runtime, parent_shape, cotangent.value().dtype())?;
    let destination = checked.allocation.as_mut_ptr();
    let numel = checked.layout.numel();
    let count = plan::region_numel(axes);

    // A region that covers every parent position overwrites all of it.
    if count != numel {
        // SAFETY: fresh packed allocation contains numel elements of width bytes.
        unsafe {
            destination.write_bytes(0, numel * width);
        }
    }

    if count > 0 {
        let lease = Value::realize(cotangent.value())?;

        let walk = Walk::new(
            axes,
            checked.layout.byte_strides(),
            (
                cotangent.layout().byte_strides(),
                cotangent.layout().byte_offset() as isize,
            ),
        );

        let copy = RegionCopy {
            width,
            lane: RegionLane::from_features(runtime.cpu_features()),
        };

        // SAFETY: the walk addresses packed parent slots inside the exclusive
        // checkout and cotangent elements inside the realized `cotangent` span; the
        // two allocations are distinct.
        unsafe { copy_region(&walk, (destination, lease.as_ptr()), copy) };
        drop(lease);
    }

    Ok(publish_checked(runtime, checked))
}

impl Differentiation for AssignIndex {
    const SAVE: SaveRequirements = SaveRequirements::new(SaveSet::none(2), SaveSet::none(1));
    const EDGES: SaveSet = SaveSet::all(2);
    const REQUESTED: Option<RequestedDifferentiation<AssignIndex>> =
        Some(RequestedDifferentiation {
            save: assign_save,
            vjp: assign_requested,
        });

    fn vjp(
        attributes: &AssignIndex,
        saved: &[SavedValue],
        cotangents: &[Tensor],
    ) -> Result<Vec<Tensor>, TensorError> {
        let cotangent = &cotangents[0];
        let axes = &attributes.axes;

        Ok(vec![
            base_gradient(cotangent, axes)?,
            value_gradient(cotangent, axes, saved[1].layout().shape())?,
        ])
    }
}

fn assign_save(
    _attributes: &AssignIndex,
    demand: RequestedInputs<'_>,
    origin: SavedOrigin,
) -> SaveKind {
    if origin.kind() == SavedOriginKind::Input && demand.contains(origin.ordinal()) {
        SaveKind::Layout
    } else {
        SaveKind::None
    }
}

fn assign_requested(
    attributes: &AssignIndex,
    request: RequestedVjp<'_>,
) -> Result<Vec<InputGradient>, TensorError> {
    let cotangent = &request.cotangents()[0];
    let axes = &attributes.axes;
    let mut gradients = Vec::with_capacity(request.demand().len());

    for ordinal in request.demand().ordinals() {
        let gradient = if ordinal == 0 {
            base_gradient(cotangent, axes)?
        } else {
            let saved = request
                .saved(SavedOrigin::input(1))
                .expect("a demanded input keeps its layout");
            value_gradient(cotangent, axes, saved.layout().shape())?
        };

        gradients.push(InputGradient {
            input_ordinal: ordinal,
            gradient,
        });
    }

    Ok(gradients)
}

/// `cotangent` with the overwritten region zeroed. The replaced base values no longer
/// reach the output.
fn base_gradient(cotangent: &Tensor, axes: &IndexAxes) -> Result<Tensor, TensorError> {
    #[cfg(test)]
    BUILT.with(|built| built.set((built.get().0 + 1, built.get().1)));

    let axes = axes.axes();
    let runtime = cotangent.value().runtime();
    let width = cotangent.dtype().width();
    let mut checked = checkout_dense(runtime, cotangent.shape(), cotangent.value().dtype())?;
    let destination = checked.allocation.as_mut_ptr();
    let numel = checked.layout.numel();
    let count = plan::region_numel(axes);

    if count == numel {
        // SAFETY: fresh packed allocation contains numel elements of width bytes.
        unsafe {
            destination.write_bytes(0, numel * width);
        }
    } else {
        let lease = Value::realize(cotangent.value())?;
        // SAFETY: the lease covers the realized `cotangent` span; the checkout is a
        // fresh exclusive packed buffer of the same element count.
        unsafe {
            copy_logical(
                LogicalCopy {
                    source: lease.as_ptr(),
                    destination,
                    width,
                },
                cotangent.layout(),
                width,
            );
        }
        drop(lease);

        if count > 0 {
            let walk = Walk::parent_only(axes, checked.layout.byte_strides());
            // SAFETY: the walk addresses packed slots inside the exclusive checkout.
            unsafe { zero_region(width, &walk, destination) };
        }
    }

    Ok(publish_checked(runtime, checked))
}

/// The region of `cotangent`, summed over the axes the value broadcast along. A value
/// with extra leading size-1 axes gets them back as views.
fn value_gradient(
    cotangent: &Tensor,
    axes: &IndexAxes,
    value_shape: &[usize],
) -> Result<Tensor, TensorError> {
    #[cfg(test)]
    BUILT.with(|built| built.set((built.get().0, built.get().1 + 1)));

    let axes = axes.axes();

    if plan::region_numel(axes) == 0 {
        let runtime = cotangent.value().runtime();
        let mut checked = checkout_dense(runtime, value_shape, cotangent.value().dtype())?;

        // SAFETY: the checkout exclusively owns space for numel built-in floating
        // or complex elements; all these dtypes encode numeric zero as zero bytes.
        unsafe {
            checked
                .allocation
                .as_mut_ptr()
                .write_bytes(0, checked.layout.numel() * cotangent.dtype().width());
        }

        return Ok(publish_checked(runtime, checked));
    }

    let layout = plan::view_layout(axes, cotangent.layout())?;
    let region = Tensor::from_value(Value::alias_layout(cotangent.value(), layout));

    if region.numel() == value_shape.iter().product() {
        // Singleton axes change shape without replicating a value. Copy each seed
        // once: summing it into +0 would erase a negative zero.
        return region.compact()?.reshape(value_shape);
    }

    let stripped = strip_leading_ones(value_shape);
    let summed = sum_to(&region, stripped)?;

    if stripped.len() == value_shape.len() {
        Ok(summed)
    } else {
        summed.reshape(value_shape)
    }
}
