//! Shared adjoints for recorded metadata views.
use crate::error::{ErrorKind, TensorError};
use crate::gradtrack::{SavedValue, ViewOp, ViewSave, item, scatter_slice, sum_to};
use crate::tensor::Tensor;

pub(super) fn view_vjp(
    _attributes: &dyn std::any::Any,
    saved: &[SavedValue],
    cotangents: &[Tensor],
) -> Result<Vec<Tensor>, TensorError> {
    let save = saved
        .first()
        .ok_or_else(|| TensorError::new(ErrorKind::Gradient, "view save is missing"))?;
    let gy = cotangents
        .first()
        .ok_or_else(|| TensorError::new(ErrorKind::Gradient, "view cotangent is missing"))?;

    if gy.device().identity() != crate::runtime::CPU_DEVICE
        && !(gy.numel() == 0
            && save.item().is_none()
            && matches!(
                save.view()?.op,
                ViewOp::Slice { .. } | ViewOp::Select { .. }
            ))
        && (save.item().is_some()
            || matches!(
                save.view()?.op,
                ViewOp::Slice { .. }
                    | ViewOp::Select { .. }
                    | ViewOp::Unfold { .. }
                    | ViewOp::Index(_)
            ))
    {
        return Err(TensorError::new(
            ErrorKind::Device,
            "view scatter gradient requires a CPU kernel",
        ));
    }

    let parent = match save.item() {
        Some(item) => item::item_adjoint(item, gy)?,
        None => adjoint_view(save.view()?, gy)?,
    };
    Ok(vec![parent])
}

fn adjoint_view(view: &ViewSave, gy: &Tensor) -> Result<Tensor, TensorError> {
    match view.op {
        ViewOp::ToDevice(device) => gy.to_device(
            gy.value()
                .runtime()
                .device(device)
                .expect("saved copy device belongs to the gradient owner"),
        ),
        ViewOp::Reshape | ViewOp::Flatten => gy.contiguous()?.reshape(view.parent.shape()),
        ViewOp::Transpose { dim0, dim1 } => gy.transpose(dim0 as isize, dim1 as isize),
        ViewOp::Permute => {
            let rank = view.perm.len();
            let mut inverse = vec![0isize; rank];
            for (axis, &source) in view.perm.iter().enumerate() {
                inverse[source] = axis as isize;
            }
            gy.permute(&inverse)
        }
        ViewOp::SqueezeAll => gy.contiguous()?.reshape(view.parent.shape()),
        ViewOp::Squeeze { .. } => gy.contiguous()?.reshape(view.parent.shape()),
        ViewOp::Unsqueeze { dim } => gy.squeeze(Some(dim as isize)),
        ViewOp::Expand => sum_to(gy, view.parent.shape()),
        ViewOp::Slice { .. } => scatter_slice(gy, view),
        ViewOp::Select { dim, index } => {
            let placed = gy.unsqueeze(dim as isize)?;
            scatter_slice(
                &placed,
                &ViewSave {
                    op: ViewOp::Slice {
                        dim,
                        start: index,
                        end: index + 1,
                    },
                    parent: view.parent.clone(),
                    perm: Box::from([]),
                },
            )
        }
        ViewOp::Unfold { dim, size, step } => crate::ops::unfold_adjoint(
            gy,
            &view.parent,
            crate::ops::WindowAdjoint::new(dim, size, step),
        ),
        ViewOp::Index(ref axes) => crate::ops::index_adjoint(gy, view.parent.shape(), axes),
    }
}

pub(super) fn higher_view(
    attributes: &dyn std::any::Any,
    saved: &[SavedValue],
    cotangents: &[Tensor],
) -> Result<Vec<Tensor>, TensorError> {
    let save = &saved[0];
    let gy = &cotangents[0];

    if save.item().is_none() && matches!(save.view()?.op, ViewOp::Expand) {
        return Ok(vec![super::higher::sum_to(gy, save.layout().shape())?]);
    }

    let mut parts = view_vjp(attributes, saved, cotangents)?;
    let scatter = save.item().is_some()
        || matches!(
            save.view()?.op,
            ViewOp::Slice { .. } | ViewOp::Select { .. } | ViewOp::Unfold { .. } | ViewOp::Index(_)
        );
    if scatter {
        static RULE: super::DifferentiationVTable = super::DifferentiationVTable {
            save: super::SaveRequirements::new(super::SaveSet::none(1), super::SaveSet::none(1)),
            edges: super::SaveSet::all(1),
            vjp: inverse_vjp,
            can_defer: || false,
            requested_save: None,
            requested_vjp: None,
            higher: Some(inverse_higher),
        };

        if super::is_highball()
            && let Some(track) = gy.track()
        {
            let node = crate::gradtrack::graph::TrackNode::new(
                (
                    crate::consist::Consist::One([crate::gradtrack::graph::Coupler::from_ref(
                        track, 0,
                    )]),
                    crate::consist::Consist::Two([
                        SavedValue::from_layout(
                            gy.layout().clone(),
                            super::SavedOrigin::input(0),
                            gy.dtype().identity(),
                        )
                        .with_device(gy.device().id()),
                        save.snapshot(super::SavedOrigin::output(0)),
                    ]),
                    1,
                ),
                (&RULE, super::SavedAttributes::Unit),
                std::slice::from_ref(&parts[0]),
            );
            parts[0].set_track(Some(super::TrackRef::Node { node, ordinal: 0 }));
        }
    }

    Ok(parts)
}

fn inverse_higher(
    attributes: &dyn std::any::Any,
    request: super::HigherOrderVjp<'_>,
) -> Result<Vec<super::InputGradient>, TensorError> {
    let saved = request.node.pick_up(true)?;
    Ok(
        inverse_vjp(attributes, saved.values(), request.cotangents())?
            .into_iter()
            .enumerate()
            .map(|(input_ordinal, gradient)| super::InputGradient {
                input_ordinal,
                gradient,
            })
            .collect(),
    )
}

fn inverse_vjp(
    _: &dyn std::any::Any,
    saved: &[SavedValue],
    cotangents: &[Tensor],
) -> Result<Vec<Tensor>, TensorError> {
    let gy = &cotangents[0];
    let save = &saved[1];

    let part = if let Some(item) = save.item() {
        match item.position {
            super::ItemPosition::Element { index } => {
                gy.contiguous()?.flatten(0, -1)?.select(0, index as i64)?
            }
            super::ItemPosition::Slab { dim, index } => gy.select(dim as isize, index as i64)?,
        }
    } else {
        match &save.view()?.op {
            ViewOp::Slice { dim, start, end } => {
                gy.slice(*dim as isize, crate::SliceRange::new(*start, *end))?
            }
            ViewOp::Select { dim, index } => gy.select(*dim as isize, *index as i64)?,
            ViewOp::Unfold { dim, size, step } => {
                gy.unfold(crate::Unfold::new(*dim as isize, *size, *step))?
            }
            ViewOp::Index(axes) => crate::ops::index_from_axes(gy, axes)?,
            _ => unreachable!("only scatter adjoints record an inverse"),
        }
    };

    Ok(vec![part])
}
