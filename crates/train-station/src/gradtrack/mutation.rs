//! Leaf mutation guards: preflight before an in-place update, identity rebind and generation
//! advance.

use std::rc::Rc;

use crate::error::{ErrorKind, TensorError};
use crate::tensor::Tensor;

use crate::gradtrack::graph::{TrackRef, TrackSlot};
use crate::gradtrack::is_highball;

/// Leaf mutation preflight before `rebind`.
pub(crate) fn pilot(target: &Tensor) -> Result<(), TensorError> {
    let Some(track) = target.track() else {
        return Ok(());
    };
    let Some((slot, generation)) = track.as_leaf() else {
        return Ok(());
    };

    if target.value().runtime().air_brake_held() {
        return Err(TensorError::new(
            ErrorKind::Gradient,
            "leaf mutation during reverse-mode pass",
        ));
    }

    if slot.generation() != generation {
        return Err(TensorError::new(
            ErrorKind::Gradient,
            "stale leaf clone cannot be mutated",
        ));
    }

    if is_highball() {
        return Err(TensorError::new(
            ErrorKind::Gradient,
            "in-place update on a requires-grad leaf",
        ));
    }

    Ok(())
}

pub(crate) fn rebind_tracked(target: &mut Tensor, replacement: Tensor) {
    let (value, track) = replacement.into_parts();
    if let Some(TrackRef::Leaf { slot, .. }) = target.track() {
        let slot = Rc::clone(slot);
        slot.bump();
        let generation = slot.generation();
        target.set_value(value);
        target.set_track(Some(TrackRef::Leaf { slot, generation }));
        return;
    }

    target.set_value(value);
    target.set_track(track);
}

/// Exclusive host-mutation protection. BlueFlag: a worker protection that keeps
/// others off the car while host mutation may have begun.
///
/// On drop (including unwind), advances the leaf generation and preserves gradients
/// when a leaf slot was armed. Failed functional mutation commits nothing; this
/// guard commits identity advancement once writes could occur.
pub(crate) struct BlueFlag {
    slot: Option<Rc<TrackSlot>>,
    track: *mut Option<TrackRef>,
    armed: bool,
}

impl BlueFlag {
    /// Arms protection for `tensor`. Writes may occur after this returns.
    pub(crate) fn arm(tensor: &mut Tensor) -> Self {
        let slot = match tensor.track() {
            Some(TrackRef::Leaf { slot, .. }) => Some(Rc::clone(slot)),
            _ => None,
        };
        Self {
            slot,
            track: std::ptr::from_mut(tensor.track_slot_mut()),
            armed: true,
        }
    }
}

impl Drop for BlueFlag {
    fn drop(&mut self) {
        if !self.armed {
            return;
        }

        self.armed = false;

        let Some(slot) = self.slot.take() else {
            return;
        };

        slot.bump();
        let generation = slot.generation();
        // SAFETY: `arm` borrowed `&mut Tensor` for the guard's lifetime; the
        // track field remains live and exclusively owned by that tensor.
        unsafe {
            *self.track = Some(TrackRef::Leaf { slot, generation });
        }
    }
}
