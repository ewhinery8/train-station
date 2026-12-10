//! Force-only reuse of an already completed, exclusively owned F32 destination.

use std::cell::Cell;

use train_station::{ErrorKind, Tensor, TensorError};

thread_local! {
    static REUSE: Cell<bool> = const { Cell::new(false) };
}

pub(crate) fn with_reuse<T>(body: impl FnOnce() -> T) -> T {
    struct Restore(bool);
    impl Drop for Restore {
        fn drop(&mut self) {
            REUSE.set(self.0);
        }
    }
    let _restore = Restore(REUSE.replace(true));
    body()
}

/// The practical recipe owner proved equal frozen F32 vector shapes before setup.
pub(crate) fn add(target: &mut Tensor, other: &Tensor) -> Result<(), TensorError> {
    if !REUSE.get() {
        return target.add_(other);
    }

    let source = other.host_read::<f32>()?;
    match target.try_write::<f32, _>(|values| {
        for (value, increment) in values.iter_mut().zip(source.as_ref()) {
            *value = crate::experiment::stores::scalar_add(*value, *increment);
        }
    }) {
        Ok(()) => Ok(()),
        Err(error) if error.kind() == ErrorKind::Allocation => target.add_(other),
        Err(error) => Err(error),
    }
}

#[cfg(test)]
mod tests;
