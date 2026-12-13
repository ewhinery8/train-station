//! Synchronous thread-local recording scopes. The newest live guard wins.

use std::cell::{Cell, RefCell};
use std::marker::PhantomData;
use std::mem::ManuallyDrop;

thread_local! {
    static MODE: Cell<GradMode> = const { Cell::new(GradMode::Highball) };
    // Guards can live in TLS initialized before this registry. Keep it available
    // through TLS teardown; the final guard releases overflow storage in leave.
    // Forgetting a guard retains its slot and any overflow storage.
    static SCOPES: RefCell<ManuallyDrop<ModeScopes>> =
        const { RefCell::new(ManuallyDrop::new(ModeScopes::new())) };
}

/// Internal recording mode. Public [`no_grad`], [`enable_grad`], and
/// [`set_grad_enabled`] set it, and [`is_grad_enabled`] reads it.
#[derive(Clone, Copy, Debug, Eq, PartialEq, Hash)]
pub(crate) enum GradMode {
    /// Recording is off.
    DarkTerritory,
    /// Recording is allowed.
    Highball,
}

/// Guard for a thread-local gradient-recording scope, from [`no_grad`], [`enable_grad`] or
/// [`set_grad_enabled`].
///
/// The scope ends when the guard is dropped, including on unwind. The most recently created
/// live guard decides the mode, even when guards are dropped out of order; with no live
/// guard, recording is enabled. Recording happens only when [`is_grad_enabled`] and a
/// participating tensor tracks gradients. A guard does not change
/// [`Tensor::tracks_grad`](crate::Tensor::tracks_grad) and is not a train/eval switch.
///
/// The guard is `!Send + !Sync`. Do not hold it across an async suspension: it keeps
/// affecting other work polled on the same thread while its task is suspended.
#[derive(Debug)]
pub struct GradGuard {
    scope: ScopeId,
    _local: PhantomData<*const ()>,
}

/// Disables gradient recording on this thread until the returned guard is dropped
/// (`torch.no_grad`).
///
/// Operations and in-place updates inside the scope are not recorded. See [`GradGuard`] for
/// nesting and async caveats.
///
/// # Examples
///
/// ```
/// use train_station::{Tensor, is_grad_enabled, no_grad};
///
/// let weight = Tensor::scalar(2.0_f32)?.requires_grad(true)?;
/// let untracked = {
///     let _guard = no_grad();
///     assert!(!is_grad_enabled());
///     weight.mul_scalar(3.0_f32)?
/// };
/// assert!(!untracked.tracks_grad());
/// assert!(is_grad_enabled());
/// # Ok::<(), train_station::TensorError>(())
/// ```
#[must_use]
#[inline]
pub fn no_grad() -> GradGuard {
    set_grad_enabled(false)
}

/// Enables gradient recording on this thread until the returned guard is dropped
/// (`torch.enable_grad`).
///
/// Use it to re-enable recording inside a [`no_grad`] scope. See [`GradGuard`] for nesting
/// and async caveats.
#[must_use]
#[inline]
pub fn enable_grad() -> GradGuard {
    set_grad_enabled(true)
}

/// Sets gradient recording on this thread until the returned guard is dropped
/// (`torch.set_grad_enabled`).
///
/// `enabled` selects [`enable_grad`] when true and [`no_grad`] when false. See [`GradGuard`]
/// for nesting and async caveats.
#[must_use]
#[inline]
pub fn set_grad_enabled(enabled: bool) -> GradGuard {
    enter(if enabled {
        GradMode::Highball
    } else {
        GradMode::DarkTerritory
    })
}

/// Whether gradient recording is enabled on this thread (`torch.is_grad_enabled`).
///
/// Recording is enabled by default; the newest live [`GradGuard`] decides. This does not read
/// [`Tensor::tracks_grad`](crate::Tensor::tracks_grad).
#[inline]
pub fn is_grad_enabled() -> bool {
    grad_mode() == GradMode::Highball
}

/// Whether gradient recording is enabled on the current thread.
#[inline]
pub(crate) fn is_highball() -> bool {
    is_grad_enabled()
}

#[inline]
pub(crate) fn grad_mode() -> GradMode {
    MODE.with(Cell::get)
}

/// Run `body` under a synchronous disabled recording scope.
#[inline]
pub(crate) fn dark_territory<T>(body: impl FnOnce() -> T) -> T {
    let _guard = enter(GradMode::DarkTerritory);
    body()
}

#[inline]
fn enter(mode: GradMode) -> GradGuard {
    let scope = SCOPES.with(|scopes| scopes.borrow_mut().enter(mode));
    MODE.with(|cell| cell.set(mode));

    GradGuard {
        scope,
        _local: PhantomData,
    }
}

impl Drop for GradGuard {
    fn drop(&mut self) {
        let mode = SCOPES.with(|scopes| scopes.borrow_mut().leave(self.scope));
        MODE.with(|cell| cell.set(mode));
    }
}

#[derive(Clone, Copy, Debug, Eq, PartialEq, Hash)]
struct ScopeId(usize);

#[derive(Clone, Copy, Debug, Eq, PartialEq, Hash)]
struct ModeScope {
    mode: GradMode,
    previous: Option<ScopeId>,
    // For a vacant slot, this is the next slot on the free list.
    next: Option<ScopeId>,
}

/// Live scope links with stable indices; ordinary two-scope nesting stays inline.
#[derive(Debug)]
struct ModeScopes {
    inline: [ModeScope; 2],
    overflow: Vec<ModeScope>,
    newest: Option<ScopeId>,
    free: Option<ScopeId>,
}

impl ModeScopes {
    const fn new() -> Self {
        let vacant = ModeScope {
            mode: GradMode::Highball,
            previous: None,
            next: None,
        };

        Self {
            inline: [
                ModeScope {
                    next: Some(ScopeId(1)),
                    ..vacant
                },
                vacant,
            ],
            overflow: Vec::new(),
            newest: None,
            free: Some(ScopeId(0)),
        }
    }

    #[inline]
    fn scope(&mut self, scope: ScopeId) -> &mut ModeScope {
        if scope.0 < self.inline.len() {
            &mut self.inline[scope.0]
        } else {
            &mut self.overflow[scope.0 - self.inline.len()]
        }
    }

    fn enter(&mut self, mode: GradMode) -> ScopeId {
        let frame = ModeScope {
            mode,
            previous: self.newest,
            next: None,
        };
        let scope = if let Some(scope) = self.free {
            self.free = self.scope(scope).next;
            *self.scope(scope) = frame;
            scope
        } else {
            let scope = ScopeId(self.inline.len() + self.overflow.len());
            self.overflow.push(frame);
            scope
        };

        if let Some(previous) = self.newest {
            self.scope(previous).next = Some(scope);
        }
        self.newest = Some(scope);
        scope
    }

    fn leave(&mut self, scope: ScopeId) -> GradMode {
        let frame = *self.scope(scope);

        if let Some(previous) = frame.previous {
            self.scope(previous).next = frame.next;
        }

        if let Some(next) = frame.next {
            self.scope(next).previous = frame.previous;
        } else {
            self.newest = frame.previous;
        }

        let Some(newest) = self.newest else {
            // Release peak-depth storage when the scope group ends.
            *self = Self::new();
            return GradMode::Highball;
        };

        self.scope(scope).next = self.free;
        self.free = Some(scope);
        self.scope(newest).mode
    }
}

#[cfg(test)]
mod tests;
