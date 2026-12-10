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
    /// Recording is off. DarkTerritory: unsignaled territory.
    DarkTerritory,
    /// Recording is allowed. Highball: proceed.
    Highball,
}

/// Synchronous thread-local recording scope, removed on drop and unwind.
///
/// `!Send + !Sync`. Does not change [`crate::Tensor::tracks_grad`] and is not
/// train/eval. Recording is on iff [`is_grad_enabled`] and a participating
/// tensor tracks gradients.
///
/// The most recently created live guard decides the mode, even when guards are
/// dropped out of order. With no live guards, recording is enabled.
/// Do not hold a guard across an async suspension: it continues to affect other
/// work polled on the same thread while its task is suspended.
#[derive(Debug)]
pub struct GradGuard {
    scope: ScopeId,
    _local: PhantomData<*const ()>,
}

/// Disables gradient recording until the returned guard is dropped.
///
/// The newest live [`GradGuard`] wins, including after out-of-order drops and
/// panic unwind. This is a synchronous thread-local scope; holding it across an
/// async suspension affects other work on that thread. Does not change
/// [`crate::Tensor::tracks_grad`]. An update inside this guard is not recorded.
#[must_use]
#[inline]
pub fn no_grad() -> GradGuard {
    set_grad_enabled(false)
}

/// Enables gradient recording until the returned guard is dropped.
///
/// The newest live [`GradGuard`] wins, including after out-of-order drops and
/// panic unwind. This is a synchronous thread-local scope; holding it across an
/// async suspension affects other work on that thread. Does not change
/// [`crate::Tensor::tracks_grad`].
#[must_use]
#[inline]
pub fn enable_grad() -> GradGuard {
    set_grad_enabled(true)
}

/// Sets gradient recording until the returned guard is dropped.
///
/// `enabled` selects the same modes as [`enable_grad`] and [`no_grad`].
/// The newest live [`GradGuard`] wins, including after out-of-order drops and
/// panic unwind. This is a synchronous thread-local scope; holding it across an
/// async suspension affects other work on that thread. Does not change
/// [`crate::Tensor::tracks_grad`]. An update inside a disabled guard is not recorded.
#[must_use]
#[inline]
pub fn set_grad_enabled(enabled: bool) -> GradGuard {
    enter(if enabled {
        GradMode::Highball
    } else {
        GradMode::DarkTerritory
    })
}

/// Whether gradient recording is enabled on this thread.
///
/// The default is enabled. The newest live [`no_grad`], [`enable_grad`], or
/// [`set_grad_enabled`] guard decides. This does not read or change
/// [`crate::Tensor::tracks_grad`].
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
