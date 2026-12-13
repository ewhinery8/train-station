//! Shared same-thread policy and synchronous overrides; no graph roots are retained.

use std::cell::{Cell, RefCell};
use std::rc::Rc;

use crate::runtime::{DeferralDiagnostics, DeferralPolicy, Runtime, RuntimeBuilder};
pub(super) mod diagnostics;
pub(super) mod policy;

#[derive(Debug)]
pub(super) struct DeferralState {
    policy: Cell<DeferralPolicy>,
    current: Cell<Option<DeferralPolicy>>,
    scopes: RefCell<Vec<(usize, DeferralPolicy)>>,
    next_scope: Cell<usize>,
}

impl DeferralState {
    pub(super) fn new(policy: DeferralPolicy) -> Self {
        Self {
            policy: Cell::new(policy),
            current: Cell::new(None),
            scopes: RefCell::new(Vec::new()),
            next_scope: Cell::new(0),
        }
    }
}

/// Scoped [`DeferralPolicy`] override for a runtime and its forks on the current thread.
///
/// Created by [`Runtime::deferral_scope`]. The newest live guard wins, including after
/// out-of-order drops or unwinding. Dropping the last guard restores the runtime's own
/// policy as set at that moment, not a copy saved when the guard was created.
///
/// The guard is neither `Send` nor `Sync`. Do not hold it across an async suspension point:
/// other work on the same thread using these runtimes would observe the override. Other
/// threads and unrelated runtimes are unaffected. Forgetting a guard keeps its override
/// alive.
#[must_use]
#[derive(Debug)]
pub struct DeferralGuard {
    state: Rc<DeferralState>,
    scope: usize,
}

impl Drop for DeferralGuard {
    fn drop(&mut self) {
        let mut scopes = self.state.scopes.borrow_mut();
        let position = scopes
            .iter()
            .position(|&(scope, _)| scope == self.scope)
            .expect("live deferral scope");
        scopes.remove(position);

        self.state
            .current
            .set(scopes.last().map(|&(_, policy)| policy));

        if scopes.is_empty() {
            *scopes = Vec::new();
            self.state.next_scope.set(0);
        }
    }
}

impl Runtime {
    /// The forward deferral policy in effect, including the newest live scoped override.
    #[inline]
    pub fn deferral_policy(&self) -> DeferralPolicy {
        let state = &self.inner.deferral;
        state.current.get().unwrap_or_else(|| state.policy.get())
    }

    /// Sets the deferral policy for future forward admissions of this runtime and its forks.
    ///
    /// Work already pending is not revisited; a later consumer counts it under the new
    /// bounds. Live [`deferral_scope`](Self::deferral_scope) overrides take precedence until
    /// dropped. Backward passes keep their own fixed bound.
    #[inline]
    pub fn set_deferral_policy(&self, policy: DeferralPolicy) {
        self.inner.deferral.policy.set(policy);
    }

    /// Overrides the deferral policy for this runtime and its forks on the current thread
    /// until the returned guard is dropped.
    ///
    /// See [`DeferralGuard`] for nesting, unwinding and async behavior.
    pub fn deferral_scope(&self, policy: DeferralPolicy) -> DeferralGuard {
        let state = &self.inner.deferral;
        let scope = state.next_scope.get();
        state
            .next_scope
            .set(scope.checked_add(1).expect("deferral scope IDs exhausted"));

        state.scopes.borrow_mut().push((scope, policy));
        state.current.set(Some(policy));

        DeferralGuard {
            state: Rc::clone(state),
            scope,
        }
    }

    /// Forward-admission counters of this runtime; its forks are not included.
    #[inline]
    pub fn deferral_diagnostics(&self) -> DeferralDiagnostics {
        self.inner.deferral_diagnostics.get()
    }

    pub(crate) fn note_forward_admission(&self, pending: (usize, usize), forced: bool) {
        if self.air_brake_held() {
            return;
        }

        let mut diagnostics = self.inner.deferral_diagnostics.get();
        diagnostics.forced_realizations = diagnostics
            .forced_realizations
            .saturating_add(usize::from(forced));
        diagnostics.high_water_invocations = diagnostics.high_water_invocations.max(pending.0);
        diagnostics.high_water_bytes = diagnostics.high_water_bytes.max(pending.1);

        self.inner.deferral_diagnostics.set(diagnostics);
    }
}

impl RuntimeBuilder {
    /// Sets the initial [`DeferralPolicy`] for forward admission; backward passes keep their own
    /// fixed bound.
    #[inline]
    #[must_use]
    pub fn deferral_policy(mut self, policy: DeferralPolicy) -> Self {
        self.deferral_policy = policy;
        self
    }
}
