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

/// Synchronous policy override for this runtime and its forks on the current thread.
///
/// The newest live guard wins, including after out-of-order drops or unwinding.
/// Dropping the final guard restores the latest live setting, not a saved copy.
/// `!Send + !Sync`; do not hold across async suspension, since other work on the
/// same thread using these owners would observe it. Other runtime families and
/// other threads are unaffected. Forgetting a guard keeps its override alive.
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
    /// Effective forward policy, including the newest live scoped override.
    #[inline]
    pub fn deferral_policy(&self) -> DeferralPolicy {
        let state = &self.inner.deferral;
        state.current.get().unwrap_or_else(|| state.policy.get())
    }

    /// Changes future forward admissions for this owner and its forks.
    ///
    /// Existing work is not traversed now; a future consumer includes it under
    /// the new bound. Live scoped overrides take precedence until dropped.
    /// Backward keeps its internal 64-invocation/16 MiB cut.
    #[inline]
    pub fn set_deferral_policy(&self, policy: DeferralPolicy) {
        self.inner.deferral.policy.set(policy);
    }

    /// Overrides forward admission for this owner and its forks on this thread.
    /// See [`DeferralGuard`] for nesting, unwind and async behavior.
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

    /// Forward admission counts and high waters for this owner (not its forks).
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
    /// Sets forward admission bounds; backward keeps its internal work budget.
    #[inline]
    #[must_use]
    pub fn deferral_policy(mut self, policy: DeferralPolicy) -> Self {
        self.deferral_policy = policy;
        self
    }
}
