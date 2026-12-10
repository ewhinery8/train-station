//! Private output and observation allowance, held before any reference work.

use crate::execution::TrialSubject;
use crate::runtime::tuning::{TuningDecline, TuningState};

/// Owner-local reservation. The process trial slot separately bounds concurrent owners.
pub(super) struct TrialAllowance<'a> {
    state: &'a TuningState,
    bytes: u64,
}

impl TuningState {
    pub(super) fn reserve_trial(
        &self,
        subject: &TrialSubject<'_>,
    ) -> Result<TrialAllowance<'_>, TuningDecline> {
        let bytes = match subject {
            TrialSubject::Variants(replay) => replay.scratch_bytes(),
            _ => subject.output_bytes().checked_mul(2),
        }
        .ok_or(TuningDecline::Memory)?;

        let held = self
            .scratch_held
            .get()
            .checked_add(bytes)
            .filter(|&held| held <= self.policy.scratch_bytes())
            .ok_or(TuningDecline::Memory)?;
        self.scratch_held.set(held);
        #[cfg(test)]
        self.scratch_peak.set(self.scratch_peak.get().max(held));

        Ok(TrialAllowance { state: self, bytes })
    }
}

impl Drop for TrialAllowance<'_> {
    fn drop(&mut self) {
        self.state
            .scratch_held
            .set(self.state.scratch_held.get() - self.bytes);
    }
}
