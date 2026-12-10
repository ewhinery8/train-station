//! Explicit preparation: a whole session on representative inputs.

use std::sync::Arc;
use std::thread;

use crate::error::{ErrorKind, TensorError};
use crate::execution::{Compare, Fault, TrialSubject, prepare_executable};
use crate::plan::Executable;
use crate::runtime::Runtime;
use crate::runtime::tuning::adopt::Adoption;
use crate::runtime::tuning::candidates::{Call, shortlist_of};
use crate::runtime::tuning::key::{KeyFacts, attribute_key};
use crate::runtime::tuning::observe::Keyed;
use crate::runtime::tuning::operation_case::OperationCase;
use crate::runtime::tuning::preparation_report::Capture;
use crate::runtime::tuning::record::{Candidate, RecordState};
use crate::runtime::tuning::session::{Host, Progress, Session, Verdict};
use crate::runtime::tuning::stats::{Counter, TuningDecline};
use crate::runtime::tuning::subject::{Barren, KeyCache, Residency, Subject};
use crate::runtime::tuning::trial::TrialSlot;
use crate::runtime::tuning::{
    PreparationOutcome, PreparationReport, Rigor, TuningMode, TuningState,
};
use crate::tensor::Tensor;

/// Attempts to take a trial slot before a preparation gives up with no verdict.
const SLOT_ATTEMPTS: u32 = 1000;

impl Runtime {
    /// Measures `executable` on representative `inputs` under this runtime's
    /// [`TuningPolicy`](crate::TuningPolicy) and publishes only a tuning record.
    ///
    /// A plain single operation, a tiled region and a compiled definition are tuned; a
    /// physical-layout or native-code plan outside a compiled set is counted as
    /// unsupported and still returns `Ok`. A compiled definition whose operands live on a
    /// device is timed with each trial fenced to the completion of all its outputs; the
    /// outputs are compared bitwise on host copies after the timed span, and the trials run
    /// one at a time inside the runtime's bounded submission grant.
    ///
    /// The session runs synchronously within the policy's prepare budget, yielding to
    /// waiting production work; it never changes the inputs, the executable or any
    /// gradient history. A subject that cannot be replayed is recorded as declined and
    /// still returns `Ok`.
    /// Use [`Self::prepare_report`] to inspect what this call achieved.
    ///
    /// # Errors
    ///
    /// [`ErrorKind::Catalog`] when tuning is disabled, the executable belongs to
    /// another catalog or the arity differs; [`ErrorKind::Layout`] or
    /// [`ErrorKind::Execution`] when an input does not match the executable.
    pub fn prepare(
        &self,
        executable: &Arc<Executable>,
        inputs: &[&Tensor],
    ) -> Result<(), TensorError> {
        if self.tuning_policy().mode() == TuningMode::Disabled {
            return Err(TensorError::new(
                ErrorKind::Catalog,
                "tuning is disabled for this runtime",
            ));
        }

        executable.admit_for_tuning(self, inputs)?;
        prepare_executable(self, executable, inputs)
    }

    /// Prepares a representative binding and reports its outcome without running a
    /// production request. Like [`Self::prepare`], this may realize deferred inputs.
    /// The report covers this subject's successful private trials only, not input
    /// realization or unrelated automatic tuning triggered by it.
    ///
    /// A measured report is a preference for this binding, not a promise of resident
    /// workspace, a prepared training path or the next request's latency.
    /// Ordinary work gates and invocation guards still govern selection.
    ///
    /// ```
    /// use train_station::{BuiltinCpuProvider, Runtime, Tensor, TensorError,
    ///     TuningMode, TuningPolicy};
    ///
    /// let runtime = Runtime::builder()
    ///     .tuning(TuningPolicy::new().with_mode(TuningMode::Explicit))
    ///     .install(BuiltinCpuProvider)?
    ///     .build()?;
    /// let (plan, measured_binding) = runtime.enter(|| -> Result<_, TensorError> {
    ///     let input = Tensor::from_slice(&[1.0f32; 64])?;
    ///     let output = input.square()?;
    ///     let plan = output.executable().expect("deferred square");
    ///     let report = runtime.prepare_report(&plan, &[&input])?;
    ///     // Startup can accept the analytical path or require a measured binding.
    ///     Ok((plan, report.is_measured()))
    /// })?;
    /// // No production output has been evaluated by this startup workflow.
    /// # let _ = (plan, measured_binding);
    /// # Ok::<(), TensorError>(())
    /// ```
    ///
    /// # Errors
    ///
    /// The same validation errors as [`Self::prepare`], including disabled tuning.
    pub fn prepare_report(
        &self,
        executable: &Arc<Executable>,
        inputs: &[&Tensor],
    ) -> Result<PreparationReport, TensorError> {
        let capture = Capture::new(&self.tuning().preparation);
        self.prepare(executable, inputs)?;
        Ok(capture.report())
    }
}

impl TuningState {
    /// Prepares a single-operation call. Every outcome is a record or a counted
    /// decline.
    pub(crate) fn prepare_call(&self, call: &Call<'_>, trial: (Candidate, &TrialSubject<'_>)) {
        if call.tracked {
            self.decline_preparation(TuningDecline::TrackedInputs);
            return;
        }

        let mut shared = None;
        let Some(attributes) = attribute_key(call, &mut shared) else {
            self.decline_preparation(TuningDecline::NotReplayable);
            return;
        };

        let case = OperationCase {
            call,
            facts: KeyFacts::of(call, attributes),
            key: KeyCache::new(),
        };
        self.prepare(&case, trial);
    }

    /// Runs one preparation of `subject`. Every outcome is a record or a counted
    /// decline.
    pub(crate) fn prepare(&self, subject: &dyn Subject, trial: (Candidate, &TrialSubject<'_>)) {
        let before = self.counters.get(Counter::TrialRuns);
        let outcome = self.prepare_subject(subject, trial);
        let runs = self.counters.get(Counter::TrialRuns).saturating_sub(before);
        self.report_preparation(PreparationReport::new(outcome, runs));
    }

    /// Records declines made before a subject can be constructed.
    pub(crate) fn decline_preparation(&self, reason: TuningDecline) {
        self.counters.decline(reason);
        self.report_preparation(PreparationReport::new(
            PreparationOutcome::Declined(reason),
            0,
        ));
    }

    fn report_preparation(&self, report: PreparationReport) {
        if self.preparation.get().is_some() {
            self.preparation.set(Some(report));
        }
    }

    fn prepare_subject(
        &self,
        subject: &dyn Subject,
        (incumbent, trial): (Candidate, &TrialSubject<'_>),
    ) -> PreparationOutcome {
        if self.busy.get() {
            return PreparationOutcome::Inconclusive;
        }
        if subject.residency() == Residency::Cold {
            self.counters.decline(TuningDecline::Cold);
            return PreparationOutcome::Declined(TuningDecline::Cold);
        }
        if let Some(reason) = subject.ineligible(&incumbent) {
            self.counters.decline(reason);
            return PreparationOutcome::Declined(reason);
        }
        let Some((fingerprint, key)) = subject.owned() else {
            self.counters.decline(TuningDecline::KeyTooLarge);
            return PreparationOutcome::Declined(TuningDecline::KeyTooLarge);
        };

        self.bind_hardware(subject.runtime());
        if self.table_has(fingerprint, subject) == Some(RecordState::Imported) {
            let adoption = {
                let table = self.table.borrow();
                let found = table
                    .probe(fingerprint, |bytes| subject.matches(bytes))
                    .expect("imported record found above");
                Adoption::of(found.record)
            };
            self.adopt(
                &Keyed {
                    subject,
                    fingerprint,
                    incumbent,
                },
                adoption,
            );
        }

        match self.table_has(fingerprint, subject) {
            Some(RecordState::Stale | RecordState::Inconclusive) | None => {}
            Some(RecordState::Measured) => return PreparationOutcome::Reused,
            Some(RecordState::Analytical) => return PreparationOutcome::Estimate,
            Some(RecordState::Declined(reason)) => return PreparationOutcome::Declined(reason),
            Some(RecordState::Imported) => unreachable!("imported record was revalidated"),
        }

        let mut session = Session::new((fingerprint, key), vec![incumbent])
            .with_context((subject.bucket_fingerprint(), subject.residency()));
        let verdict = self.prepared_verdict(subject, (&mut session, trial));
        let mut outcome = match &verdict {
            Verdict::Measured { .. } => PreparationOutcome::Measured,
            Verdict::Analytical => PreparationOutcome::Estimate,
            Verdict::Inconclusive(_) => PreparationOutcome::Inconclusive,
            Verdict::Declined(reason) => PreparationOutcome::Declined(*reason),
        };

        self.finish(&mut session, verdict);

        if outcome == PreparationOutcome::Measured
            && self.table_has(fingerprint, subject) != Some(RecordState::Measured)
        {
            outcome = PreparationOutcome::Inconclusive;
        }
        trial.release_residue();

        outcome
    }

    /// The verdict of a preparation after subject eligibility has been checked.
    fn prepared_verdict(
        &self,
        subject: &dyn Subject,
        (session, trial): (&mut Session, &TrialSubject<'_>),
    ) -> Verdict {
        let incumbent = session.incumbent();
        if self.policy.rigor() == Rigor::Estimate {
            return Verdict::Analytical;
        }

        let started = self.now();
        let hints = self.bucket_hints(subject);
        let list = match shortlist_of(subject, incumbent, self.shortlist_bound(&hints)) {
            Ok(list) => list,
            Err(barren) => {
                let reason = match barren {
                    Barren::NotReplayable => TuningDecline::NotReplayable,
                    Barren::NoCandidates { omitted } => {
                        self.counters.add(Counter::Omitted, omitted as u64);
                        TuningDecline::NoCandidates
                    }
                };
                return Verdict::Declined(reason);
            }
        };

        self.counters.add(Counter::Omitted, list.omitted as u64);
        session.replace_candidates(list.candidates);
        let elapsed = self.now().saturating_sub(started);
        session.charge_enumeration(elapsed);
        self.counters.add(Counter::EnumerationNanos, elapsed);
        self.counters.bump(Counter::Sessions);

        self.quiet(|| self.run_prepared(session, trial))
    }

    fn run_prepared(&self, session: &mut Session, subject: &TrialSubject<'_>) -> Verdict {
        let _allowance = match self.reserve_trial(subject) {
            Ok(allowance) => allowance,
            Err(reason) => return Verdict::Declined(reason),
        };

        let started = self.now();
        let Some(slot) = self.prepared_slot(subject.runtime(), started) else {
            return Verdict::Inconclusive(Default::default());
        };

        let incumbent = session.incumbent();
        let reference = subject.reference_candidate(incumbent);
        let first = match subject.run(&reference, Compare::Keep) {
            Ok(run) => run,
            Err(Fault::Memory) => return Verdict::Declined(TuningDecline::Memory),
            Err(Fault::Unfit | Fault::Failed) => return Verdict::Inconclusive(Default::default()),
        };

        drop(slot);
        let first_cost = first.nanos.saturating_add(first.validation_nanos);
        self.charge(first_cost);
        session.charge_run(first_cost);
        self.counters.bump(Counter::TrialRuns);
        self.counters.add(Counter::TrialNanos, first.nanos);

        if u128::from(first.nanos) > self.policy.trial_ceiling().as_nanos() {
            return Verdict::Declined(TuningDecline::TooLong);
        }

        let Some(kept) = first.kept else {
            return Verdict::Inconclusive(Default::default());
        };
        let reference = kept.reference();
        let host = Host {
            state: self,
            subject,
            reference: &reference,
            limit_nanos: u64::try_from(self.policy.prepare_budget().as_nanos()).unwrap_or(u64::MAX),
            owner_nanos: None,
            reference_nanos: 0,
        };

        loop {
            let Some(slot) = self.prepared_slot(subject.runtime(), started) else {
                return Verdict::Inconclusive(Default::default());
            };
            let progress = session.advance(&host);
            drop(slot);
            if let Progress::Finished(verdict) = progress {
                return verdict;
            }
        }
    }

    /// Production and the preparation deadline take priority even for the first reference.
    fn prepared_slot(&self, runtime: &Runtime, started: u64) -> Option<TrialSlot> {
        for _ in 0..SLOT_ATTEMPTS {
            if u128::from(self.now().saturating_sub(started))
                >= self.policy.prepare_budget().as_nanos()
            {
                self.counters.bump(Counter::TimedOut);
                return None;
            }

            if runtime.cpu_executor().production_waiting() {
                self.counters.bump(Counter::Yielded);
            } else if let Some(slot) = TrialSlot::try_acquire() {
                return Some(slot);
            } else {
                self.counters.bump(Counter::SlotDenied);
            }
            thread::yield_now();
        }

        None
    }
}
