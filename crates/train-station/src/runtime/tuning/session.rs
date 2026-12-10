//! One tuning session: paired, rotated trials of a bounded shortlist against the
//! analytical incumbent, ending in a verdict.
//!
//! A session owns no record until it concludes. Each [`Session::advance`] runs at most
//! one pair (incumbent and candidate, in rotated order) on private outputs, so a
//! session spreads over many production calls and never delays one by more than a
//! pair.

use std::cmp::Reverse;
use std::panic::{AssertUnwindSafe, catch_unwind};

use crate::execution::{Compare, Fault, Reference, TrialRun, TrialSubject};
use crate::runtime::tuning::measure::{Summary, narrow};
use crate::runtime::tuning::record::{Candidate, Evidence, LadderEntry};
use crate::runtime::tuning::stats::{Counter, TuningDecline};
use crate::runtime::tuning::{QuarantineReason, Residency, TuningDiagnostic, TuningState};

/// Pairs skipped for a short grant before the session gives up with no verdict.
const MAX_SKIPPED: u16 = 64;
/// Recorded pairs after which a candidate that is not faster is abandoned.
const PRUNE_AFTER: usize = 3;
/// Ladder entries kept per record.
const LADDER_ENTRIES: usize = 3;

/// What a session concluded.
pub(crate) enum Verdict {
    Measured {
        winner: Candidate,
        evidence: Evidence,
        ladder: Vec<LadderEntry>,
    },
    Inconclusive(Evidence),
    Declined(TuningDecline),
    /// `Rigor::Estimate`: the analytical incumbent, confirmed without measurement.
    Analytical,
}

pub(crate) enum Progress {
    Continue,
    /// No pair ran: the grant was short. The session keeps its place.
    Skipped,
    Finished(Verdict),
}

/// Everything one advance needs from outside the session.
pub(crate) struct Host<'a> {
    pub(crate) state: &'a TuningState,
    pub(crate) subject: &'a TrialSubject<'a>,
    pub(crate) reference: &'a Reference,
    /// Trial nanoseconds this session may spend in total.
    pub(crate) limit_nanos: u64,
    /// Remaining lifetime trial nanoseconds of the owner, if bounded.
    pub(crate) owner_nanos: Option<u64>,
    /// Nanoseconds already spent making the reference for this step.
    pub(crate) reference_nanos: u64,
}

#[derive(Default)]
struct Lane {
    samples: Vec<(u32, u32)>,
    ran: u16,
    done: bool,
}

#[derive(Clone, Copy, Debug, Eq, PartialEq, Hash)]
enum Job {
    Measure(usize),
    Confirm(usize),
}

enum Fail {
    Skipped,
    Declined(TuningDecline),
    Quarantined,
    Stopped,
}

pub(crate) struct Session {
    pub(crate) fingerprint: u64,
    pub(crate) key: Box<[u8]>,
    /// Shape bucket of the key: where a winner is remembered as a proposal.
    pub(crate) bucket: u64,
    pub(crate) residency: Residency,
    candidates: Vec<Candidate>,
    lanes: Vec<Lane>,
    /// Index of the previous measured winner when this is a retune.
    previous: Option<usize>,
    pub(crate) quarantine: u64,
    pub(crate) staleness: u8,
    leader: Option<usize>,
    leader_chosen: bool,
    confirm: Vec<(u32, u32)>,
    spent_nanos: u64,
    enumeration_nanos: u64,
    skipped: u16,
    last_baseline: u64,
    timed_out: bool,
}

impl Session {
    /// A session over `candidates`, whose first entry is the analytical incumbent.
    pub(crate) fn new(key: (u64, Box<[u8]>), candidates: Vec<Candidate>) -> Self {
        Self {
            fingerprint: key.0,
            key: key.1,
            bucket: 0,
            residency: Residency::NotApplicable,
            lanes: candidates.iter().map(|_| Lane::default()).collect(),
            candidates,
            previous: None,
            quarantine: 0,
            staleness: 0,
            leader: None,
            leader_chosen: false,
            confirm: Vec::new(),
            spent_nanos: 0,
            enumeration_nanos: 0,
            skipped: 0,
            last_baseline: 0,
            timed_out: false,
        }
    }

    /// Records the shape bucket and residency the key was made under.
    #[must_use]
    pub(crate) fn with_context(mut self, (bucket, residency): (u64, Residency)) -> Self {
        self.bucket = bucket;
        self.residency = residency;
        self
    }

    /// Replaces the candidate list, incumbent first.
    pub(crate) fn replace_candidates(&mut self, candidates: Vec<Candidate>) {
        self.lanes = candidates.iter().map(|_| Lane::default()).collect();
        self.candidates = candidates;
    }

    /// The index of a candidate with this kernel and schedule, appended when absent.
    pub(crate) fn adopt(&mut self, candidate: Candidate) -> usize {
        let parameters = candidate.configuration.parameters();
        let found = self.candidates.iter().position(|existing| {
            existing.kernel_index == candidate.kernel_index
                && existing.configuration.parameters() == parameters
        });
        found.unwrap_or_else(|| {
            self.candidates.push(candidate);
            self.lanes.push(Lane::default());
            self.candidates.len() - 1
        })
    }

    /// Marks the candidate at `previous` as the winner being re-examined and carries
    /// the old record's quarantine and staleness forward.
    pub(crate) fn retune(&mut self, previous: Option<usize>, carried: (u64, u8)) {
        self.previous = previous;
        self.quarantine = carried.0;
        self.staleness = carried.1;

        for (index, candidate) in self.candidates.iter().enumerate() {
            if candidate.ordinal < 64 && self.quarantine >> candidate.ordinal & 1 == 1 {
                self.lanes[index].done = true;
            }
        }
    }

    /// Counts a step that could not start. True once enough were skipped that the
    /// session should give up.
    pub(crate) fn skip(&mut self) -> bool {
        self.skipped += 1;
        self.skipped > MAX_SKIPPED
    }

    #[inline]
    pub(crate) fn incumbent(&self) -> Candidate {
        self.candidates[0]
    }

    #[inline]
    pub(crate) fn charge_enumeration(&mut self, nanos: u64) {
        self.enumeration_nanos = nanos;
    }

    #[inline]
    pub(crate) fn charge_run(&mut self, nanos: u64) {
        self.spent_nanos = self.spent_nanos.saturating_add(nanos);
    }

    fn next_job(&mut self, host: &Host<'_>) -> Option<Job> {
        if let Some(index) = (1..self.lanes.len()).find(|&index| !self.lanes[index].done) {
            return Some(Job::Measure(index));
        }

        if !self.leader_chosen {
            self.leader_chosen = true;
            self.leader = self.choose_leader(host.state.policy().noise_margin_permille());
        }

        let wanted = usize::from(host.state.policy().confirmation_pairs());
        match self.leader {
            Some(leader) if self.confirm.len() < wanted => Some(Job::Confirm(leader)),
            _ => None,
        }
    }

    fn choose_leader(&self, permille: u16) -> Option<usize> {
        (1..self.lanes.len())
            .filter(|&index| {
                !self.is_quarantined(index)
                    && Summary::of(&self.lanes[index].samples).wins(permille)
            })
            .max_by_key(|&index| {
                (
                    Summary::of(&self.lanes[index].samples).saving(),
                    Reverse(index),
                )
            })
    }

    fn is_quarantined(&self, index: usize) -> bool {
        let ordinal = self.candidates[index].ordinal;
        ordinal < 64 && self.quarantine >> ordinal & 1 == 1
    }

    fn over_budget(&self, host: &Host<'_>) -> bool {
        let pair = self.last_baseline.saturating_mul(2);
        self.spent_nanos.saturating_add(pair) > host.limit_nanos
            || host.owner_nanos.is_some_and(|left| pair > left)
    }

    /// Runs at most one pair, or concludes.
    pub(crate) fn advance(&mut self, host: &Host<'_>) -> Progress {
        self.charge_run(host.reference_nanos);
        let Some(job) = self.next_job(host) else {
            return Progress::Finished(self.conclude(host));
        };

        if self.over_budget(host) {
            self.timed_out = true;
            host.state.counters().bump(Counter::TimedOut);
            return Progress::Finished(self.conclude(host));
        }

        let index = match job {
            Job::Measure(index) | Job::Confirm(index) => index,
        };

        match self.run_pair(host, index) {
            Ok(pair) => {
                self.record(host, (job, pair));
                Progress::Continue
            }
            Err(Fail::Skipped) => {
                self.skipped += 1;
                if self.skipped > MAX_SKIPPED {
                    Progress::Finished(Verdict::Inconclusive(self.evidence(None, host)))
                } else {
                    Progress::Skipped
                }
            }
            Err(Fail::Declined(reason)) => Progress::Finished(Verdict::Declined(reason)),
            Err(Fail::Stopped) => {
                Progress::Finished(Verdict::Inconclusive(self.evidence(None, host)))
            }
            Err(Fail::Quarantined) => {
                self.lanes[index].done = true;
                if matches!(job, Job::Confirm(_)) {
                    self.leader = None;
                    self.leader_chosen = false;
                    self.confirm.clear();
                }
                Progress::Continue
            }
        }
    }

    fn run_pair(&mut self, host: &Host<'_>, index: usize) -> Result<(u32, u32), Fail> {
        let lane = &self.lanes[index];
        let candidate_first = (usize::from(lane.ran) + index + self.confirm.len()) % 2 == 1;
        let mut times = [0u32; 2];

        for slot in if candidate_first { [1, 0] } else { [0, 1] } {
            let (target, compare) = if slot == 0 {
                (self.candidates[0], Compare::Skip)
            } else {
                (self.candidates[index], Compare::Against(host.reference))
            };
            let run = self.timed(host, (target, compare, slot == 1))?;
            times[slot] = narrow(run.nanos);
            if slot == 0 {
                self.last_baseline = run.nanos;
                let ceiling = host.state.policy().trial_ceiling().as_nanos();
                if u128::from(run.nanos) > ceiling {
                    return Err(Fail::Declined(TuningDecline::TooLong));
                }
            }
        }

        Ok((times[0], times[1]))
    }

    fn timed(
        &mut self,
        host: &Host<'_>,
        (target, compare, is_candidate): (Candidate, Compare<'_>, bool),
    ) -> Result<TrialRun, Fail> {
        let state = host.state;
        let outcome = catch_unwind(AssertUnwindSafe(|| host.subject.run(&target, compare)));

        let run = match outcome {
            Ok(Ok(run)) => run,
            Ok(Err(Fault::Unfit)) => {
                state.counters().bump(Counter::GrantShort);
                return Err(Fail::Skipped);
            }
            Ok(Err(Fault::Memory)) => return Err(Fail::Declined(TuningDecline::Memory)),
            Ok(Err(Fault::Failed)) | Err(_) => {
                state.counters().bump(Counter::TrialFailures);
                return Err(self
                    .quarantine_candidate(host, (target, is_candidate, QuarantineReason::Failed)));
            }
        };

        state.charge(run.nanos.saturating_add(run.validation_nanos));
        self.charge_run(run.nanos.saturating_add(run.validation_nanos));
        let counters = state.counters();
        counters.bump(Counter::TrialRuns);
        counters.add(Counter::TrialNanos, run.nanos);
        counters.add(Counter::ValidationNanos, run.validation_nanos);

        if is_candidate && !run.matches {
            return Err(
                self.quarantine_candidate(host, (target, true, QuarantineReason::WrongBits))
            );
        }
        if is_candidate {
            counters.bump(Counter::Validated);
        }

        Ok(run)
    }

    fn quarantine_candidate(
        &mut self,
        host: &Host<'_>,
        (target, is_candidate, reason): (Candidate, bool, QuarantineReason),
    ) -> Fail {
        if !is_candidate {
            return Fail::Stopped;
        }
        if target.ordinal < 64 {
            self.quarantine |= 1 << target.ordinal;
        }

        host.state.counters().bump(Counter::Quarantined);
        host.state.diagnose(TuningDiagnostic::new(
            host.subject.kernel_identity(target.kernel_index),
            target.configuration,
            reason,
        ));

        Fail::Quarantined
    }

    fn record(&mut self, host: &Host<'_>, (job, pair): (Job, (u32, u32))) {
        let policy = host.state.policy();

        match job {
            Job::Confirm(_) => self.confirm.push(pair),
            Job::Measure(index) => {
                let measured = usize::from(policy.measured_pairs());
                let lane = &mut self.lanes[index];
                lane.ran += 1;
                if lane.ran > policy.warmup_pairs() {
                    lane.samples.push(pair);
                }
                let recorded = lane.samples.len();
                let flat = recorded >= PRUNE_AFTER.min(measured)
                    && Summary::of(&lane.samples).saving() <= 0;
                if recorded >= measured || flat {
                    lane.done = true;
                }
            }
        }
    }

    fn evidence(&self, leader: Option<usize>, host: &Host<'_>) -> Evidence {
        let mut samples: Vec<(u32, u32)> = leader
            .map(|index| self.lanes[index].samples.clone())
            .unwrap_or_default();
        if leader == self.leader {
            samples.extend_from_slice(&self.confirm);
        }

        let summary = if leader.is_some() {
            Summary::of(&samples)
        } else {
            Summary::of(
                &self
                    .lanes
                    .iter()
                    .flat_map(|lane| lane.samples.iter().copied())
                    .collect::<Vec<_>>(),
            )
        };

        let permille = host.state.policy().noise_margin_permille();
        Evidence {
            baseline_nanos: summary.baseline,
            winner_nanos: if leader.is_some() {
                summary.candidate
            } else {
                summary.baseline
            },
            uncertainty_nanos: narrow(summary.margin(permille)),
            samples: summary.pairs,
            extra_cost_nanos: self.spent_nanos.saturating_add(self.enumeration_nanos),
            imported: false,
        }
    }

    /// The verdict from the evidence gathered so far: the leader must also win the
    /// confirmation pairs, and a retune replaces the previous winner only when it
    /// beats it by twice the margin.
    pub(crate) fn conclude(&mut self, host: &Host<'_>) -> Verdict {
        let permille = host.state.policy().noise_margin_permille();

        if !self.leader_chosen {
            self.leader_chosen = true;
            self.leader = self.choose_leader(permille);
        }

        let Some(mut chosen) = self.leader else {
            return Verdict::Inconclusive(self.evidence(None, host));
        };
        let wanted = usize::from(host.state.policy().confirmation_pairs());
        // Evidence cut short by a budget never promotes a winner: the incumbent stays.
        let confirmed = (!self.timed_out || self.confirm.len() >= wanted)
            && (self.confirm.is_empty() || Summary::of(&self.confirm).wins(permille));
        let combined = self.combined(chosen);
        if !confirmed || !combined.wins(permille) {
            return Verdict::Inconclusive(self.evidence(None, host));
        }

        if let Some(previous) = self.previous.filter(|&previous| previous != chosen) {
            let prior = Summary::of(&self.lanes[previous].samples);
            let ahead = combined.saving() - prior.saving();
            if prior.wins(permille) && ahead <= 2 * combined.margin(permille) as i64 {
                chosen = previous;
            }
        }

        Verdict::Measured {
            winner: self.candidates[chosen],
            evidence: self.evidence(Some(chosen), host),
            ladder: self.ladder(chosen, permille),
        }
    }

    fn combined(&self, index: usize) -> Summary {
        let mut samples = self.lanes[index].samples.clone();
        if Some(index) == self.leader {
            samples.extend_from_slice(&self.confirm);
        }
        Summary::of(&samples)
    }

    /// The best measured schedule of each smaller worker class that also beat the
    /// incumbent, largest team first.
    fn ladder(&self, winner: usize, permille: u16) -> Vec<LadderEntry> {
        let teams = self.candidates[winner].configuration.workers();
        let mut best: Vec<(u32, i64, usize)> = Vec::new();

        for index in 1..self.lanes.len() {
            let workers = self.candidates[index].configuration.workers();
            let summary = Summary::of(&self.lanes[index].samples);
            let same_kernel =
                self.candidates[index].kernel_index == self.candidates[winner].kernel_index;

            if workers >= teams
                || !same_kernel
                || self.is_quarantined(index)
                || !summary.wins(permille)
            {
                continue;
            }
            match best.iter_mut().find(|entry| entry.0 == workers) {
                Some(entry) if entry.1 >= summary.saving() => {}
                Some(entry) => *entry = (workers, summary.saving(), index),
                None => best.push((workers, summary.saving(), index)),
            }
        }

        best.sort_by_key(|entry| Reverse(entry.0));
        best.truncate(LADDER_ENTRIES);
        best.into_iter()
            .map(|(workers, _, index)| LadderEntry {
                workers,
                candidate: self.candidates[index],
            })
            .collect()
    }
}
