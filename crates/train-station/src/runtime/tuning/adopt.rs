//! Revalidating an imported record on the first call that finds it.
//!
//! Import has already checked the portable implementation manifest. An export
//! stores a schedule as parameter bytes, which cannot name a `'static`
//! configuration identity. The first call with the exact key therefore enumerates the
//! subject's legal candidates again and accepts the record only when one of them has
//! those parameters. No timing happens: the evidence is the exporter's, flagged as
//! imported. A record that matches nothing is dropped and counted.

use crate::kernel::SelectionKind;
use crate::runtime::tuning::observe::{Follow, Keyed, Resolution};
use crate::runtime::tuning::record::{Evidence, Foreign, LadderEntry, Record, RecordState, Wire};
use crate::runtime::tuning::stats::Counter;
use crate::runtime::tuning::subject::Residency;
use crate::runtime::tuning::{TuningState, record::Candidate};

/// What an imported record carries into its revalidation, copied out so the table
/// borrow can end first.
pub(super) struct Adoption {
    foreign: Option<Box<Foreign>>,
    key: Box<[u8]>,
    evidence: Evidence,
    quarantine: u64,
    staleness: u8,
    residency: Residency,
}

impl Adoption {
    pub(super) fn of(record: &Record) -> Self {
        Self {
            foreign: record.foreign.clone(),
            key: record.key.clone(),
            evidence: record.evidence,
            quarantine: record.quarantine,
            staleness: record.staleness.get(),
            residency: record.residency,
        }
    }
}

fn find(candidates: &[Candidate], wire: &Wire) -> Option<Candidate> {
    candidates
        .iter()
        .find(|candidate| wire.names(candidate))
        .copied()
}

impl TuningState {
    pub(super) fn adopt(&self, keyed: &Keyed<'_>, adoption: Adoption) -> Resolution {
        let analytical = Resolution::plain(SelectionKind::Analytical);
        let proposed = keyed.subject.proposals(keyed.incumbent).ok();
        let winner = proposed.as_ref().and_then(|proposed| {
            let foreign = adoption.foreign.as_ref()?;
            find(&proposed.candidates, &foreign.winner)
        });

        let Some((winner, proposed)) = winner.zip(proposed) else {
            self.table
                .borrow_mut()
                .remove_key(keyed.fingerprint, &adoption.key);
            self.counters.bump(Counter::ImportIneligible);
            return analytical;
        };

        let ladder: Vec<LadderEntry> = adoption
            .foreign
            .iter()
            .flat_map(|foreign| foreign.ladder.iter())
            .filter_map(|(workers, wire)| {
                find(&proposed.candidates, wire).map(|candidate| LadderEntry {
                    workers: *workers,
                    candidate,
                })
            })
            .collect();

        let mut record = Record::new(keyed.fingerprint, adoption.key, winner);
        record.state.set(RecordState::Measured);
        record.ladder = ladder.into_boxed_slice();
        record.evidence = Evidence {
            imported: true,
            ..adoption.evidence
        };
        record.quarantine = adoption.quarantine;
        record.staleness.set(adoption.staleness);
        record.residency = adoption.residency;
        self.store(record);
        self.counters.bump(Counter::Hits);

        Resolution {
            selection: SelectionKind::Measured,
            follow: Follow::Nothing,
            slot: None,
            winner: Some(winner),
        }
    }
}
