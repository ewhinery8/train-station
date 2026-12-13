//! Explicit export and import of measured tuning records as caller-owned bytes.
//!
//! There is no file IO: the caller supplies and receives bytes. A blob is the header
//! (magic `TSTUNE\0\x01`, format, record count, hardware fingerprint, catalog
//! revision, payload length), the payload (exact provider manifest, then records),
//! and a trailing FNV-1a 64 checksum over all of it. Records are sorted by key bytes
//! so the same table always exports the same bytes. A blob that is damaged,
//! truncated or malformed is rejected whole; a blob measured on another hardware
//! profile or written by another catalog revision is
//! ignored whole; both are counted. Accepted records enter as `Imported` and are
//! revalidated by the first call that finds them (see `adopt`).

use std::cell::Cell;

use crate::runtime::Runtime;
use crate::runtime::tuning::TuningMode;
use crate::runtime::tuning::TuningState;
use crate::runtime::tuning::implementations;
use crate::runtime::tuning::key::MAX_KEY_BYTES;
use crate::runtime::tuning::record::{Candidate, Evidence, Foreign, Record, RecordState, Wire};
use crate::runtime::tuning::stats::Counter;
use crate::runtime::tuning::subject::{Residency, fingerprint_of};
use crate::runtime::tuning::wire::{Reader, Writer, checksum};

const MAGIC: [u8; 8] = *b"TSTUNE\0\x01";
const FORMAT: u16 = 3;
const HEADER_BYTES: usize = 8 + 2 + 4 + 8 + 8 + 4;
const TRAILER_BYTES: usize = 8;
/// Largest blob export produces and import accepts.
pub(super) const MAX_BLOB_BYTES: usize = 1 << 20;
const MAX_LADDER: usize = 3;
const MAX_PARAMETER_BYTES: usize = 512;
const STATE_MEASURED: u8 = 1;

/// What an import did with the blob as a whole.
#[derive(Clone, Copy, Debug, Eq, PartialEq, Hash)]
pub enum ImportOutcome {
    /// The blob was valid for this runtime; its records were offered to the table.
    Accepted,
    /// Bad magic, length or checksum, or a malformed record. Nothing was read in.
    Corrupt,
    /// Measured on another hardware profile. Nothing was read in.
    Foreign,
    /// Written for another catalog, implementation or format, or a portable provider name is
    /// missing or ambiguous. Nothing was read in.
    Stale,
    /// This runtime does not tune. Nothing was read in.
    Disabled,
}

/// The result of [`Runtime::import_tuning`].
#[derive(Clone, Copy, Debug, Eq, PartialEq, Hash)]
pub struct ImportReport {
    outcome: ImportOutcome,
    records: u32,
    accepted: u32,
    kept: u32,
    evicted: u32,
}

impl ImportReport {
    const fn rejected(outcome: ImportOutcome) -> Self {
        Self {
            outcome,
            records: 0,
            accepted: 0,
            kept: 0,
            evicted: 0,
        }
    }

    /// How the blob as a whole was handled.
    #[inline]
    pub const fn outcome(&self) -> ImportOutcome {
        self.outcome
    }

    /// Records the blob contained, when it was valid.
    #[inline]
    pub const fn records(&self) -> u32 {
        self.records
    }

    /// Records retained as imported. They are revalidated on first use.
    #[inline]
    pub const fn accepted(&self) -> u32 {
        self.accepted
    }

    /// Records skipped because this runtime already holds a record for the key.
    #[inline]
    pub const fn kept(&self) -> u32 {
        self.kept
    }

    /// Records evicted by the table's bounds while importing.
    #[inline]
    pub const fn evicted(&self) -> u32 {
        self.evicted
    }
}

impl Runtime {
    /// Serializes this runtime's measured tuning records for [`Self::import_tuning`] on a
    /// runtime with the same hardware profile and catalog revision.
    ///
    /// The caller owns the bytes; no file is touched. Equal tables export equal bytes. An empty
    /// table or a runtime that does not tune exports a valid blob with no records.
    ///
    /// Importing records also requires matching portable provider names and versions for every
    /// kernel. A catalog with a provider that has no portable name still tunes in-process, but
    /// its timings are not portable.
    pub fn export_tuning(&self) -> Vec<u8> {
        self.tuning().export(self)
    }

    /// Reads records exported by [`Self::export_tuning`].
    ///
    /// A damaged blob is rejected whole, and a blob from another hardware profile or catalog
    /// revision is ignored whole; both are counted in [`Self::tuning_stats`] and described by
    /// [`ImportReport::outcome`]. Accepted records are not trusted: the first call with each
    /// key revalidates its schedule against the current legal candidates, without timing.
    pub fn import_tuning(&self, blob: &[u8]) -> ImportReport {
        self.tuning().import(self, blob)
    }
}

fn encode_wire(out: &mut Writer, wire: &Wire) {
    out.u32(wire.kernel_index);
    out.u8(wire.ordinal);
    out.field(&wire.parameters);
}

fn decode_wire(input: &mut Reader<'_>) -> Option<Wire> {
    let kernel_index = input.u32()?;
    let ordinal = input.u8()?;
    let parameters = input.field()?;
    (parameters.len() <= MAX_PARAMETER_BYTES).then(|| Wire {
        kernel_index,
        ordinal,
        parameters: parameters.into(),
    })
}

fn encode_record(out: &mut Writer, record: &Record) {
    out.field(&record.key);
    out.u8(STATE_MEASURED);
    out.u8(record.residency.code());
    out.u64(record.quarantine);
    out.u8(record.staleness.get());
    let (winner, ladder): (Wire, Vec<(u32, Wire)>) = match &record.foreign {
        Some(foreign) => (foreign.winner.clone(), foreign.ladder.to_vec()),
        None => (
            Wire::of(&record.winner),
            record
                .ladder
                .iter()
                .map(|entry| (entry.workers, Wire::of(&entry.candidate)))
                .collect(),
        ),
    };

    encode_wire(out, &winner);
    out.u8(ladder.len().min(MAX_LADDER) as u8);
    for (workers, wire) in ladder.iter().take(MAX_LADDER) {
        out.u32(*workers);
        encode_wire(out, wire);
    }

    let evidence = record.evidence;
    out.u32(evidence.baseline_nanos);
    out.u32(evidence.winner_nanos);
    out.u32(evidence.uncertainty_nanos);
    out.u16(evidence.samples);
    out.u64(evidence.extra_cost_nanos);
}

fn decode_record(input: &mut Reader<'_>) -> Option<Record> {
    let key = input.field()?;
    if key.is_empty() || key.len() > MAX_KEY_BYTES {
        return None;
    }
    if input.u8()? != STATE_MEASURED {
        return None;
    }

    let residency = Residency::from_code(input.u8()?)?;
    let quarantine = input.u64()?;
    let staleness = input.u8()?;
    let winner = decode_wire(input)?;
    let count = usize::from(input.u8()?);
    if count > MAX_LADDER {
        return None;
    }

    let mut ladder = Vec::with_capacity(count);
    for _ in 0..count {
        ladder.push((input.u32()?, decode_wire(input)?));
    }

    let evidence = Evidence {
        baseline_nanos: input.u32()?,
        winner_nanos: input.u32()?,
        uncertainty_nanos: input.u32()?,
        samples: input.u16()?,
        extra_cost_nanos: input.u64()?,
        imported: true,
    };

    let mut record = Record::new(fingerprint_of(key), key.into(), Candidate::SOURCE);
    record.state = Cell::new(RecordState::Imported);
    record.residency = residency;
    record.quarantine = quarantine;
    record.staleness.set(staleness);
    record.evidence = evidence;
    record.foreign = Some(Box::new(Foreign {
        winner,
        ladder: ladder.into_boxed_slice(),
    }));

    Some(record)
}

/// The decoded payload of a blob that passed every whole-blob check.
fn decode_records(payload: &[u8], count: u32) -> Option<Vec<Record>> {
    let mut input = Reader::new(payload);
    let mut records = Vec::new();
    for _ in 0..count {
        records.push(decode_record(&mut input)?);
    }
    input.is_empty().then_some(records)
}

impl TuningState {
    pub(super) fn export(&self, runtime: &Runtime) -> Vec<u8> {
        let mut payload = Writer::new();
        let implementations = if self.policy.mode() == TuningMode::Disabled {
            None
        } else {
            implementations::encode(runtime.catalog())
        };
        let manifest = implementations.as_deref().unwrap_or_default();
        payload.u32(manifest.len() as u32);
        payload.raw(manifest);

        let mut count = 0u32;
        if self.policy.mode() != TuningMode::Disabled {
            self.bind_hardware(runtime);
            let table = self.table.borrow();
            let mut records: Vec<&Record> = table
                .records()
                .filter(|record| {
                    matches!(
                        record.state.get(),
                        RecordState::Measured | RecordState::Imported
                    )
                })
                .collect();
            records.sort_by(|left, right| left.key.cmp(&right.key));
            for record in records {
                let mut one = Writer::new();
                encode_record(&mut one, record);
                if HEADER_BYTES + payload.len() + one.len() + TRAILER_BYTES > MAX_BLOB_BYTES {
                    break;
                }
                payload.raw(&one.into_bytes());
                count += 1;
            }
        }

        let payload = payload.into_bytes();
        let mut out = Writer::new();
        out.raw(&MAGIC);
        out.u16(FORMAT);
        out.u32(count);
        out.u64(runtime.cpu_hardware().fingerprint().digest());
        out.u64(runtime.catalog().revision().digest());
        out.u32(payload.len() as u32);
        out.raw(&payload);
        let body = out.into_bytes();
        let sum = checksum(&body);
        let mut blob = body;
        blob.extend_from_slice(&sum.to_le_bytes());

        blob
    }

    pub(super) fn import(&self, runtime: &Runtime, blob: &[u8]) -> ImportReport {
        if self.policy.mode() == TuningMode::Disabled {
            return ImportReport::rejected(ImportOutcome::Disabled);
        }

        let verdict = self.validate(runtime, blob);
        let (records, payload_count) = match verdict {
            Ok(parsed) => parsed,
            Err(outcome) => {
                self.counters.bump(match outcome {
                    ImportOutcome::Foreign => Counter::ImportForeign,
                    ImportOutcome::Stale => Counter::ImportStale,
                    _ => Counter::ImportCorrupt,
                });
                return ImportReport::rejected(outcome);
            }
        };

        self.bind_hardware(runtime);
        let mut report = ImportReport {
            outcome: ImportOutcome::Accepted,
            records: payload_count,
            accepted: 0,
            kept: 0,
            evicted: 0,
        };

        for record in records {
            let present = self
                .table
                .borrow()
                .probe(record.fingerprint, |bytes| *bytes == *record.key)
                .is_some();
            if present {
                report.kept += 1;
                continue;
            }
            let inserted = self.table.borrow_mut().insert(record);
            report.accepted += u32::from(inserted.stored);
            report.evicted += inserted.evicted;
        }

        self.counters
            .add(Counter::Imported, u64::from(report.accepted));
        self.counters
            .add(Counter::Evictions, u64::from(report.evicted));

        report
    }

    /// Every whole-blob check and the record parse, before anything is retained.
    fn validate(
        &self,
        runtime: &Runtime,
        blob: &[u8],
    ) -> Result<(Vec<Record>, u32), ImportOutcome> {
        use ImportOutcome::{Corrupt, Foreign, Stale};

        if blob.len() < HEADER_BYTES + TRAILER_BYTES || blob.len() > MAX_BLOB_BYTES {
            return Err(Corrupt);
        }

        let (body, trailer) = blob.split_at(blob.len() - TRAILER_BYTES);
        let stored = u64::from_le_bytes(trailer.try_into().map_err(|_| Corrupt)?);
        if stored != checksum(body) {
            return Err(Corrupt);
        }

        let mut input = Reader::new(body);
        let magic = input.take(MAGIC.len()).ok_or(Corrupt)?;
        if magic != MAGIC {
            return Err(Corrupt);
        }
        let format = input.u16().ok_or(Corrupt)?;
        let count = input.u32().ok_or(Corrupt)?;
        let hardware = input.u64().ok_or(Corrupt)?;
        let revision = input.u64().ok_or(Corrupt)?;
        let length = input.u32().ok_or(Corrupt)? as usize;
        let payload = input.take(length).ok_or(Corrupt)?;
        if !input.is_empty() {
            return Err(Corrupt);
        }

        if format != FORMAT {
            return Err(Stale);
        }
        if hardware != runtime.cpu_hardware().fingerprint().digest() {
            return Err(Foreign);
        }
        if revision != runtime.catalog().revision().digest() {
            return Err(Stale);
        }

        let mut records = Reader::new(payload);
        let manifest_bytes = records.u32().ok_or(Corrupt)? as usize;
        let manifest = records.take(manifest_bytes).ok_or(Corrupt)?;
        if count != 0
            && implementations::encode(runtime.catalog())
                .is_none_or(|expected| *expected != *manifest)
        {
            return Err(Stale);
        }
        let records = records
            .take(payload.len() - 4 - manifest_bytes)
            .ok_or(Corrupt)?;

        decode_records(records, count)
            .map(|records| (records, count))
            .ok_or(Corrupt)
    }
}
