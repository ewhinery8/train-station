//! The record store: a set-associative timetable and a fixed admission sketch.
//!
//! `Timetable` is a railroad name for an ordinary bounded cache: power-of-two sets of
//! four ways, first-in-first-out within a set, and independent entry and byte caps. A
//! fingerprint only selects the set and the way to inspect; only the exact key bytes
//! establish a hit.

use std::collections::VecDeque;

use crate::kernel::ConfigurationParameters;
use crate::runtime::tuning::TuningPolicy;
use crate::runtime::tuning::candidates::Hint;
use crate::runtime::tuning::digest::HardwareFingerprint;
use crate::runtime::tuning::record::Record;

const WAYS: usize = 4;
/// One saturating byte per bucket: 4 KiB, however many shapes pass.
pub(crate) const SKETCH_BYTES: usize = 4096;
/// Every this many sightings all counters are halved, so unrelated one-shot
/// shapes cannot accumulate into a false promotion.
const SKETCH_AGING: u32 = 8192;

/// Schedules one shape bucket won with: a proposal for a neighbour, never a decision.
#[derive(Clone, Copy, Debug, Eq, PartialEq, Hash)]
struct Bucket {
    fingerprint: u64,
    kernel_index: u32,
    parameters: ConfigurationParameters,
}

/// Most hints one new key receives from its bucket.
const BUCKET_HINTS: usize = 4;

/// Four fingerprints (one cache line with the way pointers' tags) and their records.
struct Set {
    fingerprints: [u64; WAYS],
    records: [Option<Box<Record>>; WAYS],
}

impl Set {
    fn empty() -> Self {
        Self {
            fingerprints: [0; WAYS],
            records: [None, None, None, None],
        }
    }

    fn oldest(&self) -> Option<usize> {
        (0..WAYS)
            .filter_map(|way| {
                self.records[way]
                    .as_ref()
                    .map(|record| (way, record.sequence))
            })
            .min_by_key(|(_, sequence)| *sequence)
            .map(|(way, _)| way)
    }
}

/// Where a record lives and which insertion it is, so a later lookup by position can
/// tell a replaced record from the one it saw.
#[derive(Clone, Copy, Debug, Eq, PartialEq, Hash)]
pub(crate) struct Slot {
    set: u32,
    way: u8,
    sequence: u64,
}

/// A record and its position.
pub(crate) struct Found<'a> {
    pub(crate) record: &'a Record,
    pub(crate) slot: Slot,
}

/// Result of an insertion.
#[derive(Clone, Copy, Debug, Default, Eq, PartialEq, Hash)]
pub(crate) struct Inserted {
    pub(crate) stored: bool,
    pub(crate) evicted: u32,
}

/// The bounded record store of one owner (a `Timetable`, in railroad terms): a
/// set-associative cache with entry and byte caps, first in first out within a set.
pub(crate) struct Timetable {
    sets: Vec<Set>,
    set_count: usize,
    entries: u32,
    bytes: usize,
    limit_bytes: usize,
    sequence: u64,
    sketch: Vec<u8>,
    sightings: u32,
    hardware: Option<HardwareFingerprint>,
    /// Winners by shape bucket, oldest first. Capped apart from the records.
    buckets: VecDeque<Bucket>,
    bucket_limit: usize,
}

impl Timetable {
    /// Sizes the table from the policy. Nothing is allocated until the first insert
    /// or sighting.
    pub(crate) fn new(policy: &TuningPolicy) -> Self {
        let sets = (policy.record_entries() as usize / WAYS).max(1);
        Self {
            sets: Vec::new(),
            set_count: 1usize << sets.ilog2(),
            entries: 0,
            bytes: 0,
            limit_bytes: usize::try_from(policy.record_bytes()).unwrap_or(usize::MAX),
            sequence: 0,
            sketch: Vec::new(),
            sightings: 0,
            hardware: None,
            buckets: VecDeque::new(),
            bucket_limit: policy.bucket_entries() as usize,
        }
    }

    /// Bucket entries currently retained.
    #[inline]
    pub(crate) fn bucket_count(&self) -> usize {
        self.buckets.len()
    }

    /// Remembers that `winner` won in `bucket`, replacing an equal older entry and
    /// dropping the oldest entry beyond the bucket cap.
    pub(crate) fn note_bucket(&mut self, bucket: u64, winner: (u32, ConfigurationParameters)) {
        let (kernel_index, parameters) = winner;

        self.buckets.retain(|entry| {
            !(entry.fingerprint == bucket
                && entry.kernel_index == kernel_index
                && entry.parameters == parameters)
        });
        self.buckets.push_back(Bucket {
            fingerprint: bucket,
            kernel_index,
            parameters,
        });

        while self.buckets.len() > self.bucket_limit {
            self.buckets.pop_front();
        }
    }

    /// The newest schedules `bucket` has won with, newest first.
    pub(crate) fn hints(&self, bucket: u64) -> Vec<Hint> {
        self.buckets
            .iter()
            .rev()
            .filter(|entry| entry.fingerprint == bucket)
            .take(BUCKET_HINTS)
            .map(|entry| Hint {
                kernel_index: entry.kernel_index,
                parameters: entry.parameters,
            })
            .collect()
    }

    /// Every retained record, in no particular order.
    pub(crate) fn records(&self) -> impl Iterator<Item = &Record> {
        self.sets
            .iter()
            .flat_map(|set| set.records.iter().filter_map(|record| record.as_deref()))
    }

    /// Removes and returns every record. Test builds only.
    #[cfg(test)]
    pub(crate) fn take_all(&mut self) -> Vec<Record> {
        let mut taken = Vec::new();
        for set in &mut self.sets {
            for record in &mut set.records {
                taken.extend(record.take().map(|boxed| *boxed));
            }
        }

        self.entries = 0;
        self.bytes = 0;
        taken
    }

    /// Removes the record with exactly this key, if any.
    pub(crate) fn remove_key(&mut self, fingerprint: u64, key: &[u8]) -> bool {
        if self.sets.is_empty() {
            return false;
        }

        let index = fingerprint as usize & (self.set_count - 1);
        let way = (0..WAYS).find(|&way| {
            self.sets[index].fingerprints[way] == fingerprint
                && self.sets[index].records[way]
                    .as_ref()
                    .is_some_and(|record| *record.key == *key)
        });
        way.map(|way| self.remove(index, way)).is_some()
    }

    #[inline]
    pub(crate) const fn entries(&self) -> u32 {
        self.entries
    }

    /// Bytes the retained records account for. The fixed set array (at most
    /// `record_entries / 4` cache lines) and the 4 KiB sketch are additional.
    #[inline]
    pub(crate) const fn bytes(&self) -> usize {
        self.bytes
    }

    #[cfg(test)]
    #[inline]
    pub(crate) const fn capacity(&self) -> usize {
        self.set_count * WAYS
    }

    /// Binds the table to the machine its records were measured on. A different
    /// fingerprint drops every record and the sketch: legality and speed of
    /// schedules do not carry across machines. Returns true when it flushed.
    pub(crate) fn bind(&mut self, hardware: HardwareFingerprint) -> bool {
        if self.hardware == Some(hardware) {
            return false;
        }

        let flushed = self.hardware.is_some();
        if flushed {
            self.flush();
        }
        self.hardware = Some(hardware);
        flushed
    }

    #[inline]
    pub(crate) const fn hardware(&self) -> Option<HardwareFingerprint> {
        self.hardware
    }

    /// Drops every record, the sketch and the buckets and releases the set array and
    /// sketch (the next insert or sighting allocates them again). The hardware binding
    /// and the insertion counter stay, so a slot seen before the flush never matches a
    /// later record.
    pub(crate) fn flush(&mut self) {
        self.sets = Vec::new();
        self.sketch = Vec::new();
        self.entries = 0;
        self.bytes = 0;
        self.sightings = 0;
        self.buckets.clear();
    }

    /// The record whose fingerprint matches and whose key bytes pass `exact`.
    #[inline]
    pub(crate) fn probe(
        &self,
        fingerprint: u64,
        exact: impl Fn(&[u8]) -> bool,
    ) -> Option<Found<'_>> {
        let index = fingerprint as usize & (self.set_count - 1);
        let set = self.sets.get(index)?;

        (0..WAYS).find_map(|way| {
            if set.fingerprints[way] != fingerprint {
                return None;
            }
            set.records[way]
                .as_deref()
                .filter(|record| exact(&record.key))
                .map(|record| Found {
                    record,
                    slot: Slot {
                        set: index as u32,
                        way: way as u8,
                        sequence: record.sequence,
                    },
                })
        })
    }

    /// The record at `slot`, if it is still the insertion that was seen there.
    pub(crate) fn record_at(&self, slot: Slot) -> Option<&Record> {
        self.sets.get(slot.set as usize)?.records[usize::from(slot.way)]
            .as_deref()
            .filter(|record| record.sequence == slot.sequence)
    }

    fn allocate(&mut self) {
        if self.sets.is_empty() {
            self.sets = (0..self.set_count).map(|_| Set::empty()).collect();
        }
    }

    /// Stores `record`, replacing a record of the same key and evicting the oldest in
    /// its set, then the oldest overall, until the entry and byte caps hold. A record
    /// larger than the byte cap is not stored.
    pub(crate) fn insert(&mut self, mut record: Record) -> Inserted {
        self.allocate();
        let mut result = Inserted::default();
        let index = record.fingerprint as usize & (self.set_count - 1);

        if let Some(way) = self.same_key(index, &record) {
            self.remove(index, way);
        }

        while self.bytes + record.bytes() > self.limit_bytes && self.entries > 0 {
            self.evict_oldest();
            result.evicted += 1;
        }
        if self.bytes + record.bytes() > self.limit_bytes {
            return result;
        }

        let way = match self.sets[index].records.iter().position(Option::is_none) {
            Some(way) => way,
            None => {
                let way = self.sets[index].oldest().expect("a full set has records");
                self.remove(index, way);
                result.evicted += 1;
                way
            }
        };

        self.sequence += 1;
        record.sequence = self.sequence;
        self.bytes += record.bytes();
        self.entries += 1;
        let set = &mut self.sets[index];
        set.fingerprints[way] = record.fingerprint;
        set.records[way] = Some(Box::new(record));
        result.stored = true;

        result
    }

    fn same_key(&self, index: usize, record: &Record) -> Option<usize> {
        let set = &self.sets[index];
        (0..WAYS).find(|&way| {
            set.fingerprints[way] == record.fingerprint
                && set.records[way]
                    .as_ref()
                    .is_some_and(|existing| existing.key == record.key)
        })
    }

    fn remove(&mut self, index: usize, way: usize) {
        if let Some(record) = self.sets[index].records[way].take() {
            self.bytes -= record.bytes();
            self.entries -= 1;
        }
    }

    fn evict_oldest(&mut self) {
        let oldest = self
            .sets
            .iter()
            .enumerate()
            .filter_map(|(index, set)| {
                set.oldest().map(|way| {
                    let sequence = set.records[way]
                        .as_ref()
                        .map_or(0, |record| record.sequence);
                    (sequence, index, way)
                })
            })
            .min();

        if let Some((_, index, way)) = oldest {
            self.remove(index, way);
        }
    }

    /// Counts one sighting of a key that has no record. The returned count saturates
    /// at 255 and is shared by every key hashing to the same bucket.
    pub(crate) fn sight(&mut self, fingerprint: u64) -> u8 {
        if self.sketch.is_empty() {
            self.sketch = vec![0; SKETCH_BYTES];
        }

        self.sightings += 1;
        if self.sightings >= SKETCH_AGING {
            self.sightings = 0;
            for counter in &mut self.sketch {
                *counter >>= 1;
            }
        }

        let counter = &mut self.sketch[(fingerprint >> 32) as usize % SKETCH_BYTES];
        *counter = counter.saturating_add(1);
        *counter
    }

    /// Clears the bucket of a key once its session starts.
    pub(crate) fn forget(&mut self, fingerprint: u64) {
        if let Some(counter) = self
            .sketch
            .get_mut((fingerprint >> 32) as usize % SKETCH_BYTES)
        {
            *counter = 0;
        }
    }
}
