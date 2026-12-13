//! Owner-local bounded immutable artifacts. Fingerprints never establish equality.
use std::fmt;
use std::sync::Arc;

use crate::Runtime;
use crate::operation::TensorSpec;
use crate::plan::{Executable, identity::Identity};

/// Cumulative owner-local counters and current rounded metadata charge, excluding
/// the owner's already-live frozen catalog and handles retained by callers.
#[derive(Clone, Copy, Debug, Default, Eq, PartialEq, Hash)]
pub struct PlanCacheStats {
    /// Generated artifacts offered for retention, including those that do not fit.
    pub generations: u64,
    /// Lookups that found an equal, current artifact.
    pub hits: u64,
    /// Lookups without an equal, current artifact.
    pub misses: u64,
    /// Equal artifacts rejected because their runtime guards became stale.
    pub guard_misses: u64,
    /// Entries evicted to admit another artifact within retention limits.
    pub evictions: u64,
    /// Artifacts currently retained by this owner.
    pub entries: usize,
    /// Rounded metadata and artifact bytes currently charged to this cache.
    pub retained_bytes: usize,
}

struct CacheEntry {
    fingerprint: u64,
    identity: Box<[u8]>,
    executable: Arc<Executable>,
    bytes: usize,
}

pub(crate) struct PlanCache {
    entries: Vec<CacheEntry>,
    limits: (usize, usize),
    stats: PlanCacheStats,
    /// The client's preparation epoch last observed at lookup.
    preparation_epoch: u64,
}

impl fmt::Debug for PlanCache {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter
            .debug_struct("PlanCache")
            .field("entries", &self.entries.len())
            .field("limits", &self.limits)
            .field("stats", &self.stats)
            .field("preparation_epoch", &self.preparation_epoch)
            .finish()
    }
}

impl PlanCache {
    pub(crate) const fn new(limits: (usize, usize)) -> Self {
        Self {
            entries: Vec::new(),
            limits,
            stats: PlanCacheStats {
                generations: 0,
                hits: 0,
                misses: 0,
                guard_misses: 0,
                evictions: 0,
                entries: 0,
                retained_bytes: 0,
            },
            preparation_epoch: 0,
        }
    }

    #[inline]
    pub(crate) const fn empty(&self) -> Self {
        Self::new(self.limits)
    }

    #[inline]
    pub(crate) const fn stats(&self) -> PlanCacheStats {
        self.stats
    }

    /// Detaches every entry and its vector so the caller drops the artifacts outside the
    /// cell borrow. Residency returns to empty; the cumulative counters are kept.
    fn take_entries(&mut self) -> Vec<CacheEntry> {
        self.stats.entries = 0;
        self.stats.retained_bytes = 0;
        std::mem::take(&mut self.entries)
    }

    /// Keeps device-only roots in FIFO order, detaching CPU-dependent ownership.
    fn take_cpu_entries(&mut self) -> Vec<CacheEntry> {
        let mut retained = 0;
        for index in 0..self.entries.len() {
            if self.entries[index]
                .executable
                .plan
                .compiled()
                .is_some_and(|set| set.cpu_independent)
            {
                self.entries.swap(retained, index);
                retained += 1;
            }
        }

        if retained == 0 {
            return self.take_entries();
        }

        let released = self.entries.split_off(retained);
        for entry in &released {
            self.stats.retained_bytes -= entry.bytes;
        }

        self.stats.entries = retained;
        released
    }

    /// Returns retired ownership for release after the cache borrow ends.
    fn lookup(
        &mut self,
        runtime: &Runtime,
        encode: &impl Fn(&mut Identity),
    ) -> (Option<Arc<Executable>>, Vec<CacheEntry>) {
        // CPU permissions do not expire a device-only definition's code or fallback.
        let epoch = runtime
            .cpu_executor()
            .client_preparation_epoch(runtime.cpu_client());
        let released = if epoch != self.preparation_epoch {
            self.preparation_epoch = epoch;
            self.take_cpu_entries()
        } else {
            Vec::new()
        };

        if self.entries.is_empty() {
            self.stats.misses += 1;
            return (None, released);
        }

        let mut query = Identity::stream(None, false);
        encode(&mut query);
        let fingerprint = query.fingerprint();

        if query.is_valid() {
            for entry in &self.entries {
                if entry.fingerprint != fingerprint {
                    continue;
                }
                let mut exact = Identity::stream(Some(&entry.identity), false);
                encode(&mut exact);
                if !exact.is_exact() {
                    continue;
                }
                if !entry.executable.is_current(runtime) {
                    self.stats.guard_misses += 1;
                    continue;
                }
                self.stats.hits += 1;
                return (Some(Arc::clone(&entry.executable)), released);
            }
        }

        self.stats.misses += 1;
        (None, released)
    }

    /// Publishes the new residency before returning victims to the borrower.
    fn insert(
        &mut self,
        encode: &impl Fn(&mut Identity),
        artifact: &Arc<Executable>,
    ) -> Vec<CacheEntry> {
        let mut released = Vec::new();
        self.stats.generations += 1;

        if self.limits.0 == 0 || self.limits.1 == 0 {
            return released;
        }

        let Some(bytes) = retained_bytes(artifact) else {
            return released;
        };

        let mut key = Identity::stream(None, true);
        encode(&mut key);
        if !key.is_valid() {
            return released;
        }

        let bytes = bytes.saturating_add(rounded(key.len()));
        if bytes.saturating_add(rounded(size_of::<CacheEntry>())) > self.limits.1 {
            return released;
        }

        // FIFO avoids a warm-hit mutation or a second per-entry access clock.
        while !self.entries.is_empty()
            && (self.entries.len() >= self.limits.0
                || self
                    .stats
                    .retained_bytes
                    .saturating_add(bytes)
                    .saturating_add(rounded(size_of::<CacheEntry>()))
                    > self.limits.1)
        {
            let entry = self.entries.remove(0);
            self.stats.retained_bytes -= entry.bytes;
            self.stats.evictions += 1;
            self.stats.entries = self.entries.len();
            released.push(entry);
        }

        if self.entries.len() == self.entries.capacity() {
            let old = rounded(self.entries.capacity() * size_of::<CacheEntry>());
            self.entries.reserve_exact(1);
            self.stats.retained_bytes +=
                rounded(self.entries.capacity() * size_of::<CacheEntry>()) - old;
        }

        if self.stats.retained_bytes.saturating_add(bytes) > self.limits.1 {
            return released;
        }

        self.stats.retained_bytes += bytes;
        self.entries.push(CacheEntry {
            fingerprint: key.fingerprint(),
            identity: key.into_bytes().expect("a valid owned key"),
            executable: Arc::clone(artifact),
            bytes,
        });
        self.stats.entries = self.entries.len();

        released
    }
}

pub(super) fn rounded(bytes: usize) -> usize {
    if bytes == 0 {
        0
    } else {
        bytes.saturating_add(63) & !63
    }
}

pub(super) fn specs_bytes(specs: &[TensorSpec]) -> usize {
    rounded(size_of_val(specs))
        + specs
            .iter()
            .map(|spec| {
                if spec.rank() > 8 {
                    2 * rounded(spec.rank() * size_of::<usize>())
                } else {
                    0
                }
            })
            .sum::<usize>()
}

pub(super) fn arc_bytes(payload_bytes: usize, payload_alignment: usize) -> usize {
    let header = 2 * size_of::<std::sync::atomic::AtomicUsize>();
    let alignment = payload_alignment.max(align_of::<std::sync::atomic::AtomicUsize>());

    rounded(
        (header.next_multiple_of(payload_alignment) + payload_bytes).next_multiple_of(alignment),
    )
}

pub(super) fn attributes_bytes(
    catalog: &crate::runtime::Catalog,
    operation: crate::operation::CatalogOpId,
    attributes: &dyn std::any::Any,
) -> Option<usize> {
    let bytes = catalog
        .operation(operation)
        .expect("captured operation")
        .attribute_bytes;

    (bytes != u32::MAX).then(|| arc_bytes(bytes as usize, align_of_val(attributes)))
}

fn attribute_footprint(
    catalog: &crate::runtime::Catalog,
    operation: crate::operation::CatalogOpId,
    attributes: &dyn std::any::Any,
) -> Footprint {
    match attributes_bytes(catalog, operation, attributes) {
        Some(bytes) => Footprint::proven(bytes),
        None => Footprint {
            bytes: arc_bytes(size_of_val(attributes), align_of_val(attributes)),
            proven: false,
        },
    }
}

/// Rounded retained bytes and whether every owner behind them is sized.
///
/// `proven` is false when an operation or attribute owns memory the catalog cannot
/// size; `bytes` then covers only the inline objects and is no bound on the retained
/// heap. Cache admission needs [`Footprint::bound`]; an explicit compilation, which
/// keeps its definition alive for its caller, reads the lower bound.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub(super) struct Footprint {
    pub bytes: usize,
    pub proven: bool,
}

impl Footprint {
    #[inline]
    pub(super) const fn proven(bytes: usize) -> Self {
        Self {
            bytes,
            proven: true,
        }
    }

    #[inline]
    pub(super) const fn sum(self, other: Self) -> Self {
        Self {
            bytes: self.bytes.saturating_add(other.bytes),
            proven: self.proven && other.proven,
        }
    }

    /// The retained bytes only when every owner is sized.
    #[inline]
    pub(super) const fn bound(self) -> Option<usize> {
        if self.proven { Some(self.bytes) } else { None }
    }
}

/// Source charge of an artifact's plan: owned by the plan, or one shared pointer.
#[derive(Clone, Copy, Debug, Eq, PartialEq, Hash)]
pub(super) enum SourceCharge {
    Owned,
    Shared,
}

/// Rounded bytes of one definition: nodes, typed attribute storage, edges and keys.
///
/// Unsized operation ownership is flagged in the footprint, never guessed from a key.
pub(super) fn fusion_footprint(source: &super::Fusion) -> Footprint {
    let mut bytes = rounded(size_of::<super::Fusion>())
        + rounded(size_of_val(source.inputs.as_ref()))
        + rounded(size_of_val(source.nodes.as_ref()))
        + rounded(size_of_val(source.outputs.as_ref()))
        + source
            .identity
            .as_ref()
            .map_or(0, |identity| rounded(identity.key().as_bytes().len()));

    if let Some(training) = &source.training {
        bytes += training.bytes();
    }

    for input in &source.inputs {
        if input.spec.rank() > 8 {
            bytes += 2 * rounded(input.spec.rank() * size_of::<usize>());
        }
        if let Some(dimensions) = &input.dimensions {
            bytes += rounded(size_of_val(dimensions.as_ref()));
        }
    }

    let mut proven = true;
    for node in &source.nodes {
        let operation = node.operation.retained_bytes(&source.catalog);
        proven &= operation.proven;
        bytes += operation.bytes
            + rounded(size_of_val(node.inputs.as_ref()))
            + rounded(size_of_val(node.outputs.as_ref()))
            + node
                .key
                .as_ref()
                .map_or(0, |key| rounded(key.as_bytes().len()));
    }

    Footprint { bytes, proven }
}

/// Rounded metadata charge of an artifact. Unsized attributes or operation ownership
/// make this a lower bound, which cache admission declines.
pub(super) fn plan_bytes(artifact: &Executable, source: SourceCharge) -> Footprint {
    let plan = &artifact.plan;
    let catalog = &artifact.catalog;
    let attributes = attribute_footprint(catalog, plan.operation, plan.attributes.as_any());

    let mut bytes = arc_bytes(size_of::<Executable>(), align_of::<Executable>())
        + specs_bytes(&plan.inputs)
        + specs_bytes(&plan.outputs)
        + rounded(size_of_val(plan.aliases.as_ref()))
        + attributes.bytes;
    bytes += rounded(size_of_val(plan.scratch.as_ref()));

    for scratch in &plan.scratch {
        bytes += rounded(size_of_val(scratch.placements.as_ref()))
            + rounded(size_of_val(scratch.slots.as_ref()));
    }

    let mut proven = attributes.proven;
    if let Some(fusion) = &plan.source {
        bytes += match source {
            SourceCharge::Owned => {
                let footprint = fusion_footprint(fusion);
                proven &= footprint.proven;
                footprint.bytes
            }
            SourceCharge::Shared => size_of::<Arc<super::Fusion>>(),
        };
    }

    if let super::Extension::Structured(schedule) = &plan.extension {
        bytes += rounded(size_of::<super::reduction::Structured>())
            + rounded(size_of_val(schedule.projections.as_ref()))
            + rounded(size_of_val(schedule.configurations.as_ref()));

        let layouts: &[&crate::tensor::Layout] = match &schedule.domain {
            super::reduction::StructuredDomain::Product {
                layout, mappings, ..
            } => &[layout, &mappings[0], &mappings[1]],
            super::reduction::StructuredDomain::Row { mappings, .. } => {
                &[&mappings[0], &mappings[1]]
            }
            super::reduction::StructuredDomain::Epilogue {
                layout,
                bias_mapping,
                ..
            } => &[layout, bias_mapping],
        };

        for layout in layouts {
            if layout.rank() > 8 {
                bytes += 2 * rounded(layout.rank() * size_of::<usize>());
            }
        }
    }

    if let Some(physical) = &plan.physical {
        bytes += rounded(size_of::<super::layout::PhysicalSchedule>())
            + rounded(size_of_val(physical.nodes.as_ref()))
            + specs_bytes(&physical.specs)
            + rounded(size_of_val(physical.representations.as_ref()))
            + rounded(size_of_val(physical.walks.as_ref()))
            + rounded(size_of_val(physical.last.as_ref()));

        for node in &physical.nodes {
            let attributes = attribute_footprint(catalog, node.operation, node.attributes.as_any());
            proven &= attributes.proven;
            bytes += specs_bytes(&node.inputs)
                + specs_bytes(&node.outputs)
                + rounded(size_of_val(node.aliases.as_ref()))
                + attributes.bytes;
        }

        for representation in physical.representations.iter().flatten() {
            bytes += specs_bytes(std::slice::from_ref(&representation.spec));
        }

        for walk in physical.walks.iter().flatten() {
            bytes += rounded(size_of_val(walk.shape.as_ref()))
                + rounded(size_of_val(walk.strides.as_ref()))
                + rounded(size_of_val(walk.offsets.as_ref()));

            for map in &walk.strides {
                bytes += rounded(size_of_val(map.as_ref()));
            }
        }
    }

    if let Some(tiled) = &plan.tiled {
        bytes += rounded(size_of::<super::TiledSchedule>())
            + rounded(size_of_val(tiled.nodes.as_ref()))
            + rounded(size_of_val(tiled.configurations.as_ref()));

        if let Some(walk) = &tiled.walk {
            bytes += rounded(size_of_val(walk.shape.as_ref()))
                + rounded(size_of_val(walk.strides.as_ref()))
                + rounded(size_of_val(walk.offsets.as_ref()));

            for map in &walk.strides {
                bytes += rounded(size_of_val(map.as_ref()));
            }
        }

        for node in &tiled.nodes {
            let attributes = attribute_footprint(catalog, node.operation, node.attributes.as_any());
            proven &= attributes.proven;
            bytes += rounded(size_of_val(node.inputs.as_ref())) + attributes.bytes;
        }
    }

    Footprint { bytes, proven }
}

/// Admission charge of a cached artifact: `None` bypasses retention for unsized ownership.
fn retained_bytes(artifact: &Executable) -> Option<usize> {
    if artifact.plan.compiled().is_some() {
        return crate::plan::compile::variants::compiled_bytes(artifact);
    }
    plan_bytes(artifact, SourceCharge::Owned).bound()
}

impl Runtime {
    /// Looks up an exact plan, releasing epoch-invalidated resources outside the borrow.
    #[inline]
    pub(crate) fn cached_plan(&self, encode: &impl Fn(&mut Identity)) -> Option<Arc<Executable>> {
        let (cached, released) = self.plan_cache().borrow_mut().lookup(self, encode);
        drop(released);
        cached
    }

    /// Retains a plan, releasing FIFO victims after publishing the new cache state.
    #[inline]
    pub(crate) fn cache_plan(&self, encode: &impl Fn(&mut Identity), artifact: &Arc<Executable>) {
        let released = self.plan_cache().borrow_mut().insert(encode, artifact);
        drop(released);
    }

    /// Drops this owner's retained plans: `entries` and `retained_bytes` return to zero
    /// (counters stay cumulative) and later compiles regenerate. Live `Executable` handles,
    /// including deferred invocations, keep their artifacts; the limits are unchanged.
    /// Forks have their own cache. Cold path: one swap, the drops run after the borrow ends.
    pub fn clear_plan_cache(&self) {
        let released = self.plan_cache().borrow_mut().take_entries();
        drop(released);
    }
}

impl crate::RuntimeBuilder {
    /// Bounds owner-local retained plans (default: 256 entries and 8 MiB).
    /// Either zero disables retention. Live executable handles survive eviction.
    #[inline]
    pub fn plan_cache_limit(mut self, entries: usize, bytes: usize) -> Self {
        self.plan_cache_limit = (entries, bytes);
        self
    }
}

#[cfg(test)]
pub(super) fn force_collision(runtime: &Runtime, encode: &impl Fn(&mut Identity)) {
    let mut query = Identity::stream(None, false);
    encode(&mut query);
    for entry in &mut runtime.plan_cache().borrow_mut().entries {
        entry.fingerprint = query.fingerprint();
    }
}
