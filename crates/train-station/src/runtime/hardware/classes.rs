//! Resident worker classes: the bounded team-size ladder tuning may propose.

use std::hash::Hash;

/// Most distinct team sizes one profile reports.
pub const MAX_WORKER_CLASSES: usize = 8;

/// Ascending, deduplicated team sizes worth measuring on one machine.
///
/// The ladder starts from {1, 2, 4} and adds sizes derived from the allowed cores,
/// shared-cache domains and core classes, never beyond the logical processors or the CPU
/// quota. Read it with
/// [`HardwareProfile::worker_classes`](crate::runtime::HardwareProfile::worker_classes).
#[derive(Clone, Copy, Debug, Eq, PartialEq, Hash)]
pub struct WorkerClasses {
    counts: [u16; MAX_WORKER_CLASSES],
    len: u8,
}

/// Topology facts that [`WorkerClasses::derive`] reads; a plain value that can describe any
/// machine.
#[derive(Clone, Copy, Debug, Eq, PartialEq, Hash)]
pub struct ClassTopology<'a> {
    /// Allowed logical processors.
    pub logical: u32,
    /// Allowed physical cores, when known.
    pub physical: Option<u32>,
    /// Physical cores that share each last-level cache domain.
    pub domains: &'a [u32],
    /// Performance cores, when the allowed set mixes core classes.
    pub performance: Option<u32>,
    /// CPU quota expressed as a whole worker count, when limited.
    pub quota: Option<u32>,
}

impl WorkerClasses {
    /// The team sizes analytical selection starts from: serial, two and four workers.
    pub const SEED: Self = Self {
        counts: [1, 2, 4, 0, 0, 0, 0, 0],
        len: 3,
    };

    /// Derives the ladder from `topology`.
    ///
    /// An unknown topology yields a ladder bounded by the logical count. Candidates are taken
    /// in a fixed priority order until [`MAX_WORKER_CLASSES`] are held, then sorted: `1, 2, 4`,
    /// the physical core count, each shared-cache domain, the performance core count, the
    /// logical count when above the physical count, then powers of two downward from the
    /// physical count.
    pub fn derive(topology: ClassTopology<'_>) -> Self {
        let ceiling = topology
            .quota
            .map_or(topology.logical, |quota| quota.min(topology.logical))
            .clamp(1, u32::from(u16::MAX));
        let physical = topology
            .physical
            .unwrap_or(topology.logical)
            .clamp(1, ceiling);
        let mut classes = Self {
            counts: [0; MAX_WORKER_CLASSES],
            len: 0,
        };
        let fixed = [1, 2, 4, physical];
        let optional = [
            topology.performance,
            (ceiling > physical).then_some(ceiling),
        ];
        let candidates = fixed
            .into_iter()
            .chain(topology.domains.iter().copied())
            .chain(optional.into_iter().flatten())
            .chain(
                (0..15)
                    .rev()
                    .map(|exponent| 1u32 << exponent)
                    .filter(|&power| power < physical),
            );
        for candidate in candidates {
            classes.admit(candidate, ceiling);
        }
        let held = classes.len as usize;
        classes.counts[..held].sort_unstable();
        classes
    }

    fn admit(&mut self, candidate: u32, ceiling: u32) {
        let held = self.len as usize;
        if held == MAX_WORKER_CLASSES || candidate == 0 || candidate > ceiling {
            return;
        }
        let candidate = candidate as u16;
        if !self.counts[..held].contains(&candidate) {
            self.counts[held] = candidate;
            self.len += 1;
        }
    }

    /// Team sizes in ascending order.
    #[inline]
    pub fn as_slice(&self) -> &[u16] {
        &self.counts[..self.len as usize]
    }

    /// Number of team sizes.
    #[inline]
    pub const fn len(&self) -> usize {
        self.len as usize
    }

    /// Always false: every ladder holds at least the serial class.
    #[inline]
    pub const fn is_empty(&self) -> bool {
        self.len == 0
    }

    /// Iterates the team sizes in ascending order.
    #[inline]
    pub fn counts(self) -> impl Iterator<Item = u32> {
        self.counts
            .into_iter()
            .take(self.len as usize)
            .map(u32::from)
    }

    /// The largest team size.
    #[inline]
    pub fn largest(&self) -> u32 {
        self.as_slice().last().map_or(1, |&count| u32::from(count))
    }

    /// Whether `workers` is one of the team sizes.
    #[inline]
    pub fn contains(&self, workers: u32) -> bool {
        self.as_slice()
            .iter()
            .any(|&count| u32::from(count) == workers)
    }
}

impl Default for WorkerClasses {
    #[inline]
    fn default() -> Self {
        Self::SEED
    }
}

const fn assert_copy_hash<T: Copy + Eq + Hash + core::fmt::Debug + Send + Sync>() {}
const _: () = assert_copy_hash::<WorkerClasses>();
const _: () = assert_copy_hash::<ClassTopology<'static>>();
