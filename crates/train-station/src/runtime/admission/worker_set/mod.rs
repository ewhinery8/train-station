//! Selected worker-slot bitset (256 bits).

use std::hash::Hash;

/// Selected worker indices as a 256-bit set, independent of OS CPU identifiers.
#[derive(Clone, Copy, Debug, Eq, PartialEq, Hash)]
pub(in crate::runtime) struct WorkerSet {
    words: [u64; 4],
}

/// Ascending indices of a set. Each step clears the lowest remaining bit, so a walk
/// costs one step per member instead of one per possible index.
pub(in crate::runtime) struct WorkerSetIter {
    /// Members not yet yielded.
    set: WorkerSet,
    /// The first word that may still hold a member.
    word: usize,
}

impl WorkerSet {
    #[inline]
    pub const fn empty() -> Self {
        Self { words: [0; 4] }
    }

    #[inline]
    pub const fn count(self) -> usize {
        (self.words[0].count_ones()
            + self.words[1].count_ones()
            + self.words[2].count_ones()
            + self.words[3].count_ones()) as usize
    }

    pub fn insert(&mut self, index: usize) -> bool {
        let word = index / 64;
        let bit = index % 64;

        if word >= 4 {
            return false;
        }

        let mask = 1u64 << bit;
        if self.words[word] & mask != 0 {
            return false;
        }

        self.words[word] |= mask;
        true
    }

    #[inline]
    pub const fn contains(self, index: usize) -> bool {
        let word = index / 64;
        word < 4 && (self.words[word] & (1u64 << (index % 64))) != 0
    }

    #[cfg(feature = "parallel")]
    pub fn without_first(self) -> Self {
        let mut set = self;

        if let Some(word) = set.words.iter_mut().find(|word| **word != 0) {
            *word &= *word - 1;
        }

        set
    }

    pub fn prefix(self, count: usize) -> Self {
        let mut set = Self::empty();

        for index in self.iter().take(count) {
            set.insert(index);
        }

        set
    }

    pub fn iter(self) -> WorkerSetIter {
        WorkerSetIter { set: self, word: 0 }
    }
}

impl Iterator for WorkerSetIter {
    type Item = usize;
    #[inline]
    fn next(&mut self) -> Option<usize> {
        while let Some(word) = self.set.words.get_mut(self.word) {
            if *word != 0 {
                let bit = word.trailing_zeros() as usize;
                *word &= *word - 1;
                return Some(self.word * 64 + bit);
            }
            self.word += 1;
        }

        None
    }
}

const fn assert_copy_hash<T: Copy + Eq + Hash + core::fmt::Debug>() {}
const _: () = assert_copy_hash::<WorkerSet>();

#[cfg(test)]
mod tests;
