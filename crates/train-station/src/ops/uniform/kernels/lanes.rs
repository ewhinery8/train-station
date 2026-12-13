//! Counter-keyed lane selection shared by the uniform, normal and randint constructors.
//!
//! Word `r` of sample `i` is `mix(mix(seed) + (counter + i) * GOLDEN + r * SUBSTREAM)`. The
//! argument of `mix` is linear in `i`, so a block of consecutive samples needs one vector add
//! instead of a multiply. Only the finalizer remains per word. Every lane body writes the same
//! bits as the scalar body for the same sample indices; the lane only changes how many samples
//! one instruction stream advances.

use crate::kernel::IsaLane;
#[cfg(target_arch = "x86_64")]
use crate::ops::shared::random::{GeneratorState, mix};

/// Weight of the sample coordinate in a word's pre-mix argument.
#[cfg(target_arch = "x86_64")]
pub(crate) const GOLDEN: u64 = 0x9e37_79b9_7f4a_7c15;
/// Weight of the retry or word number in a word's pre-mix argument.
#[cfg(target_arch = "x86_64")]
pub(crate) const SUBSTREAM: u64 = 0xd134_2543_de82_ef95;

/// Implementation that fills one partition. Selection never changes the stream.
#[derive(Clone, Copy, Debug, Eq, Hash, PartialEq)]
pub(crate) enum Lane {
    /// One sample at a time through [`crate::ops::shared::random::word`].
    Scalar,
    /// Four samples per 256-bit register.
    #[cfg(target_arch = "x86_64")]
    Avx2,
}

impl Lane {
    /// Lane body for an admitted schedule. SSE and AVX-512 have no sample specialist, so they
    /// use the scalar body. AVX2 is used only when the host has that feature.
    #[inline]
    pub(crate) fn from_isa(isa: IsaLane) -> Self {
        match isa {
            #[cfg(target_arch = "x86_64")]
            IsaLane::Avx2 if std::is_x86_feature_detected!("avx2") => Self::Avx2,
            _ => Self::Scalar,
        }
    }

    /// Every lane body this host runs, scalar first.
    #[cfg(test)]
    pub(crate) fn supported() -> Vec<Self> {
        #[cfg(target_arch = "x86_64")]
        if std::is_x86_feature_detected!("avx2") {
            return vec![Self::Scalar, Self::Avx2];
        }

        vec![Self::Scalar]
    }
}

/// The stream key with its seed already mixed, for block-wise word generation.
#[cfg(target_arch = "x86_64")]
#[derive(Clone, Copy, Debug)]
pub(crate) struct Stream {
    mixed_seed: u64,
    counter: u64,
}

#[cfg(target_arch = "x86_64")]
impl Stream {
    #[inline]
    pub(crate) fn new(generator: GeneratorState) -> Self {
        Self {
            mixed_seed: mix(generator.seed),
            counter: generator.counter,
        }
    }

    /// Pre-mix argument of word `retry` for sample `index`; `mix` of it is the stream word.
    #[inline]
    pub(crate) fn origin(self, index: usize, retry: u64) -> u64 {
        self.mixed_seed
            .wrapping_add(self.counter.wrapping_add(index as u64).wrapping_mul(GOLDEN))
            .wrapping_add(retry.wrapping_mul(SUBSTREAM))
    }
}

/// Exclusive output partition. Indices count elements of `T`; `cast` keeps them.
pub(crate) struct Partition<T> {
    pub elements: *mut T,
    pub start: usize,
    pub end: usize,
}

impl<T> Clone for Partition<T> {
    #[inline]
    fn clone(&self) -> Self {
        *self
    }
}

impl<T> Copy for Partition<T> {}

impl<T> Partition<T> {
    #[inline]
    pub(crate) fn new(elements: *mut T, range: (usize, usize)) -> Self {
        Self {
            elements,
            start: range.0,
            end: range.1,
        }
    }

    /// Reinterprets the destination storage as `U` without changing element indices.
    #[inline]
    pub(crate) fn cast<U>(self) -> Partition<U> {
        Partition {
            elements: self.elements.cast(),
            start: self.start,
            end: self.end,
        }
    }

    /// The same partition from `start`, after a lane body wrote the leading elements.
    #[cfg(target_arch = "x86_64")]
    #[inline]
    pub(crate) fn resume(self, start: usize) -> Self {
        Self { start, ..self }
    }
}
