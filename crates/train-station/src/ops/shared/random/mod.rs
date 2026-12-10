//! Versioned, stateless random words shared by all construction/sampling operations.
use crate::error::{ErrorKind, TensorError};
use crate::operation::OperationKey;

/// Explicit random draw coordinates for SplitMix-derived algorithm `splitmix-substreams-v1`.
///
/// Counter units are logical samples (one permutation shuffle decision is one sample).
/// Calls consume no state: a repeated seed/counter replays exactly. Reserve `numel` counters
/// for uniform/normal/randint and `n.saturating_sub(1)` for randperm; use [`Self::advance`]
/// before reusing the stream. Empty calls reserve zero. Keep separate seeds for parameter
/// initialization, dropout and sampling, and persist those seeds and the next counters with
/// optimizer state. Counter exhaustion errors; no wrapping or implicit reseeding occurs.
///
/// Sample `i` uses `draw = counter + i`; word `r` is
/// `mix(mix(seed) + draw * GOLDEN + r * SUBSTREAM)` with wrapping word arithmetic,
/// `GOLDEN=0x9e3779b97f4a7c15`, `SUBSTREAM=0xd1342543de82ef95` and SplitMix64's
/// two multiply/xorshift finalizer. Coordinates, not output values, define stream allocation.
/// Uniform uses word 0; normal words 0 and 1; bounded draws try words 0..128. Retries never
/// consume a neighboring sample's counter. Shape, team, caching and compilation do not
/// change the logical row-major sample mapping. This is a reproducible noncryptographic
/// stream; it does not reproduce LibTorch's generator.
///
/// This is a random-number stream. It is unrelated to [`crate::Generator`], the optional
/// provider that builds compiled variants for [`crate::Runtime::compile`].
#[derive(Clone, Copy, Debug, Eq, PartialEq, Hash)]
pub struct GeneratorState {
    /// Stream identity; separate seeds give unrelated streams.
    pub(crate) seed: u64,
    /// Next unallocated sample coordinate; see [`Self::advance`].
    pub(crate) counter: u64,
}

impl GeneratorState {
    #[inline]
    /// Starts the named stream at sample counter zero.
    pub const fn new(seed: u64) -> Self {
        Self { seed, counter: 0 }
    }

    #[inline]
    /// Identity of the stateless random stream.
    pub const fn seed(self) -> u64 {
        self.seed
    }

    #[inline]
    /// Selects another stream while retaining the sample counter.
    pub const fn with_seed(mut self, seed: u64) -> Self {
        self.seed = seed;
        self
    }

    #[inline]
    /// Next unallocated logical sample coordinate.
    pub const fn counter(self) -> u64 {
        self.counter
    }

    #[inline]
    /// Selects the next logical sample coordinate without drawing values.
    pub const fn with_counter(mut self, counter: u64) -> Self {
        self.counter = counter;
        self
    }

    /// Returns the next unallocated sample coordinate, or errors without changing this key.
    pub fn advance(self, samples: u64) -> Result<Self, TensorError> {
        Ok(Self {
            seed: self.seed,
            counter: self
                .counter
                .checked_add(samples)
                .ok_or_else(|| super::construction::invalid("random counter exhausted"))?,
        })
    }

    pub(crate) fn validate(self, samples: usize) -> Result<(), TensorError> {
        self.advance(
            u64::try_from(samples)
                .map_err(|_| super::construction::invalid("random sample count overflow"))?,
        )?;
        Ok(())
    }
}

/// Parameters of a continuous distribution: mean/location and nonnegative width/stddev.
/// Parameters use F64 precision and must be finite. Uniform is half-open after output
/// rounding; zero width rounds `loc` to storage, retaining its sign of zero. Normal uses
/// Box–Muller in F64.
#[derive(Clone, Copy, Debug)]
pub struct Distribution {
    /// Mean for normal draws, lower endpoint for uniform draws.
    pub(crate) loc: f64,
    /// Standard deviation for normal draws, interval width for uniform draws.
    pub(crate) scale: f64,
}

impl PartialEq for Distribution {
    #[inline]
    fn eq(&self, other: &Self) -> bool {
        self.loc.to_bits() == other.loc.to_bits() && self.scale.to_bits() == other.scale.to_bits()
    }
}

impl Eq for Distribution {}
impl std::hash::Hash for Distribution {
    #[inline]
    fn hash<H: std::hash::Hasher>(&self, state: &mut H) {
        self.loc.to_bits().hash(state);
        self.scale.to_bits().hash(state);
    }
}

impl Distribution {
    #[inline]
    /// Captures location and scale; the sampling call validates the distribution domain.
    pub const fn new(loc: f64, scale: f64) -> Self {
        Self { loc, scale }
    }

    #[inline]
    /// Normal mean or uniform lower endpoint.
    pub const fn loc(self) -> f64 {
        self.loc
    }

    #[inline]
    /// Sets the normal mean or uniform lower endpoint.
    pub const fn with_loc(mut self, loc: f64) -> Self {
        self.loc = loc;
        self
    }

    #[inline]
    /// Normal standard deviation or uniform interval width.
    pub const fn scale(self) -> f64 {
        self.scale
    }

    #[inline]
    /// Sets the normal standard deviation or uniform interval width.
    pub const fn with_scale(mut self, scale: f64) -> Self {
        self.scale = scale;
        self
    }

    pub(crate) fn validate(self, uniform: bool) -> Result<(), TensorError> {
        if !self.loc.is_finite() || !self.scale.is_finite() || self.scale < 0.0 {
            return Err(super::construction::invalid(
                "distribution requires finite location and nonnegative finite scale",
            ));
        }

        if uniform
            && (self.loc.abs() > f64::from(f32::MAX)
                || self.scale > f64::from(f32::MAX)
                || !((self.loc + self.scale) as f32).is_finite())
        {
            return Err(super::construction::invalid("uniform endpoint overflow"));
        }

        Ok(())
    }
}

pub(crate) const RETRIES: u64 = 128;
#[inline]
pub(crate) fn mix(mut word: u64) -> u64 {
    word = (word ^ (word >> 30)).wrapping_mul(0xbf58476d1ce4e5b9);
    word = (word ^ (word >> 27)).wrapping_mul(0x94d049bb133111eb);
    word ^ (word >> 31)
}

#[inline]
pub(crate) fn word(generator: GeneratorState, index: usize, retry: u64) -> u64 {
    mix(mix(generator.seed)
        .wrapping_add((generator.counter + index as u64).wrapping_mul(0x9e3779b97f4a7c15))
        .wrapping_add(retry.wrapping_mul(0xd1342543de82ef95)))
}

/// Rejection removes the incomplete residue block: accepted population has exactly
/// floor(2^64 / bound) representatives of every output. Budget exhaustion is explicit.
pub(crate) fn bounded(bound: u64, mut raw: impl FnMut(u64) -> u64) -> Result<u64, TensorError> {
    let threshold = bound.wrapping_neg() % bound;

    for retry in 0..RETRIES {
        let value = raw(retry);
        if value >= threshold {
            return Ok(value % bound);
        }
    }

    Err(TensorError::new(
        ErrorKind::Execution,
        "random sampling retry budget exhausted",
    ))
}

#[derive(Clone, Debug)]
pub(crate) struct RandomAttributes {
    pub shape: crate::consist::Consist<usize>,
    pub generator: GeneratorState,
    pub distribution: Distribution,
}

impl RandomAttributes {
    pub fn new(
        shape: &[usize],
        generator: GeneratorState,
        distribution: (Distribution, bool),
    ) -> Result<Self, TensorError> {
        let (distribution, uniform) = distribution;
        distribution.validate(uniform)?;

        let layout = crate::Layout::from_shape(shape, 4)?;
        generator.validate(layout.numel())?;

        Ok(Self {
            shape: shape.iter().copied().collect(),
            generator,
            distribution,
        })
    }

    pub fn key(&self) -> OperationKey {
        let mut bytes = Vec::with_capacity(33 + self.shape.len() * 8);
        bytes.push(1); // algorithm version
        bytes.extend(self.generator.seed.to_le_bytes());
        bytes.extend(self.generator.counter.to_le_bytes());
        bytes.extend(self.distribution.loc.to_bits().to_le_bytes());
        bytes.extend(self.distribution.scale.to_bits().to_le_bytes());

        for &dim in self.shape.as_ref() {
            bytes.extend((dim as u64).to_le_bytes());
        }

        OperationKey::new(bytes)
    }
}

#[cfg(test)]
mod tests;
