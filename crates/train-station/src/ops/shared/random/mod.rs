//! Versioned, stateless random words shared by all construction/sampling operations.

use crate::error::{ErrorKind, TensorError};
use crate::operation::OperationKey;

/// Explicit coordinates (seed and counter) of a reproducible random stream.
///
/// The algorithm is SplitMix-derived (`splitmix-substreams-v1`), reproducible and
/// noncryptographic; it does not reproduce LibTorch's generator. Sampling consumes no state:
/// the same seed and counter replay exactly, whatever the shape, worker team, caching or
/// compilation.
///
/// Counters are logical samples, assigned in row-major order: sample `i` of a call uses
/// counter `counter + i`. A sampling call reserves one counter per output element, except
/// [`randperm`](crate::Tensor::randperm), which reserves `length - 1` (one per shuffle
/// decision); an empty call reserves none. [`Self::take`] returns the key for one draw and moves
/// past the counters it reserves, so consecutive draws never overlap; [`Self::advance`] skips an
/// explicit number of counters. Keep separate seeds for parameter initialization, dropout and
/// sampling, and persist the seeds and next counters with optimizer state. Counter exhaustion
/// is an error; the counter never wraps or reseeds implicitly.
///
/// ```
/// use train_station::{Distribution, GeneratorState, Tensor};
///
/// let mut generator = GeneratorState::new(7);
/// let init = Distribution::normal(0.0, 0.1);
/// let weight = Tensor::normal(&[4, 3], generator.take(&[4, 3])?, init)?;
/// let noise = Tensor::uniform(&[4], generator.take(&[4])?, Distribution::uniform(-1.0, 1.0))?;
///
/// // The two draws used counters 0..12 and 12..16.
/// assert_eq!(generator.counter(), 16);
/// # let _ = (weight, noise);
/// # Ok::<(), train_station::TensorError>(())
/// ```
///
/// Word `r` of sample `i` is `mix(mix(seed) + (counter + i) * GOLDEN + r * SUBSTREAM)` with
/// wrapping arithmetic, `GOLDEN = 0x9e3779b97f4a7c15`, `SUBSTREAM = 0xd1342543de82ef95` and
/// SplitMix64's finalizer as `mix`. Uniform uses word 0, normal words 0 and 1, and bounded
/// draws try words 0 to 127; retries never consume a neighboring sample's counter.
///
/// This is unrelated to [`Generator`](crate::plan::Generator), the optional provider that builds
/// compiled variants for [`Runtime::compile`](crate::Runtime::compile).
#[derive(Clone, Copy, Debug, Eq, PartialEq, Hash)]
pub struct GeneratorState {
    /// Stream identity; separate seeds give unrelated streams.
    pub(crate) seed: u64,
    /// Next unallocated sample coordinate; see [`Self::advance`].
    pub(crate) counter: u64,
}

impl GeneratorState {
    #[inline]
    /// The stream `seed` at counter zero.
    pub const fn new(seed: u64) -> Self {
        Self { seed, counter: 0 }
    }

    #[inline]
    /// The stream identity; different seeds give unrelated streams.
    pub const fn seed(self) -> u64 {
        self.seed
    }

    #[inline]
    /// Returns the state with another seed and the same counter.
    pub const fn with_seed(mut self, seed: u64) -> Self {
        self.seed = seed;
        self
    }

    #[inline]
    /// The next unallocated sample counter.
    pub const fn counter(self) -> u64 {
        self.counter
    }

    #[inline]
    /// Returns the state with the counter set to `counter` and the same seed.
    pub const fn with_counter(mut self, counter: u64) -> Self {
        self.counter = counter;
        self
    }

    /// Returns the state with the counter advanced by `samples`.
    ///
    /// # Errors
    ///
    /// [`ErrorKind::Shape`] if the counter would exceed `u64::MAX`.
    pub fn advance(self, samples: u64) -> Result<Self, TensorError> {
        Ok(Self {
            seed: self.seed,
            counter: self
                .counter
                .checked_add(samples)
                .ok_or_else(|| super::construction::invalid("random counter exhausted"))?,
        })
    }

    /// Returns the key for one elementwise draw of `shape` and advances `self` past it.
    ///
    /// The draw reserves one counter per element, as [`Tensor::normal`](crate::Tensor::normal),
    /// [`Tensor::uniform`](crate::Tensor::uniform) and [`Tensor::randint`](crate::Tensor::randint)
    /// do, so the next `take` continues where this draw ends. Equivalent to using `self` and then
    /// replacing it with `self.advance(numel)`.
    ///
    /// # Errors
    ///
    /// [`ErrorKind::Shape`] if the element count overflows or the counter would exceed
    /// `u64::MAX`; `self` is then unchanged.
    pub fn take(&mut self, shape: &[usize]) -> Result<Self, TensorError> {
        let samples = shape
            .iter()
            .try_fold(1u64, |count, &extent| count.checked_mul(extent as u64))
            .ok_or_else(|| super::construction::invalid("random sample count overflow"))?;

        let key = *self;
        *self = self.advance(samples)?;

        Ok(key)
    }

    pub(crate) fn validate(self, samples: usize) -> Result<(), TensorError> {
        self.advance(
            u64::try_from(samples)
                .map_err(|_| super::construction::invalid("random sample count overflow"))?,
        )?;
        Ok(())
    }
}

/// Location and scale of the distribution sampled by [`uniform`](crate::Tensor::uniform) and
/// [`normal`](crate::Tensor::normal).
///
/// Build it with [`Self::uniform`] (`low`, `high`) or [`Self::normal`] (`mean`, `std`). Stored
/// as `loc` and `scale`: for uniform draws `loc` is the lower endpoint and `scale` the interval
/// width; for normal draws they are the mean and standard deviation. Both are F64, must be
/// finite, and `scale` must be nonnegative; sampling checks this. A zero scale rounds `loc` to
/// the output dtype, keeping its sign of zero.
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
    /// Uniform draws in `[low, high)` (`torch.Tensor.uniform_(low, high)`): `loc` is `low` and
    /// `scale` is `high - low`. Sampling refuses `high < low`.
    pub const fn uniform(low: f64, high: f64) -> Self {
        Self::new(low, high - low)
    }

    #[inline]
    /// Normal draws with mean `mean` and standard deviation `std` (`torch.normal(mean, std)`).
    pub const fn normal(mean: f64, std: f64) -> Self {
        Self::new(mean, std)
    }

    #[inline]
    /// A distribution with the given `loc` and `scale`: the mean and standard deviation for
    /// normal draws, the lower endpoint and interval width for uniform draws. Prefer
    /// [`Self::uniform`] and [`Self::normal`]; this form states a uniform width exactly.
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

        let layout = crate::tensor::Layout::from_shape(shape, 4)?;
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
