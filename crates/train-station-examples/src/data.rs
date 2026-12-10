//! Seeded draws and deterministic minibatches. Random Tensors take an explicit key and consume
//! no state, so the application owns the key and advances it by the samples it reserved
//! ([`Stream`]); an epoch order is a seeded permutation cut into fixed-size index batches
//! ([`Sampler`]). Nothing here is a data-loader framework: a batch is an I64 index Tensor and
//! `index_select` gathers rows.
use train_station::{
    Distribution, ErrorKind, F32_DTYPE, GeneratorState, IntegerRange, Tensor, TensorError,
};

/// A counter-based random stream: every draw reserves `numel` counters and advances the key.
/// The key is plain data, so a checkpoint can store it and a replay continues exactly. A draw
/// that fails (a bad distribution, an empty range, an exhausted counter) leaves the key where it
/// was, so the failed call reserved nothing.
#[derive(Clone, Copy, Debug, Eq, PartialEq, Hash)]
pub struct Stream {
    key: GeneratorState,
}

impl Stream {
    #[inline]
    pub const fn new(seed: u64) -> Self {
        Self::from_key(GeneratorState::new(seed).with_counter(0))
    }

    #[inline]
    pub const fn from_key(key: GeneratorState) -> Self {
        Self { key }
    }

    /// The next unreserved key.
    #[inline]
    pub const fn key(self) -> GeneratorState {
        self.key
    }

    /// The key a draw of `shape` uses and the key after it; the stream moves only when the draw
    /// succeeds.
    fn reserve(&self, shape: &[usize]) -> Result<(GeneratorState, GeneratorState), TensorError> {
        let samples = shape
            .iter()
            .try_fold(1usize, |count, &extent| count.checked_mul(extent))
            .ok_or_else(|| {
                TensorError::new(ErrorKind::Shape, format!("shape {shape:?} overflows usize"))
            })?;
        Ok((self.key, self.key.advance(samples as u64)?))
    }

    /// Normal samples with mean zero and standard deviation `scale`.
    pub fn normal(&mut self, shape: &[usize], scale: f32) -> Result<Tensor, TensorError> {
        let (key, next) = self.reserve(shape)?;
        let samples = Tensor::normal(shape, key, Distribution::new(0.0, f64::from(scale)))?;
        self.key = next;
        Ok(samples)
    }

    /// Uniform samples in `[0, 1)`.
    pub fn uniform(&mut self, shape: &[usize]) -> Result<Tensor, TensorError> {
        let (key, next) = self.reserve(shape)?;
        let samples = Tensor::uniform(shape, key, Distribution::new(0.0, 1.0))?;
        self.key = next;
        Ok(samples)
    }

    /// I64 samples in `[low, high)`.
    pub fn integers(
        &mut self,
        shape: &[usize],
        range: IntegerRange,
    ) -> Result<Tensor, TensorError> {
        let (key, next) = self.reserve(shape)?;
        let samples = Tensor::randint(shape, key, range)?;
        self.key = next;
        Ok(samples)
    }

    /// An I64 permutation of `0..count`. It reserves `count - 1` counters, one per shuffle
    /// decision.
    pub fn permutation(&mut self, count: usize) -> Result<Tensor, TensorError> {
        let next = self.key.advance(count.saturating_sub(1) as u64)?;
        let order = Tensor::randperm(count, self.key)?;
        self.key = next;
        Ok(order)
    }
}

/// Shuffled epochs of fixed-size index batches over `samples` rows. The last partial batch of
/// an epoch is dropped so every batch has the same shape (a changed batch shape is a changed
/// shape for every cache downstream).
#[derive(Clone, Copy, Debug, Eq, PartialEq, Hash)]
pub struct Sampler {
    stream: Stream,
    samples: usize,
    batch: usize,
}

impl Sampler {
    /// Panics-free by construction: `batch` is clamped to `1..=samples`.
    pub fn new(seed: u64, samples: usize, batch: usize) -> Self {
        Self {
            stream: Stream::new(seed),
            samples,
            batch: batch.clamp(1, samples.max(1)),
        }
    }

    /// Full batches per epoch.
    #[inline]
    pub const fn batches_per_epoch(&self) -> usize {
        self.samples / self.batch
    }

    #[inline]
    pub const fn batch(&self) -> usize {
        self.batch
    }

    /// The key of the next epoch's shuffle; persist it to resume the order.
    #[inline]
    pub const fn key(&self) -> GeneratorState {
        self.stream.key()
    }

    /// Draws the next epoch: one `[batch]` I64 index Tensor per full batch, covering distinct
    /// rows. The shuffle reserves `samples - 1` counters.
    pub fn epoch(&mut self) -> Result<Vec<Tensor>, TensorError> {
        let order = self.stream.permutation(self.samples)?;
        (0..self.batches_per_epoch())
            .map(|index| {
                let start = index * self.batch;
                order.narrow(0, start as i64, self.batch)
            })
            .collect()
    }
}

/// Rows `indices` of `table` along dimension 0.
pub fn rows(table: &Tensor, indices: &Tensor) -> Result<Tensor, TensorError> {
    table.index_select(0, indices)
}

/// Exact bit patterns of an F32 Tensor, observed on the host.
pub fn bits(tensor: &Tensor) -> Result<Vec<u32>, TensorError> {
    // Observation boundary: bit patterns are compared on the host.
    Ok(tensor
        .to_vec::<f32>()?
        .iter()
        .map(|value| value.to_bits())
        .collect())
}

/// Largest absolute elementwise difference of two same-shape F32 Tensors, observed once.
pub fn max_difference(left: &Tensor, right: &Tensor) -> Result<f32, TensorError> {
    let difference = left
        .sub(right)?
        .abs()?
        .max_dims(&train_station::ReduceOptions::all())?;

    // Observation boundary: one scalar leaves the Tensor domain.
    difference.item::<f32>()
}

/// Fraction of rows of `[n, classes]` logits whose arg-max equals the I64 `labels`, observed
/// once.
pub fn accuracy(logits: &Tensor, labels: &Tensor) -> Result<f32, TensorError> {
    let correct = logits
        .argmax(Some(1), false)?
        .eq(labels)?
        .cast(&F32_DTYPE)?
        .mean()?;

    // Observation boundary: one scalar leaves the Tensor domain.
    correct.item::<f32>()
}
