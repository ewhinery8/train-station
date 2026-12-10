//! A finite-capacity replay buffer held entirely in Tensors, and the collection loop that fills
//! it.
//!
//! One transition is `(observation, action, reward, final observation, terminated)`: the
//! observation the action was taken from, the action, the reward, the observation the action
//! led to before any reset, and whether the lane delivered. Off-policy learners bootstrap from
//! the final observation unless `terminated`, so a time limit needs no flag here. Each field is
//! one table with `capacity` rows, so sampling a batch is five `index_select` calls and the
//! host holds only three integers: the capacity, the write cursor and the number of valid rows.
//!
//! Rows are written in arrival order at the cursor and wrap to row 0 at the capacity, so rows
//! `0..len` are always the valid ones and sampling indices drawn from `0..len` never read a row
//! that was not written.
//!
//! Cost of a write, as arithmetic. Tensors are values: `set_index_` writes a new buffer for the
//! whole table and rebinds the handle, it does not store into the old one. A push therefore
//! copies every table, however few rows it adds. That is why [`ReplayBuffer::push`] takes a
//! chunk of many rows (one write per table, two when it wraps) and [`collect`] returns one
//! chunk per iteration, instead of pushing a row or a step at a time.
use train_station::{BOOL_DTYPE, I64_DTYPE, IndexSpec, IntegerRange, Tensor, TensorError, no_grad};

use crate::ExampleError;
use crate::data::Stream;
use crate::rl::env::Environment;
use crate::rl::evaluation::EpisodeLog;

/// What one action row holds.
#[derive(Clone, Copy, Debug, Eq, PartialEq, Hash)]
pub enum ActionKind {
    /// An I64 index, shape `[rows, 1]`.
    Index,
    /// An F32 command with this many columns, shape `[rows, width]`.
    Vector(usize),
}

impl ActionKind {
    /// Columns of one action row.
    #[inline]
    pub const fn width(self) -> usize {
        match self {
            Self::Index => 1,
            Self::Vector(width) => width,
        }
    }
}

/// Rows of the five fields, detached. Used for a chunk to store, the tables of a buffer and a
/// sampled batch.
#[derive(Clone, Debug)]
pub struct Transitions {
    /// `[rows, observation_size]` F32: the observation each action was taken from.
    pub observations: Tensor,
    /// `[rows, 1]` I64 or `[rows, width]` F32 ([`ActionKind`]).
    pub actions: Tensor,
    /// `[rows, 1]` F32.
    pub rewards: Tensor,
    /// `[rows, observation_size]` F32: the observation after the transition, before any reset.
    pub final_observations: Tensor,
    /// `[rows, 1]` Bool: the lane delivered.
    pub terminated: Tensor,
}

impl Transitions {
    /// All five fields in storage order.
    #[inline]
    pub fn fields(&self) -> [&Tensor; 5] {
        [
            &self.observations,
            &self.actions,
            &self.rewards,
            &self.final_observations,
            &self.terminated,
        ]
    }

    fn fields_mut(&mut self) -> [&mut Tensor; 5] {
        [
            &mut self.observations,
            &mut self.actions,
            &mut self.rewards,
            &mut self.final_observations,
            &mut self.terminated,
        ]
    }

    /// Row count, read from the observations.
    #[inline]
    pub fn rows(&self) -> usize {
        self.observations.shape()[0]
    }

    /// Concatenates chunks along the row axis, then evaluates the result.
    pub fn concatenate(chunks: &[Self]) -> Result<Self, TensorError> {
        let join = |pick: fn(&Self) -> &Tensor| {
            Tensor::concatenate(&chunks.iter().map(pick).collect::<Vec<_>>(), 0)
        };
        let joined = Self {
            observations: join(|chunk| &chunk.observations)?,
            actions: join(|chunk| &chunk.actions)?,
            rewards: join(|chunk| &chunk.rewards)?,
            final_observations: join(|chunk| &chunk.final_observations)?,
            terminated: join(|chunk| &chunk.terminated)?,
        };
        joined.eval()?;
        Ok(joined)
    }

    /// Rows `start..end` of every field, as views of the same buffers.
    fn rows_between(&self, start: usize, end: usize) -> Result<Self, TensorError> {
        let cut = |field: &Tensor| field.narrow(0, start as i64, end - start);
        Ok(Self {
            observations: cut(&self.observations)?,
            actions: cut(&self.actions)?,
            rewards: cut(&self.rewards)?,
            final_observations: cut(&self.final_observations)?,
            terminated: cut(&self.terminated)?,
        })
    }

    /// Evaluates every field, so no deferred work remains.
    pub fn eval(&self) -> Result<(), TensorError> {
        self.fields()
            .into_iter()
            .try_for_each(|field| field.eval().map(|_| ()))
    }
}

/// The tables plus the host metadata: capacity, cursor and valid count.
#[derive(Debug)]
pub struct ReplayBuffer {
    capacity: usize,
    cursor: usize,
    len: usize,
    observation_size: usize,
    actions: ActionKind,
    tables: Transitions,
}

impl ReplayBuffer {
    /// An empty buffer of `capacity` rows of `observation_size` features and `actions` rows.
    pub fn new(
        capacity: usize,
        observation_size: usize,
        actions: ActionKind,
    ) -> Result<Self, ExampleError> {
        if capacity == 0 || observation_size == 0 || actions.width() == 0 {
            return Err(ExampleError::Check(
                "a replay buffer needs capacity, observations and actions".into(),
            ));
        }

        let zeros = |width: usize| Tensor::zeros(&[capacity, width]);
        let tables = Transitions {
            observations: zeros(observation_size)?,
            actions: match actions {
                ActionKind::Index => zeros(1)?.cast(&I64_DTYPE)?,
                ActionKind::Vector(width) => zeros(width)?,
            },
            rewards: zeros(1)?,
            final_observations: zeros(observation_size)?,
            terminated: zeros(1)?.cast(&BOOL_DTYPE)?,
        };
        tables.eval()?;

        Ok(Self {
            capacity,
            cursor: 0,
            len: 0,
            observation_size,
            actions,
            tables,
        })
    }

    #[inline]
    pub const fn capacity(&self) -> usize {
        self.capacity
    }

    /// Row the next write starts at.
    #[inline]
    pub const fn cursor(&self) -> usize {
        self.cursor
    }

    /// Number of valid rows; they are rows `0..len`.
    #[inline]
    pub const fn len(&self) -> usize {
        self.len
    }

    #[inline]
    pub const fn is_empty(&self) -> bool {
        self.len == 0
    }

    #[inline]
    pub const fn is_full(&self) -> bool {
        self.len == self.capacity
    }

    /// The stored tables; only rows `0..len` are valid.
    #[inline]
    pub const fn tables(&self) -> &Transitions {
        &self.tables
    }

    /// Writes `chunk` (`1..=capacity` rows) at the cursor, wrapping past the last row, and
    /// advances the cursor and the valid count. The chunk's shapes and dtypes are checked
    /// first, and the new tables are built in locals, so on any error the buffer is unchanged.
    pub fn push(&mut self, chunk: &Transitions) -> Result<(), ExampleError> {
        self.check(chunk)?;

        let _guard = no_grad();
        let rows = chunk.rows();
        let first = rows.min(self.capacity - self.cursor);

        // The part that fits before the last row, then (when the chunk wraps) the rest at row 0.
        let mut parts = vec![(self.cursor, chunk.rows_between(0, first)?)];
        if first < rows {
            parts.push((0, chunk.rows_between(first, rows)?));
        }

        let mut next = self.tables.clone();
        for (start, part) in &parts {
            let region = IndexSpec::Slice {
                start: Some(*start as i64),
                end: Some((start + part.rows()) as i64),
                step: 1,
            };
            for (table, field) in next.fields_mut().into_iter().zip(part.fields()) {
                table.set_index_(std::slice::from_ref(&region), field)?;
            }
        }
        next.eval()?;

        self.tables = next;
        self.cursor = (self.cursor + rows) % self.capacity;
        self.len = (self.len + rows).min(self.capacity);
        Ok(())
    }

    /// `batch` rows drawn uniformly with replacement from the valid rows. The result is a
    /// detached copy; later pushes do not change it.
    pub fn sample(&self, stream: &mut Stream, batch: usize) -> Result<Transitions, ExampleError> {
        if self.is_empty() || batch == 0 {
            return Err(ExampleError::Check(
                "sampling needs a non-empty buffer and a positive batch".into(),
            ));
        }

        let _guard = no_grad();
        let indices = stream.integers(&[batch], IntegerRange::new(0, self.len as i64))?;
        let take = |table: &Tensor| table.index_select(0, &indices);
        let sample = Transitions {
            observations: take(&self.tables.observations)?,
            actions: take(&self.tables.actions)?,
            rewards: take(&self.tables.rewards)?,
            final_observations: take(&self.tables.final_observations)?,
            terminated: take(&self.tables.terminated)?,
        };
        sample.eval()?;
        Ok(sample)
    }

    /// The public boundary: a chunk of another layout is an error before anything is written.
    fn check(&self, chunk: &Transitions) -> Result<(), ExampleError> {
        let rows = chunk.rows();
        if rows == 0 || rows > self.capacity {
            return Err(ExampleError::Check(format!(
                "a chunk of {rows} rows does not fit a buffer of capacity {}",
                self.capacity
            )));
        }

        let widths = [
            self.observation_size,
            self.actions.width(),
            1,
            self.observation_size,
            1,
        ];
        let tables = self.tables.fields();
        for ((field, table), width) in chunk.fields().into_iter().zip(tables).zip(widths) {
            if field.shape() != [rows, width]
                || field.dtype().identity() != table.dtype().identity()
            {
                return Err(ExampleError::Check(format!(
                    "a chunk field has shape {:?} and dtype {:?}, expected [{rows}, {width}] and {:?}",
                    field.shape(),
                    field.dtype(),
                    table.dtype()
                )));
            }
        }
        Ok(())
    }
}

/// Steps the `(environment, log)` pair `steps` times and returns one chunk of `steps * lanes`
/// rows. `act` maps the observation `[lanes, O]` to an action and runs under `no_grad`. Every
/// step also goes into `log`, so the training episodes are counted whatever the policy.
pub fn collect<A>(
    (environment, log): (&mut Environment, &mut EpisodeLog),
    steps: usize,
    mut act: A,
) -> Result<Transitions, ExampleError>
where
    A: FnMut(&Tensor) -> Result<Tensor, ExampleError>,
{
    let _guard = no_grad();
    let mut observation = environment.observation()?;
    let mut chunks = Vec::with_capacity(steps);

    for _ in 0..steps {
        let action = act(&observation)?;
        let step = environment.step(&action)?;
        log.record(&step)?;

        chunks.push(Transitions {
            observations: observation,
            actions: action,
            rewards: step.reward,
            final_observations: step.final_observation,
            terminated: step.terminated,
        });
        observation = step.next_observation;
    }
    Ok(Transitions::concatenate(&chunks)?)
}
