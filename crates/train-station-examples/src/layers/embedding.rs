//! Embedding table `[vocabulary, width]` read by integer selection. The backward pass of
//! `index_select` scatter-adds: a row selected twice receives the sum of both gradients, and a
//! row never selected receives an exact zero.
use train_station::{Tensor, TensorError};

use crate::ExampleError;
use crate::store::{Builder, Param, Parameters};

/// `torch.nn.Embedding`: a table of `vocabulary` rows of `width` values read by token id.
#[derive(Clone, Copy, Debug, Eq, PartialEq, Hash)]
pub struct Embedding {
    pub table: Param,
    pub width: usize,
}

impl Embedding {
    /// Adds the table `name` with normal values of standard deviation 0.1.
    pub fn new(
        builder: &mut Builder,
        name: &str,
        (vocabulary, width): (usize, usize),
    ) -> Result<Self, ExampleError> {
        Ok(Self {
            table: builder.normal(name, (&[vocabulary, width], 0.1))?,
            width,
        })
    }

    /// Looks up an I64 index Tensor of any shape or layout: `[...] -> [..., width]`. An index
    /// outside `0..vocabulary` is never clamped: it is an `ErrorKind::Index` error reported when
    /// the result is realized (`eval`, the first observation, or `backward`).
    pub fn forward(&self, store: &Parameters, ids: &Tensor) -> Result<Tensor, TensorError> {
        let mut shape = ids.shape().to_vec();
        shape.push(self.width);
        store
            .value(self.table)
            .index_select(0, &ids.contiguous()?.flatten(0, -1)?)?
            .reshape(&shape)
    }
}
