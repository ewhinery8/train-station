//! Calls of the bit tests: operands, masks of both kinds with and without the causal rule,
//! and the reference's view of each batch matrix.

use super::super::{Attention, AttentionOptions, MaskKind};
use crate::Tensor;
use crate::ops::scaled_dot_product_attention::tests::bits_operands::{
    Mix, Operand, Storage, Stream,
};
use crate::ops::scaled_dot_product_attention::tests::bits_reference::{Problem, Solved, forward};

/// The shape of an explicit mask over `[.., L, S]`.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub(in super::super) enum MaskShape {
    /// `[L, S]`.
    Full,
    /// `[1, S]`.
    SharedRow,
    /// `[L, 1]`.
    SharedKey,
    /// `[S]`.
    Keys,
    /// `[L, S]` behind every other stored element.
    Spaced,
    /// `[L, S]` stored key-major.
    Transposed,
    /// The whole batch prefix, then `[L, S]`.
    Batched,
    /// The first batch axis, then ones, then `[1, S]`: padded keys per sequence.
    Padding,
}

/// The masking of one call.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub(in super::super) enum Masking {
    Open,
    Causal,
    Bool(MaskShape),
    Float(MaskShape),
    /// The causal rule together with a Boolean mask.
    CausalBool(MaskShape),
    /// The causal rule together with a float mask.
    CausalFloat(MaskShape),
}

impl Masking {
    pub(in super::super) const fn causal(self) -> bool {
        matches!(
            self,
            Self::Causal | Self::CausalBool(_) | Self::CausalFloat(_)
        )
    }

    const fn explicit(self) -> Option<(MaskKind, MaskShape)> {
        match self {
            Self::Open | Self::Causal => None,
            Self::Bool(layout) | Self::CausalBool(layout) => Some((MaskKind::Bool, layout)),
            Self::Float(layout) | Self::CausalFloat(layout) => Some((MaskKind::Float, layout)),
        }
    }
}

/// The shape of one call.
#[derive(Clone, Copy, Debug)]
pub(in super::super) struct Shape {
    /// Queries, keys, depth and value width.
    pub(in super::super) extents: (usize, usize, usize, usize),
    /// The batch prefix of the query, key and value operands.
    pub(in super::super) prefixes: [&'static [usize]; 3],
    pub(in super::super) storages: [Storage; 3],
}

impl Shape {
    /// One matrix, stored densely.
    pub(in super::super) const fn plain(extents: (usize, usize, usize, usize)) -> Self {
        Self {
            extents,
            prefixes: [&[], &[], &[]],
            storages: [Storage::Dense; 3],
        }
    }
}

/// One call with everything the kernel and the reference read.
pub(in super::super) struct Case {
    pub(in super::super) prefix: Vec<usize>,
    pub(in super::super) query: Operand,
    pub(in super::super) key: Operand,
    pub(in super::super) value: Operand,
    /// A float mask's elements. A Boolean mask holds `-inf` where it is clear and `+0.0`
    /// where it is set, and stores `element == 0`.
    pub(in super::super) mask: Option<(MaskKind, Operand)>,
    pub(in super::super) causal: bool,
    pub(in super::super) scale: Option<f64>,
    /// Grouped-query attention: the keys and values may hold fewer heads than the query.
    pub(in super::super) grouped: bool,
}

/// The broadcast of two batch prefixes.
fn broadcast(left: &[usize], right: &[usize]) -> Vec<usize> {
    let rank = left.len().max(right.len());
    (0..rank)
        .map(|axis| {
            let extent = |prefix: &[usize]| {
                (axis + prefix.len())
                    .checked_sub(rank)
                    .map_or(1, |own| prefix[own])
            };
            extent(left).max(extent(right))
        })
        .collect()
}

/// The matrix of an operand with batch prefix `own` that batch matrix `batch` of `prefix`
/// reads.
pub(in super::super) fn read(prefix: &[usize], own: &[usize], batch: usize) -> usize {
    let lead = prefix.len() - own.len();
    let mut index = 0;
    let mut stride: usize = prefix.iter().product();

    for (axis, &extent) in prefix.iter().enumerate() {
        stride /= extent;
        let coordinate = batch / stride % extent;
        if axis >= lead {
            // The operand's matrices each serve a run of consecutive coordinates: all of
            // them when it broadcasts, a group of heads under grouped-query attention.
            let held = own[axis - lead];
            index = index * held + coordinate * held / extent;
        }
    }

    index
}

impl Case {
    pub(in super::super) fn new(shape: Shape, flavor: (Masking, Mix, u64)) -> Self {
        let (queries, keys, depth, values) = shape.extents;
        let (masking, mix, seed) = flavor;
        let salt = ((queries * 31 + keys) * 131 + depth * 7 + values) as u64;
        let mut stream = Stream::new(seed ^ salt);

        let mut operand = |ordinal: usize, matrix: [usize; 2]| {
            let shape_of = [shape.prefixes[ordinal], &matrix].concat();
            Operand {
                values: mix.fill(shape_of.iter().product(), &mut stream),
                shape: shape_of,
                storage: shape.storages[ordinal],
            }
        };
        let query = operand(0, [queries, depth]);
        let key = operand(1, [keys, depth]);
        let value = operand(2, [keys, values]);
        let prefix = broadcast(
            &broadcast(shape.prefixes[0], shape.prefixes[1]),
            shape.prefixes[2],
        );

        let mask = masking.explicit().map(|(kind, layout)| {
            let mask = Self::mask((&prefix, queries, keys), (kind, layout, mix), &mut stream);
            (kind, mask)
        });

        Self {
            prefix,
            query,
            key,
            value,
            mask,
            causal: masking.causal(),
            scale: None,
            grouped: false,
        }
    }

    /// A third of a mask's rows are closed entirely, and a float mask carries `-inf`,
    /// ordinary offsets and, in the special mix, a rare NaN.
    fn mask(
        scores: (&[usize], usize, usize),
        flavor: (MaskKind, MaskShape, Mix),
        stream: &mut Stream,
    ) -> Operand {
        let (prefix, queries, keys) = scores;
        let (kind, layout, mix) = flavor;
        let ones = vec![1; prefix.len().saturating_sub(1)];
        let (shape, storage) = match layout {
            MaskShape::Full => (vec![queries, keys], Storage::Dense),
            MaskShape::SharedRow => (vec![1, keys], Storage::Dense),
            MaskShape::SharedKey => (vec![queries, 1], Storage::Dense),
            MaskShape::Keys => (vec![keys], Storage::Dense),
            MaskShape::Spaced => (vec![queries, keys], Storage::Spaced),
            MaskShape::Transposed => (vec![queries, keys], Storage::DepthMajor),
            MaskShape::Batched => ([prefix, &[queries, keys]].concat(), Storage::Dense),
            MaskShape::Padding => (
                [&prefix[..1], &ones[..], &[1, keys]].concat(),
                Storage::Dense,
            ),
        };

        let columns = *shape.last().unwrap();
        let count: usize = shape.iter().product();
        let rows = count / columns;
        let closed: Vec<bool> = (0..rows)
            .map(|_| stream.next().is_multiple_of(3) && rows > 1)
            .collect();
        let values = (0..count)
            .map(|index| {
                let pick = stream.next() % 97;
                if closed[index / columns] || pick < 30 {
                    f32::NEG_INFINITY
                } else if kind == MaskKind::Bool {
                    0.0
                } else if pick == 96 && mix == Mix::Special {
                    f32::NAN
                } else {
                    stream.unit() * 6.0
                }
            })
            .collect();

        Operand {
            shape,
            values,
            storage,
        }
    }

    pub(in super::super) fn extents(&self) -> (usize, usize, usize, usize) {
        let (queries, depth) = self.query.matrix_shape();
        let (keys, values) = self.value.matrix_shape();
        (queries, keys, depth, values)
    }

    pub(in super::super) fn batches(&self) -> usize {
        self.prefix.iter().product()
    }

    /// The scale as the one F32 factor of the query.
    pub(in super::super) fn factor(&self) -> f32 {
        let depth = self.extents().2;
        self.scale.unwrap_or_else(|| 1.0 / (depth as f64).sqrt()) as f32
    }

    /// The operand matrix batch matrix `batch` reads, for the query, key and value.
    pub(in super::super) fn reads(&self, batch: usize) -> [usize; 3] {
        [&self.query, &self.key, &self.value].map(|operand| {
            let own = &operand.shape[..operand.shape.len() - 2];
            read(&self.prefix, own, batch)
        })
    }

    /// The mask element the pair `(batch, query, key)` reads.
    pub(in super::super) fn mask_element(&self, batch: usize, pair: (usize, usize)) -> usize {
        let (_, mask) = self.mask.as_ref().expect("the call has a mask");
        let (queries, keys, ..) = self.extents();
        let full = [&self.prefix[..], &[queries, keys]].concat();
        let pair_index = (batch * queries + pair.0) * keys + pair.1;
        read(&full, &mask.shape, pair_index)
    }

    /// The mask elements of every batch matrix, `queries × keys` each.
    pub(in super::super) fn masks(&self) -> Option<Vec<Vec<f32>>> {
        let (_, mask) = self.mask.as_ref()?;
        let (queries, keys, ..) = self.extents();

        Some(
            (0..self.batches())
                .map(|batch| {
                    (0..queries * keys)
                        .map(|pair| {
                            mask.values[self.mask_element(batch, (pair / keys, pair % keys))]
                        })
                        .collect()
                })
                .collect(),
        )
    }

    /// Batch matrix `batch` as the reference reads it.
    pub(in super::super) fn problem<'case>(
        &'case self,
        masks: &'case Option<Vec<Vec<f32>>>,
        batch: usize,
    ) -> Problem<'case> {
        let (queries, keys, depth, values) = self.extents();
        let [query, key, value] = self.reads(batch);

        Problem {
            queries,
            keys,
            depth,
            values,
            query: self.query.matrix(query),
            key: self.key.matrix(key),
            value: self.value.matrix(value),
            mask: masks.as_ref().map(|masks| &masks[batch][..]),
            boolean: self
                .mask
                .as_ref()
                .is_some_and(|mask| mask.0 == MaskKind::Bool),
            causal: self.causal,
            scale: self.factor(),
        }
    }

    /// The reference output and statistics of the whole call.
    pub(in super::super) fn solve(&self) -> Solved {
        let masks = self.masks();
        let mut solved = Solved::default();
        for batch in 0..self.batches() {
            let one = forward(&self.problem(&masks, batch));
            solved.output.extend(one.output);
            solved.statistics.extend(one.statistics);
        }

        solved
    }

    pub(in super::super) fn attributes(&self) -> Attention {
        Attention {
            options: AttentionOptions::new()
                .with_causal(self.causal)
                .with_scale(self.scale)
                .with_enable_gqa(self.grouped)
                .packed(),
            mask: self.mask.as_ref().map_or(MaskKind::None, |mask| mask.0),
        }
    }

    /// The query, key and value views, then the mask's.
    pub(in super::super) fn tensors(&self) -> Vec<Tensor> {
        let mut tensors: Vec<Tensor> = [&self.query, &self.key, &self.value]
            .iter()
            .map(|operand| operand.tensor(false))
            .collect();
        if let Some((kind, mask)) = &self.mask {
            tensors.push(mask.tensor(*kind == MaskKind::Bool));
        }

        tensors
    }
}
