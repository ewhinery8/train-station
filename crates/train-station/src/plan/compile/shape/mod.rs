//! Bounded fixed-rank shape program for elementwise broadcast chains.
//!
//! Output extents are a flat table of right-aligned broadcast expressions over the
//! actual input extents. Evaluation uses only a stack array: no allocation, no
//! solver. Probe inference screens candidate programs; selection also binds ordinary
//! inference and tile admission to actual metadata before authorizing a variant.
use crate::operation::shape::{broadcast_dim, is_valid_shape};
use crate::plan::definition::InputDeclaration;
use crate::plan::region::bind_nodes;
use crate::plan::{Dimension, Fusion};
use crate::{Layout, TensorSpec};

/// Largest expression table a program may use, whatever the configured limit.
pub(in crate::plan) const MAX_EXPRESSIONS: usize = 128;
/// Largest rank a shape program supports.
pub(in crate::plan) const MAX_RANK: usize = 8;
const MAX_LABELS: usize = 16;
const PRIMES: [usize; MAX_LABELS] = [2, 3, 5, 7, 11, 13, 17, 19, 23, 29, 31, 37, 41, 43, 47, 53];

/// One table entry; operands reference earlier entries only.
#[derive(Clone, Copy, Debug, Eq, PartialEq, Hash)]
enum Expression {
    /// Actual extent of an input axis.
    Leaf { input: u8, axis: u8 },
    /// `a == b` gives `a`; `a == 1` gives `b`; `b == 1` gives `a`; otherwise a miss.
    Broadcast(u16, u16),
}

/// Result of evaluating a program on actual extents.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub(in crate::plan) enum Evaluation {
    /// Final output extents, right-aligned to `rank` entries.
    Shape(Extents),
    /// Two extents cannot broadcast.
    Incompatible,
    /// A node output differs from the final shape, so a fused chain would change
    /// intermediate extents or failure indices.
    Intermediate,
}

/// Inline output extents.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub(in crate::plan) struct Extents {
    values: [usize; MAX_RANK],
    rank: usize,
}

impl Extents {
    #[inline]
    pub(in crate::plan) fn as_slice(&self) -> &[usize] {
        &self.values[..self.rank]
    }
}

/// Immutable program; node output rows follow definition order.
#[derive(Clone, Debug, Eq, PartialEq, Hash)]
pub(in crate::plan) struct ShapeProgram {
    expressions: Box<[Expression]>,
    /// `nodes * rank` expression indices: each node's output axes.
    outputs: Box<[u16]>,
    rank: usize,
}

impl ShapeProgram {
    /// Builds the program from the definition's declared dimensions, or `None` when a
    /// projection, declaration, rank, label count or expression budget is outside the
    /// bounded form.
    pub(in crate::plan) fn build(fusion: &Fusion, limit: usize) -> Option<Self> {
        if fusion.outputs.is_empty() {
            return None;
        }

        let limit = limit.min(MAX_EXPRESSIONS);
        let external = fusion.inputs.len();
        let mut builder = Builder::new(limit);
        let mut labels = Vec::new();
        let mut axes: Vec<Option<Vec<u16>>> = Vec::new();

        for (input, declared) in fusion.inputs.iter().enumerate() {
            let dimensions = declared.dimensions.as_ref()?;

            if dimensions.len() > MAX_RANK {
                return None;
            }

            for dimension in dimensions.iter() {
                if let Dimension::Runtime(label) = dimension
                    && !labels.contains(label)
                {
                    labels.push(*label);
                }
            }

            let row: Option<Vec<u16>> = (0..dimensions.len())
                .map(|axis| builder.leaf(u8::try_from(input).ok()?, axis as u8))
                .collect();
            axes.push(Some(row?));
        }

        if labels.len() > MAX_LABELS || external > usize::from(u8::MAX) {
            return None;
        }

        let mut rows: Vec<Vec<u16>> = Vec::with_capacity(fusion.nodes.len());
        for node in fusion.nodes.iter() {
            let operands: Vec<&Vec<u16>> = node
                .inputs
                .iter()
                .map(|slot| axes.get(slot.index)?.as_ref())
                .collect::<Option<_>>()?;

            let row = match operands.as_slice() {
                [only] => (*only).clone(),
                [left, right] => builder.broadcast(left, right)?,
                _ => return None,
            };

            if node.outputs.len() != 1 {
                return None;
            }

            let slot = node.outputs[0].index;
            axes.resize(slot + 1, None);
            axes[slot] = Some(row.clone());
            rows.push(row);
        }

        let rank = rows.last()?.len();

        if rank == 0 || rows.iter().any(|row| row.len() != rank) {
            return None;
        }

        Some(Self {
            expressions: builder.table.into_boxed_slice(),
            outputs: rows.into_iter().flatten().collect(),
            rank,
        })
    }

    #[inline]
    pub(in crate::plan) fn bytes(&self) -> usize {
        size_of_val(self.expressions.as_ref()) + size_of_val(self.outputs.as_ref())
    }

    #[inline]
    pub(in crate::plan) const fn rank(&self) -> usize {
        self.rank
    }

    /// Evaluates every table entry once on the stack.
    pub(in crate::plan) fn evaluate<'a>(
        &self,
        shapes: impl Fn(usize) -> &'a [usize],
    ) -> Evaluation {
        if self.expressions.len() <= 16 {
            self.evaluate_in::<16>(shapes)
        } else {
            self.evaluate_in::<MAX_EXPRESSIONS>(shapes)
        }
    }

    fn evaluate_in<'a, const TABLE: usize>(
        &self,
        shapes: impl Fn(usize) -> &'a [usize],
    ) -> Evaluation {
        let mut values = [0usize; TABLE];

        for (slot, expression) in self.expressions.iter().enumerate() {
            values[slot] = match *expression {
                Expression::Leaf { input, axis } => shapes(usize::from(input))[usize::from(axis)],
                Expression::Broadcast(left, right) => {
                    let (left, right) = (values[usize::from(left)], values[usize::from(right)]);
                    match broadcast_dim(left, right) {
                        Ok(extent) => extent,
                        Err(_) => return Evaluation::Incompatible,
                    }
                }
            };
        }

        let last = self.outputs.len() - self.rank;
        let mut extents = Extents {
            values: [0; MAX_RANK],
            rank: self.rank,
        };

        for (axis, &index) in self.outputs[last..].iter().enumerate() {
            extents.values[axis] = values[usize::from(index)];
        }

        for row in self.outputs[..last].chunks_exact(self.rank) {
            if row
                .iter()
                .zip(&self.outputs[last..])
                .any(|(&node, &output)| values[usize::from(node)] != values[usize::from(output)])
            {
                return Evaluation::Intermediate;
            }
        }

        if !is_valid_shape(extents.as_slice(), crate::F32_DTYPE.element_stride()) {
            return Evaluation::Incompatible;
        }

        Evaluation::Shape(extents)
    }

    /// Representative extents with every runtime label equal to `extent`.
    pub(in crate::plan) fn uniform_specs(
        fusion: &Fusion,
        extent: usize,
    ) -> Option<Vec<TensorSpec>> {
        fusion
            .inputs
            .iter()
            .map(|declared| declared.with_extents(|_| extent))
            .collect()
    }

    /// Requires program and ordinary inference to agree on every probe binding:
    /// incompatibility, final extents, the exact contiguous output layout and the
    /// equality of every node output with the final shape.
    pub(in crate::plan) fn agrees_with_inference(&self, fusion: &Fusion) -> bool {
        let mut labels: Vec<u32> = Vec::new();

        for declared in fusion.inputs.iter() {
            for dimension in declared.dimensions.iter().flat_map(|axes| axes.iter()) {
                if let Dimension::Runtime(label) = dimension
                    && !labels.contains(label)
                {
                    labels.push(*label);
                }
            }
        }

        let value = |probe: usize, label: u32| {
            let dense = labels.iter().position(|&known| known == label).unwrap_or(0);
            match probe {
                0 => PRIMES[dense],
                1 => 1,
                2 if dense % 2 == 0 => 1,
                3 if dense % 2 == 1 => 1,
                4 => 3,
                _ => PRIMES[dense],
            }
        };

        (0..5).all(|probe| {
            let Some(specs) = fusion
                .inputs
                .iter()
                .map(|declared| declared.with_extents(|label| value(probe, label)))
                .collect::<Option<Vec<_>>>()
            else {
                return false;
            };

            let evaluation = self.evaluate(|input| specs[input].shape());
            match (bind_nodes(fusion, specs), evaluation) {
                (Err(_), Evaluation::Incompatible) => true,
                (Ok(binding), Evaluation::Shape(extents)) => {
                    let region = binding.region(fusion);
                    let output = &region.specs()[fusion.outputs[0].index];
                    output.dtype == crate::F32_DTYPE.identity()
                        && Layout::from_shape(extents.as_slice(), 4)
                            .is_ok_and(|expected| output.layout == expected)
                        && fusion.nodes.iter().all(|node| {
                            region.specs()[node.outputs[0].index].shape() == extents.as_slice()
                        })
                }
                (Ok(binding), Evaluation::Intermediate) => {
                    let region = binding.region(fusion);
                    let last = region.specs()[fusion.outputs[0].index].shape();
                    fusion
                        .nodes
                        .iter()
                        .any(|node| region.specs()[node.outputs[0].index].shape() != last)
                }
                _ => false,
            }
        })
    }
}

impl InputDeclaration {
    /// Representative specification with `assign(label)` for every runtime axis.
    fn with_extents(&self, assign: impl Fn(u32) -> usize) -> Option<TensorSpec> {
        let shape: Vec<usize> = self
            .dimensions
            .as_ref()?
            .iter()
            .map(|dimension| match *dimension {
                Dimension::Fixed(extent) => extent,
                Dimension::Runtime(label) => assign(label),
            })
            .collect();
        let layout = Layout::from_shape(&shape, self.spec.layout.element_stride()).ok()?;

        Some(TensorSpec::new(self.spec.dtype, layout, self.spec.device))
    }
}

struct Builder {
    table: Vec<Expression>,
    limit: usize,
}

impl Builder {
    fn new(limit: usize) -> Self {
        Self {
            table: Vec::new(),
            limit,
        }
    }

    fn entry(&mut self, expression: Expression) -> Option<u16> {
        if let Some(found) = self.table.iter().position(|known| *known == expression) {
            return Some(found as u16);
        }

        (self.table.len() < self.limit).then(|| {
            self.table.push(expression);
            (self.table.len() - 1) as u16
        })
    }

    fn leaf(&mut self, input: u8, axis: u8) -> Option<u16> {
        self.entry(Expression::Leaf { input, axis })
    }

    /// Right-aligned broadcast of two axis rows.
    fn broadcast(&mut self, left: &[u16], right: &[u16]) -> Option<Vec<u16>> {
        let rank = left.len().max(right.len());
        let mut row = Vec::with_capacity(rank);

        for axis in 0..rank {
            let pick = |side: &[u16]| {
                (axis + side.len())
                    .checked_sub(rank)
                    .map(|index| side[index])
            };

            row.push(match (pick(left), pick(right)) {
                (Some(left), Some(right)) if left == right => left,
                (Some(left), Some(right)) => self.entry(Expression::Broadcast(left, right))?,
                (Some(only), None) | (None, Some(only)) => only,
                (None, None) => unreachable!("every axis lies in one operand"),
            });
        }

        Some(row)
    }
}

#[cfg(test)]
mod tests;
