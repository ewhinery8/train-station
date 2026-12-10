//! The gradient rows one job continues: a product of the group's score adjoints or
//! probabilities with rows that are already near, resumed where an earlier leaf, group or
//! batch matrix left each chain.

use super::{ELEMENT, Group, Leaf, Target};
use crate::ops::matmul::chain::{self, ChainProduct};
use crate::ops::scaled_dot_product_attention::backward::{adjoint_passes, adjoint_passes::Pair};
use crate::ops::scaled_dot_product_attention::forward::GROUP;
use crate::ops::scaled_dot_product_attention::softmax::Tile;

impl Group<'_> {
    /// Continues the group's query gradient rows over one leaf: `dQ[row][d]` takes
    /// `fma(W[row][key], K[key][d], dQ[row][d])` for the leaf's keys in ascending order.
    /// `walked` is the leaf, whether the rows' chains are already started, and the rows of
    /// the query matrix.
    ///
    /// # Safety
    /// As for [`super::group`]; the tile holds the leaf's score adjoints.
    pub(super) unsafe fn query_rows(&self, adjoints: &Tile, walked: (Leaf, bool, *mut f32)) {
        let ((first, count), resume, gradient) = walked;
        let (call, key) = (self.call, self.batch.key);

        // SAFETY: the leaf's keys are initialized (gathered when their elements are not
        // adjacent) and the group's gradient rows belong to this job.
        unsafe {
            let (right, right_term) = if key.column != ELEMENT {
                (
                    self.scratch.gathered.add(first * call.depth).cast_const(),
                    call.depth as isize * ELEMENT,
                )
            } else {
                let rows = key
                    .pointer
                    .add(key.base)
                    .byte_offset(first as isize * key.row);
                (rows.cast::<f32>(), key.row)
            };

            chain::product(
                call.isa,
                &ChainProduct {
                    rows: self.rows,
                    columns: call.depth,
                    terms: count,
                    left: adjoints.scores,
                    left_row: adjoints.row_stride,
                    left_term: adjoints.key_stride,
                    right,
                    right_term,
                    out: gradient.add(self.first_row * call.depth),
                    out_row: call.depth as isize * ELEMENT,
                    resume,
                    publish: false,
                    blocking: call.blocking,
                },
            );
        }
    }

    /// Continues the key and value gradient rows of one leaf over the group's rows:
    /// `dK[key][d]` takes `fma(W[row][key], Qs[row][d], dK[key][d])` and `dV[key][v]` takes
    /// `fma(p[row][key], dO[row][v], dV[key][v])` for the group's rows in ascending order.
    /// The first group of the first batch matrix to reach a key starts its chains from
    /// `+0.0`; the last group of the last one publishes them while the rows are still near.
    /// `walked` is the leaf and this group, then the key and value targets. Returns whether
    /// a row it published holds a NaN.
    ///
    /// # Safety
    /// As for [`super::group`]; the tiles hold the leaf's probabilities and, for a key gradient,
    /// its score adjoints.
    pub(super) unsafe fn key_rows(
        &self,
        pair: &Pair,
        walked: ((Leaf, usize), [Option<Target>; 2]),
    ) -> bool {
        let (((first, count), group), targets) = walked;
        let (call, scratch) = (self.call, self.scratch);
        let sides = [
            (&pair.adjoints, scratch.queries, call.depth, targets[0]),
            (&pair.probabilities, scratch.seeds, call.values, targets[1]),
        ];
        let mut unordered = false;

        for (tile, packed, columns, target) in sides {
            let Some(target) = target else {
                continue;
            };

            // An earlier batch matrix started every key a group reaches. Otherwise the
            // first group starts every key, or under the causal horizon each group starts
            // the keys from its own first row on.
            let fresh = if target.resumed || !(call.causal || group == 0) {
                first + count
            } else if call.causal {
                (group * GROUP).clamp(first, first + count)
            } else {
                first
            };
            let parts = [
                (first, fresh - first, true),
                (fresh, first + count - fresh, false),
            ];

            for (start, keys, resume) in parts {
                // SAFETY: the row packs hold the group's rows, and the part's gradient rows
                // belong to this job and hold their chains so far when it resumes them.
                unsafe {
                    chain::product(
                        call.isa,
                        &ChainProduct {
                            rows: keys,
                            columns,
                            terms: self.rows,
                            left: tile
                                .scores
                                .byte_offset((start - first) as isize * tile.key_stride),
                            left_row: tile.key_stride,
                            left_term: tile.row_stride,
                            right: packed,
                            right_term: columns as isize * ELEMENT,
                            out: target.rows.add(start * columns),
                            out_row: columns as isize * ELEMENT,
                            resume,
                            publish: false,
                            blocking: call.blocking,
                        },
                    );
                }
            }

            if group + 1 == call.groups() && target.last {
                // SAFETY: the leaf's gradient rows are finished chains of this job.
                unsafe {
                    let finished = (target.rows.add(first * columns), count * columns);
                    unordered |= adjoint_passes::published(call.isa, finished, None);
                }
            }
        }

        unordered
    }
}
