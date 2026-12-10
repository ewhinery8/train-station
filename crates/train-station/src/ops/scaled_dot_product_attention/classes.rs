//! Which batch matrices of a call read the same operand matrix.
//!
//! On every axis of the output's batch prefix an operand either has the output's extent or
//! fewer matrices, each read by a run of consecutive output coordinates: all of them when the
//! axis is broadcast, the heads of one group under grouped-query attention. The output
//! matrices that read one operand matrix form a class. A gradient into that matrix is one
//! chain over its class in ascending output order, so one job walks a whole class.

use crate::ops::shared::small::Small;

/// A partition of the output's batch matrices, axis by axis.
#[derive(Clone)]
pub(super) struct Classes {
    /// The output's batch prefix.
    extents: Small<usize, 8>,
    /// Consecutive coordinates of each axis that fall in one class.
    repeats: Small<usize, 8>,
    count: usize,
    members: usize,
}

impl Classes {
    /// Every batch matrix in a class of its own.
    pub(super) fn single(prefix: &[usize]) -> Self {
        Self::of(prefix, prefix)
    }

    /// The classes that read one matrix of an operand whose batch prefix is `operand`: the
    /// trailing axes of `prefix`, each with an extent that divides the output's.
    pub(super) fn of(prefix: &[usize], operand: &[usize]) -> Self {
        let leading = prefix.len() - operand.len();
        let mut extents = Small::filled(prefix.len(), 1);
        let mut repeats = Small::filled(prefix.len(), 1);
        extents.as_mut_slice().copy_from_slice(prefix);

        for (axis, repeat) in repeats.as_mut_slice().iter_mut().enumerate() {
            let extent = if axis < leading {
                1
            } else {
                operand[axis - leading]
            };
            *repeat = prefix[axis].checked_div(extent).unwrap_or(1).max(1);
        }

        Self {
            extents,
            repeats,
            count: 0,
            members: 0,
        }
        .counted()
    }

    /// The finest partition whose classes hold whole classes of both.
    #[must_use]
    pub(super) fn join(mut self, other: &Self) -> Self {
        for (repeat, &theirs) in self
            .repeats
            .as_mut_slice()
            .iter_mut()
            .zip(other.repeats.as_slice())
        {
            // Both divide the axis, so the common boundaries are the multiples of their
            // least common multiple.
            let (mut left, mut right) = (*repeat, theirs);
            while right != 0 {
                (left, right) = (right, left % right);
            }
            *repeat = *repeat / left * theirs;
        }

        self.counted()
    }

    fn counted(mut self) -> Self {
        let (extents, repeats) = (self.extents.as_slice(), self.repeats.as_slice());
        self.members = repeats.iter().product();
        self.count = if extents.contains(&0) {
            0
        } else {
            extents
                .iter()
                .zip(repeats)
                .map(|(extent, repeat)| extent / repeat)
                .product()
        };
        self
    }

    /// Classes of the partition.
    #[inline]
    pub(super) const fn count(&self) -> usize {
        self.count
    }

    /// Batch matrices in each class.
    #[inline]
    pub(super) const fn members(&self) -> usize {
        self.members
    }

    /// The class of batch matrix `batch`: for an operand's classes, the row-major index of
    /// the operand matrix it reads.
    pub(super) fn class(&self, mut batch: usize) -> usize {
        let (extents, repeats) = (self.extents.as_slice(), self.repeats.as_slice());
        let (mut class, mut stride) = (0, 1);

        for axis in (0..extents.len()).rev() {
            let coordinate = batch % extents[axis];
            batch /= extents[axis];
            class += coordinate / repeats[axis] * stride;
            stride *= extents[axis] / repeats[axis];
        }

        class
    }

    /// The batch matrix that is member `ordinal` of `class`. Members ascend with `ordinal`.
    pub(super) fn member(&self, mut class: usize, mut ordinal: usize) -> usize {
        let (extents, repeats) = (self.extents.as_slice(), self.repeats.as_slice());
        let (mut batch, mut stride) = (0, 1);

        for axis in (0..extents.len()).rev() {
            let classes = extents[axis] / repeats[axis];
            let coordinate = class % classes * repeats[axis] + ordinal % repeats[axis];
            class /= classes;
            ordinal /= repeats[axis];
            batch += coordinate * stride;
            stride *= extents[axis];
        }

        batch
    }

    /// Whether batch matrix `batch` is the first and the last member of its class.
    pub(super) fn ends(&self, mut batch: usize) -> (bool, bool) {
        let (extents, repeats) = (self.extents.as_slice(), self.repeats.as_slice());
        let (mut first, mut last) = (true, true);

        for axis in (0..extents.len()).rev() {
            let within = batch % extents[axis] % repeats[axis];
            batch /= extents[axis];
            first &= within == 0;
            last &= within + 1 == repeats[axis];
        }

        (first, last)
    }
}
