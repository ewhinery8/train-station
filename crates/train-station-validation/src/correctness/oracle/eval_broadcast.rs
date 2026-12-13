//! Broadcast indexing and matmul geometry shared by the F64 forward and VJP oracles.

/// Exact F32 → F64 embedding of every operand.
pub(super) fn widen(inputs: &[Vec<f32>]) -> Vec<Vec<f64>> {
    inputs
        .iter()
        .map(|row| row.iter().map(|value| *value as f64).collect())
        .collect()
}

pub(super) fn pair(inputs: &[Vec<f64>]) -> (&[f64], &[f64]) {
    (
        inputs.first().map(Vec::as_slice).unwrap_or(&[]),
        inputs.get(1).map(Vec::as_slice).unwrap_or(&[]),
    )
}

pub(in crate::correctness) fn broadcast_shape(shapes: &[Vec<usize>]) -> Vec<usize> {
    let rank = shapes.iter().map(Vec::len).max().unwrap_or(0);
    let mut out = vec![1usize; rank];

    for shape in shapes {
        let pad = rank - shape.len();
        for (axis, dim) in shape.iter().enumerate() {
            let out_dim = &mut out[pad + axis];
            if *out_dim == 1 {
                *out_dim = *dim;
            } else if *dim != 1 && *dim != *out_dim {
                // Invalid broadcast — caller should have expected_error.
                *out_dim = (*out_dim).max(*dim);
            }
        }
    }

    out
}

/// Visit every broadcast output element with the flat indices of both operands.
pub(in crate::correctness) fn for_each_broadcast(
    shapes: &[Vec<usize>],
    mut visit: impl FnMut(usize, usize, usize),
) {
    let out_shape = broadcast_shape(shapes);
    let left_shape = shapes.first().map(Vec::as_slice).unwrap_or(&[]);
    let right_shape = shapes.get(1).map(Vec::as_slice).unwrap_or(&[]);
    let numel: usize = out_shape.iter().product();

    for index in 0..numel {
        let coords = unravel(index, &out_shape);

        visit(
            index,
            ravel(&coords, left_shape, &out_shape),
            ravel(&coords, right_shape, &out_shape),
        );
    }
}

pub(super) fn map_broadcast<T>(
    inputs: &[Vec<f64>],
    shapes: &[Vec<usize>],
    op: impl Fn(f64, f64) -> T,
) -> Vec<T> {
    let (left, right) = pair(inputs);
    let mut out = Vec::new();

    for_each_broadcast(shapes, |_, li, ri| out.push(op(left[li], right[ri])));

    out
}

pub(super) fn unravel(index: usize, shape: &[usize]) -> Vec<usize> {
    let mut coords = vec![0; shape.len()];
    let mut rem = index;

    for axis in (0..shape.len()).rev() {
        let dim = shape[axis].max(1);
        coords[axis] = rem % dim;
        rem /= dim;
    }

    coords
}

pub(super) fn ravel(coords: &[usize], shape: &[usize], out_shape: &[usize]) -> usize {
    let pad = out_shape.len().saturating_sub(shape.len());
    let mut index = 0usize;
    let mut stride = 1usize;

    for axis in (0..shape.len()).rev() {
        let dim = shape[axis].max(1);
        let coord = if dim == 1 { 0 } else { coords[pad + axis] };
        index += coord * stride;
        stride *= dim;
    }

    index
}

/// Flat offset into an operand of `shape` for element `index` of the broadcast `out` shape.
pub(super) fn broadcast_offset(shape: &[usize], out: &[usize], index: usize) -> usize {
    ravel(&unravel(index, out), shape, out)
}

/// `torch.matmul` operand projection: rank-1 left is `[1, K]`, rank-1 right is `[K, 1]`
/// (projected axes are dropped from the output), and batch axes broadcast.
pub(super) struct MatmulGeometry {
    pub rows: usize,
    pub depth: usize,
    pub columns: usize,
    batch: Vec<usize>,
    left_batch: Vec<usize>,
    right_batch: Vec<usize>,
}

impl MatmulGeometry {
    pub(super) fn new(shapes: &[Vec<usize>]) -> Option<Self> {
        let (left, right) = (shapes.first()?, shapes.get(1)?);
        if left.is_empty() || right.is_empty() {
            return None;
        }

        let left: Vec<usize> = if left.len() == 1 {
            vec![1, left[0]]
        } else {
            left.clone()
        };
        let right: Vec<usize> = if right.len() == 1 {
            vec![right[0], 1]
        } else {
            right.clone()
        };

        let (left_batch, left_matrix) = left.split_at(left.len() - 2);
        let (right_batch, right_matrix) = right.split_at(right.len() - 2);

        if left_matrix[1] != right_matrix[0] {
            return None;
        }

        let rank = left_batch.len().max(right_batch.len());

        for axis in 0..rank {
            let dim = |batch: &[usize]| {
                let pad = rank - batch.len();
                if axis < pad { 1 } else { batch[axis - pad] }
            };
            let (left_extent, right_extent) = (dim(left_batch), dim(right_batch));
            if left_extent != right_extent && left_extent != 1 && right_extent != 1 {
                return None;
            }
        }

        let batch = broadcast_shape(&[left_batch.to_vec(), right_batch.to_vec()]);

        Some(Self {
            rows: left_matrix[0],
            depth: left_matrix[1],
            columns: right_matrix[1],
            batch,
            left_batch: left_batch.to_vec(),
            right_batch: right_batch.to_vec(),
        })
    }

    #[inline]
    pub(super) fn batch_count(&self) -> usize {
        self.batch.iter().product()
    }

    /// Batch count divided by one operand's own batch count (0 = left, 1 = right).
    #[inline]
    pub(super) fn batch_repeats(&self, slot: usize) -> usize {
        let own: usize = if slot == 0 {
            self.left_batch.iter().product()
        } else {
            self.right_batch.iter().product()
        };
        self.batch_count() / own.max(1)
    }

    /// Element offsets of the `[M, K]` and `[K, N]` matrices for one output batch.
    pub(super) fn offsets(&self, batch_index: usize) -> (usize, usize) {
        let coords = unravel(batch_index, &self.batch);
        (
            ravel(&coords, &self.left_batch, &self.batch) * self.rows * self.depth,
            ravel(&coords, &self.right_batch, &self.batch) * self.depth * self.columns,
        )
    }

    #[inline]
    pub(super) fn fits(&self, left: usize, right: usize) -> bool {
        let left_count: usize = self.left_batch.iter().product();
        let right_count: usize = self.right_batch.iter().product();
        left == left_count * self.rows * self.depth
            && right == right_count * self.depth * self.columns
    }
}
