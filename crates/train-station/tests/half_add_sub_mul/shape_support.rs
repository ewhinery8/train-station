//! Exact dyadic forward and VJP definitions for the half add/sub/mul shape sweep.

use train_station::{BF16_DTYPE, BackwardOptions, Dtype, F16_DTYPE, F32_DTYPE, SliceRange, Tensor};

#[derive(Clone, Copy, Debug, Eq, Hash, PartialEq)]
pub(super) enum Arithmetic {
    Add,
    Sub,
    Mul,
}

impl Arithmetic {
    pub(super) const ALL: [Self; 3] = [Self::Add, Self::Sub, Self::Mul];

    fn apply(self, left: &Tensor, right: &Tensor) -> Tensor {
        match self {
            Self::Add => left.add(right),
            Self::Sub => left.sub(right),
            Self::Mul => left.mul(right),
        }
        .unwrap()
    }

    fn definition(self, (left, right): (f32, f32), seed: f32) -> (f32, f32, f32) {
        match self {
            Self::Add => (left + right, seed, seed),
            Self::Sub => (left - right, seed, -seed),
            Self::Mul => (left * right, seed * right, seed * left),
        }
    }
}

struct Operand {
    leaf: Tensor,
    view: Tensor,
    indices: Vec<usize>,
    values: Vec<f32>,
}

impl Operand {
    fn new(shape: &[usize], dtype: &Dtype) -> Self {
        let values: Vec<f32> = (0..count(shape))
            .map(|index| [0.5, -2.0, 1.0, 2.0][index % 4])
            .collect();
        let leaf = tensor(&values, shape, dtype).requires_grad(true).unwrap();
        Self {
            view: leaf.clone(),
            indices: (0..values.len()).collect(),
            leaf,
            values,
        }
    }
}

fn count(shape: &[usize]) -> usize {
    if shape.contains(&0) {
        0
    } else {
        shape.iter().product()
    }
}

fn tensor(values: &[f32], shape: &[usize], dtype: &Dtype) -> Tensor {
    Tensor::from_iter(values.iter().copied(), shape)
        .unwrap()
        .cast(dtype)
        .unwrap()
}

fn values(tensor: &Tensor) -> Vec<f32> {
    tensor.cast(&F32_DTYPE).unwrap().to_vec::<f32>().unwrap()
}

fn broadcast(left: &[usize], right: &[usize]) -> Vec<usize> {
    let rank = left.len().max(right.len());
    let mut shape = vec![1; rank];

    for input in [left, right] {
        for (axis, &extent) in input.iter().enumerate() {
            let output = &mut shape[rank - input.len() + axis];
            assert!(*output == extent || *output == 1 || extent == 1);
            if *output == 1 {
                *output = extent;
            }
        }
    }

    shape
}

fn input_index(mut flat: usize, output: &[usize], input: &[usize]) -> usize {
    let mut index = 0;
    let mut stride = 1;

    for axis in (0..output.len()).rev() {
        let coordinate = flat % output[axis];
        flat /= output[axis];
        if axis + input.len() >= output.len() {
            let extent = input[axis + input.len() - output.len()];
            if extent != 1 {
                index += coordinate * stride;
            }
            stride *= extent;
        }
    }

    index
}

fn assert_case(operation: Arithmetic, operands: (&Operand, &Operand), dtype: &Dtype) {
    let (left, right) = operands;
    let shape = broadcast(left.view.shape(), right.view.shape());
    let seeds: Vec<f32> = (0..count(&shape))
        .map(|index| [0.5, -1.0, 1.5, -2.0][index % 4])
        .collect();
    let mut expected = Vec::with_capacity(seeds.len());
    let mut left_gradient = vec![0.0; left.values.len()];
    let mut right_gradient = vec![0.0; right.values.len()];

    for (flat, &seed) in seeds.iter().enumerate() {
        let left_index = left.indices[input_index(flat, &shape, left.view.shape())];
        let right_index = right.indices[input_index(flat, &shape, right.view.shape())];
        let (value, left_part, right_part) =
            operation.definition((left.values[left_index], right.values[right_index]), seed);
        expected.push(value);
        left_gradient[left_index] += left_part;
        right_gradient[right_index] += right_part;
    }

    let output = operation.apply(&left.view, &right.view);
    assert_eq!(output.shape(), shape, "{operation:?}/{}", dtype.name());
    assert_eq!(output.dtype().identity(), dtype.identity());
    assert_eq!(values(&output), expected, "{operation:?}/{}", dtype.name());
    output
        .backward_with(
            BackwardOptions::new()
                .with_seed(tensor(&seeds, &shape, dtype))
                .with_retain(false),
        )
        .unwrap();

    for (operand, expected) in [(left, left_gradient), (right, right_gradient)] {
        let gradient = operand.leaf.grad().unwrap();
        assert_eq!(gradient.shape(), operand.leaf.shape());
        assert_eq!(gradient.dtype().identity(), dtype.identity());
        assert_eq!(
            values(&gradient),
            expected,
            "{operation:?}/{}",
            dtype.name()
        );
    }
}

pub(super) fn sweep_shapes(operations: &[Arithmetic]) {
    let mut forms: Vec<(&[usize], &[usize])> = vec![
        (&[], &[]),
        (&[1], &[]),
        (&[2, 3], &[3]),
        (&[2, 1, 3], &[1, 4, 1]),
        (&[2, 1, 2, 1, 1, 1, 1, 1, 3], &[3]),
        (&[2, 0, 3], &[3]),
        (&[0, 0], &[1, 0]),
    ];

    let huge = [
        1usize.checked_shl(32).unwrap_or(0),
        1usize.checked_shl(32).unwrap_or(0),
        0,
    ];

    if usize::BITS >= 64 {
        forms.push((&huge, &[]));
    }

    for dtype in [&F16_DTYPE, &BF16_DTYPE] {
        for &(left_shape, right_shape) in &forms {
            for &operation in operations {
                assert_case(
                    operation,
                    (
                        &Operand::new(left_shape, dtype),
                        &Operand::new(right_shape, dtype),
                    ),
                    dtype,
                );
            }
        }
    }
}

pub(super) fn sweep_views(operations: &[Arithmetic]) {
    for dtype in [&F16_DTYPE, &BF16_DTYPE] {
        for class in 0..3 {
            for &operation in operations {
                let mut left = Operand::new(
                    match class {
                        0 => &[3, 2],
                        1 => &[4, 3],
                        _ => &[1, 3],
                    },
                    dtype,
                );
                let right = Operand::new(&[3], dtype);

                (left.view, left.indices) = match class {
                    0 => (left.leaf.transpose(0, 1).unwrap(), vec![0, 2, 4, 1, 3, 5]),
                    1 => (
                        left.leaf.slice(0, SliceRange::new(1, 3)).unwrap(),
                        (3..9).collect(),
                    ),
                    _ => (left.leaf.expand(&[2, 3]).unwrap(), vec![0, 1, 2, 0, 1, 2]),
                };

                assert_case(operation, (&left, &right), dtype);
            }
        }
    }
}
