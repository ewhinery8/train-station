//! Operands of the bit tests: the value mixes the contract names, and the views a logical
//! operand is stored behind.

use crate::{Bool, Tensor};

/// A stored element no logical element maps to: a NaN, so a stray read shows.
const FOREIGN: u32 = 0x7fa5_5a5a;

/// Deterministic xorshift stream.
pub(in super::super) struct Stream(u64);

impl Stream {
    pub(in super::super) fn new(seed: u64) -> Self {
        Self(seed.wrapping_mul(0x9e37_79b9_7f4a_7c15) | 1)
    }

    pub(in super::super) fn next(&mut self) -> u64 {
        self.0 ^= self.0 << 13;
        self.0 ^= self.0 >> 7;
        self.0 ^= self.0 << 17;
        self.0
    }

    /// Uniform in `[-0.5, 0.5)`.
    pub(in super::super) fn unit(&mut self) -> f32 {
        ((self.next() >> 11) as f64 / (1u64 << 53) as f64 - 0.5) as f32
    }
}

/// What an operand's elements are drawn from.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub(in super::super) enum Mix {
    /// Uniform finite values.
    Plain,
    /// Mostly tiny values of both signs and both zeros: products underflow to signed zeros.
    Zeros,
    /// Plain with a sprinkle of both zeros, both infinities and NaNs in every operand.
    Special,
    /// Plain with two special elements planted in each operand, so a call with a thousand
    /// keys still has rows and columns that are numbers.
    Sparse,
}

const PLANTED: [f32; 7] = [
    -0.0,
    f32::NEG_INFINITY,
    1e30,
    f32::INFINITY,
    0.0,
    f32::NAN,
    -1e30,
];

impl Mix {
    fn draw(self, stream: &mut Stream) -> f32 {
        let unit = stream.unit();
        let pick = stream.next() % 211;
        match self {
            Self::Plain | Self::Sparse => unit * 4.0,
            Self::Zeros => match pick % 7 {
                0 => -0.0,
                1 => 0.0,
                2 => -1e-30,
                3 => 1e-30,
                _ => unit * 1e-22,
            },
            Self::Special => match pick {
                0 => -0.0,
                1 => 0.0,
                2 => f32::INFINITY,
                3 => f32::NEG_INFINITY,
                4 => f32::NAN,
                5 => -f32::NAN,
                6 => 1e30,
                _ => unit * 4.0,
            },
        }
    }

    /// `count` elements of the mix.
    pub(in super::super) fn fill(self, count: usize, stream: &mut Stream) -> Vec<f32> {
        let mut values: Vec<f32> = (0..count).map(|_| self.draw(stream)).collect();
        if self == Self::Sparse && count != 0 {
            for _ in 0..2 {
                let at = stream.next() as usize % count;
                values[at] = PLANTED[stream.next() as usize % PLANTED.len()];
            }
        }

        values
    }
}

/// How a logical `[.., rows, columns]` operand is stored.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub(in super::super) enum Storage {
    Dense,
    /// The last two axes transposed: a row's elements are `rows` apart.
    DepthMajor,
    /// Three foreign elements beside each row, two of them before it.
    Padded,
    /// Every other stored element along the columns.
    Spaced,
    /// `[.., L, H, E]` read as `[.., H, L, E]`: rows are `H · E` apart.
    HeadSplit,
}

/// Where a logical `(row, column)` is inside one stored matrix.
type Place = Box<dyn Fn(usize, usize) -> usize>;

/// One operand: its logical shape and row-major elements, and how it is stored.
#[derive(Clone, Debug)]
pub(in super::super) struct Operand {
    pub(in super::super) shape: Vec<usize>,
    pub(in super::super) values: Vec<f32>,
    pub(in super::super) storage: Storage,
}

impl Operand {
    pub(in super::super) fn matrix_shape(&self) -> (usize, usize) {
        let rank = self.shape.len();
        (self.shape[rank - 2], self.shape[rank - 1])
    }

    /// One matrix of the operand, row-major.
    pub(in super::super) fn matrix(&self, index: usize) -> &[f32] {
        let (rows, columns) = self.matrix_shape();
        &self.values[index * rows * columns..(index + 1) * rows * columns]
    }

    /// The stored shape and elements.
    fn stored(&self) -> (Vec<usize>, Vec<f32>) {
        if self.values.is_empty() || self.storage == Storage::Dense {
            return (self.shape.clone(), self.values.clone());
        }
        if self.storage == Storage::HeadSplit {
            return self.split();
        }

        let rank = self.shape.len();
        let (rows, columns) = self.matrix_shape();
        // The stored matrix's shape, and where a logical `(row, column)` is inside it.
        let (matrix, place): (Vec<usize>, Place) = match self.storage {
            Storage::DepthMajor => (
                vec![columns, rows],
                Box::new(move |row, column| column * rows + row),
            ),
            Storage::Padded => (
                vec![rows, columns + 3],
                Box::new(move |row, column| row * (columns + 3) + 2 + column),
            ),
            _ => (
                vec![rows, columns, 2],
                Box::new(move |row, column| (row * columns + column) * 2),
            ),
        };

        let width: usize = matrix.iter().product();
        let matrices = self.values.len() / (rows * columns);
        let mut stored = vec![f32::from_bits(FOREIGN); matrices * width];
        for (index, &value) in self.values.iter().enumerate() {
            let (batch, inner) = (index / (rows * columns), index % (rows * columns));
            stored[batch * width + place(inner / columns, inner % columns)] = value;
        }

        ([&self.shape[..rank - 2], &matrix[..]].concat(), stored)
    }

    /// The head-split storage: the head and row axes exchanged.
    fn split(&self) -> (Vec<usize>, Vec<f32>) {
        let rank = self.shape.len();
        let (heads, rows, columns) = (
            self.shape[rank - 3],
            self.shape[rank - 2],
            self.shape[rank - 1],
        );
        let shape = [&self.shape[..rank - 3], &[rows, heads, columns]].concat();

        let mut stored = vec![0.0f32; self.values.len()];
        for (index, &value) in self.values.iter().enumerate() {
            let (column, rest) = (index % columns, index / columns);
            let (row, rest) = (rest % rows, rest / rows);
            let (head, group) = (rest % heads, rest / heads);
            stored[((group * rows + row) * heads + head) * columns + column] = value;
        }

        (shape, stored)
    }

    /// The view the kernel reads. A Boolean operand stores `value == 0`.
    pub(in super::super) fn tensor(&self, boolean: bool) -> Tensor {
        let (shape, stored) = self.stored();
        let dense = if boolean {
            let bytes: Vec<Bool> = stored
                .iter()
                .map(|&value| Bool(u8::from(value == 0.0)))
                .collect();
            Tensor::from_slice(&bytes)
        } else {
            Tensor::from_slice(&stored)
        }
        .unwrap()
        .reshape(&shape)
        .unwrap();
        if self.values.is_empty() {
            return dense;
        }

        match self.storage {
            Storage::Dense => dense,
            Storage::DepthMajor => dense.transpose(-2, -1).unwrap(),
            Storage::Padded => dense.narrow(-1, 2, *self.shape.last().unwrap()).unwrap(),
            Storage::Spaced => dense.select(-1, 0).unwrap(),
            Storage::HeadSplit => dense.transpose(-3, -2).unwrap(),
        }
    }
}

/// Elements of `got` whose bits differ from `want`.
pub(in super::super) fn differing(got: &[f32], want: &[f32]) -> usize {
    assert_eq!(got.len(), want.len(), "element counts differ");
    got.iter()
        .zip(want)
        .filter(|(got, want)| got.to_bits() != want.to_bits())
        .count()
}
