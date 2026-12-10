//! The AVX2 across kernel against the ascending-K chain and one bias add, bit for bit.

use crate::kernel::ACROSS_ROWS;
use crate::ops::matmul::kernels::across_avx2::{AcrossProduct, product};
use crate::ops::matmul::kernels::lanes_avx2::Avx2Lanes;
use crate::ops::matmul::kernels::tile_avx2::BiasRow;
use crate::ops::matmul::tests::host_runs_avx2;

/// Output slots the kernel must leave alone.
const GUARD: f64 = 777.0;

trait Float: Avx2Lanes + core::fmt::Debug + core::ops::Add<Output = Self> {
    fn of(value: f64) -> Self;
    fn chained(self, right: Self, sum: Self) -> Self;
    fn published(self) -> Self;
    fn bits(self) -> u64;
    /// Bit equality, except that two NaNs agree: a propagated payload is not specified.
    fn same(self, other: Self) -> bool;
}

impl Float for f32 {
    fn of(value: f64) -> f32 {
        value as f32
    }

    fn chained(self, right: f32, sum: f32) -> f32 {
        self.mul_add(right, sum)
    }

    fn published(self) -> f32 {
        super::super::finish::scalar(self)
    }

    fn bits(self) -> u64 {
        u64::from(self.to_bits())
    }

    fn same(self, other: f32) -> bool {
        self.to_bits() == other.to_bits() || (self.is_nan() && other.is_nan())
    }
}

impl Float for f64 {
    fn of(value: f64) -> f64 {
        value
    }

    fn chained(self, right: f64, sum: f64) -> f64 {
        self.mul_add(right, sum)
    }

    fn published(self) -> f64 {
        self
    }

    fn bits(self) -> u64 {
        self.to_bits()
    }

    fn same(self, other: f64) -> bool {
        self.to_bits() == other.to_bits() || (self.is_nan() && other.is_nan())
    }
}

/// Values that cancel exactly, with signed zeros and infinities among them, so chains
/// reach NaN through `0 × ∞` and `∞ − ∞`.
fn values<T: Float>(count: usize, seed: u64) -> Vec<T> {
    let mut state = seed.wrapping_mul(0x9e37_79b9_7f4a_7c15) | 1;
    (0..count)
        .map(|index| {
            state ^= state << 13;
            state ^= state >> 7;
            state ^= state << 17;
            match index % 211 {
                17 => T::of(f64::INFINITY),
                113 => T::of(-0.0),
                _ => T::of(((state >> 40) % 33) as f64 * 0.25 - 4.0),
            }
        })
        .collect()
}

/// The bias a product takes: none, one element for every column, or one for each.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
enum Bias {
    Absent,
    Shared,
    Row,
}

/// One product of `shape = (rows, terms, columns)` by the kernel, checked against the
/// definition: operands a stride apart when `wide`, and the chain published when `publish`.
fn check<T: Float>(shape: (usize, usize, usize), bias_form: Bias, (wide, publish): (bool, bool)) {
    let (rows, terms, columns) = shape;
    let seed = (rows * 131 + terms * 17 + columns) as u64;
    let bytes = |elements: usize| (elements * size_of::<T>()) as isize;
    let (left_row, left_term) = if wide { (2 * terms + 3, 2) } else { (terms, 1) };
    let right_column = if wide { terms + 5 } else { terms };
    let out_row = columns + 3;

    let left = values::<T>(rows * left_row + 8, seed);
    let right = values::<T>(columns * right_column + 8, seed + 1);
    let bias = values::<T>(columns, seed + 2);
    let mut out = vec![T::of(GUARD); rows * out_row];

    // SAFETY: the host runs AVX2 and FMA3; the buffers span the product at its strides.
    unsafe {
        product(&AcrossProduct {
            rows,
            columns,
            terms,
            left: left.as_ptr(),
            left_row: bytes(left_row),
            left_term: bytes(left_term),
            right: right.as_ptr(),
            right_column: bytes(right_column),
            out: out.as_mut_ptr(),
            out_row: bytes(out_row),
            publish,
            bias: match bias_form {
                Bias::Absent => BiasRow::NONE,
                Bias::Shared => BiasRow::new(bias.as_ptr(), 0),
                Bias::Row => BiasRow::new(bias.as_ptr(), 1),
            },
        });
    }

    for row in 0..rows {
        for column in 0..out_row {
            let got = out[row * out_row + column];
            let case = format!("{shape:?} {bias_form:?} wide {wide} at ({row},{column})");
            if column >= columns {
                assert_eq!(
                    got.bits(),
                    T::of(GUARD).bits(),
                    "{case}: wrote past the row"
                );
                continue;
            }

            let sum = (0..terms).fold(T::of(0.0), |sum, term| {
                left[row * left_row + term * left_term]
                    .chained(right[column * right_column + term], sum)
            });
            let sum = if publish { sum.published() } else { sum };
            let want = match bias_form {
                Bias::Absent => sum,
                Bias::Shared => sum + bias[0],
                Bias::Row => sum + bias[column],
            };
            assert!(got.same(want), "{case}: got {got:?}, expected {want:?}");
        }
    }
}

fn cases<T: Float>() {
    for rows in 1..=ACROSS_ROWS {
        for columns in [1usize, 2, 7, 8, 9, 16, 17, 23, 24, 25, 31, 49] {
            for terms in [1usize, 3, 4, 5, 8, 9, 16, 17, 33] {
                let wide = (rows + columns + terms) % 2 == 1;
                for bias in [Bias::Absent, Bias::Shared, Bias::Row] {
                    check::<T>((rows, terms, columns), bias, (wide, bias == Bias::Absent));
                }
            }
        }
    }
}

/// Every row count the kernel takes, bands of one to three vectors with every tail,
/// squares that end early in K, operands a stride apart and each bias form.
#[test]
fn across_products_are_the_chain_and_one_bias_add_for_every_band_and_tail() {
    if !host_runs_avx2() {
        return;
    }

    cases::<f32>();
    cases::<f64>();
}
