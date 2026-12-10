//! One-column products against the contract's tree, bit for bit: every leaf, operand
//! layout, kernel and team size.

use super::{Ahead, ColumnRows, rows_scalar};
use crate::kernel::DispatchMode;
use crate::ops::matmul::kernels::microkernel::GemmElement;
use crate::ops::matmul::tests::host_runs_avx2;
use crate::ops::shared::tests::contraction_tree::{TreeFloat, contraction_tree};
use crate::runtime::{BuiltinCpuProvider, CpuExecutionOptions, Runtime};
use crate::tensor::Tensor;

/// Output slots a leaf must leave alone.
const GUARD: f64 = 777.0;

/// A leaf entry point: tree sums of `count` rows of a run, to adjacent slots.
type Leaf<T> = unsafe fn(&ColumnRows<T>, *mut T, usize);

trait Float: GemmElement + TreeFloat + PartialEq + core::fmt::Debug {
    /// Kernel names of the scalar and the AVX2 matmul for this element.
    const KERNELS: [&'static str; 2];
    fn of(value: f64) -> Self;
    /// A magnitude whose square underflows to zero, with the sign of `sign`.
    fn tiny(sign: f64) -> Self;
    fn bits(self) -> u64;
    /// The quiet-NaN bit of [`Self::bits`].
    const QUIET: u64;
    /// The value in F64, exactly for every non-NaN value.
    fn wide(self) -> f64;
    fn tensor(values: Vec<Self>, shape: &[usize]) -> Tensor;
    fn values(tensor: &Tensor) -> Vec<Self>;
}

impl Float for f32 {
    const KERNELS: [&'static str; 2] = ["matmul_cpu_scalar", "matmul_cpu_avx2"];

    fn of(value: f64) -> f32 {
        value as f32
    }

    fn tiny(sign: f64) -> f32 {
        1e-30f32.copysign(sign as f32)
    }

    fn bits(self) -> u64 {
        u64::from(self.to_bits())
    }

    const QUIET: u64 = 0x0040_0000;

    fn wide(self) -> f64 {
        f64::from(self)
    }

    fn tensor(values: Vec<f32>, shape: &[usize]) -> Tensor {
        Tensor::from_iter(values, shape).expect("tensor")
    }

    fn values(tensor: &Tensor) -> Vec<f32> {
        tensor.to_vec::<f32>().expect("values")
    }
}

impl Float for f64 {
    const KERNELS: [&'static str; 2] = ["matmul_f64_cpu_scalar", "matmul_f64_cpu_avx2"];

    fn of(value: f64) -> f64 {
        value
    }

    fn tiny(sign: f64) -> f64 {
        1e-200f64.copysign(sign)
    }

    fn bits(self) -> u64 {
        self.to_bits()
    }

    const QUIET: u64 = 0x0008_0000_0000_0000;

    fn wide(self) -> f64 {
        self
    }

    fn tensor(values: Vec<f64>, shape: &[usize]) -> Tensor {
        Tensor::from_iter(values, shape).expect("tensor")
    }

    fn values(tensor: &Tensor) -> Vec<f64> {
        tensor.to_vec::<f64>().expect("values")
    }
}

/// A value whose products round, so a different summation order changes the bits.
fn rounded(seed: u64) -> f64 {
    let mut state = seed.wrapping_mul(0x9e37_79b9_7f4a_7c15) | 1;
    state ^= state << 13;
    state ^= state >> 7;
    state ^= state << 17;

    let mantissa = ((state >> 11) % 2001) as f64 - 1000.0;
    let exponent = ((state >> 40) % 25) as i32 - 12;
    mantissa * 1.000_123 * 2f64.powi(exponent)
}

/// Left term `(row, term)`. Every fourth row also holds infinities and NaNs.
fn left_term<T: Float>(row: usize, term: usize) -> T {
    if term % 97 == 5 {
        return T::tiny(1.0);
    }

    match (row % 4 == 3, (row * 7 + term) % 211) {
        (true, 17) => T::of(f64::INFINITY),
        (true, 29) => T::of(f64::NEG_INFINITY),
        (true, 71) => T::of(f64::NAN),
        (_, 113) => T::of(-0.0),
        _ => T::of(rounded((row * 8191 + term) as u64)),
    }
}

/// Right term `term`. With [`left_term`], term `97 j + 5` is a product that underflows to
/// `-0.0`, which a masked tail must not turn into `+0.0`.
fn right_term<T: Float>(term: usize) -> T {
    match term % 97 {
        5 => T::tiny(-1.0),
        41 => T::of(-0.0),
        _ => T::of(rounded(0x5bd1_e995 + term as u64)),
    }
}

/// Whether the tree's NaN bits are open for these terms: two NaN sources can meet in one
/// operation, and IEEE 754 and Rust leave the surviving payload to the compiled operand order,
/// so only the NaN class is fixed (the one-column contraction is the sum tree; see
/// `canonical_sum_row`). A source is an input NaN payload, or the default NaN that `inf * 0`
/// or infinite products of both signs make.
fn open<T: Float>(pairs: &[(T, T)]) -> bool {
    let mut payloads = Vec::new();
    let mut infinities = [false; 2];
    let mut invalid = false;
    for &(left, right) in pairs {
        let (wide_left, wide_right) = (left.wide(), right.wide());
        for (value, wide) in [(left, wide_left), (right, wide_right)] {
            if wide.is_nan() {
                payloads.push(value.bits() | T::QUIET);
            }
        }
        if wide_left.is_nan() || wide_right.is_nan() {
            continue;
        }

        let product = wide_left * wide_right;
        invalid |= product.is_nan();
        if product.is_infinite() {
            infinities[usize::from(product.is_sign_negative())] = true;
        }
    }

    payloads.sort_unstable();
    payloads.dedup();
    payloads.len() + usize::from(invalid || infinities == [true; 2]) > 1
}

/// How a leaf reads its operands.
#[derive(Clone, Copy, Debug)]
enum Reads {
    Adjacent,
    StridedRight,
    StridedLeft,
    Transposed,
    TransposedStridedRight,
}

impl Reads {
    const ALL: [Self; 5] = [
        Self::Adjacent,
        Self::StridedRight,
        Self::StridedLeft,
        Self::Transposed,
        Self::TransposedStridedRight,
    ];

    /// Element strides of the left operand's rows and terms, and of the right vector.
    fn strides(self, rows: usize, terms: usize) -> ((usize, usize), usize) {
        match self {
            Self::Adjacent => ((terms, 1), 1),
            Self::StridedRight => ((terms + 3, 1), 3),
            Self::StridedLeft => ((2 * terms + 5, 2), 1),
            Self::Transposed => ((1, rows + 2), 1),
            Self::TransposedStridedRight => ((1, rows), 2),
        }
    }
}

/// Runs `leaf` on one product and compares every output with the contract's tree.
fn one_product<T: Float>(leaf: (Leaf<T>, &str), reads: Reads, shape: (usize, usize)) {
    let (leaf, name) = leaf;
    let (rows, terms) = shape;
    let ((row_stride, term_stride), right_stride) = reads.strides(rows, terms);
    let mut left = vec![T::of(GUARD); (rows - 1) * row_stride + (terms - 1) * term_stride + 1];
    let mut right = vec![T::of(GUARD); (terms - 1) * right_stride + 1];
    for term in 0..terms {
        right[term * right_stride] = right_term(term);
        for row in 0..rows {
            left[row * row_stride + term * term_stride] = left_term(row, term);
        }
    }

    let size = size_of::<T>() as isize;
    let wants: Vec<(T, bool)> = (0..rows)
        .map(|row| {
            let pairs: Vec<(T, T)> = (0..terms)
                .map(|term| (left_term(row, term), right_term(term)))
                .collect();
            (contraction_tree(&pairs), open(&pairs))
        })
        .collect();

    // Asking the cache ahead of the loads never changes a bit or a written slot.
    for ahead in [Ahead::None, Ahead::Left, Ahead::Both] {
        let run = ColumnRows {
            left: left.as_ptr(),
            left_row: row_stride as isize * size,
            left_term: term_stride as isize * size,
            right: right.as_ptr(),
            right_term: right_stride as isize * size,
            terms,
            ahead,
        };
        let mut out = vec![T::of(GUARD); rows + 2];
        // SAFETY: the buffers span the run, the outputs are `out[1..=rows]`, and the caller
        // checked the host features of `leaf`.
        unsafe { leaf(&run, out.as_mut_ptr().add(1), rows) };

        let case = format!("{name} {reads:?} {rows}x{terms} {ahead:?}");
        assert_eq!(out[0].bits(), T::of(GUARD).bits(), "{case} wrote before");
        assert_eq!(
            out[rows + 1].bits(),
            T::of(GUARD).bits(),
            "{case} wrote past"
        );
        for (row, &(want, open)) in wants.iter().enumerate() {
            let got = out[row + 1];
            if open && got.wide().is_nan() && want.wide().is_nan() {
                continue;
            }
            assert_eq!(got.bits(), want.bits(), "{case} row {row}");
        }
    }
}

/// Every layout over row counts and K extents around the lane row, the leaf block, the
/// vector widths and several blocks.
fn every_product<T: Float>(leaf: Leaf<T>, name: &str) {
    let terms = [
        1usize, 2, 3, 4, 7, 8, 9, 15, 16, 17, 31, 32, 33, 47, 63, 64, 65, 100, 127, 128, 129, 255,
        256, 257, 511, 512, 513, 1000, 1023, 1024, 1025, 2049, 3100, 9300,
    ];
    let rows = [1usize, 2, 3, 5, 16, 17, 33, 70];

    for reads in Reads::ALL {
        for terms in terms {
            for rows in rows {
                if terms > 1100 && rows > 17 {
                    continue;
                }
                one_product::<T>((leaf, name), reads, (rows, terms));
            }
        }
    }
}

#[test]
fn the_scalar_leaf_is_the_tree_for_every_layout() {
    every_product::<f32>(rows_scalar::<f32>, "scalar f32");
    every_product::<f64>(rows_scalar::<f64>, "scalar f64");
}

#[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
#[test]
fn the_fused_scalar_leaf_is_the_tree_for_every_layout() {
    if !crate::runtime::CpuFeatures::detect().fma() {
        return;
    }
    every_product::<f32>(super::rows_scalar_fma::<f32>, "scalar-fma f32");
    every_product::<f64>(super::rows_scalar_fma::<f64>, "scalar-fma f64");
}

#[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
#[test]
fn the_vector_leaves_are_the_tree_for_every_layout() {
    if !host_runs_avx2() {
        return;
    }
    every_product::<f32>(<f32 as GemmElement>::column, "avx2 f32");
    every_product::<f64>(<f64 as GemmElement>::column, "avx2 f64");
}

/// `left @ right` on a runtime with `workers` workers, under a forced kernel schedule or
/// automatic dispatch. `None` when the host cannot seat the team.
fn product_bits<T: Float>(
    forced: Option<(&'static str, &'static str)>,
    workers: u32,
    operands: (&Tensor, &Tensor),
) -> Option<Vec<u64>> {
    let mut builder = Runtime::builder()
        .cpu_execution(CpuExecutionOptions::new().with_max_workers(workers))
        .install(BuiltinCpuProvider)
        .expect("builtin");
    if let Some((kernel, schedule)) = forced {
        builder = builder.dispatch_mode(DispatchMode::force_schedule(
            (kernel, "1.0.0"),
            (schedule, workers),
        ));
    }
    let runtime = builder.build().expect("runtime");
    let limit = runtime
        .cpu_executor()
        .client_worker_limit(runtime.cpu_client());
    if limit < workers as usize {
        return None;
    }

    let (left, right) = operands;
    Some(runtime.enter(|| {
        let product = left.matmul(right).expect("matmul");
        T::values(&product).into_iter().map(T::bits).collect()
    }))
}

/// A one-column product through the public operation: operand values in logical order
/// with their shapes, and whether the left operand is stored transposed.
struct Public {
    left: &'static [usize],
    right: &'static [usize],
    transposed: bool,
}

impl Public {
    /// `(batch, rows, terms)` of the product, with the right operand's batch extent.
    fn extents(&self) -> ((usize, usize, usize), usize) {
        let terms = *self.left.last().expect("left rank");
        let (rows, left_batch) = match self.left.len() {
            1 => (1, 1),
            rank => (
                self.left[rank - 2],
                self.left[..rank - 2].iter().product::<usize>(),
            ),
        };
        let right_matrix = if self.right.len() == 1 { 1 } else { 2 };
        let right_batch = self.right[..self.right.len() - right_matrix]
            .iter()
            .product::<usize>();

        ((left_batch.max(right_batch), rows, terms), right_batch)
    }

    fn check<T: Float>(&self) {
        let ((batch, rows, terms), right_batch) = self.extents();
        let left_batch = self.left.iter().product::<usize>() / (rows * terms);
        let left_at = |matrix: usize, row: usize, term: usize| -> T {
            T::of(rounded(
                ((matrix % left_batch) * 131 + row * 8191 + term) as u64,
            ))
        };
        let right_at = |matrix: usize, term: usize| -> T {
            T::of(rounded(
                0x5bd1_e995 + ((matrix % right_batch) * 977 + term) as u64,
            ))
        };

        let want: Vec<u64> = (0..batch * rows)
            .map(|job| {
                let (matrix, row) = (job / rows, job % rows);
                let pairs: Vec<(T, T)> = (0..terms)
                    .map(|term| (left_at(matrix, row, term), right_at(matrix, term)))
                    .collect();
                contraction_tree(&pairs).finish().bits()
            })
            .collect();

        let left = self.left_tensor::<T>((left_batch, rows, terms), &left_at);
        let right_values = (0..right_batch)
            .flat_map(|matrix| (0..terms).map(move |term| (matrix, term)))
            .map(|(matrix, term)| right_at(matrix, term))
            .collect();
        let right = T::tensor(right_values, self.right);

        let [scalar, vector] = T::KERNELS;
        let mut schedules = vec![
            (None, 1u32),
            (Some((scalar, "serial-mnk-scalar-cleanup")), 1),
            (Some((scalar, "team2-mnk-edge-tile")), 2),
        ];
        if host_runs_avx2() {
            schedules.extend([
                (Some((vector, "serial-mnk-avx2-gemv")), 1),
                (Some((vector, "team2-mnk-edge-tile")), 2),
                (Some((vector, "team4-mnk-edge-tile")), 4),
            ]);
        }

        for (forced, workers) in schedules {
            let Some(got) = product_bits::<T>(forced, workers, (&left, &right)) else {
                continue;
            };
            assert_eq!(
                got, want,
                "{:?} @ {:?} transposed {} under {forced:?} x{workers}",
                self.left, self.right, self.transposed
            );
        }
    }

    /// The left operand, stored as it is shaped or with its last two axes exchanged.
    fn left_tensor<T: Float>(
        &self,
        (batch, rows, terms): (usize, usize, usize),
        at: &dyn Fn(usize, usize, usize) -> T,
    ) -> Tensor {
        if !self.transposed {
            let values = (0..batch * rows * terms)
                .map(|index| at(index / (rows * terms), index / terms % rows, index % terms))
                .collect();
            return T::tensor(values, self.left);
        }

        let values = (0..batch * rows * terms)
            .map(|index| at(index / (rows * terms), index % rows, index / rows % terms))
            .collect();
        let rank = self.left.len();
        let mut stored = self.left.to_vec();
        stored.swap(rank - 2, rank - 1);
        T::tensor(values, &stored)
            .transpose(-2, -1)
            .expect("transposed view")
    }
}

#[test]
fn every_kernel_and_team_publishes_the_tree_for_one_column_products() {
    let products = [
        // Dot products inside one block and across several.
        (&[1usize][..], &[1usize][..], false),
        (&[37], &[37], false),
        (&[1000], &[1000], false),
        (&[5000], &[5000], false),
        // Matrix-vector products, on rows and through a transposed view.
        (&[70, 300], &[300], false),
        (&[9, 2500], &[2500], false),
        (&[300, 70], &[70], true),
        (&[40, 1300], &[1300], true),
        // One explicit column, batches and a broadcast right operand.
        (&[33, 129], &[129, 1], false),
        (&[129], &[129, 1], false),
        (&[3, 40, 130], &[130], false),
        (&[3, 40, 130], &[3, 130, 1], false),
        (&[2, 3, 17, 65], &[65, 1], true),
        (&[300, 16], &[2, 16, 1], false),
        // Fewer outputs than workers: a team shares each output's blocks, with a ragged
        // last subtree, a partial last block, strided terms and a batch.
        (&[100_003], &[100_003], false),
        (&[3, 40_000], &[40_000], false),
        (&[2, 9000], &[9000], true),
        (&[2, 1, 6000], &[6000], false),
        // One term for each output: a vector scaled by one element.
        (&[70_001, 1], &[1], false),
        (&[4, 1037, 1], &[1, 1], false),
    ];

    for (left, right, transposed) in products {
        let product = Public {
            left,
            right,
            transposed,
        };
        product.check::<f32>();
        product.check::<f64>();
    }
}
