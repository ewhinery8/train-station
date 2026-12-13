//! The AVX2 whole-product kernels against the ascending-K chain, bit for bit.

use crate::kernel::DispatchMode;
use crate::ops::matmul::kernels::lanes_avx2::Avx2Lanes;
use crate::ops::matmul::kernels::live_avx2::{LiveBlocking, LiveProduct, product};
use crate::ops::matmul::kernels::packed_avx2::{
    BlockLeft, PANEL_ROWS, PackSource, PackedBlock, block, pack_left, pack_right, panel_columns,
};
use crate::ops::matmul::kernels::tile_avx2::BiasRow;
use crate::ops::matmul::tests::host_runs_avx2;
use crate::runtime::{BuiltinCpuProvider, CpuExecutionOptions, Runtime};
use crate::tensor::Tensor;

/// Output slots a kernel must leave alone.
const GUARD: f64 = 777.0;

trait Float: Avx2Lanes + core::fmt::Debug {
    fn of(value: f64) -> Self;
    fn chained(self, right: Self, sum: Self) -> Self;
    fn published(self) -> Self;
    fn bits(self) -> u64;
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
}

/// A matrix inside a larger buffer. Strides are in elements.
struct Matrix<T> {
    data: Vec<T>,
    shape: (usize, usize),
    strides: (usize, usize),
}

impl<T: Float> Matrix<T> {
    /// Values that cancel exactly, with signed zeros, infinities and NaNs among them.
    fn filled(shape: (usize, usize), strides: (usize, usize), seed: u64) -> Self {
        let mut state = seed.wrapping_mul(0x9e37_79b9_7f4a_7c15) | 1;
        let count = shape.0 * strides.0 + shape.1 * strides.1 + 8;
        let data = (0..count)
            .map(|index| {
                state ^= state << 13;
                state ^= state >> 7;
                state ^= state << 17;
                match index % 211 {
                    17 => T::of(f64::INFINITY),
                    29 => T::of(f64::NEG_INFINITY),
                    71 => T::of(f64::NAN),
                    113 => T::of(-0.0),
                    _ => T::of(((state >> 40) % 33) as f64 * 0.25 - 4.0),
                }
            })
            .collect();

        Self {
            data,
            shape,
            strides,
        }
    }

    fn at(&self, row: usize, column: usize) -> T {
        self.data[row * self.strides.0 + column * self.strides.1]
    }

    fn byte_strides(&self) -> (isize, isize) {
        let size = size_of::<T>();
        (
            (self.strides.0 * size) as isize,
            (self.strides.1 * size) as isize,
        )
    }
}

/// One ascending-K fused chain per output from `+0`, published as the element publishes.
fn chain<T: Float>(left: &Matrix<T>, right: &Matrix<T>) -> Vec<u64> {
    let (rows, terms) = left.shape;
    let columns = right.shape.1;
    let mut out = Vec::with_capacity(rows * columns);

    for row in 0..rows {
        for column in 0..columns {
            let mut sum = T::of(0.0);
            for term in 0..terms {
                sum = left.at(row, term).chained(right.at(term, column), sum);
            }
            out.push(sum.published().bits());
        }
    }

    out
}

/// Operands for `shape = (rows, terms, columns)`: adjacent, or strided where the kernels
/// allow it. Returns them with the output's row stride.
fn operands<T: Float>(
    shape: (usize, usize, usize),
    strided: bool,
) -> (Matrix<T>, Matrix<T>, usize) {
    let (rows, terms, columns) = shape;
    let seed = (rows * 131 + terms * 17 + columns) as u64;
    if strided {
        (
            Matrix::filled((rows, terms), (2 * terms + 3, 2), seed),
            Matrix::filled((terms, columns), (columns + 5, 1), seed + 1),
            columns + 3,
        )
    } else {
        (
            Matrix::filled((rows, terms), (terms, 1), seed),
            Matrix::filled((terms, columns), (columns, 1), seed + 1),
            columns,
        )
    }
}

fn assert_output<T: Float>(got: &[T], want: &[u64], case: ((usize, usize, usize), &str)) {
    let ((rows, columns, stride), case) = case;
    for row in 0..rows {
        for column in 0..stride {
            let value = got[row * stride + column].bits();
            if column < columns {
                assert_eq!(
                    value,
                    want[row * columns + column],
                    "{case} at ({row},{column})"
                );
            } else {
                assert_eq!(value, T::of(GUARD).bits(), "{case} wrote past row {row}");
            }
        }
    }
}

fn live_cases<T: Float>() {
    let blockings = [(4usize, 5usize, 16usize), (32, 12, 40), (64, 252, 1488)];
    for rows in [1usize, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 17, 25] {
        for columns in [1usize, 3, 8, 9, 16, 17, 24, 33, 49, 97] {
            for terms in [1usize, 5, 33] {
                let strided = (rows + columns + terms) % 2 == 1;
                let (left, right, out_stride) = operands::<T>((rows, terms, columns), strided);
                let want = chain(&left, &right);

                for (sweep, block_rows, block_columns) in blockings {
                    let mut out = vec![T::of(GUARD); rows * out_stride + 8];
                    let live = LiveProduct {
                        rows,
                        columns,
                        terms,
                        left: left.data.as_ptr(),
                        left_row: left.byte_strides().0,
                        left_term: left.byte_strides().1,
                        right: right.data.as_ptr(),
                        right_term: right.byte_strides().0,
                        out: out.as_mut_ptr(),
                        out_row: (out_stride * size_of::<T>()) as isize,
                        resume: false,
                        publish: true,
                        bias: BiasRow::NONE,
                        blocking: LiveBlocking {
                            terms: sweep,
                            rows: block_rows,
                            columns: block_columns,
                        },
                    };
                    // SAFETY: the host runs AVX2 and FMA3; the buffers span the product.
                    unsafe { product(&live) };
                    let case = format!("live {rows}x{terms}x{columns} sweep {sweep}");
                    assert_output(&out, &want, ((rows, columns, out_stride), &case));
                }
            }
        }
    }
}

/// The packed loops as the driver runs them, with `tiles = (kc, mc, nc)`.
fn packed_product<T: Float>(
    operands: (&Matrix<T>, &Matrix<T>),
    out: (&mut [T], usize),
    tiles: (usize, usize, usize),
) {
    let (left, right) = operands;
    let (out, out_stride) = out;
    let ((rows, terms), columns) = (left.shape, right.shape.1);
    let (kc, mc, nc) = tiles;
    let size = size_of::<T>() as isize;
    let mut left_pack = vec![T::of(GUARD); mc.next_multiple_of(PANEL_ROWS) * kc];
    let mut right_pack = vec![T::of(GUARD); kc * nc.next_multiple_of(panel_columns::<T>())];

    for n0 in (0..columns).step_by(nc) {
        for k0 in (0..terms).step_by(kc) {
            let (width, depth) = ((columns - n0).min(nc), (terms - k0).min(kc));
            // SAFETY: the host runs AVX2 and FMA3; windows are inside the operands and the
            // packs hold whole panels of them.
            unsafe {
                pack_right(
                    PackSource {
                        first: right.data.as_ptr().add(k0 * right.strides.0 + n0),
                        across: size,
                        term: right.byte_strides().0,
                        extent: width,
                        terms: depth,
                    },
                    right_pack.as_mut_ptr(),
                );

                for m0 in (0..rows).step_by(mc) {
                    let height = (rows - m0).min(mc);
                    let first = left
                        .data
                        .as_ptr()
                        .add(m0 * left.strides.0 + k0 * left.strides.1);
                    let (left_row, left_term) = left.byte_strides();
                    let feed = if left.strides.1 == 1 {
                        BlockLeft::live(first, left_row, left_term)
                    } else {
                        let source = PackSource {
                            first,
                            across: left_row,
                            term: left_term,
                            extent: height,
                            terms: depth,
                        };
                        pack_left(source, left_pack.as_mut_ptr());
                        BlockLeft::packed(left_pack.as_ptr(), depth)
                    };
                    block(&PackedBlock {
                        rows: height,
                        columns: width,
                        terms: depth,
                        left: feed,
                        right: right_pack.as_ptr(),
                        out: out.as_mut_ptr().add(m0 * out_stride + n0),
                        out_row: out_stride as isize * size,
                        resume: k0 != 0,
                        publish: k0 + depth == terms,
                        bias: BiasRow::NONE,
                    });
                }
            }
        }
    }
}

fn packed_cases<T: Float>() {
    let shapes = [
        (1usize, 1usize, 1usize),
        (7, 5, 3),
        (6, 16, 16),
        (13, 9, 17),
        (25, 33, 40),
        (12, 8, 8),
        (37, 50, 65),
        (50, 1, 70),
        (5, 70, 33),
        (31, 65, 48),
    ];
    let tiles = [
        (1usize << 20, 6usize << 16, 16usize << 16),
        (16, 12, 32),
        (7, 6, 16),
        (33, 18, 48),
    ];

    for shape in shapes {
        for strided in [false, true] {
            let (rows, terms, columns) = shape;
            let (left, right, out_stride) = operands::<T>(shape, strided);
            let want = chain(&left, &right);

            for (kc, mc, nc) in tiles {
                let fitted = (
                    kc.min(terms),
                    mc.min(rows.next_multiple_of(PANEL_ROWS)),
                    nc.min(columns.next_multiple_of(16)),
                );
                let mut out = vec![T::of(GUARD); rows * out_stride + 8];
                packed_product((&left, &right), (&mut out, out_stride), fitted);
                let case = format!("packed {rows}x{terms}x{columns} tiles {fitted:?}");
                assert_output(&out, &want, ((rows, columns, out_stride), &case));
            }
        }
    }
}

#[test]
fn live_kernels_are_the_chain_for_every_tile_and_layout() {
    if !host_runs_avx2() {
        return;
    }
    live_cases::<f32>();
    live_cases::<f64>();
}

#[test]
fn packed_kernels_are_the_chain_for_every_tile_and_layout() {
    if !host_runs_avx2() {
        return;
    }
    packed_cases::<f32>();
    packed_cases::<f64>();
}

/// `left @ right` under a forced kernel schedule, as bits.
fn forced(
    kernel: (&'static str, &'static str),
    schedule: (&'static str, u32),
    operands: [(&[f32], &[usize]); 2],
) -> Option<Vec<u32>> {
    let runtime = Runtime::builder()
        .cpu_execution(CpuExecutionOptions::new().with_max_workers(schedule.1))
        .install(BuiltinCpuProvider)
        .expect("builtin")
        .dispatch_mode(DispatchMode::force_schedule(kernel, schedule))
        .build()
        .expect("runtime");
    let limit = runtime
        .cpu_executor()
        .client_worker_limit(runtime.cpu_client());
    if limit < schedule.1 as usize {
        return None;
    }

    let [(left, left_shape), (right, right_shape)] = operands;
    Some(runtime.enter(|| {
        let left = Tensor::from_iter(left.to_vec(), left_shape).expect("left");
        let right = Tensor::from_iter(right.to_vec(), right_shape).expect("right");
        let product = left.matmul(&right).expect("matmul");
        let values = product.to_vec::<f32>().expect("values");
        values.iter().map(|value| value.to_bits()).collect()
    }))
}

#[test]
fn every_whole_product_schedule_matches_the_scalar_kernel() {
    if !host_runs_avx2() {
        return;
    }

    // Live and colliding right rows, a matrix-vector product and a batch of matrices.
    let shapes: [(&[usize], &[usize]); 5] = [
        (&[100, 129], &[129, 70]),
        (&[64, 40], &[40, 512]),
        (&[97, 400], &[400, 128]),
        (&[300, 257], &[257]),
        (&[5, 30, 70], &[5, 70, 130]),
    ];
    let schedules = [
        ("serial-mnk-avx2-6x16-packed", 1u32),
        ("serial-mnk-avx2-6x16-direct", 1),
        ("serial-mnk-avx2-gemv", 1),
        ("team2-mnk-edge-tile", 2),
        ("team4-mnk-edge-tile", 4),
        ("team2-mnk-packed-dynamic", 2),
        ("team4-mnk-packed-dynamic", 4),
    ];

    for (left_shape, right_shape) in shapes {
        let count = |shape: &[usize]| shape.iter().product::<usize>();
        let left: Vec<f32> = (0..count(left_shape))
            .map(|index| (index % 17) as f32 * 0.125 - 1.0)
            .collect();
        let right: Vec<f32> = (0..count(right_shape))
            .map(|index| (index % 13) as f32 * 0.25 - 0.75)
            .collect();
        let operands = [(&left[..], left_shape), (&right[..], right_shape)];
        let want = forced(
            ("matmul_cpu_scalar", "1.0.0"),
            ("serial-mnk-scalar-cleanup", 1),
            operands,
        )
        .expect("scalar");

        for schedule in schedules {
            // One output column is never packed and has its own serial schedule.
            let vector = right_shape.len() == 1;
            let matrix = schedule.0.ends_with("6x16-direct") || schedule.0.contains("packed");
            if (vector && matrix) || (!vector && schedule.0.ends_with("gemv")) {
                continue;
            }
            if let Some(got) = forced(("matmul_cpu_avx2", "1.0.0"), schedule, operands) {
                assert_eq!(
                    got, want,
                    "{} on {left_shape:?} @ {right_shape:?}",
                    schedule.0
                );
            }
        }
    }
}
