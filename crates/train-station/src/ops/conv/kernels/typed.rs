//! Bounded private panels reuse GEMM bodies; each accumulator stays wide across K.
use super::gemm::Pointer;
use super::pack::{Bias, Cursor, Kind, Operand, Task, output_indices};
use crate::dtype::{Bf16, F16};
use crate::ops::conv::element::{Accumulator, Element};
use crate::ops::conv::shape::Geometry;
use crate::ops::matmul::{GemmElement, PackedPanel};
use crate::ops::shared::canonical::CanonicalFloat;
use crate::ops::shared::simd::Isa;
use crate::{KernelCall, TensorError};

const ROWS: usize = 6;
const COLUMNS: usize = 16;
const DEPTH: usize = 64;

pub(in crate::ops::conv) fn execute<const D: usize>(
    isa: Isa,
    geometry: (Geometry, Kind, bool),
    call: &mut KernelCall<'_>,
) -> Result<(), TensorError> {
    let dtype = call.inputs()[0].spec().dtype;
    if dtype == crate::F64_DTYPE.identity() {
        run::<f64, D>(isa, geometry, call)
    } else if dtype == crate::F16_DTYPE.identity() {
        run::<F16, D>(isa, geometry, call)
    } else {
        run::<Bf16, D>(isa, geometry, call)
    }
}

struct Work<'a, S: Element>
where
    S::Accumulator: Accumulator,
{
    task: Task<'a, S>,
    output: Pointer,
    path: <S::Accumulator as GemmElement>::Path,
    columns: usize,
    depth: usize,
}

fn run<S: Element, const D: usize>(
    isa: Isa,
    (geometry, kind, bias): (Geometry, Kind, bool),
    call: &mut KernelCall<'_>,
) -> Result<(), TensorError>
where
    S::Accumulator: Accumulator,
{
    let task = Task {
        geometry,
        kind,
        left: Operand::<S>::new::<D>(call.inputs()[0], false),
        right: Operand::<S>::new::<D>(call.inputs()[1], kind != Kind::Weight),
        bias: bias.then(|| Bias::<S>::new(call.inputs()[2])),
    };

    let (rows, columns, _) = task.dimensions();
    if rows == 0 || columns == 0 {
        return Ok(());
    }

    // F64 uses half as many columns at the same register budget.
    let width = if S::Accumulator::BYTES == 8 {
        8
    } else {
        COLUMNS
    };

    let configuration = call.configuration();
    let workers = configuration.map_or(1, |config| config.workers().max(1) as usize);

    let work = Work {
        task,
        output: Pointer(call.outputs()[0].as_mut_ptr()),
        path: S::Accumulator::select(isa, call.cpu_features(), (ROWS, width)),
        columns: width,
        depth: configuration.map_or(DEPTH, |config| (config.tile_k() as usize).clamp(1, DEPTH)),
    };

    let row_tiles = rows.div_ceil(ROWS);
    let column_tiles = columns.div_ceil(width);
    let jobs = geometry.groups * row_tiles * column_tiles;

    call.run_ranked(workers, |rank| {
        for job in (rank..jobs).step_by(workers) {
            let group = job / (row_tiles * column_tiles);
            let tile = job % (row_tiles * column_tiles);
            work.tile((
                group,
                tile / column_tiles * ROWS,
                tile % column_tiles * width,
            ));
        }
    })
}

impl<S: Element> Work<'_, S>
where
    S::Accumulator: Accumulator,
{
    fn tile(&self, (group, row, column): (usize, usize, usize)) {
        let (rows, columns, depth) = self.task.dimensions();
        let rows = (rows - row).min(ROWS);
        let columns = (columns - column).min(self.columns);
        let mut accumulator = [S::Accumulator::ZERO; ROWS * COLUMNS];
        let mut left = [S::Accumulator::ZERO; ROWS * DEPTH];
        let mut right = [S::Accumulator::ZERO; COLUMNS * DEPTH];

        for start in (0..depth).step_by(self.depth) {
            let count = (depth - start).min(self.depth);
            let mut inner = Cursor::new(start, self.task.k_shape());
            let mut exceptional = false;

            for term in 0..count {
                let mut position = Cursor::new(row, self.task.row_shape());
                for lane in 0..rows {
                    left[term * rows + lane] =
                        self.task.left_value(group, (position.index, inner.index));
                    position.advance();
                }
                for lane in 0..columns {
                    let value = self.task.right_value(group, (inner.index, column + lane));
                    exceptional |= self.task.kind == Kind::Input && !value.is_finite();
                    right[term * columns + lane] = value;
                }
                inner.advance();
            }

            if exceptional {
                // Absent input-adjoint edges omit nonfinite products. Recompute
                // this tile from +0 so no earlier panel can change the chain.
                self.sparse((group, row, column), &mut accumulator);
                return;
            }

            let panel = PackedPanel {
                epilogue: std::ptr::null(),
                finish_nan: false,
                packed_a: left.as_ptr(),
                packed_b: right.as_ptr(),
                a_stride: rows,
                b_stride: columns,
                out: accumulator.as_mut_ptr().cast(),
                c_row: (COLUMNS * S::Accumulator::BYTES) as isize,
                c_col: S::Accumulator::BYTES as isize,
                c_base: 0,
                row0: 0,
                col0: 0,
                mr: rows,
                nr: columns,
                kc: count,
                load_c: start != 0,
            };

            // SAFETY: the path was selected under host guards, packs contain only
            // initialized logical K terms, and this invocation owns the full tile.
            unsafe { S::Accumulator::packed(self.path, panel) };
        }

        self.store((group, row, column), &accumulator);
    }

    fn sparse(&self, origin: (usize, usize, usize), accumulator: &mut [S::Accumulator]) {
        let (group, row, column) = origin;
        let (rows, columns, _) = self.task.dimensions();
        let rows = (rows - row).min(ROWS);
        let columns = (columns - column).min(self.columns);
        let mut position = Cursor::new(row, self.task.row_shape());

        for lane in 0..rows {
            for channel in 0..columns {
                let mut inner = Cursor::new(0, self.task.k_shape());
                let mut total = S::Accumulator::ZERO;
                for _ in 0..self.task.dimensions().2 {
                    let right = self
                        .task
                        .right_value(group, (inner.index, column + channel));
                    if right.is_finite()
                        || self
                            .task
                            .input_point(group, (position.index, inner.index))
                            .is_some()
                    {
                        total = self
                            .task
                            .left_value(group, (position.index, inner.index))
                            .mul_add(right, total);
                    }
                    inner.advance();
                }
                accumulator[lane * COLUMNS + channel] = total;
            }
            position.advance();
        }

        self.store(origin, accumulator);
    }

    fn store(&self, (group, row, column): (usize, usize, usize), accumulator: &[S::Accumulator]) {
        let (rows, columns, _) = self.task.dimensions();
        let rows = (rows - row).min(ROWS);
        let columns = (columns - column).min(self.columns);

        for lane in 0..rows {
            let (base, stride) =
                output_indices((self.task.geometry, self.task.kind), group, row + lane);
            for channel in 0..columns {
                let mut value = accumulator[lane * COLUMNS + channel];
                if let Some(bias) = self.task.bias {
                    value = value + bias.read(group * self.task.dimensions().1 + column + channel);
                }
                let index = base + (column + channel) * stride;
                // SAFETY: output_indices maps disjoint tiles into the checked
                // contiguous output; narrowing is the only storage rounding.
                unsafe { self.output.0.cast::<S>().add(index).write(S::narrow(value)) };
            }
        }
    }
}
