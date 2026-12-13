//! Scalar CPU matmul over a worker team: per-batch stride tables and tile-partitioned row jobs.

use crate::error::TensorError;
use crate::kernel::KernelCall;
use crate::layout::Layout;
use crate::ops::shared::INLINE_RANK;
use crate::ops::shared::cpu::Offsets;

use super::cpu::{Inputs, matmul_plan, partition_tiles, zero_packed};
use super::microkernel::GemmElement;
use super::{gemm, gemm::setup::Prefix};
use crate::ops::matmul::axes::normalized_axes;
use crate::ops::matmul::contract::{MatmulPlan, gemm_rows};

struct ScalarTeam {
    plan: MatmulPlan,
    rank: usize,
    inline_left: [isize; INLINE_RANK],
    inline_right: [isize; INLINE_RANK],
    inline_out: [isize; INLINE_RANK],
    inline_shape: [usize; INLINE_RANK],
    spill_left: Option<Vec<isize>>,
    spill_right: Option<Vec<isize>>,
    spill_out: Option<Vec<isize>>,
    spill_shape: Option<Vec<usize>>,
}

pub(in crate::ops::matmul) fn matmul_cpu_team<T: GemmElement>(
    call: &mut KernelCall<'_>,
    workers: usize,
    tile_m: usize,
) -> Result<(), TensorError> {
    let Some(team) = ScalarTeam::prepare::<T>(call)? else {
        return Ok(());
    };
    team.run::<T>(call, (workers, tile_m))
}

impl ScalarTeam {
    fn prepare<T: GemmElement>(call: &mut KernelCall<'_>) -> Result<Option<Self>, TensorError> {
        let left = call.inputs()[0];
        let right = call.inputs()[1];
        let output = &mut call.outputs()[0];

        if output.spec().layout.numel() == 0 {
            return Ok(None);
        }

        let axes = normalized_axes(left.spec().layout.shape(), right.spec().layout.shape());

        if axes.k == 0 {
            zero_packed::<T>(output);
            return Ok(None);
        }

        let mut team = Self {
            plan: matmul_plan(Inputs { left, right }, output, &axes),
            rank: 0,
            inline_left: [0; INLINE_RANK],
            inline_right: [0; INLINE_RANK],
            inline_out: [0; INLINE_RANK],
            inline_shape: [1; INLINE_RANK],
            spill_left: None,
            spill_right: None,
            spill_out: None,
            spill_shape: None,
        };

        team.rank = team.plan.batch_rank;
        team.plan.out = output.as_mut_ptr();

        team.fill((
            left.spec().layout,
            right.spec().layout,
            output.spec().layout,
        ));

        Ok(Some(team))
    }

    fn fill(&mut self, layouts: (&Layout, &Layout, &Layout)) {
        let (left, right, out) = layouts;
        let rank = self.rank;
        if rank == 0 {
            return;
        }
        let left_prefix = self.plan.left_prefix;
        let right_prefix = self.plan.right_prefix;
        let (left_store, right_store, out_store, shape_store) = self.stores();

        gemm::setup::fill_prefix(
            Prefix {
                layout: left,
                prefix_len: left_prefix,
            },
            left_store,
            &out.shape()[..rank],
        );
        gemm::setup::fill_prefix(
            Prefix {
                layout: right,
                prefix_len: right_prefix,
            },
            right_store,
            &out.shape()[..rank],
        );

        out_store.copy_from_slice(&out.byte_strides()[..rank]);
        shape_store.copy_from_slice(&out.shape()[..rank]);
    }

    fn stores(&mut self) -> (&mut [isize], &mut [isize], &mut [isize], &mut [usize]) {
        let rank = self.rank;
        if rank > INLINE_RANK {
            (
                self.spill_left.get_or_insert_with(|| vec![0; rank]),
                self.spill_right.get_or_insert_with(|| vec![0; rank]),
                self.spill_out.get_or_insert_with(|| vec![0; rank]),
                self.spill_shape.get_or_insert_with(|| vec![1; rank]),
            )
        } else {
            (
                &mut self.inline_left[..rank],
                &mut self.inline_right[..rank],
                &mut self.inline_out[..rank],
                &mut self.inline_shape[..rank],
            )
        }
    }

    fn run<T: GemmElement>(
        &self,
        call: &mut KernelCall<'_>,
        team: (usize, usize),
    ) -> Result<(), TensorError> {
        let (workers, tile_m) = team;
        let rank = self.rank;

        let left = self
            .spill_left
            .as_deref()
            .unwrap_or(&self.inline_left[..rank]);
        let right = self
            .spill_right
            .as_deref()
            .unwrap_or(&self.inline_right[..rank]);
        let out = self
            .spill_out
            .as_deref()
            .unwrap_or(&self.inline_out[..rank]);
        let shape = self
            .spill_shape
            .as_deref()
            .unwrap_or(&self.inline_shape[..rank]);

        dispatch_scalar_rows::<T>(
            call,
            &self.plan,
            ScalarRows {
                left,
                right,
                out,
                shape,
                rank,
                tile_m,
                workers,
            },
        )
    }
}

#[derive(Clone, Copy)]
struct ScalarRows<'a> {
    left: &'a [isize],
    right: &'a [isize],
    out: &'a [isize],
    shape: &'a [usize],
    rank: usize,
    tile_m: usize,
    workers: usize,
}

fn dispatch_scalar_rows<T: GemmElement>(
    call: &mut KernelCall<'_>,
    plan: &MatmulPlan,
    rows: ScalarRows<'_>,
) -> Result<(), TensorError> {
    let batch_count = if rows.rank == 0 {
        1
    } else {
        rows.shape[..rows.rank].iter().copied().product()
    };
    let row_tiles = ((plan.rows + rows.tile_m - 1) / rows.tile_m.max(1)).max(1);
    let jobs = batch_count.saturating_mul(row_tiles);

    let bases = Offsets {
        left: plan.left_off,
        right: plan.right_off,
        out: plan.out_off,
    };
    let plan = *plan;

    call.run_ranked(rows.workers, |rank_id| {
        run_scalar_share::<T>(
            plan,
            ScalarJobs {
                rows,
                bases,
                row_tiles,
                jobs,
            },
            rank_id,
        );
    })
}

#[derive(Clone, Copy)]
struct ScalarJobs<'a> {
    rows: ScalarRows<'a>,
    bases: Offsets,
    row_tiles: usize,
    jobs: usize,
}

fn run_scalar_share<T: GemmElement>(plan: MatmulPlan, jobs: ScalarJobs<'_>, rank_id: usize) {
    let ScalarJobs {
        rows,
        bases,
        row_tiles,
        jobs,
    } = jobs;

    if rank_id >= rows.workers {
        return;
    }

    let (start, end) = partition_tiles(jobs, rank_id, rows.workers);
    for job in start..end {
        let batch = job / row_tiles;
        let tile = job % row_tiles;
        let row0 = tile * rows.tile_m;
        let row1 = (row0 + rows.tile_m).min(plan.rows);
        let rank = rows.rank;

        let batch_bases = Offsets {
            left: gemm::setup::offset_at(
                bases.left,
                batch,
                (&rows.shape[..rank], &rows.left[..rank]),
            ),
            right: gemm::setup::offset_at(
                bases.right,
                batch,
                (&rows.shape[..rank], &rows.right[..rank]),
            ),
            out: gemm::setup::offset_at(bases.out, batch, (&rows.shape[..rank], &rows.out[..rank])),
        };

        // SAFETY: job is a disjoint C tile; K stays sequential.
        unsafe {
            if plan.contiguous_k {
                gemm_rows::<T, true>(plan, batch_bases, (row0, row1));
            } else {
                gemm_rows::<T, false>(plan, batch_bases, (row0, row1));
            }
        }
    }
}
