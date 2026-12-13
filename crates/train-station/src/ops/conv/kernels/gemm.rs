//! Bounded patch panels and register tiles accumulated in rank-private output tiles.

use std::sync::atomic::{AtomicUsize, Ordering};

use crate::TensorError;
use crate::kernel::{KernelCall, PackingChoice, PartitionMode};
use crate::memory::{Allocation, AllocationRequest};
use crate::ops::{
    matmul::{PackedPanel, PackedPath},
    shared::simd::Isa,
};

use {
    super::pack::Cursor, super::pack::Kind, super::pack::Task, super::pack::output_coordinates,
    crate::ops::conv::configuration,
};

/// F32 elements of one shared weight-adjoint right panel: 2 MiB, read by every rank.
const RIGHT_PANEL: usize = 1 << 19;

/// Weight-adjoint row spans per rank, so uneven cores balance by claiming.
const SPANS: usize = 4;

/// Provenance-preserving scoped address; access remains unsafe and partitioned by rank.
#[derive(Clone, Copy)]
pub(in crate::ops::conv) struct Pointer(pub(in crate::ops::conv) *mut u8);
// SAFETY: sharing the address does not dereference it; every access below proves
// disjoint output/rank-scratch ownership or a read-only completed B panel.
unsafe impl Sync for Pointer {}

/// One group's column block over a run of K terms.
#[derive(Clone, Copy)]
pub(super) struct Tile {
    pub group: usize,
    pub n0: usize,
    pub nlen: usize,
    pub k0: usize,
    pub klen: usize,
}

/// Rows `m0..m0 + mlen` of the left matrix, accumulated by `rank` in output tile `tile`.
#[derive(Clone, Copy)]
pub(super) struct Rows {
    pub rank: usize,
    pub tile: usize,
    pub m0: usize,
    pub mlen: usize,
}

pub(in crate::ops::conv) fn execute(
    isa: Isa,
    task: Task<'_>,
    call: &mut KernelCall<'_>,
) -> Result<(), TensorError> {
    let (rows, columns, k) = task.dimensions();
    if rows == 0 || columns == 0 {
        return Ok(());
    }

    let config = configuration::schedule(call.configuration());
    let out = Pointer(call.outputs()[0].as_mut_ptr());
    let workers = config.workers() as usize;

    if k == 0 || config.packing() != PackingChoice::SharedPanel {
        return call.run_ranked(workers, |rank| direct(task, out, (rank, workers)));
    }

    let (mc, kc) = (usize::from(config.tile_m()), usize::from(config.tile_k()));
    let (mr, nr) = (usize::from(config.mr()), usize::from(config.nr()));
    let nc = usize::from(config.tile_n()).min(columns);
    // A weight adjoint's K runs over every patch: its kernel rows split into a few spans
    // per rank, each with a tile that persists across bounded shared right panels. Position
    // rows finish one rank-private tile per job instead.
    let owned = task.kind == Kind::Weight;
    let span = if owned {
        rows.div_ceil(workers * SPANS).next_multiple_of(mr)
    } else {
        mc
    };
    let tile_count = if owned { rows.div_ceil(span) } else { workers };
    let depth = if owned {
        ((RIGHT_PANEL / nc / kc).max(1) * kc).min(k)
    } else {
        k
    };

    let left = scratch(call, mc * kc * workers)?;
    let right = scratch(call, depth * nc)?;
    let tiles = scratch(call, span * nc * tile_count)?;
    let run = Run {
        #[cfg(feature = "validation")]
        native_packing: crate::ops::shared::native_pack::selected(call.cpu_features()),
        #[cfg(feature = "validation")]
        nchw_runs: crate::ops::conv::nchw_run_packing(),
        tiles: Pointer(tiles.as_ptr().cast_mut()),
        task,
        out,
        packed_left: Pointer(left.as_ptr().cast_mut()),
        packed_right: Pointer(right.as_ptr().cast_mut()),
        mc,
        nc,
        kc,
        mr,
        nr,
        span,
        micro: PackedPath::select(isa, call.cpu_features(), (mr, nr)),
    };
    let schedule = Schedule {
        workers,
        depth,
        dynamic: config.partition() == PartitionMode::Dynamic,
        owned,
    };

    if run.contract(call, schedule)? {
        // No ranks are live here. A nonfinite input-adjoint weight
        // requires the sparse edge definition: absent gy positions
        // have no product, rather than an artificial 0 * Inf/NaN.
        // Recompute private output, including any earlier blocks.
        return call.run_ranked(workers, |rank| {
            crate::ops::conv::sparse::execute(isa, task, (out, rank, workers))
        });
    }

    Ok(())
}

fn scratch(call: &KernelCall<'_>, elements: usize) -> Result<Allocation, TensorError> {
    let pool = call
        .pool()
        .expect("builtin CPU execution supplies its pool");
    let device = call
        .device()
        .expect("builtin CPU execution supplies its device");

    pool.checkout(&AllocationRequest {
        kind: crate::runtime::MemoryKind::Host,
        bytes: (elements * 4 + 63) & !63,
        alignment: 64,
        device,
    })
}

/// Team size, K terms per packed right panel, whether ranks claim jobs dynamically and
/// whether each job owns its output tile.
#[derive(Clone, Copy)]
struct Schedule {
    workers: usize,
    depth: usize,
    dynamic: bool,
    owned: bool,
}

pub(super) struct Run<'a> {
    #[cfg(feature = "validation")]
    pub(super) native_packing: bool,
    #[cfg(feature = "validation")]
    pub(super) nchw_runs: bool,
    /// `span x nc` output tiles, row-major with contiguous columns: one per rank, or one per
    /// job when chains continue across right panels.
    tiles: Pointer,
    pub(super) task: Task<'a>,
    out: Pointer,
    pub(super) packed_left: Pointer,
    pub(super) packed_right: Pointer,
    pub(super) mc: usize,
    nc: usize,
    pub(super) kc: usize,
    pub(super) mr: usize,
    pub(super) nr: usize,
    span: usize,
    micro: PackedPath,
}

impl Run<'_> {
    /// Runs every group and column block; reports a nonfinite input-adjoint weight instead.
    fn contract(&self, call: &KernelCall<'_>, schedule: Schedule) -> Result<bool, TensorError> {
        let Schedule {
            workers,
            depth,
            dynamic,
            owned,
        } = schedule;
        let (rows, columns, k) = self.task.dimensions();
        let jobs = rows.div_ceil(self.span);

        for group in 0..self.task.geometry.groups {
            for n0 in (0..columns).step_by(self.nc) {
                for k0 in (0..k).step_by(depth) {
                    let panel = Tile {
                        group,
                        n0,
                        nlen: (columns - n0).min(self.nc),
                        k0,
                        klen: (k - k0).min(depth),
                    };
                    if self.pack_shared(call, (panel, workers))? {
                        return Ok(true);
                    }

                    let last = k0 + panel.klen == k;
                    let next = AtomicUsize::new(0);
                    let job = |rank: usize, job: usize| {
                        let part = Rows {
                            rank,
                            tile: if owned { job } else { rank },
                            m0: job * self.span,
                            mlen: (rows - job * self.span).min(self.span),
                        };
                        self.accumulate(panel, part);
                        if last {
                            self.store(panel, part);
                        }
                    };
                    call.run_ranked(workers, |rank| {
                        if dynamic {
                            loop {
                                let claimed = next.fetch_add(1, Ordering::Relaxed);
                                if claimed >= jobs {
                                    break;
                                }
                                job(rank, claimed);
                            }
                        } else {
                            (rank..jobs)
                                .step_by(workers)
                                .for_each(|claimed| job(rank, claimed));
                        }
                    })?;
                }
            }
        }

        Ok(false)
    }

    /// Extends the ascending-K chains of `rows` over the packed right `panel`.
    ///
    /// The rank's tile holds each chain between K blocks, so a later block resumes it exactly.
    fn accumulate(&self, panel: Tile, rows: Rows) {
        let Rows {
            rank,
            tile,
            m0,
            mlen,
        } = rows;
        let tile = self.tiles.0.wrapping_add(tile * self.span * self.nc * 4);

        for block in (0..panel.klen).step_by(self.kc) {
            let klen = (panel.klen - block).min(self.kc);
            let k0 = panel.k0 + block;

            for sub in (0..mlen).step_by(self.mc) {
                let sublen = (mlen - sub).min(self.mc);
                let part = Rows {
                    rank,
                    m0: m0 + sub,
                    mlen: sublen,
                    ..rows
                };
                let packed_left = self.pack_a(Tile { k0, klen, ..panel }, part);

                for column in (0..panel.nlen).step_by(self.nr) {
                    let nr = (panel.nlen - column).min(self.nr);
                    for row in (0..sublen).step_by(self.mr) {
                        let mr = (sublen - row).min(self.mr);
                        let micro = PackedPanel {
                            epilogue: std::ptr::null(),
                            finish_nan: false,
                            packed_a: packed_left.wrapping_add(row * klen),
                            packed_b: self
                                .packed_right
                                .0
                                .cast::<f32>()
                                .wrapping_add(column * panel.klen + block * nr),
                            a_stride: mr,
                            b_stride: nr,
                            out: tile,
                            c_row: (panel.nlen * 4) as isize,
                            c_col: 4,
                            c_base: 0,
                            row0: sub + row,
                            col0: column,
                            mr,
                            nr,
                            kc: klen,
                            load_c: k0 != 0,
                        };

                        // SAFETY: initialized packed prefixes, guarded features, and this
                        // rank's exclusive tile rows, written by the prior K block if loaded.
                        unsafe {
                            self.micro.packed(micro);
                        }
                    }
                }
            }
        }
    }

    /// Publishes the finished chains of `rows`, adding the bias, one output line at a time.
    fn store(&self, panel: Tile, rows: Rows) {
        let Rows { tile, m0, mlen, .. } = rows;
        let Tile {
            group, n0, nlen, ..
        } = panel;
        let geo = self.task.geometry;
        let tile = self
            .tiles
            .0
            .cast::<f32>()
            .wrapping_add(tile * self.span * self.nc);
        // Rows are contiguous in the output until the end of their image.
        let line = match self.task.kind {
            Kind::Weight => usize::MAX,
            Kind::Input => geo.input[2] * geo.input[3],
            Kind::Forward => geo.output[2] * geo.output[3],
        };
        let mut row = 0;

        while row < mlen {
            let count = (line - (m0 + row) % line).min(mlen - row);
            let (base, stride) =
                output_coordinates((self.task.geometry, self.task.kind), group, m0 + row);

            for column in 0..nlen {
                let bias = self
                    .task
                    .bias
                    .map(|bias| bias.read(group * (geo.weight[0] / geo.groups) + n0 + column));
                // SAFETY: the microkernels initialized these tile elements; this rank owns
                // the output rows, which are contiguous for `count` elements in this column.
                unsafe {
                    let source = tile.add(row * nlen + column);
                    let dest = self.out.0.add(base + (n0 + column) * stride).cast::<f32>();
                    for index in 0..count {
                        let value = source.add(index * nlen).read();
                        dest.add(index).write(match bias {
                            Some(bias) => value + bias,
                            None => value,
                        });
                    }
                }
            }

            row += count;
        }
    }
}

pub(in crate::ops::conv) fn direct(task: Task<'_>, out: Pointer, (rank, workers): (usize, usize)) {
    let (rows, columns, klen) = task.dimensions();

    let jobs = task.geometry.groups * rows;
    for job in (rank..jobs).step_by(workers) {
        let group = job / rows;
        let row = job % rows;
        let position = Cursor::new(row, task.row_shape()).index;
        let (base, stride) = output_coordinates((task.geometry, task.kind), group, row);
        for column in 0..columns {
            let mut acc = 0.0f32;
            let mut k = Cursor::new(0, task.k_shape());
            for _ in 0..klen {
                let right = task.right_value(group, (k.index, column));
                if right.is_finite()
                    || task.kind != Kind::Input
                    || task.input_point(group, (position, k.index)).is_some()
                {
                    acc = task
                        .left_value(group, (position, k.index))
                        .mul_add(right, acc);
                }
                k.advance();
            }

            if let Some(bias) = task.bias {
                acc += bias.read(group * columns + column);
            }
            // SAFETY: rank owns this row, all logical elements are written exactly once.
            unsafe {
                out.0.add(base + column * stride).cast::<f32>().write(acc);
            }
        }
    }
}
