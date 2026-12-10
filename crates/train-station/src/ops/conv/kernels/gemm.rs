//! Bounded patch panels and register-tile stores into contiguous logical outputs.
use std::sync::atomic::{AtomicUsize, Ordering};

use crate::kernel::{PackingChoice, PartitionMode};
use crate::memory::AllocationRequest;
use crate::ops::{
    matmul::{PackedPanel, PackedPath},
    shared::simd::Isa,
};
use crate::{KernelCall, TensorError};

use {
    super::pack::Cursor, super::pack::Kind, super::pack::LeftPanel, super::pack::Task,
    super::pack::output_coordinates, crate::ops::conv::configuration,
};
/// Provenance-preserving scoped address; access remains unsafe and partitioned by rank.
#[derive(Clone, Copy)]
pub(in crate::ops::conv) struct Pointer(pub(in crate::ops::conv) *mut u8);
// SAFETY: sharing the address does not dereference it; every access below proves
// disjoint output/rank-scratch ownership or a read-only completed B panel.
unsafe impl Sync for Pointer {}
#[derive(Clone, Copy)]
struct Tile {
    group: usize,
    n0: usize,
    nlen: usize,
    k0: usize,
    klen: usize,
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

    if k == 0 || config.packing() != PackingChoice::SharedPanel {
        let workers = config.workers() as usize;
        return call.run_ranked(workers, |rank| direct(task, out, (rank, workers)));
    }

    let (mc, nc, kc) = (
        usize::from(config.tile_m()),
        usize::from(config.tile_n()),
        usize::from(config.tile_k()),
    );
    let workers = config.workers() as usize;
    let a_elements = mc * kc * workers;
    let b_elements = kc * nc;

    let pool = call
        .pool()
        .expect("builtin CPU execution supplies its pool");
    let device = call
        .device()
        .expect("builtin CPU execution supplies its device");
    let left = pool.checkout(&AllocationRequest {
        kind: crate::runtime::MemoryKind::Host,
        bytes: (a_elements * 4 + 63) & !63,
        alignment: 64,
        device,
    })?;
    let right = pool.checkout(&AllocationRequest {
        kind: crate::runtime::MemoryKind::Host,
        bytes: (b_elements * 4 + 63) & !63,
        alignment: 64,
        device,
    })?;
    let store = pool.checkout(&AllocationRequest {
        kind: crate::runtime::MemoryKind::Host,
        bytes: (usize::from(config.mr()) * usize::from(config.nr()) * workers * 4 + 63) & !63,
        alignment: 64,
        device,
    })?;

    let run = Run {
        #[cfg(feature = "validation")]
        native_packing: crate::ops::shared::native_pack::selected(call.cpu_features()),
        #[cfg(feature = "validation")]
        nchw_runs: crate::ops::conv::nchw_run_packing(),
        store: Pointer(store.as_ptr().cast_mut()),
        task,
        out,
        packed_left: Pointer(left.as_ptr().cast_mut()),
        packed_right: Pointer(right.as_ptr().cast_mut()),
        mc,
        kc,
        mr: usize::from(config.mr()),
        nr: usize::from(config.nr()),
        micro: PackedPath::select(
            isa,
            call.cpu_features(),
            (usize::from(config.mr()), usize::from(config.nr())),
        ),
    };

    for group in 0..task.geometry.groups {
        for n0 in (0..columns).step_by(nc) {
            let nlen = (columns - n0).min(nc);
            for k0 in (0..k).step_by(kc) {
                let klen = (k - k0).min(kc);
                let tile = Tile {
                    group,
                    n0,
                    nlen,
                    k0,
                    klen,
                };
                if run.pack_b(tile) {
                    // No ranks are live here. A nonfinite input-adjoint weight
                    // requires the sparse edge definition: absent gy positions
                    // have no product, rather than an artificial 0 * Inf/NaN.
                    // Recompute private output, including any earlier K panels.
                    return call.run_ranked(workers, |rank| {
                        crate::ops::conv::sparse::execute(isa, task, (out, rank, workers))
                    });
                }

                let jobs = rows.div_ceil(mc);
                let next = AtomicUsize::new(0);
                call.run_ranked(workers, |rank| {
                    if config.partition() == PartitionMode::Dynamic {
                        loop {
                            let tile = next.fetch_add(1, Ordering::Relaxed);
                            if tile >= jobs {
                                break;
                            }
                            run.tile(
                                Tile {
                                    group,
                                    n0,
                                    nlen,
                                    k0,
                                    klen,
                                },
                                (rank, tile * mc, (rows - tile * mc).min(mc)),
                            );
                        }
                    } else {
                        for tile in (rank..jobs).step_by(workers) {
                            run.tile(
                                Tile {
                                    group,
                                    n0,
                                    nlen,
                                    k0,
                                    klen,
                                },
                                (rank, tile * mc, (rows - tile * mc).min(mc)),
                            );
                        }
                    }
                })?;
            }
        }
    }

    Ok(())
}

struct Run<'a> {
    #[cfg(feature = "validation")]
    native_packing: bool,
    #[cfg(feature = "validation")]
    nchw_runs: bool,
    store: Pointer,
    task: Task<'a>,
    out: Pointer,
    packed_left: Pointer,
    packed_right: Pointer,
    mc: usize,
    kc: usize,
    mr: usize,
    nr: usize,
    micro: PackedPath,
}

impl Run<'_> {
    fn pack_b(&self, tile: Tile) -> bool {
        let Tile {
            group,
            n0,
            nlen,
            k0,
            klen,
        } = tile;

        let mut cursor = 0;
        let mut exceptional_input = false;

        for column in (0..nlen).step_by(self.nr) {
            let nr = (nlen - column).min(self.nr);
            let mut k = Cursor::new(k0, self.task.k_shape());
            for _ in 0..klen {
                #[cfg(feature = "validation")]
                if self.native_packing {
                    // SAFETY: this B micro-panel owns nr initialized-or-vacant
                    // slots and the logical forward weight window is admitted.
                    let copied = unsafe {
                        self.task.pack_native_right(
                            (group, k.index),
                            (
                                n0 + column,
                                nr,
                                self.packed_right.0.cast::<f32>().add(cursor),
                            ),
                        )
                    };
                    if copied {
                        cursor += nr;
                        k.advance();
                        continue;
                    }
                }
                for lane in 0..nr {
                    let value = self.task.right_value(group, (k.index, n0 + column + lane));
                    exceptional_input |= self.task.kind == Kind::Input && !value.is_finite();
                    // SAFETY: each micro-panel writes its initialized kc*nr prefix.
                    unsafe {
                        self.packed_right.0.cast::<f32>().add(cursor).write(value);
                    }
                    cursor += 1;
                }
                k.advance();
            }
        }

        exceptional_input
    }

    #[inline]
    fn pack_a(&self, tile: Tile, (rank, m0, mlen): (usize, usize, usize)) -> *mut f32 {
        let Tile {
            group, k0, klen, ..
        } = tile;
        let packed_left = self
            .packed_left
            .0
            .cast::<f32>()
            .wrapping_add(rank * self.mc * self.kc);

        for row in (0..mlen).step_by(self.mr) {
            let mr = (mlen - row).min(self.mr);
            let mut position = Cursor::new(m0 + row, self.task.row_shape());
            for lane in 0..mr {
                // SAFETY: this rank owns the micro-panel; the lane's K slots
                // are distinct and cover exactly klen logical terms.
                let packed = unsafe {
                    let panel = LeftPanel {
                        dest: packed_left.wrapping_add(row * klen + lane),
                        k0,
                        klen,
                        rows: mr,
                    };
                    #[cfg(feature = "validation")]
                    let packed =
                        self.nchw_runs && self.task.pack_nchw_runs((group, position.index), panel);
                    #[cfg(not(feature = "validation"))]
                    let packed = false;
                    packed || self.task.pack_channels_last((group, position.index), panel)
                };
                if !packed {
                    let mut k = Cursor::new(k0, self.task.k_shape());
                    for term in 0..klen {
                        let value = self.task.left_value(group, (position.index, k.index));
                        // SAFETY: rank owns mc*kc elements; panels contain logical K only.
                        unsafe {
                            packed_left.add(row * klen + term * mr + lane).write(value);
                        }
                        k.advance();
                    }
                }
                position.advance();
            }
        }

        packed_left
    }

    fn tile(&self, tile: Tile, (rank, m0, mlen): (usize, usize, usize)) {
        let Tile {
            group,
            n0,
            nlen,
            k0,
            klen,
        } = tile;

        let packed_left = self.pack_a(tile, (rank, m0, mlen));
        let bias = self
            .task
            .bias
            .filter(|_| k0 + klen == self.task.dimensions().2);
        let store = self
            .store
            .0
            .cast::<f32>()
            .wrapping_add(rank * self.mr * self.nr);

        for column in (0..nlen).step_by(self.nr) {
            let nr = (nlen - column).min(self.nr);
            for row in (0..mlen).step_by(self.mr) {
                let mr = (mlen - row).min(self.mr);

                if k0 != 0 {
                    for lane in 0..mr {
                        let (base, stride) = output_coordinates(
                            (self.task.geometry, self.task.kind),
                            group,
                            m0 + row + lane,
                        );
                        for col in 0..nr {
                            // SAFETY: a prior K panel initialized exactly these exclusive output lanes.
                            unsafe {
                                store.add(lane * nr + col).write(
                                    self.out
                                        .0
                                        .add(base + (n0 + column + col) * stride)
                                        .cast::<f32>()
                                        .read(),
                                );
                            }
                        }
                    }
                }

                let panel = PackedPanel {
                    epilogue: std::ptr::null(),
                    finish_nan: false,
                    packed_a: packed_left.wrapping_add(row * klen),
                    packed_b: self
                        .packed_right
                        .0
                        .cast::<f32>()
                        .wrapping_add(column * klen),
                    a_stride: mr,
                    b_stride: nr,
                    out: store.cast(),
                    c_row: (nr * 4) as isize,
                    c_col: 4,
                    c_base: 0,
                    row0: 0,
                    col0: 0,
                    mr,
                    nr,
                    kc: klen,
                    load_c: k0 != 0,
                };

                // SAFETY: initialized packed prefixes, guarded features, exclusive scratch tile.
                unsafe {
                    self.micro.packed(panel);
                }

                for lane in 0..mr {
                    let (base, stride) = output_coordinates(
                        (self.task.geometry, self.task.kind),
                        group,
                        m0 + row + lane,
                    );
                    for col in 0..nr {
                        // SAFETY: the microkernel initialized every tile lane and this rank owns its output rows.
                        unsafe {
                            self.out
                                .0
                                .add(base + (n0 + column + col) * stride)
                                .cast::<f32>()
                                .write({
                                    let value = store.add(lane * nr + col).read();
                                    if let Some(bias) = bias {
                                        value
                                            + bias.read(
                                                group
                                                    * (self.task.geometry.weight[0]
                                                        / self.task.geometry.groups)
                                                    + n0
                                                    + column
                                                    + col,
                                            )
                                    } else {
                                        value
                                    }
                                });
                        }
                    }
                }
            }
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
