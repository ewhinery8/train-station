//! BLIS five-loop packed GEMM driver (Nc → Kc → Mc → Nr → Mr), generic over the element.

use crate::error::TensorError;
use crate::kernel::{KernelCall, KernelConfiguration, KernelInput, KernelOutput, PackingChoice};
use crate::ops::shared::INLINE_RANK;
use crate::ops::shared::cpu::{Offsets, StridedAxes, advance_offsets};
use crate::ops::shared::simd::Isa;

pub(in crate::ops::matmul) use self::packs::checkout_packs;
use super::microkernel::{GemmElement, MicroPanel};
use super::pack::{LiveMatrix, PackJob, pack_a, pack_b};
pub(in crate::ops::matmul) mod barrier;
pub(in crate::ops::matmul) mod packs;
pub(in crate::ops::matmul) mod parallel;
pub(in crate::ops::matmul) mod setup;

#[derive(Clone, Copy)]
pub(in crate::ops::matmul) struct Gemm {
    pub(in crate::ops::matmul) epilogue: *const crate::ops::matmul::epilogue::Epilogue,
    pub(in crate::ops::matmul) finish_nan: bool,
    pub(in crate::ops::matmul) left: *const u8,
    pub(in crate::ops::matmul) right: *const u8,
    pub(in crate::ops::matmul) out: *mut u8,
    pub(in crate::ops::matmul) rows: usize,
    pub(in crate::ops::matmul) n: usize,
    pub(in crate::ops::matmul) k: usize,
    pub(in crate::ops::matmul) left_row: isize,
    pub(in crate::ops::matmul) left_k: isize,
    pub(in crate::ops::matmul) right_n: isize,
    pub(in crate::ops::matmul) right_k: isize,
    pub(in crate::ops::matmul) out_row: isize,
    pub(in crate::ops::matmul) out_n: isize,
    pub(in crate::ops::matmul) batch_rank: usize,
    pub(in crate::ops::matmul) left_prefix: usize,
    pub(in crate::ops::matmul) right_prefix: usize,
    pub(in crate::ops::matmul) left_off: usize,
    pub(in crate::ops::matmul) right_off: usize,
    pub(in crate::ops::matmul) out_off: usize,
    /// Null when this call has no bias. Matmul leaves it null so its chain is unchanged.
    pub(in crate::ops::matmul) bias: *const u8,
    /// Byte stride of bias along N. Zero broadcasts one scalar.
    pub(in crate::ops::matmul) bias_stride: isize,
    pub(in crate::ops::matmul) bias_off: usize,
}

// SAFETY: ranked partitions write disjoint C tiles; pointers stay in proven spans.
unsafe impl Send for Gemm {}
// SAFETY: ranked partitions write disjoint C tiles; pointers stay in proven spans.
unsafe impl Sync for Gemm {}

pub(in crate::ops::matmul) struct Schedule<T: GemmElement> {
    #[cfg(feature = "validation")]
    pub(in crate::ops::matmul) native_packing: bool,
    pub(in crate::ops::matmul) micro: T::Path,
    pub(in crate::ops::matmul) mr: usize,
    pub(in crate::ops::matmul) nr: usize,
    pub(in crate::ops::matmul) mc: usize,
    pub(in crate::ops::matmul) nc: usize,
    pub(in crate::ops::matmul) kc: usize,
    pub(in crate::ops::matmul) packing: PackingChoice,
    pub(in crate::ops::matmul) partition: crate::kernel::PartitionMode,
}

impl<T: GemmElement> Clone for Schedule<T> {
    #[inline]
    fn clone(&self) -> Self {
        *self
    }
}

impl<T: GemmElement> Copy for Schedule<T> {}

/// Shared driver state for five-loop / micro-tile walks.
pub(crate) struct GemmRun<T: GemmElement> {
    pub(in crate::ops::matmul) gemm: Gemm,
    pub(in crate::ops::matmul) schedule: Schedule<T>,
    pub(in crate::ops::matmul) packs: PackPtrs,
    pub(in crate::ops::matmul) bases: Offsets,
}

impl<T: GemmElement> Clone for GemmRun<T> {
    #[inline]
    fn clone(&self) -> Self {
        *self
    }
}

impl<T: GemmElement> Copy for GemmRun<T> {}

/// One Mc×Nc×Kc window over live A/B panels.
#[derive(Clone, Copy)]
pub(in crate::ops::matmul) struct TileExtent {
    pub(in crate::ops::matmul) origin: (usize, usize, usize),
    pub(in crate::ops::matmul) size: (usize, usize, usize),
    pub(in crate::ops::matmul) left: LiveMatrix,
    pub(in crate::ops::matmul) right: LiveMatrix,
}

/// Batch operand inputs for prefix stride materialization.
struct BatchInputs<'a> {
    left: &'a KernelInput<'a>,
    right: &'a KernelInput<'a>,
}

pub(in crate::ops::matmul) fn run_matmul<T: GemmElement>(
    isa: Isa,
    call: &mut KernelCall<'_>,
) -> Result<(), TensorError> {
    let inputs = call.bound_inputs();
    let gemm = self::setup::gemm_from(&inputs[0], &inputs[1], &call.outputs()[0]);
    launch::<T>(isa, call, gemm.as_ref())
}

pub(in crate::ops::matmul) fn launch<T: GemmElement>(
    isa: Isa,
    call: &mut KernelCall<'_>,
    gemm: Option<&Gemm>,
) -> Result<(), TensorError> {
    #[cfg(test)]
    let _admit = super::pack::admit_pack_count();

    let Some(gemm) = gemm else {
        return super::cpu::matmul_cpu_configured::<T>(call);
    };
    if gemm.n == 1 {
        return crate::ops::matmul::column::run::<T>(isa, call, gemm);
    }

    let schedule = self::setup::schedule_from::<T>(isa, call);
    let workers = call
        .configuration()
        .unwrap_or(KernelConfiguration::OPAQUE)
        .workers()
        .max(1) as usize;

    if workers > 1 {
        return self::parallel::matmul_team::<T>(
            self::parallel::TeamPlan {
                gemm: *gemm,
                schedule,
                workers,
            },
            call,
        );
    }

    matmul_serial::<T>(gemm, schedule, call)
}

fn matmul_serial<T: GemmElement>(
    gemm: &Gemm,
    schedule: Schedule<T>,
    call: &mut KernelCall<'_>,
) -> Result<(), TensorError> {
    let out = self::setup::output_of(gemm, call);
    let pack = checkout_packs::<T>(call, schedule, 1)?;

    let packs = PackPtrs {
        packed_a: pack
            .as_ref()
            .map(|(left_pack, _)| left_pack.as_ptr() as usize),
        packed_b: pack
            .as_ref()
            .map(|(_, right_pack)| right_pack.as_ptr() as usize),
        a_panel: schedule.mc.saturating_mul(schedule.kc),
    };

    let bases = Offsets {
        left: gemm.left_off,
        right: gemm.right_off,
        out: gemm.out_off,
    };

    // The one copy of the geometry: the run owns it with this call's output pointer.
    let mut run = GemmRun {
        gemm: Gemm { out, ..*gemm },
        schedule,
        packs,
        bases,
    };

    let inputs = call.bound_inputs();
    walk_batches::<T>(
        &mut run,
        BatchInputs {
            left: &inputs[0],
            right: &inputs[1],
        },
        call.outputs(),
    );

    Ok(())
}

#[derive(Clone, Copy)]
pub(in crate::ops::matmul) struct PackPtrs {
    pub(in crate::ops::matmul) packed_a: Option<usize>,
    pub(in crate::ops::matmul) packed_b: Option<usize>,
    /// Elements in one worker's A panel (mc×kc).
    pub(in crate::ops::matmul) a_panel: usize,
}

impl PackPtrs {
    #[inline]
    pub(in crate::ops::matmul) fn a_ptr<T>(self) -> Option<*mut T> {
        self.packed_a.map(|addr| addr as *mut T)
    }

    #[inline]
    pub(in crate::ops::matmul) fn b_ptr<T>(self) -> Option<*mut T> {
        self.packed_b.map(|addr| addr as *mut T)
    }
}

fn walk_batches<T: GemmElement>(
    run: &mut GemmRun<T>,
    inputs: BatchInputs<'_>,
    outputs: &mut [KernelOutput<'_>],
) {
    let rank = run.gemm.batch_rank;
    let out_layout = outputs[0].spec().layout;
    let shape = &out_layout.shape()[..rank];
    let mut inline_left = [0isize; INLINE_RANK];
    let mut inline_right = [0isize; INLINE_RANK];
    let mut inline_coords = [0usize; INLINE_RANK];
    let (mut heap_left, mut heap_right, mut heap_coords);

    let (left_strides, right_strides, coords) = if rank <= INLINE_RANK {
        (
            &mut inline_left[..rank],
            &mut inline_right[..rank],
            &mut inline_coords[..rank],
        )
    } else {
        heap_left = vec![0; rank];
        heap_right = vec![0; rank];
        heap_coords = vec![0; rank];
        (
            &mut heap_left[..],
            &mut heap_right[..],
            &mut heap_coords[..],
        )
    };

    self::setup::fill_prefix(
        self::setup::Prefix {
            layout: inputs.left.spec().layout,
            prefix_len: run.gemm.left_prefix,
        },
        left_strides,
        shape,
    );
    self::setup::fill_prefix(
        self::setup::Prefix {
            layout: inputs.right.spec().layout,
            prefix_len: run.gemm.right_prefix,
        },
        right_strides,
        shape,
    );

    let batch_count = if rank == 0 {
        1
    } else {
        shape.iter().copied().product()
    };

    // The pack holds one kc×nc panel, so packed B survives the batch walk only
    // when that panel is all of a broadcast B.
    let b_broadcast = rank > 0
        && run.gemm.k <= run.schedule.kc
        && run.gemm.n <= run.schedule.nc
        && right_strides.iter().all(|&stride| stride == 0);
    let mut packed_b_ready = false;

    for index in 0..batch_count {
        five_loop::<T>(run, !b_broadcast || !packed_b_ready);
        packed_b_ready = b_broadcast;

        if index + 1 == batch_count {
            break;
        }

        let mut walk = StridedAxes {
            shape,
            left_strides,
            right_strides,
            out_strides: &out_layout.byte_strides()[..rank],
            coords,
        };
        advance_offsets(&mut run.bases, &mut walk);
    }
}

fn five_loop<T: GemmElement>(run: &GemmRun<T>, pack_b_panel: bool) {
    let matrix = crate::ops::matmul::whole::Step::Matrix {
        run,
        pack_right: pack_b_panel,
    };
    // SAFETY: the run's operands, packs and output are the ones the tile walk below uses.
    if unsafe { T::whole(run.schedule.micro, matrix) } {
        return;
    }

    let gemm = run.gemm;
    let schedule = run.schedule;
    let packs = run.packs;
    let bases = run.bases;

    let a_live = LiveMatrix {
        base: gemm.left.wrapping_add(bases.left),
        row_stride: gemm.left_row,
        col_stride: gemm.left_k,
    };
    let b_live = LiveMatrix {
        base: gemm.right.wrapping_add(bases.right),
        row_stride: gemm.right_k,
        col_stride: gemm.right_n,
    };

    let mut n0 = 0usize;
    while n0 < gemm.n {
        let nc = (gemm.n - n0).min(schedule.nc);
        let mut k0 = 0usize;
        while k0 < gemm.k {
            let kc = (gemm.k - k0).min(schedule.kc);

            if let (Some(b_pack), true) = (packs.b_ptr::<T>(), pack_b_panel) {
                // SAFETY: lease covers kc×nc; live B spans the panel.
                unsafe {
                    pack_b(PackJob {
                        #[cfg(feature = "validation")]
                        native: schedule.native_packing,
                        dest: b_pack,
                        live: LiveMatrix {
                            base: b_live.base.wrapping_offset(
                                (k0 as isize).wrapping_mul(b_live.row_stride)
                                    + (n0 as isize).wrapping_mul(b_live.col_stride),
                            ),
                            row_stride: b_live.row_stride,
                            col_stride: b_live.col_stride,
                        },
                        major0: 0,
                        k0: 0,
                        major_len: nc,
                        kc,
                        micro: schedule.nr.max(1),
                    });
                }
            }

            let mut m0 = 0usize;
            while m0 < gemm.rows {
                let mc = (gemm.rows - m0).min(schedule.mc);
                if let Some(a_pack) = packs.a_ptr::<T>() {
                    // SAFETY: lease covers mc×kc; live A spans the panel.
                    unsafe {
                        pack_a(PackJob {
                            #[cfg(feature = "validation")]
                            native: schedule.native_packing,
                            dest: a_pack,
                            live: LiveMatrix {
                                base: a_live.base.wrapping_offset(
                                    (m0 as isize).wrapping_mul(a_live.row_stride)
                                        + (k0 as isize).wrapping_mul(a_live.col_stride),
                                ),
                                row_stride: a_live.row_stride,
                                col_stride: a_live.col_stride,
                            },
                            major0: 0,
                            k0: 0,
                            major_len: mc,
                            kc,
                            micro: schedule.mr.max(1),
                        });
                    }
                }

                micro_tiles::<T>(
                    *run,
                    TileExtent {
                        origin: (m0, n0, k0),
                        size: (mc, nc, kc),
                        left: a_live,
                        right: b_live,
                    },
                );

                m0 += schedule.mc;
            }

            k0 += schedule.kc;
        }

        n0 += schedule.nc;
    }
}

pub(in crate::ops::matmul) fn micro_tiles<T: GemmElement>(run: GemmRun<T>, tile: TileExtent) {
    let gemm = run.gemm;
    let schedule = run.schedule;
    let packs = run.packs;
    let bases = run.bases;
    let (m0, n0, k0) = tile.origin;
    let (mc, nc, kc) = tile.size;
    let packed = packs.a_ptr::<T>().is_some() && packs.b_ptr::<T>().is_some();

    let mut jr = 0usize;
    while jr < nc {
        let nr = (nc - jr).min(schedule.nr);
        let mut ir = 0usize;
        while ir < mc {
            let mr = (mc - ir).min(schedule.mr);

            let panel = MicroPanel::<T> {
                packed_a: if packed {
                    // SAFETY: pack_a wrote contiguous mr×kc panels; ir selects one.
                    unsafe {
                        packs.a_ptr::<T>().unwrap().add(super::pack::micro_offset(
                            ir,
                            schedule.mr.max(1),
                            kc,
                        ))
                    }
                } else {
                    std::ptr::null()
                },
                packed_b: if packed {
                    // SAFETY: pack_b wrote contiguous kc×nr panels; jr selects one.
                    unsafe {
                        packs.b_ptr::<T>().unwrap().add(super::pack::micro_offset(
                            jr,
                            schedule.nr.max(1),
                            kc,
                        ))
                    }
                } else {
                    std::ptr::null()
                },
                a_stride: mr,
                b_stride: nr,
                out: gemm.out,
                c_row: gemm.out_row,
                c_col: gemm.out_n,
                c_base: bases.out,
                row0: m0 + ir,
                col0: n0 + jr,
                mr,
                nr,
                kc,
                load_c: k0 != 0,
                epilogue: if k0 + kc == gemm.k {
                    gemm.epilogue
                } else {
                    std::ptr::null()
                },
                finish_nan: gemm.finish_nan && k0 + kc == gemm.k,
            };

            if packed {
                // SAFETY: packed panels and exclusive C.
                unsafe { T::packed(schedule.micro, panel) };
            } else {
                let left = LiveMatrix {
                    base: tile.left.base.wrapping_offset(
                        ((m0 + ir) as isize).wrapping_mul(tile.left.row_stride)
                            + (k0 as isize).wrapping_mul(tile.left.col_stride),
                    ),
                    row_stride: tile.left.row_stride,
                    col_stride: tile.left.col_stride,
                };
                let right = LiveMatrix {
                    base: tile.right.base.wrapping_offset(
                        (k0 as isize).wrapping_mul(tile.right.row_stride)
                            + ((n0 + jr) as isize).wrapping_mul(tile.right.col_stride),
                    ),
                    row_stride: tile.right.row_stride,
                    col_stride: tile.right.col_stride,
                };
                // SAFETY: live panels and exclusive C.
                unsafe { T::direct(schedule.micro, [left, right], panel) };
            }

            if !gemm.bias.is_null() && k0 + kc == gemm.k {
                crate::ops::matmul::project::add_bias::<T>(
                    gemm,
                    crate::ops::matmul::project::BiasTile {
                        base: bases.out,
                        origin: (m0 + ir, n0 + jr),
                        size: (mr, nr),
                    },
                );
            }

            ir += schedule.mr;
        }

        jr += schedule.nr;
    }
}
