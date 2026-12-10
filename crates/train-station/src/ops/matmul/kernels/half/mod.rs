//! Half storage adapter: bounded F32 packs and a live F32 output microtile across K.
//! Reuses the F32 register microkernel; narrowing happens once after the final panel.

use super::gemm::Gemm;
use super::microkernel::{MicroPanel, MicroPath};
use crate::dtype::{Bf16, F16, F16_DTYPE, F32_DTYPE, Half};
use crate::error::TensorError;
use crate::kernel::KernelCall;
use crate::layout::Layout;
use crate::ops::shared::simd::Isa;

const ROWS: usize = 6;
const COLUMNS: usize = 16;
const K_PANEL: usize = 64;

pub(in crate::ops::matmul) fn run(
    isa: Option<Isa>,
    call: &mut KernelCall<'_>,
) -> Result<(), TensorError> {
    let inputs = call.bound_inputs();
    let Some(gemm) = super::gemm::setup::gemm_from(&inputs[0], &inputs[1], &call.outputs()[0])
    else {
        let output = &mut call.outputs()[0];
        let layout = output.spec().layout;
        // SAFETY: the fresh packed output owns exactly these bytes. Empty K writes +0;
        // empty output writes nothing, and no input is read.
        unsafe {
            output
                .as_mut_ptr()
                .add(layout.byte_offset())
                .write_bytes(0, layout.numel() * layout.element_stride());
        }
        return Ok(());
    };

    run_gemm(isa, call, (gemm, false))
}

pub(in crate::ops::matmul) fn run_linear(
    isa: Option<Isa>,
    call: &mut KernelCall<'_>,
) -> Result<(), TensorError> {
    if call.outputs()[0].spec().layout.numel() == 0 {
        return Ok(());
    }

    let fused_bias = crate::ops::matmul::project::bias_is_fused(call.inputs());
    let gemm = crate::ops::matmul::project::linear_gemm(call);
    run_gemm(isa, call, (gemm, fused_bias))
}

fn run_gemm(
    isa: Option<Isa>,
    call: &mut KernelCall<'_>,
    plan: (Gemm, bool),
) -> Result<(), TensorError> {
    if call.inputs()[0].spec().dtype == F16_DTYPE.identity() {
        if call.outputs()[0].spec().dtype == F32_DTYPE.identity() {
            run_of::<F16, true>(isa, call, plan)
        } else {
            run_of::<F16, false>(isa, call, plan)
        }
    } else if call.outputs()[0].spec().dtype == F32_DTYPE.identity() {
        run_of::<Bf16, true>(isa, call, plan)
    } else {
        run_of::<Bf16, false>(isa, call, plan)
    }
}

struct Work<'a> {
    gemm: Gemm,
    left_layout: &'a Layout,
    right_layout: &'a Layout,
    out_layout: &'a Layout,
    fused_bias: bool,
    path: MicroPath,
    chunk: usize,
}
// SAFETY: immutable input leases outlive the joined call; output microtiles are disjoint.
unsafe impl Send for Work<'_> {}
// SAFETY: each ranked job exclusively owns its output microtile.
unsafe impl Sync for Work<'_> {}

fn run_of<H: Half, const F32_OUTPUT: bool>(
    isa: Option<Isa>,
    call: &mut KernelCall<'_>,
    (mut gemm, fused_bias): (Gemm, bool),
) -> Result<(), TensorError> {
    let left = call.inputs()[0];
    let right = call.inputs()[1];
    let output_layout = call.outputs()[0].spec().layout;

    if output_layout.numel() == 0 {
        return Ok(());
    }

    let configuration = call.configuration();
    let workers = configuration.map_or(1, |config| config.workers().max(1) as usize);
    gemm.out = call.outputs()[0].as_mut_ptr();

    let work = Work {
        gemm,
        left_layout: left.spec().layout,
        right_layout: right.spec().layout,
        out_layout: output_layout,
        fused_bias,
        path: isa.map_or(MicroPath::Scalar, |isa| {
            MicroPath::select(isa, call.cpu_features(), (ROWS, COLUMNS))
        }),
        chunk: configuration.map_or(K_PANEL, |config| {
            (config.tile_k() as usize).clamp(1, K_PANEL)
        }),
    };

    let rank = gemm.batch_rank;
    let batches: usize = work.out_layout.shape()[..rank].iter().product();
    let row_tiles = gemm.rows.div_ceil(ROWS);
    let column_tiles = gemm.n.div_ceil(COLUMNS);
    let jobs = batches * row_tiles * column_tiles;

    call.run_ranked(workers, |worker| {
        for job in worker * jobs / workers..(worker + 1) * jobs / workers {
            let batch = job / (row_tiles * column_tiles);
            let tile = job % (row_tiles * column_tiles);
            work.tile::<H, F32_OUTPUT>((
                batch,
                tile / column_tiles * ROWS,
                tile % column_tiles * COLUMNS,
            ));
        }
    })
}

impl Work<'_> {
    fn tile<H: Half, const F32_OUTPUT: bool>(&self, (batch, row, column): (usize, usize, usize)) {
        let gemm = self.gemm;
        let rows = (gemm.rows - row).min(ROWS);
        let columns = (gemm.n - column).min(COLUMNS);
        let rank = gemm.batch_rank;
        let shape = &self.out_layout.shape()[..rank];
        let left_base = batch_offset((self.left_layout, gemm.left_prefix), shape, batch);
        let right_base = batch_offset((self.right_layout, gemm.right_prefix), shape, batch);

        // Bounded invocation-local panels, independent of the tensor's size.
        let mut accumulator = [0.0f32; ROWS * COLUMNS];
        let mut left_pack = [0.0f32; ROWS * K_PANEL];
        let mut right_pack = [0.0f32; COLUMNS * K_PANEL];

        for k0 in (0..gemm.k).step_by(self.chunk) {
            let kc = (gemm.k - k0).min(self.chunk);
            for k in 0..kc {
                for lane in 0..rows {
                    let offset = left_base.wrapping_add_signed(
                        (row + lane) as isize * gemm.left_row + (k0 + k) as isize * gemm.left_k,
                    );
                    // SAFETY: normalized axes and batch broadcast map into the live source lease.
                    left_pack[k * rows + lane] =
                        unsafe { gemm.left.add(offset).cast::<H>().read_unaligned() }.widen();
                }
                for lane in 0..columns {
                    let offset = right_base.wrapping_add_signed(
                        (column + lane) as isize * gemm.right_n + (k0 + k) as isize * gemm.right_k,
                    );
                    // SAFETY: same layout proof for the right source lease.
                    right_pack[k * columns + lane] =
                        unsafe { gemm.right.add(offset).cast::<H>().read_unaligned() }.widen();
                }
            }

            let panel = MicroPanel {
                epilogue: std::ptr::null(),
                finish_nan: false,
                packed_a: left_pack.as_ptr(),
                packed_b: right_pack.as_ptr(),
                a_stride: rows,
                b_stride: columns,
                out: accumulator.as_mut_ptr().cast(),
                c_row: (COLUMNS * 4) as isize,
                c_col: 4,
                c_base: 0,
                row0: 0,
                col0: 0,
                mr: rows,
                nr: columns,
                kc,
                load_c: k0 != 0,
            };

            // SAFETY: path selected under the host feature guard; initialized logical packs
            // and exclusive F32 tile cover all edge lanes. No padded K enters the chain.
            unsafe {
                self.path.packed(panel);
            }
        }

        self.store::<H, F32_OUTPUT>((batch, row, column), &accumulator);
    }

    fn store<H: Half, const F32_OUTPUT: bool>(
        &self,
        (batch, row, column): (usize, usize, usize),
        accumulator: &[f32],
    ) {
        let gemm = self.gemm;
        let rows = (gemm.rows - row).min(ROWS);
        let columns = (gemm.n - column).min(COLUMNS);
        let out_base = gemm.out_off + batch * gemm.rows * gemm.n * self.out_layout.element_stride();

        for i in 0..rows {
            for j in 0..columns {
                let offset = out_base.wrapping_add_signed(
                    (row + i) as isize * gemm.out_row + (column + j) as isize * gemm.out_n,
                );
                let mut value = accumulator[i * COLUMNS + j];

                if !gemm.bias.is_null() {
                    let bias_offset = gemm
                        .bias_off
                        .wrapping_add_signed((column + j) as isize * gemm.bias_stride);
                    // SAFETY: the checked scalar/vector bias addresses an initialized H.
                    let bias =
                        unsafe { gemm.bias.add(bias_offset).cast::<H>().read_unaligned() }.widen();
                    value = if self.fused_bias {
                        if gemm.k == 0 { bias } else { value + bias }
                    } else {
                        // The unfused LibTorch form publishes the half matmul before add.
                        H::narrow(value).widen() + bias
                    };
                }

                // SAFETY: one job owns this packed output tile, including empty-K +0.
                unsafe {
                    if F32_OUTPUT {
                        gemm.out.add(offset).cast::<f32>().write_unaligned(value);
                    } else {
                        gemm.out
                            .add(offset)
                            .cast::<H>()
                            .write_unaligned(H::narrow(value));
                    }
                }
            }
        }
    }
}

fn batch_offset((input, prefix): (&Layout, usize), shape: &[usize], batch: usize) -> usize {
    let mut offset = input.byte_offset();
    let mut remaining = batch;
    let leading = shape.len() - prefix;

    for axis in (0..shape.len()).rev() {
        let coordinate = remaining % shape[axis];
        remaining /= shape[axis];
        if axis >= leading && input.shape()[axis - leading] != 1 {
            offset = offset
                .wrapping_add_signed(coordinate as isize * input.byte_strides()[axis - leading]);
        }
    }

    offset
}

/// Complete half schedules describe private conversion panels and F32 arithmetic.
pub(in crate::ops::matmul) fn configurations(
    query: crate::kernel::ConfigurationQuery<'_>,
    isa: crate::kernel::IsaLane,
) -> crate::kernel::ConfigurationSet {
    let signature = query.signature();
    let (left, right) = (signature.inputs[0].layout, signature.inputs[1].layout);
    let axes = crate::ops::matmul::axes::normalized_axes(left.shape(), right.shape());
    let rank = axes.left_batch.len().max(axes.right_batch.len());
    let batch = signature.outputs[0].shape()[..rank]
        .iter()
        .fold(1usize, |total, &extent| total.saturating_mul(extent));

    configurations_for(query, isa, (batch, axes.rows, axes.n, axes.k))
}

pub(in crate::ops::matmul) fn configurations_for(
    query: crate::kernel::ConfigurationQuery<'_>,
    isa: crate::kernel::IsaLane,
    (batch, rows, columns, k): (usize, usize, usize, usize),
) -> crate::kernel::ConfigurationSet {
    use crate::kernel::{
        ConfigurationIdentity, ConfigurationParts, ConfigurationSet, KernelConfiguration,
        PackingChoice, PartitionMode, ResourceRequirements, TailStrategy, Traversal, WorkFacts,
    };

    // SSE has no packed F32 microkernel; this entry uses the scalar FMA chain.
    let isa = if isa == crate::kernel::IsaLane::Sse {
        crate::kernel::IsaLane::Scalar
    } else {
        isa
    };

    let signature = query.signature();
    let (flops, mut logical, mut issued, cache) =
        traffic((batch as u64, rows as u64, columns as u64, k as u64), isa);

    if signature.outputs[0].dtype == F32_DTYPE.identity() {
        let extra = (batch as u64)
            .saturating_mul(rows as u64)
            .saturating_mul(columns as u64)
            .saturating_mul(2);
        logical = logical.saturating_add(extra);
        issued = issued.saturating_add(extra);
    }
    let limit = crate::kernel::cap_workers(query);
    let lane = isa.width() as u16;
    let mut result = ConfigurationSet::EMPTY;

    for (workers, name) in [
        (1, "serial-half-f32-tile"),
        (2, "team2-half-f32-tile"),
        (4, "team4-half-f32-tile"),
    ] {
        if workers > limit {
            continue;
        }

        let configuration = KernelConfiguration::try_new(ConfigurationParts {
            identity: ConfigurationIdentity::new(name, "1.0.0"),
            resources: ResourceRequirements::new(workers).with_scratch(
                ((ROWS + COLUMNS) * K_PANEL + ROWS * COLUMNS) as u64 * 4 * workers as u64,
                false,
            ),
            isa,
            tail: TailStrategy::SmallerEdgeTile,
            packing: PackingChoice::PrivatePanel,
            traversal: Traversal::MatmulMnk,
            replay: false,
            tiles: (ROWS as u16, COLUMNS as u16, K_PANEL as u16),
            mr: ROWS as u16,
            nr: COLUMNS as u16,
            partition: PartitionMode::Static,
            work: WorkFacts::analytical((flops, logical, issued, cache), (4, lane, lane), false),
        })
        .expect("fixed half schedule is valid");

        let configuration = if workers > 1 && flops < 16 * 1024 * 1024 {
            configuration.for_force()
        } else {
            configuration
        };

        let _ = result.push(configuration);
    }

    result
}

/// Source-level traffic model; counters saturate for valid virtual broadcast shapes.
fn traffic(
    (batch, rows, columns, k): (u64, u64, u64, u64),
    isa: crate::kernel::IsaLane,
) -> (u64, u64, u64, u64) {
    let output = batch.saturating_mul(rows).saturating_mul(columns);

    if output == 0 {
        return (0, 0, 0, 0);
    }

    let flops = output.saturating_mul(k).saturating_mul(2);
    let logical = batch.saturating_mul(2).saturating_mul(
        rows.saturating_mul(k)
            .saturating_add(k.saturating_mul(columns))
            .saturating_add(rows.saturating_mul(columns)),
    );

    let row_tiles = rows.div_ceil(ROWS as u64);
    let column_tiles = columns.div_ceil(COLUMNS as u64);
    let packed = batch.saturating_mul(k).saturating_mul(
        rows.saturating_mul(column_tiles)
            .saturating_add(columns.saturating_mul(row_tiles)),
    );

    let input_reads = if isa == crate::kernel::IsaLane::Scalar {
        output.saturating_mul(k).saturating_mul(8)
    } else {
        packed.saturating_mul(4)
    };
    let panels = k.div_ceil(K_PANEL as u64);

    // Initialize each fixed tile, then store/load live F32 cells at panel boundaries
    // and read them once for the final half store. These are modeled bytes, not DRAM counters.
    let initialized = batch
        .saturating_mul(row_tiles)
        .saturating_mul(column_tiles)
        .saturating_mul((ROWS * COLUMNS * 4) as u64);
    let accumulator = output.saturating_mul(if panels == 0 {
        4
    } else {
        panels.saturating_mul(8)
    });

    let issued = packed
        .saturating_mul(6)
        .saturating_add(input_reads)
        .saturating_add(initialized)
        .saturating_add(accumulator)
        .saturating_add(output.saturating_mul(2));

    (
        flops,
        logical,
        issued,
        ((ROWS + COLUMNS) * K_PANEL + ROWS * COLUMNS) as u64 * 4,
    )
}

#[cfg(test)]
mod tests;
