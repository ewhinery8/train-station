//! Direct complex register tiles: independent ascending-K component FMA chains.

use crate::dtype::{C64, C64_DTYPE, C128, Complex};
use crate::error::TensorError;
use crate::kernel::{
    ConfigurationIdentity, ConfigurationParts, ConfigurationQuery, ConfigurationSet, IsaLane,
    Kernel, KernelCall, KernelConfiguration, KernelIdentity, KernelOutcome, KernelSignature,
    KernelSpec, PackingChoice, PartitionMode, ResourceRequirements, TailStrategy, Traversal,
    WorkFacts, cap_workers,
};
use crate::ops::matmul::Matmul;
use crate::runtime::{BuiltinCpuProvider, ProviderIdentity, RuntimeBuilder};
const ROWS: usize = 2;
const COLUMNS: usize = 4;
#[derive(Clone, Copy, Debug, Default, Eq, Hash, PartialEq)]
struct Cpu<const VECTOR: bool = false>;
// SAFETY: supports proves normalized complex operands, vector flags, batch broadcasting and
// fresh packed output. Tile ownership partitions all outputs; workers join before publication.
unsafe impl<const VECTOR: bool> Kernel for Cpu<VECTOR> {
    type Attributes = Matmul;
    const DOMAIN: crate::kernel::KernelDomain = crate::kernel::KernelDomain::Complex;
    fn supports(&self, attributes: &Matmul, signature: KernelSignature<'_>) -> bool {
        (!VECTOR
            || (crate::ops::shared::simd::Isa::Avx2.host_available()
                && crate::ops::shared::simd::CpuFeatures::detect().fma()))
            && (crate::ops::matmul::supports_dtype(&crate::C64_DTYPE, attributes, signature)
                || crate::ops::matmul::supports_dtype(&crate::C128_DTYPE, attributes, signature))
    }

    fn configurations(&self, _: &Matmul, query: ConfigurationQuery<'_>) -> ConfigurationSet {
        configurations(query, VECTOR)
    }

    fn run(
        &self,
        attributes: &Matmul,
        mut call: KernelCall<'_>,
    ) -> Result<KernelOutcome, TensorError> {
        if call.inputs()[0].spec().dtype == C64_DTYPE.identity() {
            run::<C64, VECTOR>(&mut call, attributes)?;
        } else {
            run::<C128, VECTOR>(&mut call, attributes)?;
        }
        Ok(KernelOutcome::Ready)
    }
}

pub(crate) fn execute(call: &mut KernelCall<'_>) -> Result<(), TensorError> {
    let attributes = crate::ops::matmul::Matmul::new(false, false);
    if call.inputs()[0].spec().dtype == C64_DTYPE.identity() {
        run::<C64, false>(call, &attributes)
    } else {
        run::<C128, false>(call, &attributes)
    }
}

pub(in crate::ops::matmul) fn install(builder: &mut RuntimeBuilder) -> Result<(), TensorError> {
    builder.register_kernel(
        KernelSpec {
            operation: crate::ops::matmul::MATMUL,
            identity: KernelIdentity {
                name: "matmul_complex_cpu",
                version: "1.0.0",
            },
            priority: 902,
            provider: ProviderIdentity::of::<BuiltinCpuProvider>("1.0.0"),
        },
        Cpu::<false>,
    )?;
    crate::ops::shared::simd::register_specialist(
        builder,
        crate::ops::shared::simd::SpecialistReg {
            spec: KernelSpec {
                operation: crate::ops::matmul::MATMUL,
                identity: KernelIdentity {
                    name: "matmul_complex_avx2",
                    version: "1.0.0",
                },
                priority: 904,
                provider: ProviderIdentity::of::<BuiltinCpuProvider>("1.0.0"),
            },
            kernel: Cpu::<true>,
            feature: crate::kernel::KernelFeature::new("fma"),
        },
    )?;
    packed_kernel::install(builder)
}

fn configurations(query: ConfigurationQuery<'_>, vector: bool) -> ConfigurationSet {
    let signature = query.signature();
    let output = signature.outputs[0].layout;
    let axes = crate::ops::matmul::axes::normalized_axes(
        signature.inputs[0].shape(),
        signature.inputs[1].shape(),
    );
    let prefix = axes.left_batch.len().max(axes.right_batch.len());
    let batches = output.shape()[..prefix]
        .iter()
        .fold(1u64, |total, &size| total.saturating_mul(size as u64));
    let (rows, columns, k, width) = (
        axes.rows as u64,
        axes.n as u64,
        axes.k as u64,
        output.element_stride() as u64,
    );
    let outputs = batches.saturating_mul(rows).saturating_mul(columns);
    let flops = outputs.saturating_mul(k).saturating_mul(8);
    let logical = if outputs == 0 {
        0
    } else {
        width.saturating_mul(batches).saturating_mul(
            rows.saturating_mul(k)
                .saturating_add(k.saturating_mul(columns))
                .saturating_add(rows.saturating_mul(columns)),
        )
    };
    let issued = width.saturating_mul(batches).saturating_mul(
        rows.saturating_mul(k)
            .saturating_mul(columns.div_ceil(COLUMNS as u64))
            .saturating_add(
                k.saturating_mul(columns)
                    .saturating_mul(rows.div_ceil(ROWS as u64)),
            )
            .saturating_add(rows.saturating_mul(columns)),
    );
    let mut set = ConfigurationSet::EMPTY;
    for (workers, scalar, packed) in [
        (1, "serial-complex-tile", "serial-complex-avx2-tile"),
        (2, "team2-complex-tile", "team2-complex-avx2-tile"),
        (4, "team4-complex-tile", "team4-complex-avx2-tile"),
    ] {
        let name = if vector { packed } else { scalar };
        if workers > cap_workers(query) {
            continue;
        }
        let config = KernelConfiguration::try_new(ConfigurationParts {
            identity: ConfigurationIdentity::new(name, "1.0.0"),
            resources: ResourceRequirements::new(workers),
            isa: if vector {
                IsaLane::Avx2
            } else {
                IsaLane::Scalar
            },
            tail: TailStrategy::SmallerEdgeTile,
            packing: PackingChoice::Direct,
            traversal: Traversal::MatmulMnk,
            replay: false,
            tiles: (ROWS as u16, COLUMNS as u16, 1),
            mr: ROWS as u16,
            nr: COLUMNS as u16,
            partition: PartitionMode::Static,
            work: WorkFacts::analytical(
                (flops, logical, issued, (ROWS * COLUMNS) as u64 * width),
                (
                    width as u16,
                    if vector { (32 / width) as u16 } else { 1 },
                    if vector { (32 / width) as u16 } else { 1 },
                ),
                false,
            ),
        })
        .expect("fixed complex tile configuration");
        let config = if workers > 1 && flops < 1024 * 1024 {
            config.for_force()
        } else {
            config
        };
        let _ = set.push(config);
    }
    set
}

struct Work<'a> {
    left: *const u8,
    right: *const u8,
    output: *mut u8,
    left_layout: &'a crate::tensor::Layout,
    right_layout: &'a crate::tensor::Layout,
    shape: &'a [usize],
    axes: crate::ops::matmul::axes::MatmulAxes<'a>,
    conjugation: (bool, bool),
}
// SAFETY: the leases live until ranked work joins; output tiles are disjoint.
unsafe impl Send for Work<'_> {}
// SAFETY: inputs are immutable, and no output slot has two owners.
unsafe impl Sync for Work<'_> {}
fn run<C: Complex, const VECTOR: bool>(
    call: &mut KernelCall<'_>,
    attributes: &Matmul,
) -> Result<(), TensorError> {
    let (left, right) = (call.inputs()[0], call.inputs()[1]);
    let out = call.outputs()[0].spec().layout;
    if out.numel() == 0 {
        return Ok(());
    }
    let axes = crate::ops::matmul::axes::normalized_axes(
        left.spec().layout.shape(),
        right.spec().layout.shape(),
    );
    let prefix = axes.left_batch.len().max(axes.right_batch.len());
    let work = Work {
        left: left.as_ptr(),
        right: right.as_ptr(),
        output: call.outputs()[0].as_mut_ptr(),
        left_layout: left.spec().layout,
        right_layout: right.spec().layout,
        shape: &out.shape()[..prefix],
        axes,
        conjugation: (attributes.conjugate_left, attributes.conjugate_right),
    };
    let batches: usize = work.shape.iter().product();
    let jobs = batches * work.axes.rows.div_ceil(ROWS) * work.axes.n.div_ceil(COLUMNS);
    let workers = call
        .configuration()
        .map_or(1, |config| config.workers().max(1) as usize);
    call.run_ranked(workers, |rank| {
        for job in rank * jobs / workers..(rank + 1) * jobs / workers {
            work.tile::<C, VECTOR>(job);
        }
    })
}

impl Work<'_> {
    fn tile<C: Complex, const VECTOR: bool>(&self, job: usize) {
        let row_tiles = self.axes.rows.div_ceil(ROWS);
        let col_tiles = self.axes.n.div_ceil(COLUMNS);
        let batch = job / (row_tiles * col_tiles);
        let tile = job % (row_tiles * col_tiles);
        let (row, col) = (tile / col_tiles * ROWS, tile % col_tiles * COLUMNS);
        let rows = (self.axes.rows - row).min(ROWS);
        let columns = (self.axes.n - col).min(COLUMNS);
        let left_base = batch_offset(
            self.left_layout,
            self.axes.left_batch.len(),
            (self.shape, batch),
        );
        let right_base = batch_offset(
            self.right_layout,
            self.axes.right_batch.len(),
            (self.shape, batch),
        );
        let (left_row, left_k) =
            super::gemm::setup::left_matrix_strides(self.left_layout, self.axes.left_vector);
        let (right_n, right_k) =
            super::gemm::setup::right_matrix_strides(self.right_layout, self.axes.right_vector);
        let mut sums = [C::ZERO; ROWS * COLUMNS];
        #[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
        if VECTOR {
            // SAFETY: supports and feature registration require AVX2/FMA; this job owns the
            // tile, and all source starts are proved by normalized live-layout coordinates.
            unsafe {
                vector::tile(
                    self,
                    (left_base, right_base),
                    (row, col, rows, columns),
                    sums.as_mut_ptr().cast(),
                    size_of::<C>(),
                );
            }
            self.store::<C>((batch, row, col, rows, columns), &sums);
            return;
        }

        for k in 0..self.axes.k {
            let mut left = [C::ZERO; ROWS];
            let mut right = [C::ZERO; COLUMNS];
            for (i, lane) in left.iter_mut().enumerate().take(rows) {
                let offset = left_base
                    .wrapping_add_signed((row + i) as isize * left_row + k as isize * left_k);
                // SAFETY: validated batch/core coordinates address initialized left elements.
                let value = unsafe { self.left.add(offset).cast::<C>().read_unaligned() };
                *lane = if self.conjugation.0 {
                    value.conj()
                } else {
                    value
                };
            }
            for (j, lane) in right.iter_mut().enumerate().take(columns) {
                let offset = right_base
                    .wrapping_add_signed((col + j) as isize * right_n + k as isize * right_k);
                // SAFETY: same layout proof for the right operand, including broadcast axes.
                let value = unsafe { self.right.add(offset).cast::<C>().read_unaligned() };
                *lane = if self.conjugation.1 {
                    value.conj()
                } else {
                    value
                };
            }
            for i in 0..rows {
                for j in 0..columns {
                    sums[i * COLUMNS + j] = sums[i * COLUMNS + j].accumulate(left[i], right[j]);
                }
            }
        }
        self.store::<C>((batch, row, col, rows, columns), &sums);
    }

    fn store<C: Complex>(
        &self,
        (batch, row, col, rows, columns): (usize, usize, usize, usize, usize),
        sums: &[C; ROWS * COLUMNS],
    ) {
        for i in 0..rows {
            for j in 0..columns {
                let index = (batch * self.axes.rows + row + i) * self.axes.n + col + j;
                // SAFETY: each job owns a disjoint packed output tile, including K=0 identity.
                unsafe {
                    self.output
                        .cast::<C>()
                        .add(index)
                        .write_unaligned(sums[i * COLUMNS + j]);
                }
            }
        }
    }
}

fn batch_offset(
    layout: &crate::tensor::Layout,
    prefix: usize,
    (shape, batch): (&[usize], usize),
) -> usize {
    let mut offset = layout.byte_offset();
    let mut remaining = batch;
    let leading = shape.len() - prefix;
    for axis in (0..shape.len()).rev() {
        let coordinate = remaining % shape[axis];
        remaining /= shape[axis];
        if axis >= leading && layout.shape()[axis - leading] != 1 {
            offset = offset
                .wrapping_add_signed(coordinate as isize * layout.byte_strides()[axis - leading]);
        }
    }
    offset
}

#[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
mod vector;

mod packed;
mod packed_kernel;
pub use packed_kernel::MatmulComplexPackedCpuKernel;
#[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
mod packed_vector;
#[cfg(test)]
mod tests;
