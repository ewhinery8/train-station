//! Seeded row VJPs. The dot is the canonical block tree; each output is one
//! multiply then one subtract. Half widens, then rounds once on the store.
//!
//! A packed unit-stride row assigns lane `j` to elements `j, j + width, …`
//! inside every block, the same leaves as the scalar walk, then teams whole rows.

use std::marker::PhantomData;

use crate::dtype::{Bf16, F16};
use crate::error::TensorError;
use crate::execution::Value;
use crate::ops::shared::adjoint::pointwise::preferred_isa;
use crate::ops::shared::adjoint::schedule::{RowWork, checkout_for, for_rows, publish_checked};
use crate::ops::shared::axis_rows::{along, row_origin};
use crate::ops::shared::canonical::{CanonicalFloat, reduce_blocks};
use crate::ops::shared::lane_ops::{LaneElement, LaneOps, canonical_nan};
use crate::ops::shared::lanes::LaneMask;
use crate::ops::shared::simd::Isa;
use crate::tensor::Tensor;

use crate::ops::softmax::kernels::float::{Exponential, RowFloat, RowStorage, read, write};

#[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
mod packed;

#[cfg(test)]
mod tests;

#[derive(Clone, Copy)]
struct Split {
    axis: usize,
    extent: usize,
    rows: usize,
}

impl Split {
    fn new(value: &Tensor, dim: i64) -> Result<Self, TensorError> {
        if value.numel() == 0 {
            return Ok(Self {
                axis: crate::layout::wrap_dim(dim as isize, value.rank())?,
                extent: 0,
                rows: 0,
            });
        }

        let axis = crate::ops::shared::axis_rows::reduced_axis(value.shape(), dim as isize)?;
        Ok(Self {
            axis: axis.axis,
            extent: axis.extent,
            rows: axis.rows,
        })
    }
}

/// F32 log-softmax save: the wrapped axis, and the statistics table when tracked.
#[derive(Clone, Copy)]
pub(crate) struct SavedLog<'a> {
    pub dim: i64,
    pub statistics: Option<&'a Tensor>,
}

/// Pointer to a realized `[rows, 2]` F32 statistics table. Workers only read it.
#[derive(Clone, Copy)]
struct StatsPtr(*const u8);

// SAFETY: the lease outlives the joined team, and every read is a shared f32 load.
unsafe impl Send for StatsPtr {}
// SAFETY: statistics pairs are immutable for the life of the team.
unsafe impl Sync for StatsPtr {}

impl StatsPtr {
    /// Pair at `row`. Callers capture this wrapper, not the raw pointer field.
    #[inline]
    fn pair(self, row: usize) -> (f32, f32) {
        (
            read::<f32>(self.0, row * 8),
            read::<f32>(self.0, row * 8 + 4),
        )
    }
}

struct Factors<F> {
    seed: F,
    value: F,
    dot: F,
    norm: Option<(F, F)>,
}

struct Request<'a, N> {
    seed: &'a Tensor,
    value: &'a Tensor,
    split: Split,
    norm_at: &'a N,
    kernel_name: &'static str,
}

pub(crate) fn vjp<const LOG: bool>(
    seed: &Tensor,
    value: &Tensor,
    dim: i64,
) -> Result<Tensor, TensorError> {
    let split = Split::new(value, dim)?;
    let identity = value.dtype().identity();

    if identity == crate::F32_DTYPE.identity() {
        launch::<f32, LOG>((seed, value), split)
    } else if identity == crate::F64_DTYPE.identity() {
        launch::<f64, LOG>((seed, value), split)
    } else if identity == crate::F16_DTYPE.identity() {
        launch::<F16, LOG>((seed, value), split)
    } else {
        launch::<Bf16, LOG>((seed, value), split)
    }
}

fn launch<S: RowStorage, const LOG: bool>(
    tensors: (&Tensor, &Tensor),
    split: Split,
) -> Result<Tensor, TensorError> {
    let (seed, value) = tensors;
    drive::<S, LOG, _>(Request {
        seed,
        value,
        split,
        norm_at: &no_norm::<S>,
        kernel_name: if LOG {
            "log_softmax_vjp_cpu_scalar"
        } else {
            "softmax_vjp_cpu_scalar"
        },
    })
}

/// F32 log-softmax, including the tracked statistics table.
pub(crate) fn f32_log(
    seed: &Tensor,
    value: &Tensor,
    saved: SavedLog<'_>,
) -> Result<Tensor, TensorError> {
    let split = Split::new(value, saved.dim)?;
    let kernel_name = if saved.statistics.is_some() {
        "log_softmax_statistics_vjp_cpu_scalar"
    } else {
        "log_softmax_vjp_cpu_scalar"
    };

    let Some(statistics) = saved.statistics.filter(|_| split.rows != 0) else {
        return drive::<f32, true, _>(Request {
            seed,
            value,
            split,
            norm_at: &no_norm::<f32>,
            kernel_name,
        });
    };

    let lease = Value::realize(statistics.value())?;
    let stats = StatsPtr(lease.as_ptr());
    let norm_at = move |row: usize| Some(stats.pair(row));

    drive::<f32, true, _>(Request {
        seed,
        value,
        split,
        norm_at: &norm_at,
        kernel_name,
    })
}

fn no_norm<S: RowStorage>(_: usize) -> Option<(S::Float, S::Float)> {
    None
}

fn drive<S, const LOG: bool, N>(request: Request<'_, N>) -> Result<Tensor, TensorError>
where
    S: RowStorage,
    N: Fn(usize) -> Option<(S::Float, S::Float)> + Sync,
{
    let Request {
        seed,
        value,
        split,
        norm_at,
        kernel_name,
    } = request;
    let seed_lease = Value::realize(seed.value())?;
    let value_lease = Value::realize(value.value())?;
    let runtime = value.value().runtime();
    let mut checked = checkout_for::<S>(runtime, value.shape(), value.value().dtype())?;

    if split.rows == 0 {
        return Ok(publish_checked(runtime, checked));
    }

    let width = size_of::<S>() as u64;
    let elements = (split.rows as u64).saturating_mul(split.extent as u64);

    // The dot reads the reduced tensors; the multiply-subtract reads them again and writes.
    let traffic = if LOG { 4 } else { 5 };

    {
        let launch = Launch {
            seed: seed_lease.as_ptr(),
            value: value_lease.as_ptr(),
            destination: checked.allocation.as_mut_ptr(),
            shape: value.shape(),
            seed_strides: seed.layout().byte_strides(),
            value_strides: value.layout().byte_strides(),
            destination_strides: checked.layout.byte_strides(),
            seed_base: seed.layout().byte_offset(),
            value_base: value.layout().byte_offset(),
            axis: split.axis,
            extent: split.extent,
            isa: preferred_isa(runtime),
            marker: PhantomData::<S>,
        };
        for_rows(
            RowWork {
                runtime,
                jobs: split.rows,
                elements: split.rows.saturating_mul(split.extent),
                bytes: elements.saturating_mul(width).saturating_mul(traffic),
                flops_per_element: if LOG { 16 } else { 4 },
                kernel_name,
            },
            |row| launch.row::<LOG>(row, norm_at(row)),
        )?;
    }

    drop(value_lease);
    drop(seed_lease);
    Ok(publish_checked(runtime, checked))
}

struct Launch<'a, S: RowStorage> {
    seed: *const u8,
    value: *const u8,
    destination: *mut u8,
    shape: &'a [usize],
    seed_strides: &'a [isize],
    value_strides: &'a [isize],
    destination_strides: &'a [isize],
    seed_base: usize,
    value_base: usize,
    axis: usize,
    extent: usize,
    isa: Option<Isa>,
    marker: PhantomData<S>,
}

// SAFETY: the leases and the exclusive checkout outlive the joined team.
unsafe impl<S: RowStorage> Send for Launch<'_, S> {}
// SAFETY: rows read shared inputs and write disjoint destination elements.
unsafe impl<S: RowStorage> Sync for Launch<'_, S> {}

impl<S: RowStorage> Launch<'_, S> {
    fn row<const LOG: bool>(&self, row: usize, norm: Option<(S::Float, S::Float)>) {
        let _ = self.marker;
        Walk::<S> {
            seed: self.seed,
            value: self.value,
            destination: self.destination,
            seed_origin: row_origin(
                self.shape,
                self.seed_strides,
                self.seed_base,
                self.axis,
                row,
            ),
            value_origin: row_origin(
                self.shape,
                self.value_strides,
                self.value_base,
                self.axis,
                row,
            ),
            destination_origin: row_origin(self.shape, self.destination_strides, 0, self.axis, row),
            seed_stride: self.seed_strides.get(self.axis).copied().unwrap_or(0),
            value_stride: self.value_strides.get(self.axis).copied().unwrap_or(0),
            destination_stride: self
                .destination_strides
                .get(self.axis)
                .copied()
                .unwrap_or(0),
            extent: self.extent,
            norm,
            marker: PhantomData,
        }
        .run::<LOG>(self.isa);
    }
}

#[derive(Clone, Copy)]
struct Walk<S: RowStorage> {
    seed: *const u8,
    value: *const u8,
    destination: *mut u8,
    seed_origin: usize,
    value_origin: usize,
    destination_origin: usize,
    seed_stride: isize,
    value_stride: isize,
    destination_stride: isize,
    extent: usize,
    norm: Option<(S::Float, S::Float)>,
    marker: PhantomData<S>,
}

impl<S: RowStorage> Walk<S> {
    #[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
    fn packed(self) -> bool {
        let width = size_of::<S>() as isize;
        self.seed_stride == width && self.value_stride == width && self.destination_stride == width
    }

    fn run<const LOG: bool>(self, isa: Option<Isa>) {
        let _ = self.marker;

        #[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
        if self.packed()
            && let Some(isa) = isa
        {
            // SAFETY: unit strides from a checked row origin cover `extent` initialized
            // inputs and exclusive outputs. `isa` is one the runtime features allow.
            unsafe {
                packed::apply::<S, LOG>(isa, self.vector_work());
            }
            return;
        }

        #[cfg(not(any(target_arch = "x86", target_arch = "x86_64")))]
        let _ = isa;

        self.scalar::<LOG>();
    }

    /// # Safety
    /// [`Self::packed`] is true: each origin starts `extent` contiguous elements.
    #[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
    unsafe fn vector_work(self) -> packed::Work<S> {
        // SAFETY: the caller proved a positive unit stride, so each origin starts a contiguous row.
        unsafe {
            packed::Work {
                seed: self.seed.add(self.seed_origin).cast(),
                value: self.value.add(self.value_origin).cast(),
                destination: self.destination.add(self.destination_origin).cast(),
                extent: self.extent,
                norm: self.norm,
                marker: PhantomData::<S>,
            }
        }
    }

    fn scalar<const LOG: bool>(self) {
        let dot = reduce_blocks((0, self.extent.div_ceil(S::Float::BLOCK)), |block| {
            scalar_block::<S, LOG>(self, block)
        });

        for index in 0..self.extent {
            write::<S>(
                self.destination,
                along(self.destination_origin, self.destination_stride, index),
                gradient::<S, LOG>(Factors {
                    seed: self.load_seed(index),
                    value: self.load_value(index),
                    dot,
                    norm: self.norm,
                }),
            );
        }
    }

    fn load_seed(self, index: usize) -> S::Float {
        read::<S>(self.seed, along(self.seed_origin, self.seed_stride, index))
    }

    fn load_value(self, index: usize) -> S::Float {
        read::<S>(
            self.value,
            along(self.value_origin, self.value_stride, index),
        )
    }

    fn term<const LOG: bool>(self, index: usize) -> S::Float {
        let seed = self.load_seed(index);
        if LOG {
            seed
        } else {
            seed * self.load_value(index)
        }
    }
}

fn scalar_block<S: RowStorage, const LOG: bool>(walk: Walk<S>, block: usize) -> S::Float {
    let start = block * S::Float::BLOCK;
    let limit = walk.extent.min(start + S::Float::BLOCK);
    let mut lanes = [S::Float::ZERO; 64];

    for index in start..limit {
        let lane = (index - start) % S::Float::LANES;
        lanes[lane] = lanes[lane] + walk.term::<LOG>(index);
    }

    fold::<S::Float>(&mut lanes)
}

#[inline(always)]
fn fold<F: RowFloat>(lanes: &mut [F; 64]) -> F {
    let mut width = F::LANES / 2;
    while width != 0 {
        for index in 0..width {
            lanes[index] = lanes[index] + lanes[index + width];
        }
        width /= 2;
    }
    lanes[0]
}

/// One output in the scalar register: the lane formula, so every width shares its NaN bits.
#[inline(always)]
fn gradient<S: RowStorage, const LOG: bool>(factors: Factors<S::Float>) -> S::Float {
    let Factors {
        seed,
        value,
        dot,
        norm,
    } = factors;
    let splat = <S::Float as LaneElement>::Scalar::splat;
    let mut output = S::Float::ZERO;

    // SAFETY: the scalar register needs no ISA extension and `output` is one exclusive slot.
    unsafe {
        gradient_lanes::<_, LOG>(splat(seed), splat(value), Scale { dot, norm }).store(&mut output)
    };

    output
}

/// The row's dot and, for the log form, its saved normalization.
#[derive(Clone, Copy)]
struct Scale<F> {
    dot: F,
    norm: Option<(F, F)>,
}

/// `seed - exp(projected) * dot` (log) or `value * (seed - dot)`. A NaN output takes each
/// primitive's canonical NaN, the first NaN operand in written order
/// ([`canonical_nan`]): with two NaN operands the bare multiply leaves the payload to the
/// compiler, which may swap its operands at one width and not another. A finite output pays one
/// compare and one branch; a non-NaN output has no NaN intermediate, so only a NaN output repairs.
#[inline(always)]
fn gradient_lanes<L: LaneOps, const LOG: bool>(seed: L, value: L, scale: Scale<L::Elem>) -> L
where
    L::Elem: RowFloat,
{
    let Scale { dot, norm } = scale;
    let dot = L::splat(dot);

    if LOG {
        let projected = match norm {
            Some((maximum, shift)) if maximum.is_finite() => {
                value.sub(L::splat(maximum)).sub(L::splat(shift))
            }
            Some(_) => L::splat(L::Elem::NAN),
            None => value,
        };
        let term = L::run_unary(Exponential, projected);
        let product = term.mul(dot);
        let output = seed.sub(product);
        if !output.cmpne(output).any() {
            return output;
        }

        let product = canonical_nan((term, dot), product);
        canonical_nan((seed, product), seed.sub(product))
    } else {
        let difference = seed.sub(dot);
        let output = value.mul(difference);
        if !output.cmpne(output).any() {
            return output;
        }

        let difference = canonical_nan((seed, dot), difference);
        canonical_nan((value, difference), value.mul(difference))
    }
}
