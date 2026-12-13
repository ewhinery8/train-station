//! Row-wise unfold adjoint.
//!
//! Each window is one row along the appended axis. Windows run in ascending
//! index, so a parent slot accumulates contributors in that order. Wide
//! non-overlapping windows are copies (`step >= size`) and keep signed-zero
//! and NaN payloads. F32 always adds onto a zeroed buffer, including that
//! case. Half overlap rounds each ascending-window addition to its storage dtype,
//! matching the stable native adjoint; its scratch values are exact F32 widenings.

use std::ops::Add;

use crate::dtype::{
    BF16_DTYPE, Bf16, C64, C64_DTYPE, C128, C128_DTYPE, F16, F16_DTYPE, F32_DTYPE, F64_DTYPE, Half,
};
use crate::error::{ErrorKind, TensorError};
use crate::execution::Value;
use crate::layout::Layout;
use crate::ops::shared::adjoint::schedule::{checkout_dense, publish_checked};
use crate::ops::shared::simd::CpuFeatures;
use crate::ops::shared::small::Small;
use crate::tensor::Tensor;

use super::WindowAdjoint;

#[derive(Clone, Copy, Debug, Eq, PartialEq, Hash)]
enum VectorWidth {
    Scalar,
    Sse,
    Avx2,
}

#[derive(Clone, Copy, Debug, Eq, PartialEq, Hash)]
enum RowMode {
    /// Byte copy of a non-overlapping wide window.
    Copy,
    AddF32,
    AddF64,
    AddC64,
    AddC128,
    HalfF16,
    HalfBf16,
}

struct Job<'a> {
    shape: &'a [usize],
    source_strides: &'a [isize],
    destination_strides: &'a [isize],
    source: *const u8,
    destination: *mut u8,
    source_offset: isize,
    dim: usize,
    size: usize,
    step: usize,
    windows: usize,
    width: usize,
    mode: RowMode,
    vector: VectorWidth,
}

pub(super) fn unfold_adjoint(
    cotangent: &Tensor,
    parent: &Layout,
    window: WindowAdjoint,
) -> Result<Tensor, TensorError> {
    let runtime = cotangent.value().runtime();
    let mut checked = checkout_dense(runtime, parent.shape(), cotangent.value().dtype())?;
    let width = cotangent.dtype().width();

    if cotangent.numel() == 0 {
        // SAFETY: the exclusive checkout covers every packed parent element.
        unsafe { zero_packed(checked.allocation.as_mut_ptr(), parent.numel(), width) };
        return Ok(publish_checked(runtime, checked));
    }

    let mode = row_mode(cotangent, window.step, window.size)?;
    let writes_every = matches!(mode, RowMode::HalfF16 | RowMode::HalfBf16);
    if !writes_every {
        // SAFETY: same exclusive checkout. Half overlap stores every slot itself.
        unsafe { zero_packed(checked.allocation.as_mut_ptr(), parent.numel(), width) };
    }

    if parent.numel() != 0 {
        let lease = Value::realize(cotangent.value())?;
        debug_assert_eq!(cotangent.shape().last().copied(), Some(window.size));
        let shape = parent.shape();
        let source_strides = copied_strides(cotangent.layout().byte_strides());
        let destination_strides = copied_strides(checked.layout.byte_strides());

        let job = Job {
            shape,
            source_strides: source_strides.as_slice(),
            destination_strides: destination_strides.as_slice(),
            source: lease.as_ptr(),
            destination: checked.allocation.as_mut_ptr(),
            source_offset: cotangent.layout().byte_offset() as isize,
            dim: window.dim,
            size: window.size,
            step: window.step,
            windows: if shape.is_empty() {
                1
            } else {
                cotangent.shape()[window.dim]
            },
            width,
            mode,
            vector: vector_width(runtime.cpu_features()),
        };

        scatter(&job);
        drop(lease);
    }

    Ok(publish_checked(runtime, checked))
}

fn row_mode(cotangent: &Tensor, step: usize, size: usize) -> Result<RowMode, TensorError> {
    let identity = cotangent.dtype().identity();
    let copy = step >= size;

    if identity == F32_DTYPE.identity() {
        Ok(RowMode::AddF32)
    } else if identity == F64_DTYPE.identity() {
        Ok(if copy { RowMode::Copy } else { RowMode::AddF64 })
    } else if identity == F16_DTYPE.identity() {
        Ok(if copy {
            RowMode::Copy
        } else {
            RowMode::HalfF16
        })
    } else if identity == BF16_DTYPE.identity() {
        Ok(if copy {
            RowMode::Copy
        } else {
            RowMode::HalfBf16
        })
    } else if identity == C64_DTYPE.identity() {
        Ok(if copy { RowMode::Copy } else { RowMode::AddC64 })
    } else if identity == C128_DTYPE.identity() {
        Ok(if copy {
            RowMode::Copy
        } else {
            RowMode::AddC128
        })
    } else {
        Err(TensorError::new(
            ErrorKind::Dtype,
            "unfold adjoint dtype is unsupported",
        ))
    }
}

fn copied_strides(strides: &[isize]) -> Small<isize, 8> {
    let mut copied = Small::<isize, 8>::filled(strides.len(), 0);
    copied.as_mut_slice().copy_from_slice(strides);
    copied
}

fn vector_width(features: CpuFeatures) -> VectorWidth {
    if features.avx2() {
        VectorWidth::Avx2
    } else if features.sse2() {
        VectorWidth::Sse
    } else {
        VectorWidth::Scalar
    }
}

fn scatter(job: &Job<'_>) {
    let mut coordinates = Small::<usize, 8>::filled(job.shape.len(), 0);
    match job.mode {
        RowMode::HalfF16 => scatter_half::<F16>(job, coordinates.as_mut_slice()),
        RowMode::HalfBf16 => scatter_half::<Bf16>(job, coordinates.as_mut_slice()),
        _ => loop {
            for window in 0..job.windows {
                apply_window(job, coordinates.as_slice(), window);
            }
            if !advance(coordinates.as_mut_slice(), job.shape, job.dim) {
                break;
            }
        },
    }
}

fn scatter_half<T: Half + Copy>(job: &Job<'_>, coordinates: &mut [usize]) {
    let row_length = if job.shape.is_empty() {
        1
    } else {
        job.shape[job.dim]
    };
    let mut widened = Small::<f32, 32>::filled(row_length, 0.0);

    loop {
        for value in widened.as_mut_slice() {
            *value = 0.0;
        }

        let values = widened.as_mut_slice();
        for window in 0..job.windows {
            let mut source = job
                .source
                .wrapping_offset(source_offset(job, coordinates, window));
            let start = window * job.step;
            let along = window_stride(job);
            for slot in &mut values[start..start + job.size] {
                // SAFETY: this fold addresses one initialized cotangent element.
                // The slot stays inside the parent axis by the unfold bound.
                let value = unsafe { source.cast::<T>().read_unaligned() };
                *slot = T::widen(T::narrow(*slot + T::widen(value)));
                source = source.wrapping_offset(along);
            }
        }

        let base = destination_offset(job, coordinates, 0);
        let along = packed_dim_stride(job);
        for (position, value) in widened.as_slice().iter().enumerate() {
            // SAFETY: every packed parent slot of this row is inside the exclusive checkout.
            // Scratch already contains the exact widening of the staged half sum.
            unsafe {
                job.destination
                    .wrapping_offset(base + position as isize * along)
                    .cast::<T>()
                    .write_unaligned(T::narrow(*value));
            }
        }

        if !advance(coordinates, job.shape, job.dim) {
            break;
        }
    }
}

fn apply_window(job: &Job<'_>, coordinates: &[usize], window: usize) {
    let source = job
        .source
        .wrapping_offset(source_offset(job, coordinates, window));
    let destination =
        job.destination
            .wrapping_offset(destination_offset(job, coordinates, window * job.step));
    let source_step = window_stride(job);
    let destination_step = packed_dim_stride(job);

    // SAFETY: the window's `size` elements lie in the realized cotangent and the
    // exclusive packed gradient. The two allocations do not overlap.
    unsafe {
        dispatch_window(job, (destination, source), (destination_step, source_step));
    }
}

/// # Safety
/// As [`apply_window`]: `size` in-range elements at the two bases, stepped by the pair.
unsafe fn dispatch_window(job: &Job<'_>, bases: (*mut u8, *const u8), steps: (isize, isize)) {
    let (destination, source) = bases;
    let (destination_step, source_step) = steps;
    let contiguous = source_step == job.width as isize && destination_step == job.width as isize;

    match job.mode {
        RowMode::Copy => {
            // SAFETY: forwarded; a copy writes each visited slot once.
            unsafe { copy_window((destination, source), (job.size, job.width), steps) };
        }
        RowMode::AddF32 => {
            // SAFETY: forwarded f32 slots.
            unsafe { add_window::<f32>(job, bases, steps) };
        }
        RowMode::AddF64 => {
            // SAFETY: forwarded f64 slots.
            unsafe { add_window::<f64>(job, bases, steps) };
        }
        RowMode::AddC64 => {
            // SAFETY: one complex is two adjacent f32 lanes when the window is contiguous.
            unsafe {
                if contiguous {
                    add_lanes(job, bases, (job.size * 2, 4));
                } else {
                    add_window::<C64>(job, bases, steps);
                }
            }
        }
        RowMode::AddC128 => {
            // SAFETY: one complex is two adjacent f64 lanes when the window is contiguous.
            unsafe {
                if contiguous {
                    add_lanes(job, bases, (job.size * 2, 8));
                } else {
                    add_window::<C128>(job, bases, steps);
                }
            }
        }
        RowMode::HalfF16 | RowMode::HalfBf16 => {}
    }
}

/// # Safety
/// `job.size` elements of `T` are in range at both bases.
unsafe fn add_window<T: Copy + Add<Output = T>>(
    job: &Job<'_>,
    bases: (*mut u8, *const u8),
    steps: (isize, isize),
) {
    let (destination_step, source_step) = steps;
    let contiguous = source_step == job.width as isize && destination_step == job.width as isize;
    let lane_bytes = size_of::<T>();

    if contiguous && (lane_bytes == 4 || lane_bytes == 8) {
        // SAFETY: the contiguous row is `job.size` lanes of `T`.
        unsafe { add_lanes(job, bases, (job.size, lane_bytes)) };
        return;
    }

    let (mut destination, mut source) = bases;
    for _ in 0..job.size {
        // SAFETY: forwarded element.
        unsafe {
            let slot = destination.cast::<T>();
            let value = source.cast::<T>().read_unaligned();
            slot.write_unaligned(slot.read_unaligned() + value);
        }
        destination = destination.wrapping_offset(destination_step);
        source = source.wrapping_offset(source_step);
    }
}

/// # Safety
/// `lanes.0` contiguous lanes of `lanes.1` bytes are in range at both bases and do not overlap.
unsafe fn add_lanes(job: &Job<'_>, bases: (*mut u8, *const u8), lanes: (usize, usize)) {
    let (count, lane_bytes) = lanes;

    let minimum = if lane_bytes == 8 { 2 } else { 4 };
    if count >= minimum && job.vector != VectorWidth::Scalar {
        #[cfg(target_arch = "x86_64")]
        {
            let (destination, source) = bases;

            // SAFETY: forwarded span; the vector width was selected from host features.
            unsafe {
                super::kernels::rows_x86::add_contiguous(
                    (destination, source),
                    (count, lane_bytes),
                    job.vector == VectorWidth::Avx2,
                );
            }
            return;
        }
    }

    for index in 0..count {
        // SAFETY: lane `index` is inside the forwarded span.
        unsafe { add_scalar_lane(bases, index, lane_bytes) };
    }
}

/// # Safety
/// Lane `index` of `lane_bytes` (4 or 8) is in range at both contiguous bases.
#[inline]
unsafe fn add_scalar_lane(bases: (*mut u8, *const u8), index: usize, lane_bytes: usize) {
    let (destination, source) = bases;
    // SAFETY: forwarded.
    unsafe {
        if lane_bytes == 8 {
            let slot = destination.cast::<f64>().add(index);
            let value = source.cast::<f64>().add(index).read_unaligned();
            slot.write_unaligned(slot.read_unaligned() + value);
        } else {
            let slot = destination.cast::<f32>().add(index);
            let value = source.cast::<f32>().add(index).read_unaligned();
            slot.write_unaligned(slot.read_unaligned() + value);
        }
    }
}

/// # Safety
/// `span.0` elements of `span.1` bytes are in range. Contiguous rows are adjacent.
unsafe fn copy_window(bases: (*mut u8, *const u8), span: (usize, usize), steps: (isize, isize)) {
    let (mut destination, mut source) = bases;
    let (length, width) = span;
    let (destination_step, source_step) = steps;

    if source_step == width as isize && destination_step == width as isize {
        // SAFETY: the window is one adjacent byte span on each side.
        unsafe { destination.copy_from_nonoverlapping(source, length * width) };
        return;
    }

    for _ in 0..length {
        // SAFETY: forwarded element.
        unsafe { destination.copy_from_nonoverlapping(source, width) };
        destination = destination.wrapping_offset(destination_step);
        source = source.wrapping_offset(source_step);
    }
}

fn window_stride(job: &Job<'_>) -> isize {
    job.source_strides[job.shape.len()]
}

fn packed_dim_stride(job: &Job<'_>) -> isize {
    job.destination_strides
        .get(job.dim)
        .copied()
        .unwrap_or(job.width as isize)
}

fn source_offset(job: &Job<'_>, coordinates: &[usize], window: usize) -> isize {
    let mut offset = job.source_offset;
    for (axis, &stored) in coordinates.iter().enumerate() {
        let coordinate = if axis == job.dim { window } else { stored };
        offset = offset.wrapping_add(coordinate as isize * job.source_strides[axis]);
    }

    offset
}

fn destination_offset(job: &Job<'_>, coordinates: &[usize], along_dim: usize) -> isize {
    let mut offset = 0isize;
    for (axis, &stored) in coordinates.iter().enumerate() {
        let coordinate = if axis == job.dim { along_dim } else { stored };
        offset += coordinate as isize * job.destination_strides[axis];
    }

    offset
}

fn advance(coordinates: &mut [usize], shape: &[usize], dim: usize) -> bool {
    for axis in (0..shape.len()).rev() {
        if axis == dim {
            continue;
        }

        coordinates[axis] += 1;
        if coordinates[axis] < shape[axis] {
            return true;
        }
        coordinates[axis] = 0;
    }

    false
}

/// # Safety
/// `pointer` addresses `elements` packed elements of `width` bytes, exclusively.
unsafe fn zero_packed(pointer: *mut u8, elements: usize, width: usize) {
    // SAFETY: forwarded.
    unsafe { pointer.write_bytes(0, elements * width) };
}
