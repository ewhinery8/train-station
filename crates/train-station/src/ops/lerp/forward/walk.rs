//! One-pass scalar `lerp`. Broadcast and mixed-width loads stay here; a packed same-dtype real
//! float span uses the SIMD body.
//!
//! Half and BF16 widen to f32, apply the f32 formula (a scalar weight is that f32, not a weight
//! rounded to the half), and narrow once on store. Wider floats and complex values round each
//! arithmetic step of the formula in the output dtype.

#![allow(
    clippy::too_many_arguments,
    reason = "the scalar walk threads sources, the plan and the element index"
)]

use crate::dtype::{Bf16, C64, C128, F16, NumericKind};
use crate::ops::lerp::scalar::LerpScalar;

use crate::ops::lerp::formula::{lerp_c64, lerp_c128, lerp_f32, lerp_f64};

/// Pointers and dtypes for one fused pass. `kinds` is start, end, weight, output.
///
/// A scalar weight leaves `inputs[2]` unset and stores the coefficient in `scalar`. `count` is 2
/// or 3.
#[derive(Clone, Copy)]
pub(in crate::ops::lerp) struct Sources {
    pub inputs: [*const u8; 3],
    pub out: *mut u8,
    pub kinds: [NumericKind; 4],
    pub scalar: LerpScalar,
    pub count: u8,
    pub out_width: usize,
}

// SAFETY: the launch joins before return, and each rank writes a disjoint index range.
unsafe impl Send for Sources {}
// SAFETY: workers read the inputs and write disjoint output elements.
unsafe impl Sync for Sources {}

/// Strides for a scalar index walk. `direct` is a contiguous same-shape offset-zero span.
pub(in crate::ops::lerp) struct Plan<'a> {
    pub shape: &'a [usize],
    pub strides: [&'a [isize]; 3],
    pub bases: [usize; 3],
    pub widths: [usize; 3],
    pub direct: bool,
}

pub(in crate::ops::lerp) fn write_range(
    sources: Sources,
    plan: &Plan<'_>,
    start: usize,
    end: usize,
) {
    match sources.kinds[3] {
        NumericKind::F32 | NumericKind::F16 | NumericKind::Bf16 => {
            write_f32(sources, plan, start, end)
        }
        NumericKind::F64 => write_f64(sources, plan, start, end),
        NumericKind::C64 => write_c64(sources, plan, start, end),
        NumericKind::C128 => write_c128(sources, plan, start, end),
        _ => {}
    }
}

fn write_f32(sources: Sources, plan: &Plan<'_>, start: usize, end: usize) {
    let scalar = sources.scalar.coeff_f32();
    for index in start..end {
        let weight = if sources.count == 2 {
            scalar
        } else {
            load_f32(sources, plan, 2, index)
        };
        let value = lerp_f32(
            load_f32(sources, plan, 0, index),
            load_f32(sources, plan, 1, index),
            weight,
        );
        store_f32(sources, index, value);
    }
}

fn write_f64(sources: Sources, plan: &Plan<'_>, start: usize, end: usize) {
    let scalar = sources.scalar.coeff_f64();
    for index in start..end {
        let weight = if sources.count == 2 {
            scalar
        } else {
            load_f64(sources, plan, 2, index)
        };
        let value = lerp_f64(
            load_f64(sources, plan, 0, index),
            load_f64(sources, plan, 1, index),
            weight,
        );
        write(sources.out, index * sources.out_width, value);
    }
}

fn write_c64(sources: Sources, plan: &Plan<'_>, start: usize, end: usize) {
    let scalar = sources.scalar.coeff_c64();
    for index in start..end {
        let weight = if sources.count == 2 {
            scalar
        } else {
            load_c64(sources, plan, 2, index)
        };
        let value = lerp_c64(
            load_c64(sources, plan, 0, index),
            load_c64(sources, plan, 1, index),
            weight,
        );
        write(sources.out, index * sources.out_width, value);
    }
}

fn write_c128(sources: Sources, plan: &Plan<'_>, start: usize, end: usize) {
    let scalar = sources.scalar.coeff_c128();
    for index in start..end {
        let weight = if sources.count == 2 {
            scalar
        } else {
            load_c128(sources, plan, 2, index)
        };
        let value = lerp_c128(
            load_c128(sources, plan, 0, index),
            load_c128(sources, plan, 1, index),
            weight,
        );
        write(sources.out, index * sources.out_width, value);
    }
}

fn load_f32(sources: Sources, plan: &Plan<'_>, input: usize, index: usize) -> f32 {
    let offset = offset(plan, input, index);
    let pointer = sources.inputs[input];
    match sources.kinds[input] {
        NumericKind::F32 => read::<f32>(pointer, offset),
        NumericKind::F64 => read::<f64>(pointer, offset) as f32,
        NumericKind::F16 => read::<F16>(pointer, offset).to_f32(),
        NumericKind::Bf16 => read::<Bf16>(pointer, offset).to_f32(),
        NumericKind::C64 => read::<C64>(pointer, offset).re,
        NumericKind::C128 => read::<C128>(pointer, offset).re as f32,
        _ => 0.0,
    }
}

fn load_f64(sources: Sources, plan: &Plan<'_>, input: usize, index: usize) -> f64 {
    let offset = offset(plan, input, index);
    let pointer = sources.inputs[input];
    match sources.kinds[input] {
        NumericKind::F64 => read::<f64>(pointer, offset),
        NumericKind::F32 => f64::from(read::<f32>(pointer, offset)),
        NumericKind::F16 => f64::from(read::<F16>(pointer, offset).to_f32()),
        NumericKind::Bf16 => f64::from(read::<Bf16>(pointer, offset).to_f32()),
        NumericKind::C64 => f64::from(read::<C64>(pointer, offset).re),
        NumericKind::C128 => read::<C128>(pointer, offset).re,
        _ => 0.0,
    }
}

fn load_c64(sources: Sources, plan: &Plan<'_>, input: usize, index: usize) -> C64 {
    let offset = offset(plan, input, index);
    let pointer = sources.inputs[input];
    match sources.kinds[input] {
        NumericKind::C64 => read::<C64>(pointer, offset),
        NumericKind::C128 => {
            let value = read::<C128>(pointer, offset);
            C64::new(value.re as f32, value.im as f32)
        }
        _ => C64::new(load_f32(sources, plan, input, index), 0.0),
    }
}

fn load_c128(sources: Sources, plan: &Plan<'_>, input: usize, index: usize) -> C128 {
    let offset = offset(plan, input, index);
    let pointer = sources.inputs[input];
    match sources.kinds[input] {
        NumericKind::C128 => read::<C128>(pointer, offset),
        NumericKind::C64 => {
            let value = read::<C64>(pointer, offset);
            C128::new(f64::from(value.re), f64::from(value.im))
        }
        _ => C128::new(load_f64(sources, plan, input, index), 0.0),
    }
}

fn store_f32(sources: Sources, index: usize, value: f32) {
    let offset = index * sources.out_width;
    match sources.kinds[3] {
        NumericKind::F16 => write(sources.out, offset, F16::from_f32(value)),
        NumericKind::Bf16 => write(sources.out, offset, Bf16::from_f32(value)),
        _ => write(sources.out, offset, value),
    }
}

fn offset(plan: &Plan<'_>, input: usize, index: usize) -> usize {
    if plan.direct {
        index * plan.widths[input]
    } else {
        flat_offset(plan.shape, plan.strides[input], plan.bases[input], index)
    }
}

fn flat_offset(shape: &[usize], strides: &[isize], base: usize, index: usize) -> usize {
    if shape.is_empty() {
        return base;
    }

    let mut rest = index;
    let mut offset = base;
    for axis in (0..shape.len()).rev() {
        let dim = shape[axis].max(1);
        let coord = rest % dim;
        rest /= dim;
        offset = offset.wrapping_add_signed((coord as isize).wrapping_mul(strides[axis]));
    }

    offset
}

/// # Safety
/// `offset` addresses one initialized `T` in `pointer`'s allocation.
fn read<T: Copy>(pointer: *const u8, offset: usize) -> T {
    // SAFETY: the caller proved one initialized element at `offset`.
    unsafe { pointer.add(offset).cast::<T>().read_unaligned() }
}

/// # Safety
/// `offset` addresses one exclusive `T` slot in `pointer`.
fn write<T: Copy>(pointer: *mut u8, offset: usize, value: T) {
    // SAFETY: the caller proved one exclusive element slot at `offset`.
    unsafe { pointer.add(offset).cast::<T>().write_unaligned(value) }
}
