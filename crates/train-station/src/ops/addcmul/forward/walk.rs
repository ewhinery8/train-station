//! One-pass scalar `self + (value * t1) * t2`.
//!
//! Half and BF16 widen to f32, multiply by the f32 coefficient (not the coefficient rounded to
//! the half), and narrow once on store. Wider floats, integers and complex values round each
//! multiply and the add in the output dtype. Integers wrap to the output width after each
//! multiply and the add. No FMA and no quiet-NaN repair.

#![allow(
    clippy::too_many_arguments,
    reason = "the scalar walk threads sources, the plan and the element index"
)]

use crate::dtype::{Bf16, C64, C128, F16, NumericKind};
use crate::ops::addcmul::scalar::AddcmulScalar;

/// Pointers and dtypes for one fused pass. `kinds` is self, t1, t2, output.
#[derive(Clone, Copy)]
pub(in crate::ops::addcmul) struct Sources {
    pub inputs: [*const u8; 3],
    pub out: *mut u8,
    pub kinds: [NumericKind; 4],
    pub value: AddcmulScalar,
    pub out_width: usize,
}

// SAFETY: the launch joins before return, and each rank writes a disjoint index range.
unsafe impl Send for Sources {}
// SAFETY: workers read the inputs and write disjoint output elements.
unsafe impl Sync for Sources {}

/// Strides for a scalar index walk. `direct` is a contiguous same-shape offset-zero span.
pub(in crate::ops::addcmul) struct Plan<'a> {
    pub shape: &'a [usize],
    pub strides: [&'a [isize]; 3],
    pub bases: [usize; 3],
    pub widths: [usize; 3],
    pub direct: bool,
}

pub(in crate::ops::addcmul) fn write_range(
    sources: Sources,
    plan: &Plan<'_>,
    start: usize,
    end: usize,
) {
    if matches!(
        sources.kinds[3],
        NumericKind::F32 | NumericKind::F16 | NumericKind::Bf16
    ) {
        write_f32(sources, plan, start, end);
    } else if sources.kinds[3] == NumericKind::F64 {
        write_f64(sources, plan, start, end);
    } else if sources.kinds[3] == NumericKind::C64 {
        write_c64(sources, plan, start, end);
    } else if sources.kinds[3] == NumericKind::C128 {
        write_c128(sources, plan, start, end);
    } else if is_unsigned(sources.kinds[3]) {
        write_unsigned(sources, plan, start, end);
    } else if sources.kinds[3] != NumericKind::Bool {
        write_signed(sources, plan, start, end);
    }
}

fn write_f32(sources: Sources, plan: &Plan<'_>, start: usize, end: usize) {
    let coeff = sources.value.coeff_f32();
    for index in start..end {
        let product =
            (coeff * load_f32(sources, plan, 1, index)) * load_f32(sources, plan, 2, index);
        store_f32(sources, index, load_f32(sources, plan, 0, index) + product);
    }
}

fn write_f64(sources: Sources, plan: &Plan<'_>, start: usize, end: usize) {
    let coeff = sources.value.coeff_f64();
    for index in start..end {
        let product =
            (coeff * load_f64(sources, plan, 1, index)) * load_f64(sources, plan, 2, index);
        store_real(sources, index, load_f64(sources, plan, 0, index) + product);
    }
}

fn write_c64(sources: Sources, plan: &Plan<'_>, start: usize, end: usize) {
    let coeff = sources.value.coeff_c64();
    for index in start..end {
        let product =
            (coeff * load_c64(sources, plan, 1, index)) * load_c64(sources, plan, 2, index);
        store_c64(sources, index, load_c64(sources, plan, 0, index) + product);
    }
}

fn write_c128(sources: Sources, plan: &Plan<'_>, start: usize, end: usize) {
    let coeff = sources.value.coeff_c128();
    for index in start..end {
        let product =
            (coeff * load_c128(sources, plan, 1, index)) * load_c128(sources, plan, 2, index);
        store_c128(sources, index, load_c128(sources, plan, 0, index) + product);
    }
}

fn write_signed(sources: Sources, plan: &Plan<'_>, start: usize, end: usize) {
    let bits = sources.kinds[3].bits();
    let coeff = sources.value.coeff_i128();
    for index in start..end {
        let first = wrap_i(coeff.wrapping_mul(load_i128(sources, plan, 1, index)), bits);
        let second = wrap_i(first.wrapping_mul(load_i128(sources, plan, 2, index)), bits);
        let sum = wrap_i(
            load_i128(sources, plan, 0, index).wrapping_add(second),
            bits,
        );

        store_i128(sources, index, sum);
    }
}

fn write_unsigned(sources: Sources, plan: &Plan<'_>, start: usize, end: usize) {
    let bits = sources.kinds[3].bits();
    let coeff = sources.value.coeff_i128() as u128;
    for index in start..end {
        let first = wrap_u(coeff.wrapping_mul(load_u128(sources, plan, 1, index)), bits);
        let second = wrap_u(first.wrapping_mul(load_u128(sources, plan, 2, index)), bits);
        let sum = wrap_u(
            load_u128(sources, plan, 0, index).wrapping_add(second),
            bits,
        );

        store_u128(sources, index, sum);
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
        NumericKind::Bool => f32::from(read::<u8>(pointer, offset) != 0),
        NumericKind::C64 => read::<C64>(pointer, offset).re,
        NumericKind::C128 => read::<C128>(pointer, offset).re as f32,
        kind if is_unsigned(kind) => load_unsigned_bits(kind, pointer, offset) as f32,
        kind => load_signed_bits(kind, pointer, offset) as f32,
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
        NumericKind::Bool => f64::from(read::<u8>(pointer, offset) != 0),
        NumericKind::C64 => f64::from(read::<C64>(pointer, offset).re),
        NumericKind::C128 => read::<C128>(pointer, offset).re,
        kind if is_unsigned(kind) => load_unsigned_bits(kind, pointer, offset) as f64,
        kind => load_signed_bits(kind, pointer, offset) as f64,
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

fn load_i128(sources: Sources, plan: &Plan<'_>, input: usize, index: usize) -> i128 {
    let offset = offset(plan, input, index);
    let kind = sources.kinds[input];
    if is_unsigned(kind) {
        load_unsigned_bits(kind, sources.inputs[input], offset) as i128
    } else {
        load_signed_bits(kind, sources.inputs[input], offset)
    }
}

fn load_u128(sources: Sources, plan: &Plan<'_>, input: usize, index: usize) -> u128 {
    let offset = offset(plan, input, index);
    let kind = sources.kinds[input];
    if is_unsigned(kind) || kind == NumericKind::Bool {
        load_unsigned_bits(kind, sources.inputs[input], offset)
    } else {
        load_signed_bits(kind, sources.inputs[input], offset) as u128
    }
}

fn load_signed_bits(kind: NumericKind, pointer: *const u8, offset: usize) -> i128 {
    match kind {
        NumericKind::I8 => i128::from(read::<i8>(pointer, offset)),
        NumericKind::I16 => i128::from(read::<i16>(pointer, offset)),
        NumericKind::I32 => i128::from(read::<i32>(pointer, offset)),
        NumericKind::I64 => i128::from(read::<i64>(pointer, offset)),
        NumericKind::I128 => read::<i128>(pointer, offset),
        NumericKind::Bool => i128::from(read::<u8>(pointer, offset) != 0),
        _ => 0,
    }
}

fn load_unsigned_bits(kind: NumericKind, pointer: *const u8, offset: usize) -> u128 {
    match kind {
        NumericKind::U8 | NumericKind::Bool => u128::from(read::<u8>(pointer, offset)),
        NumericKind::U16 => u128::from(read::<u16>(pointer, offset)),
        NumericKind::U32 => u128::from(read::<u32>(pointer, offset)),
        NumericKind::U64 => u128::from(read::<u64>(pointer, offset)),
        NumericKind::U128 => read::<u128>(pointer, offset),
        _ => 0,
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

fn store_real(sources: Sources, index: usize, value: f64) {
    write(sources.out, index * sources.out_width, value);
}

fn store_c64(sources: Sources, index: usize, value: C64) {
    write(sources.out, index * sources.out_width, value);
}

fn store_c128(sources: Sources, index: usize, value: C128) {
    write(sources.out, index * sources.out_width, value);
}

fn store_i128(sources: Sources, index: usize, value: i128) {
    let offset = index * sources.out_width;
    match sources.kinds[3] {
        NumericKind::I8 => write(sources.out, offset, value as i8),
        NumericKind::I16 => write(sources.out, offset, value as i16),
        NumericKind::I32 => write(sources.out, offset, value as i32),
        NumericKind::I64 => write(sources.out, offset, value as i64),
        _ => write(sources.out, offset, value),
    }
}

fn store_u128(sources: Sources, index: usize, value: u128) {
    let offset = index * sources.out_width;
    match sources.kinds[3] {
        NumericKind::U8 => write(sources.out, offset, value as u8),
        NumericKind::U16 => write(sources.out, offset, value as u16),
        NumericKind::U32 => write(sources.out, offset, value as u32),
        NumericKind::U64 => write(sources.out, offset, value as u64),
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

pub(in crate::ops::addcmul) fn flat_offset(
    shape: &[usize],
    strides: &[isize],
    base: usize,
    index: usize,
) -> usize {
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

fn wrap_i(value: i128, bits: u32) -> i128 {
    if bits >= 128 {
        value
    } else {
        value.wrapping_shl(128 - bits).wrapping_shr(128 - bits)
    }
}

fn wrap_u(value: u128, bits: u32) -> u128 {
    if bits >= 128 {
        value
    } else {
        value & ((1u128 << bits) - 1)
    }
}

const fn is_unsigned(kind: NumericKind) -> bool {
    matches!(
        kind,
        NumericKind::U8
            | NumericKind::U16
            | NumericKind::U32
            | NumericKind::U64
            | NumericKind::U128
    )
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
