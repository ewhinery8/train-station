//! Lane-generic SIMD wrappers for elementwise tile bodies. `core::arch` only.

#![allow(clippy::too_many_arguments)]
/// Per-width comparison and active-lane mask.
pub(crate) trait LaneMask: Copy {
    /// Empty mask (no lanes set).
    #[cfg(any(test, target_arch = "x86", target_arch = "x86_64"))]
    fn none() -> Self;
    /// First `count` lanes set; `count` in `0..=WIDTH`.
    fn first_n(count: usize) -> Self;
    fn any(self) -> bool;
    fn and(self, other: Self) -> Self;
    fn or(self, other: Self) -> Self;
}

/// F32 SIMD register abstraction. Methods are `#[inline(always)]` so they compile
/// inside the caller's `#[target_feature]` region.
pub(crate) trait Lanes: Copy {
    type Mask: LaneMask;
    const WIDTH: usize;
    /// # Safety
    /// `ptr` addresses `WIDTH` initialized F32 values (possibly unaligned).
    // SAFETY: SIMD intrinsic on registers, or a pointer the caller proved covers this lane width.
    unsafe fn load(ptr: *const f32) -> Self;
    /// # Safety
    /// `ptr` addresses `WIDTH` exclusive F32 slots.
    // SAFETY: SIMD intrinsic on registers, or a pointer the caller proved covers this lane width.
    unsafe fn store(self, ptr: *mut f32);
    /// # Safety
    /// Active lanes of `mask` address initialized F32; inactive lanes must not
    /// be loaded from memory.
    // SAFETY: SIMD intrinsic on registers, or a pointer the caller proved covers this lane width.
    unsafe fn load_masked(ptr: *const f32, mask: Self::Mask) -> Self;
    /// # Safety
    /// Active lanes of `mask` address exclusive F32 slots; inactive lanes must
    /// not be stored.
    // SAFETY: SIMD intrinsic on registers, or a pointer the caller proved covers this lane width.
    unsafe fn store_masked(self, ptr: *mut f32, mask: Self::Mask);
    fn splat(value: f32) -> Self;
    fn add(self, rhs: Self) -> Self;
    fn sub(self, rhs: Self) -> Self;
    fn mul(self, rhs: Self) -> Self;
    fn div(self, rhs: Self) -> Self;
    fn sqrt(self) -> Self;
    /// One IEEE FMA rounding. AVX2 and AVX-512 use hardware FMA. Scalar and
    /// SSE2 emulate it with an f64 product, round-to-odd add, and f32 round.
    fn fma(self, mul: Self, add: Self) -> Self;
    fn abs(self) -> Self;
    fn neg(self) -> Self;
    /// Bitwise AND of each lane with the splat of `mask`.
    fn and_u32(self, mask: u32) -> Self;
    /// Bitwise OR of each lane with the splat of `mask`.
    fn or_u32(self, mask: u32) -> Self;
    /// Bitwise XOR of each lane with the splat of `mask`.
    fn xor_u32(self, mask: u32) -> Self;
    /// Reinterpret bits as i32, convert each lane to f32 (`cvtepi32_ps`).
    fn i32_bits_to_f32(self) -> Self;
    /// Truncate toward zero to i32 and reinterpret those bits as f32 pattern.
    /// NaN and out-of-range lanes give `i32::MIN` (`cvttps2dq`).
    fn trunc_to_i32_bits(self) -> Self;
    /// Integer add on the bit patterns (`paddd`), then reinterpret as f32.
    fn add_i32_bits(self, rhs: Self) -> Self;
    /// Logical right shift of each lane's bit pattern by `imm` (0..31).
    fn shr_u32(self, imm: i32) -> Self;
    /// Logical left shift of each lane's bit pattern by `imm` (0..31).
    fn shl_u32(self, imm: i32) -> Self;
    fn cmpeq(self, rhs: Self) -> Self::Mask;
    fn cmpne(self, rhs: Self) -> Self::Mask;
    fn cmplt(self, rhs: Self) -> Self::Mask;
    fn cmple(self, rhs: Self) -> Self::Mask;
    fn cmpgt(self, rhs: Self) -> Self::Mask;
    fn cmpge(self, rhs: Self) -> Self::Mask;
    fn select(mask: Self::Mask, if_true: Self, if_false: Self) -> Self;
    fn to_bits(self) -> Self::Bits;
    fn from_bits(bits: Self::Bits) -> Self;
    type Bits: Copy;
    /// Nearest integer, ties to even (`roundps` immediate 0). Keeps ±0, ±Inf
    /// and quiets NaN, bitwise equal on every width.
    fn round(self) -> Self;
    /// Toward zero (`roundps` immediate 3), same edge cases as [`Lanes::round`].
    fn trunc(self) -> Self;
    /// Evaluate `body` in f64 on every lane and round each result to f32 once.
    ///
    /// The register is widened half by half (the scalar lane has one half), so
    /// the arithmetic is packed f64 on the register's own ISA.
    fn map_wide<B: WideUnary>(self, body: B) -> Self;
    /// [`Lanes::map_wide`] over two registers, lane by lane.
    fn map_wide_pair<B: WideBinary>(self, other: Self, body: B) -> Self;
    /// [`Lanes::map_wide`] over three registers, lane by lane.
    fn map_wide_triple<B: WideTernary>(self, second: Self, third: Self, body: B) -> Self;
    /// Pack compare mask to canonical Bool bytes (0/1) at `out` for active lanes.
    ///
    /// # Safety
    /// `out` has `WIDTH` exclusive u8 slots; only active `mask` lanes are written
    /// when `active` is narrower than `WIDTH`.
    // SAFETY: SIMD intrinsic on registers, or a pointer the caller proved covers this lane width.
    unsafe fn store_bool_mask(mask: Self::Mask, out: *mut u8, active: Self::Mask);
}

/// Every F32 with magnitude at least `2^23` is an integer.
pub(crate) const TWO_POW_23: f32 = 8_388_608.0;
const TWO_POW_31: f32 = 2_147_483_648.0;
/// F32 quiet-NaN bit; `roundps` quiets a signaling NaN.
pub(crate) const QUIET_NAN_BIT: u32 = 0x0040_0000;

/// `roundps` result for an input with `|x| >= 2^23`, infinite or NaN.
#[inline(always)]
fn integral_passthrough(x: f32) -> f32 {
    if x.is_nan() {
        f32::from_bits(x.to_bits() | QUIET_NAN_BIT)
    } else {
        x
    }
}

/// Bit-exact f32 FMA. The f32 product is exact in f64. The sum is rounded to
/// odd, then to f32, so scalar hosts match AVX2 `vfmadd` without calling `fmaf`.
/// Outlined: inlining the round-to-odd branches into every transcendental makes
/// LLVM's loop vectorizer fail to finish.
#[inline(never)]
pub(crate) fn f32_fma(factor: f32, mul: f32, add: f32) -> f32 {
    let product = f64::from(factor) * f64::from(mul);
    let addend = f64::from(add);
    let sum = product + addend;
    let intermediate = sum - product;
    let error = (addend - intermediate) + (product - (sum - intermediate));

    round_to_odd(sum, error) as f32
}

#[inline(always)]
fn round_to_odd(sum: f64, error: f64) -> f64 {
    if error == 0.0 || !sum.is_finite() {
        return sum;
    }

    let bits = sum.to_bits();
    if bits & 1 != 0 {
        return sum;
    }

    let negative = bits >> 63 != 0;
    let toward_positive = error > 0.0;

    let adjusted = match (negative, toward_positive) {
        (false, true) => bits + 1,
        (false, false) => {
            if bits == 0 {
                0x8000_0000_0000_0001
            } else {
                bits - 1
            }
        }
        (true, true) => {
            if bits == 0x8000_0000_0000_0000 {
                1
            } else {
                bits - 1
            }
        }
        (true, false) => bits + 1,
    };

    f64::from_bits(adjusted)
}

/// Scalar lane. Used for strided walks and ISA tails without maskload.
#[derive(Clone, Copy)]
#[repr(transparent)]
pub(crate) struct F32x1(f32);
#[derive(Clone, Copy)]
#[repr(transparent)]
pub(crate) struct F32x1Mask(bool);
impl LaneMask for F32x1Mask {
    #[cfg(any(test, target_arch = "x86", target_arch = "x86_64"))]
    #[inline(always)]
    fn none() -> Self {
        Self(false)
    }

    #[inline(always)]
    fn first_n(count: usize) -> Self {
        Self(count > 0)
    }

    #[inline(always)]
    fn any(self) -> bool {
        self.0
    }

    #[inline(always)]
    fn and(self, other: Self) -> Self {
        Self(self.0 & other.0)
    }

    #[inline(always)]
    fn or(self, other: Self) -> Self {
        Self(self.0 | other.0)
    }
}

impl Lanes for F32x1 {
    type Mask = F32x1Mask;
    type Bits = u32;
    const WIDTH: usize = 1;
    /// # Safety
    /// `ptr` addresses `WIDTH` initialized elements (possibly unaligned).
    #[inline(always)]
    unsafe fn load(ptr: *const f32) -> Self {
        // SAFETY: caller proved one initialized f32; byte-offset views may be unaligned.
        unsafe { Self(ptr.read_unaligned()) }
    }

    /// # Safety
    /// `ptr` addresses `WIDTH` exclusive element slots.
    #[inline(always)]
    unsafe fn store(self, ptr: *mut f32) {
        // SAFETY: caller proved one exclusive f32 slot; alignment is not required.
        unsafe { ptr.write_unaligned(self.0) }
    }

    /// # Safety
    /// Active lanes of `mask` address initialized elements; inactive lanes are not loaded.
    #[inline(always)]
    unsafe fn load_masked(ptr: *const f32, mask: Self::Mask) -> Self {
        if mask.0 {
            // SAFETY: active lane is an initialized f32.
            unsafe { Self::load(ptr) }
        } else {
            Self(0.0)
        }
    }

    /// # Safety
    /// Active lanes of `mask` address exclusive element slots; inactive lanes are not stored.
    #[inline(always)]
    unsafe fn store_masked(self, ptr: *mut f32, mask: Self::Mask) {
        if mask.0 {
            // SAFETY: active lane is an exclusive f32 slot.
            unsafe { self.store(ptr) }
        }
    }

    #[inline(always)]
    fn splat(value: f32) -> Self {
        Self(value)
    }

    #[inline(always)]
    fn add(self, rhs: Self) -> Self {
        Self(self.0 + rhs.0)
    }

    #[inline(always)]
    fn sub(self, rhs: Self) -> Self {
        Self(self.0 - rhs.0)
    }

    #[inline(always)]
    fn mul(self, rhs: Self) -> Self {
        Self(self.0 * rhs.0)
    }

    #[inline(always)]
    fn div(self, rhs: Self) -> Self {
        Self(self.0 / rhs.0)
    }

    #[inline(always)]
    fn sqrt(self) -> Self {
        Self(self.0.sqrt())
    }

    #[inline(always)]
    fn fma(self, mul: Self, add: Self) -> Self {
        Self(f32_fma(self.0, mul.0, add.0))
    }

    #[inline(always)]
    fn abs(self) -> Self {
        Self(self.0.abs())
    }

    #[inline(always)]
    fn neg(self) -> Self {
        Self(-self.0)
    }

    #[inline(always)]
    fn and_u32(self, mask: u32) -> Self {
        Self(f32::from_bits(self.0.to_bits() & mask))
    }

    #[inline(always)]
    fn or_u32(self, mask: u32) -> Self {
        Self(f32::from_bits(self.0.to_bits() | mask))
    }

    #[inline(always)]
    fn xor_u32(self, mask: u32) -> Self {
        Self(f32::from_bits(self.0.to_bits() ^ mask))
    }

    #[inline(always)]
    fn i32_bits_to_f32(self) -> Self {
        Self(self.0.to_bits() as i32 as f32)
    }

    /// `cvttps2dq`: NaN and values outside `[-2^31, 2^31)` give `i32::MIN`.
    #[inline(always)]
    fn trunc_to_i32_bits(self) -> Self {
        let x = self.0;
        let bits = if x.abs() < TWO_POW_31 {
            x as i32
        } else {
            i32::MIN
        };

        Self(f32::from_bits(bits as u32))
    }

    #[inline(always)]
    fn add_i32_bits(self, rhs: Self) -> Self {
        Self(f32::from_bits(
            self.0.to_bits().wrapping_add(rhs.0.to_bits()),
        ))
    }

    #[inline(always)]
    fn shr_u32(self, imm: i32) -> Self {
        Self(f32::from_bits(self.0.to_bits() >> (imm as u32)))
    }

    #[inline(always)]
    fn shl_u32(self, imm: i32) -> Self {
        Self(f32::from_bits(self.0.to_bits() << (imm as u32)))
    }

    #[inline(always)]
    fn cmpeq(self, rhs: Self) -> Self::Mask {
        F32x1Mask(self.0 == rhs.0)
    }

    #[inline(always)]
    fn cmpne(self, rhs: Self) -> Self::Mask {
        F32x1Mask(self.0 != rhs.0)
    }

    #[inline(always)]
    fn cmplt(self, rhs: Self) -> Self::Mask {
        F32x1Mask(self.0 < rhs.0)
    }

    #[inline(always)]
    fn cmple(self, rhs: Self) -> Self::Mask {
        F32x1Mask(self.0 <= rhs.0)
    }

    #[inline(always)]
    fn cmpgt(self, rhs: Self) -> Self::Mask {
        F32x1Mask(self.0 > rhs.0)
    }

    #[inline(always)]
    fn cmpge(self, rhs: Self) -> Self::Mask {
        F32x1Mask(self.0 >= rhs.0)
    }

    #[inline(always)]
    fn select(mask: Self::Mask, if_true: Self, if_false: Self) -> Self {
        if mask.0 { if_true } else { if_false }
    }

    #[inline(always)]
    fn to_bits(self) -> u32 {
        self.0.to_bits()
    }

    #[inline(always)]
    fn from_bits(bits: u32) -> Self {
        Self(f32::from_bits(bits))
    }

    #[inline(always)]
    fn round(self) -> Self {
        let x = self.0;
        let magnitude = x.abs();

        if magnitude < TWO_POW_23 {
            Self(((magnitude + TWO_POW_23) - TWO_POW_23).copysign(x))
        } else {
            Self(integral_passthrough(x))
        }
    }

    #[inline(always)]
    fn trunc(self) -> Self {
        let x = self.0;
        if x.abs() < TWO_POW_23 {
            Self(((x as i32) as f32).copysign(x))
        } else {
            Self(integral_passthrough(x))
        }
    }

    #[inline(always)]
    fn map_wide<B: WideUnary>(self, body: B) -> Self {
        Self(body.apply(F64x1(f64::from(self.0))).0 as f32)
    }

    #[inline(always)]
    fn map_wide_pair<B: WideBinary>(self, other: Self, body: B) -> Self {
        let each = body.apply(F64x1(f64::from(self.0)), F64x1(f64::from(other.0)));
        Self(each.0 as f32)
    }

    #[inline(always)]
    fn map_wide_triple<B: WideTernary>(self, second: Self, third: Self, body: B) -> Self {
        let each = body.apply(
            F64x1(f64::from(self.0)),
            F64x1(f64::from(second.0)),
            F64x1(f64::from(third.0)),
        );
        Self(each.0 as f32)
    }

    /// # Safety
    /// `out` has `WIDTH` exclusive u8 slots; only active `mask` lanes are written when `active` is
    /// narrower than `WIDTH`.
    #[inline(always)]
    unsafe fn store_bool_mask(mask: Self::Mask, out: *mut u8, active: Self::Mask) {
        if active.0 {
            // SAFETY: active lane is an exclusive u8.
            unsafe { out.write(u8::from(mask.0)) }
        }
    }
}

/// Byte SIMD for Bool logical ops (canonical 0/1 bytes).
pub(crate) trait ByteLanes: Copy {
    const WIDTH: usize;
    /// # Safety
    /// `ptr` addresses `WIDTH` initialized bytes.
    // SAFETY: SIMD intrinsic on registers, or a pointer the caller proved covers this lane width.
    unsafe fn load(ptr: *const u8) -> Self;
    /// # Safety
    /// `ptr` addresses `WIDTH` exclusive bytes.
    // SAFETY: SIMD intrinsic on registers, or a pointer the caller proved covers this lane width.
    unsafe fn store(self, ptr: *mut u8);
    fn bit_and(self, rhs: Self) -> Self;
    fn bit_or(self, rhs: Self) -> Self;
    fn bit_xor(self, rhs: Self) -> Self;
    fn splat(value: u8) -> Self;
}

#[derive(Clone, Copy)]
#[repr(transparent)]
pub(crate) struct U8x1(u8);
impl U8x1 {
    #[inline(always)]
    pub(crate) const fn from_byte(value: u8) -> Self {
        Self(value)
    }

    #[inline(always)]
    pub(crate) const fn byte(self) -> u8 {
        self.0
    }
}

impl ByteLanes for U8x1 {
    const WIDTH: usize = 1;
    /// # Safety
    /// `ptr` addresses `WIDTH` initialized bytes.
    #[inline(always)]
    unsafe fn load(ptr: *const u8) -> Self {
        // SAFETY: caller proved one initialized byte.
        unsafe { Self(ptr.read()) }
    }

    /// # Safety
    /// `ptr` addresses `WIDTH` exclusive bytes.
    #[inline(always)]
    unsafe fn store(self, ptr: *mut u8) {
        // SAFETY: caller proved one exclusive byte.
        unsafe { ptr.write(self.0) }
    }

    #[inline(always)]
    fn bit_and(self, rhs: Self) -> Self {
        Self(self.0 & rhs.0)
    }

    #[inline(always)]
    fn bit_or(self, rhs: Self) -> Self {
        Self(self.0 | rhs.0)
    }

    #[inline(always)]
    fn bit_xor(self, rhs: Self) -> Self {
        Self(self.0 ^ rhs.0)
    }

    #[inline(always)]
    fn splat(value: u8) -> Self {
        Self(value)
    }
}

/// Scratch for building an AVX2 integer mask from the first `n` lanes (n ≤ 8).
#[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
#[inline(always)]
pub(crate) fn avx2_tail_mask_bits(n: usize) -> [i32; 8] {
    [
        if n > 0 { -1 } else { 0 },
        if n > 1 { -1 } else { 0 },
        if n > 2 { -1 } else { 0 },
        if n > 3 { -1 } else { 0 },
        if n > 4 { -1 } else { 0 },
        if n > 5 { -1 } else { 0 },
        if n > 6 { -1 } else { 0 },
        if n > 7 { -1 } else { 0 },
    ]
}

#[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
pub(crate) use self::avx2::F32x8;
#[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
pub(crate) use self::avx512::F32x16;
#[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
pub(crate) use self::bytes::{U8x16, U8x32, U8x64};
#[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
pub(crate) use self::f64_avx2::F64x4;
#[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
pub(crate) use self::f64_avx512::F64x8;
#[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
pub(crate) use self::f64_sse::F64x2;
#[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
pub(crate) use self::sse::F32x4;
pub(crate) use self::wide::{F64x1, WideBinary, WideLanes, WideTernary, WideUnary, trunc_wide};
#[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
pub(super) mod avx2;
#[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
pub(super) mod avx512;
#[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
pub(super) mod bytes;
pub(super) mod double;
#[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
pub(super) mod f64_avx2;
#[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
pub(super) mod f64_avx512;
#[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
pub(super) mod f64_sse;
pub(crate) mod fold;
#[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
pub(super) mod fold_x86;
pub(super) mod half;
#[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
pub(super) mod sse;
pub(super) mod wide;
