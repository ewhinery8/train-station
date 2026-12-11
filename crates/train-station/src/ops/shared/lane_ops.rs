//! Element-generic lane abstraction for elementwise tile bodies.
//!
//! [`Lanes`] stays the F32 register contract. [`LaneOps`] is the contract the
//! element-generic drivers use: every [`Lanes`] type implements it through one
//! `#[inline(always)]` blanket impl that delegates to the F32 methods, and the
//! F64 registers implement it directly. A body written once as a generic over
//! [`LaneOps`] therefore instantiates for both element types, and an F64 value
//! can never reach an F32 register because [`LaneOps::Elem`] types the pointers.
//!
//! A module imports exactly one of [`Lanes`] and [`LaneOps`]: both are
//! implemented by the F32 registers and both name `add`, `splat`, and so on.

#![allow(clippy::too_many_arguments)]

use super::lanes::{F32x1, F64x1, LaneMask, Lanes, QUIET_NAN_BIT};
#[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
use super::lanes::{F32x4, F32x8, F32x16, F64x2, F64x4, F64x8};
use crate::dtype::Element;
use crate::ops::shared::bodies::{BinaryBody, TernaryBody, UnaryBody};

pub(crate) use super::lanes::half::round_lanes;

/// Quiet-NaN bit of an F64.
pub(crate) const QUIET_NAN_BIT_F64: u64 = 0x0008_0000_0000_0000;
/// Default NaN the hardware produces for an invalid F32 operation.
const DEFAULT_NAN_F32: u32 = 0xffc0_0000;
/// Default NaN the hardware produces for an invalid F64 operation.
pub(crate) const DEFAULT_NAN_F64: u64 = 0xfff8_0000_0000_0000;

/// A floating element type the lane drivers can walk: its width, constants and
/// the register type of each ISA.
pub(crate) trait LaneElement: Element {
    const BYTES: usize;
    const TWO: Self;
    /// One element per register: strided walks and tails without a vector.
    type Scalar: LaneOps<Elem = Self>;
    #[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
    type Sse: LaneOps<Elem = Self>;
    #[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
    type Avx2: LaneOps<Elem = Self>;
    #[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
    type Avx512: LaneOps<Elem = Self>;
}

impl LaneElement for f32 {
    const BYTES: usize = 4;
    const TWO: Self = 2.0;
    type Scalar = F32x1;
    #[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
    type Sse = F32x4;
    #[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
    type Avx2 = F32x8;
    #[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
    type Avx512 = F32x16;
}

impl LaneElement for f64 {
    const BYTES: usize = 8;
    const TWO: Self = 2.0;
    type Scalar = F64x1;
    #[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
    type Sse = F64x2;
    #[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
    type Avx2 = F64x4;
    #[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
    type Avx512 = F64x8;
}

/// Floating SIMD register of [`LaneOps::Elem`] values. Methods are
/// `#[inline(always)]` so they compile inside the caller's `#[target_feature]`
/// region.
pub(crate) trait LaneOps: Copy {
    type Elem: LaneElement;
    type Mask: LaneMask;
    const WIDTH: usize;
    /// # Safety
    /// `ptr` addresses `WIDTH` initialized elements (possibly unaligned).
    // SAFETY: SIMD intrinsic on registers, or a pointer the caller proved covers this lane width.
    unsafe fn load(ptr: *const Self::Elem) -> Self;
    /// # Safety
    /// `ptr` addresses `WIDTH` exclusive element slots.
    // SAFETY: SIMD intrinsic on registers, or a pointer the caller proved covers this lane width.
    unsafe fn store(self, ptr: *mut Self::Elem);
    /// # Safety
    /// Active lanes of `mask` address initialized elements; inactive lanes are not loaded.
    // SAFETY: SIMD intrinsic on registers, or a pointer the caller proved covers this lane width.
    unsafe fn load_masked(ptr: *const Self::Elem, mask: Self::Mask) -> Self;
    /// # Safety
    /// Active lanes of `mask` address exclusive element slots; inactive lanes are not stored.
    // SAFETY: SIMD intrinsic on registers, or a pointer the caller proved covers this lane width.
    unsafe fn store_masked(self, ptr: *mut Self::Elem, mask: Self::Mask);
    fn splat(value: Self::Elem) -> Self;
    fn add(self, rhs: Self) -> Self;
    fn sub(self, rhs: Self) -> Self;
    fn mul(self, rhs: Self) -> Self;
    fn div(self, rhs: Self) -> Self;
    fn neg(self) -> Self;
    /// Each lane's sign bit cleared (a NaN keeps its payload and loses its sign).
    fn abs(self) -> Self;
    /// Each lane rounded toward zero (`-0.5` gives `-0`); a NaN, an infinity and a zero pass through.
    fn trunc_toward_zero(self) -> Self;
    /// Ordered equality: a NaN lane is clear.
    fn cmpeq(self, rhs: Self) -> Self::Mask;
    /// Unordered not-equal: a NaN lane is set, so `x.cmpne(x)` is the NaN mask.
    fn cmpne(self, rhs: Self) -> Self::Mask;
    fn select(mask: Self::Mask, if_true: Self, if_false: Self) -> Self;
    /// Each lane with its quiet-NaN bit set (a NaN keeps its sign and payload).
    fn quieted(self) -> Self;
    /// The negative quiet NaN an invalid operation produces on x86.
    fn default_nan() -> Self;
    /// Body hook: the body's formula for this element type.
    fn run_binary<B: BinaryBody>(body: B, left: Self, right: Self) -> Self;
    fn run_unary<B: UnaryBody>(body: B, input: Self) -> Self;
    fn run_unary_pair<B: UnaryBody>(body: B, left: Self, right: Self) -> (Self, Self);
    fn run_ternary<B: TernaryBody>(body: B, seed: Self, left: Self, right: Self) -> Self;
}

/// F64 registers that compare lane by lane and write the result as Bool bytes: the form a
/// comparison body takes on 8-byte elements. `cmpeq` and `cmpne` come from [`LaneOps`]; every
/// ordered compare leaves a lane clear when either operand is NaN.
pub(crate) trait CompareLanes: LaneOps<Elem = f64> {
    fn cmplt(self, rhs: Self) -> Self::Mask;
    fn cmple(self, rhs: Self) -> Self::Mask;
    fn cmpgt(self, rhs: Self) -> Self::Mask;
    fn cmpge(self, rhs: Self) -> Self::Mask;
    /// Writes every lane of `mask` as a Bool byte (0 or 1) at `out`.
    ///
    /// # Safety
    /// `out` addresses `WIDTH` exclusive bytes.
    // SAFETY: the caller proved `WIDTH` exclusive output bytes.
    unsafe fn store_bool_mask(mask: Self::Mask, out: *mut u8);
}

/// Writes the low `N` bits of `bits` as `N` Bool bytes (0 or 1) at `out`, lane 0 first.
///
/// # Safety
/// `out` addresses `N` exclusive bytes, and `N` is at most 8.
#[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
#[inline(always)]
// SAFETY: the caller proved `N` exclusive output bytes.
pub(super) unsafe fn store_bits_as_bools<const N: usize>(bits: u32, out: *mut u8) {
    let mut word = 0u64;
    let mut lane = 0;
    while lane < N {
        word |= u64::from((bits >> lane) & 1) << (8 * lane);
        lane += 1;
    }

    let bytes = word.to_le_bytes();
    // SAFETY: `N` exclusive output bytes; `bytes` holds eight.
    unsafe { out.copy_from_nonoverlapping(bytes.as_ptr(), N) };
}

/// The canonical NaN of an IEEE binary primitive: each NaN lane of `result` becomes the first NaN
/// input in logical `(left, right)` order with its sign and payload and the quiet bit set, or the
/// default NaN when neither input is NaN (zero times infinity, infinity minus infinity). The
/// hardware picks a NaN payload by operand slot, which the compiler may swap for a commutative
/// operation, so ISAs and layouts only agree bitwise through this rule.
#[inline(always)]
pub(crate) fn repair_nan<L: LaneOps>(inputs: (L, L), result: L, output_nan: L::Mask) -> L {
    let (left, right) = inputs;
    let right_nan = L::select(right.cmpne(right), right.quieted(), L::default_nan());
    let replacement = L::select(left.cmpne(left), left.quieted(), right_nan);
    L::select(output_nan, replacement, result)
}

/// `result` with [`repair_nan`] applied when any lane is NaN; the finite path is one compare and
/// one branch.
#[inline(always)]
pub(crate) fn canonical_nan<L: LaneOps>(inputs: (L, L), result: L) -> L {
    let output_nan = result.cmpne(result);

    if !output_nan.any() {
        return result;
    }

    repair_nan(inputs, result, output_nan)
}

/// `left + right` with [`canonical_nan`], in the scalar register.
#[inline(always)]
pub(crate) fn canonical_add<T: LaneElement>(left: T, right: T) -> T {
    scalar_canonical(left, right, |left, right| left.add(right))
}

/// `left * right` with [`canonical_nan`], in the scalar register.
#[inline(always)]
pub(crate) fn canonical_mul<T: LaneElement>(left: T, right: T) -> T {
    scalar_canonical(left, right, |left, right| left.mul(right))
}

#[inline(always)]
fn scalar_canonical<T: LaneElement>(
    left: T,
    right: T,
    primitive: impl Fn(T::Scalar, T::Scalar) -> T::Scalar,
) -> T {
    let lanes = (T::Scalar::splat(left), T::Scalar::splat(right));
    let mut output = left;
    // SAFETY: `output` is one exclusive element slot.
    unsafe { canonical_nan(lanes, primitive(lanes.0, lanes.1)).store(&mut output) };
    output
}

/// Finite and infinite lanes keep `computed`. A NaN input or result is replaced
/// by `scalar`, because a vector mul or div may quiet a different payload than
/// the same scalar operator.
#[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
#[inline(always)]
pub(crate) fn scalar_nan_lanes<L: LaneOps>(
    inputs: L,
    computed: L,
    scalar: impl Fn(L::Elem) -> L::Elem,
) -> L
where
    L::Elem: ScalarNan,
{
    let unusual = inputs.cmpne(inputs).or(computed.cmpne(computed));

    if !unusual.any() {
        return computed;
    }

    debug_assert!(L::WIDTH <= 16);
    let mut input_lanes = [L::Elem::lane_zero(); 16];
    let mut output_lanes = [L::Elem::lane_zero(); 16];

    // SAFETY: the local arrays cover every supported register width.
    unsafe {
        inputs.store(input_lanes.as_mut_ptr());
        computed.store(output_lanes.as_mut_ptr());
    }

    for (input, output) in input_lanes
        .iter()
        .zip(output_lanes.iter_mut())
        .take(L::WIDTH)
    {
        if input.is_lane_nan() || output.is_lane_nan() {
            *output = scalar(*input);
        }
    }

    // SAFETY: every lane of the local array is initialized.
    unsafe { L::load(output_lanes.as_ptr()) }
}

/// `f32` and `f64` NaN test used by `scalar_nan_lanes`.
pub(crate) trait ScalarNan: Copy {
    #[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
    fn lane_zero() -> Self;
    #[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
    fn is_lane_nan(self) -> bool;
}

impl ScalarNan for f32 {
    #[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
    #[inline(always)]
    fn lane_zero() -> Self {
        0.0
    }

    #[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
    #[inline(always)]
    fn is_lane_nan(self) -> bool {
        self.is_nan()
    }
}

impl ScalarNan for f64 {
    #[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
    #[inline(always)]
    fn lane_zero() -> Self {
        0.0
    }

    #[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
    #[inline(always)]
    fn is_lane_nan(self) -> bool {
        self.is_nan()
    }
}

/// ATen's `(0 < x) - (x < 0)` on F64 registers: `+1`, `-1`, and `+0` for a zero (either sign) and
/// a NaN. Built from equality masks, which the F64 registers share with the F32 ones.
#[inline(always)]
pub(crate) fn sign_f64<L: LaneOps<Elem = f64>>(input: L) -> L {
    let zero = L::splat(0.0);
    let is_nonzero_number = input.cmpne(zero).and(input.cmpeq(input));
    // A nonzero number is positive exactly when it equals its magnitude.
    let direction = L::select(input.cmpeq(input.abs()), L::splat(1.0), L::splat(-1.0));
    L::select(is_nonzero_number, direction, zero)
}

impl<L: Lanes> LaneOps for L {
    type Elem = f32;
    type Mask = <L as Lanes>::Mask;
    const WIDTH: usize = <L as Lanes>::WIDTH;
    /// # Safety
    /// `ptr` addresses `WIDTH` initialized elements (possibly unaligned).
    #[inline(always)]
    unsafe fn load(ptr: *const f32) -> Self {
        // SAFETY: the caller proved `WIDTH` initialized f32 values.
        unsafe { <L as Lanes>::load(ptr) }
    }

    /// # Safety
    /// `ptr` addresses `WIDTH` exclusive element slots.
    #[inline(always)]
    unsafe fn store(self, ptr: *mut f32) {
        // SAFETY: the caller proved `WIDTH` exclusive f32 slots.
        unsafe { <L as Lanes>::store(self, ptr) }
    }

    /// # Safety
    /// Active lanes of `mask` address initialized elements; inactive lanes are not loaded.
    #[inline(always)]
    unsafe fn load_masked(ptr: *const f32, mask: <L as Lanes>::Mask) -> Self {
        // SAFETY: the caller proved the active lanes.
        unsafe { <L as Lanes>::load_masked(ptr, mask) }
    }

    /// # Safety
    /// Active lanes of `mask` address exclusive element slots; inactive lanes are not stored.
    #[inline(always)]
    unsafe fn store_masked(self, ptr: *mut f32, mask: <L as Lanes>::Mask) {
        // SAFETY: the caller proved the active lanes.
        unsafe { <L as Lanes>::store_masked(self, ptr, mask) }
    }

    #[inline(always)]
    fn splat(value: f32) -> Self {
        <L as Lanes>::splat(value)
    }

    #[inline(always)]
    fn add(self, rhs: Self) -> Self {
        <L as Lanes>::add(self, rhs)
    }

    #[inline(always)]
    fn sub(self, rhs: Self) -> Self {
        <L as Lanes>::sub(self, rhs)
    }

    #[inline(always)]
    fn mul(self, rhs: Self) -> Self {
        <L as Lanes>::mul(self, rhs)
    }

    #[inline(always)]
    fn div(self, rhs: Self) -> Self {
        <L as Lanes>::div(self, rhs)
    }

    #[inline(always)]
    fn neg(self) -> Self {
        <L as Lanes>::neg(self)
    }

    #[inline(always)]
    fn abs(self) -> Self {
        <L as Lanes>::abs(self)
    }

    #[inline(always)]
    fn trunc_toward_zero(self) -> Self {
        <L as Lanes>::trunc(self)
    }

    #[inline(always)]
    fn cmpeq(self, rhs: Self) -> <L as Lanes>::Mask {
        <L as Lanes>::cmpeq(self, rhs)
    }

    #[inline(always)]
    fn cmpne(self, rhs: Self) -> <L as Lanes>::Mask {
        <L as Lanes>::cmpne(self, rhs)
    }

    #[inline(always)]
    fn select(mask: <L as Lanes>::Mask, if_true: Self, if_false: Self) -> Self {
        <L as Lanes>::select(mask, if_true, if_false)
    }

    #[inline(always)]
    fn quieted(self) -> Self {
        <L as Lanes>::or_u32(self, QUIET_NAN_BIT)
    }

    #[inline(always)]
    fn default_nan() -> Self {
        <L as Lanes>::splat(f32::from_bits(DEFAULT_NAN_F32))
    }

    #[inline(always)]
    fn run_binary<B: BinaryBody>(body: B, left: Self, right: Self) -> Self {
        body.apply(left, right)
    }

    #[inline(always)]
    fn run_unary<B: UnaryBody>(body: B, input: Self) -> Self {
        body.apply(input)
    }

    #[inline(always)]
    fn run_unary_pair<B: UnaryBody>(body: B, left: Self, right: Self) -> (Self, Self) {
        body.apply_pair(left, right)
    }

    #[inline(always)]
    fn run_ternary<B: TernaryBody>(body: B, seed: Self, left: Self, right: Self) -> Self {
        body.apply(seed, left, right)
    }
}

/// The per-register F64 hooks: every F64 register runs a body's `*_f64` form.
macro_rules! f64_body_hooks {
    () => {
        #[inline(always)]
        fn run_binary<B: BinaryBody>(body: B, left: Self, right: Self) -> Self {
            const { assert!(B::F64, "this body has no f64 form") };
            body.apply_f64(left, right)
        }

        #[inline(always)]
        fn run_unary<B: UnaryBody>(body: B, input: Self) -> Self {
            const { assert!(B::F64, "this body has no f64 form") };
            body.apply_f64(input)
        }

        #[inline(always)]
        fn run_unary_pair<B: UnaryBody>(body: B, left: Self, right: Self) -> (Self, Self) {
            const { assert!(B::F64, "this body has no f64 form") };
            (body.apply_f64(left), body.apply_f64(right))
        }

        #[inline(always)]
        fn run_ternary<B: TernaryBody>(body: B, seed: Self, left: Self, right: Self) -> Self {
            const { assert!(B::F64, "this body has no f64 form") };
            body.apply_f64(seed, left, right)
        }
    };
}

pub(crate) use f64_body_hooks;
