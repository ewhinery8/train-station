//! Two independent vectors with the ordinary lane arithmetic in each component.

use crate::ops::shared::lanes::{LaneMask, Lanes, WideBinary, WideTernary, WideUnary};

#[derive(Clone, Copy, Debug)]
pub(in crate::ops) struct PairLanes<L: Lanes>(L, L);

#[derive(Clone, Copy)]
pub(in crate::ops) struct PairMask<L: Lanes>(L::Mask, L::Mask);

impl<L: Lanes> PairLanes<L> {
    #[inline]
    pub(in crate::ops) const fn new(left: L, right: L) -> Self {
        Self(left, right)
    }

    #[inline]
    pub(in crate::ops) const fn into_pair(self) -> (L, L) {
        (self.0, self.1)
    }
}

impl<L: Lanes> LaneMask for PairMask<L> {
    #[cfg(any(test, target_arch = "x86", target_arch = "x86_64"))]
    #[inline(always)]
    fn none() -> Self {
        Self(L::Mask::none(), L::Mask::none())
    }

    #[inline(always)]
    fn first_n(count: usize) -> Self {
        Self(
            L::Mask::first_n(count.min(L::WIDTH)),
            L::Mask::first_n(count.saturating_sub(L::WIDTH)),
        )
    }

    #[inline(always)]
    fn any(self) -> bool {
        self.0.any() || self.1.any()
    }

    #[inline(always)]
    fn and(self, other: Self) -> Self {
        Self(self.0.and(other.0), self.1.and(other.1))
    }

    #[inline(always)]
    fn or(self, other: Self) -> Self {
        Self(self.0.or(other.0), self.1.or(other.1))
    }
}

macro_rules! unary {
    ($($method:ident),+ $(,)?) => {$(
        #[inline(always)]
        fn $method(self) -> Self { Self(self.0.$method(), self.1.$method()) }
    )+};
}

macro_rules! binary {
    ($($method:ident),+ $(,)?) => {$(
        #[inline(always)]
        fn $method(self, other: Self) -> Self { Self(self.0.$method(other.0), self.1.$method(other.1)) }
    )+};
}

macro_rules! compare_pair {
    ($($method:ident),+ $(,)?) => {$(
        #[inline(always)]
        fn $method(self, other: Self) -> Self::Mask {
            PairMask(self.0.$method(other.0), self.1.$method(other.1))
        }
    )+};
}

macro_rules! immediate {
    ($($method:ident: $argument:ty),+ $(,)?) => {$(
        #[inline(always)]
        fn $method(self, value: $argument) -> Self {
            Self(self.0.$method(value), self.1.$method(value))
        }
    )+};
}

impl<L: Lanes> Lanes for PairLanes<L> {
    type Mask = PairMask<L>;
    type Bits = (L::Bits, L::Bits);
    const WIDTH: usize = L::WIDTH * 2;

    /// # Safety
    /// `pointer` addresses both complete vectors, `2 * WIDTH` initialized elements (possibly
    /// unaligned).
    #[inline(always)]
    unsafe fn load(pointer: *const f32) -> Self {
        // SAFETY: caller proves both complete vectors are initialized.
        unsafe { Self(L::load(pointer), L::load(pointer.add(L::WIDTH))) }
    }

    /// # Safety
    /// `pointer` addresses both complete vectors, `2 * WIDTH` exclusive element slots.
    #[inline(always)]
    unsafe fn store(self, pointer: *mut f32) {
        // SAFETY: caller proves both complete vectors are exclusive output slots.
        unsafe {
            self.0.store(pointer);
            self.1.store(pointer.add(L::WIDTH));
        }
    }

    /// # Safety
    /// Active lanes of `mask` address initialized elements; inactive lanes are not loaded.
    #[inline(always)]
    unsafe fn load_masked(pointer: *const f32, mask: Self::Mask) -> Self {
        let left = if mask.0.any() {
            // SAFETY: caller proves initialized addresses for active first-vector lanes.
            unsafe { L::load_masked(pointer, mask.0) }
        } else {
            L::splat(0.0)
        };
        let right = if mask.1.any() {
            // SAFETY: active second-vector lanes prove this offset is within the backing allocation.
            unsafe { L::load_masked(pointer.add(L::WIDTH), mask.1) }
        } else {
            L::splat(0.0)
        };

        Self(left, right)
    }

    /// # Safety
    /// Active lanes of `mask` address exclusive element slots; inactive lanes are not stored.
    #[inline(always)]
    unsafe fn store_masked(self, pointer: *mut f32, mask: Self::Mask) {
        if mask.0.any() {
            // SAFETY: caller proves exclusive addresses for active first-vector lanes.
            unsafe { self.0.store_masked(pointer, mask.0) };
        }
        if mask.1.any() {
            // SAFETY: active second-vector lanes prove this offset is within the backing allocation.
            unsafe { self.1.store_masked(pointer.add(L::WIDTH), mask.1) };
        }
    }

    #[inline(always)]
    fn splat(value: f32) -> Self {
        Self(L::splat(value), L::splat(value))
    }
    unary!(
        sqrt,
        abs,
        neg,
        i32_bits_to_f32,
        trunc_to_i32_bits,
        round,
        trunc
    );
    binary!(add, sub, mul, div, add_i32_bits);
    compare_pair!(cmpeq, cmpne, cmplt, cmple, cmpgt, cmpge);
    immediate!(and_u32: u32, or_u32: u32, xor_u32: u32, shr_u32: i32, shl_u32: i32);
    #[inline(always)]
    fn fma(self, factor: Self, addend: Self) -> Self {
        Self(
            self.0.fma(factor.0, addend.0),
            self.1.fma(factor.1, addend.1),
        )
    }

    #[inline(always)]
    fn select(mask: Self::Mask, if_true: Self, if_false: Self) -> Self {
        Self(
            L::select(mask.0, if_true.0, if_false.0),
            L::select(mask.1, if_true.1, if_false.1),
        )
    }

    #[inline(always)]
    fn to_bits(self) -> Self::Bits {
        (self.0.to_bits(), self.1.to_bits())
    }

    #[inline(always)]
    fn from_bits(bits: Self::Bits) -> Self {
        Self(L::from_bits(bits.0), L::from_bits(bits.1))
    }

    #[inline(always)]
    fn map_wide<B: WideUnary>(self, body: B) -> Self {
        Self(self.0.map_wide(body), self.1.map_wide(body))
    }

    #[inline(always)]
    fn map_wide_pair<B: WideBinary>(self, other: Self, body: B) -> Self {
        Self(
            self.0.map_wide_pair(other.0, body),
            self.1.map_wide_pair(other.1, body),
        )
    }

    #[inline(always)]
    fn map_wide_triple<B: WideTernary>(self, second: Self, third: Self, body: B) -> Self {
        Self(
            self.0.map_wide_triple(second.0, third.0, body),
            self.1.map_wide_triple(second.1, third.1, body),
        )
    }

    /// # Safety
    /// `output` has `2 * WIDTH` exclusive u8 slots; only active `mask` lanes are written.
    #[inline(always)]
    unsafe fn store_bool_mask(mask: Self::Mask, output: *mut u8, active: Self::Mask) {
        if active.0.any() {
            // SAFETY: caller proves exclusive byte slots for active first-vector lanes.
            unsafe { L::store_bool_mask(mask.0, output, active.0) };
        }
        if active.1.any() {
            // SAFETY: active second-vector bytes prove this offset is within the backing allocation.
            unsafe { L::store_bool_mask(mask.1, output.add(L::WIDTH), active.1) };
        }
    }
}
