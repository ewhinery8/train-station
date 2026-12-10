//! Accumulator and publication precision of explicit-dtype reductions.

use crate::dtype::{Bf16, Bool, C64, C128, Element, F16};

pub(in crate::ops::sum) trait Arithmetic: Copy + PartialEq {
    const ZERO: Self;
    const ONE: Self;
    const LANES: usize;
    fn add(self, right: Self) -> Self;
    fn multiply(self, right: Self) -> Self;
    fn divide_count(self, count: usize) -> Self;
    fn quotient(self, right: Self) -> Self;
    #[inline(always)]
    fn conjugate(self) -> Self {
        self
    }
}

pub(in crate::ops::sum) trait Storage: Element {
    type Accumulator: Arithmetic;
    type Carry: Arithmetic;
    fn widen(self) -> Self::Accumulator;
    fn narrow(value: Self::Accumulator) -> Self;
    fn carry(self) -> Self::Carry;
    #[inline(always)]
    fn carry_conjugate(self) -> Self::Carry {
        self.carry().conjugate()
    }
    fn publish(value: Self::Carry) -> Self;
    #[inline(always)]
    fn carry_accumulator(value: Self::Carry) -> Self::Accumulator {
        Self::publish(value).widen()
    }
}

pub(in crate::ops::sum) trait Float: Arithmetic + PartialOrd {
    const INFINITY: Self;
    const NEG_INFINITY: Self;
    const NAN: Self;
    fn from_f32(value: f32) -> Self;
    fn count(value: usize) -> Self;
    fn subtract(self, right: Self) -> Self;
    fn divide(self, right: Self) -> Self;
    fn abs(self) -> Self;
    fn power(self, order: Self) -> Self;
    fn sqrt(self) -> Self;
    fn exp(self) -> Self;
    fn ln(self) -> Self;
    fn is_nan(self) -> bool;
}

macro_rules! float_arithmetic {
    ($float:ty, $lanes:expr, $exp:path) => {
        #[allow(clippy::unnecessary_cast)]
        impl Arithmetic for $float {
            const ZERO: Self = 0.0;
            const ONE: Self = 1.0;
            const LANES: usize = $lanes;
            #[inline(always)]
            fn add(self, right: Self) -> Self {
                self + right
            }
            #[inline(always)]
            fn multiply(self, right: Self) -> Self {
                self * right
            }
            #[inline(always)]
            fn divide_count(self, count: usize) -> Self {
                (self as f64 / count as f64) as Self
            }
            #[inline(always)]
            fn quotient(self, right: Self) -> Self {
                self / right
            }
        }
        #[allow(clippy::unnecessary_cast)]
        impl Float for $float {
            const INFINITY: Self = Self::INFINITY;
            const NEG_INFINITY: Self = Self::NEG_INFINITY;
            const NAN: Self = Self::NAN;
            #[inline(always)]
            fn from_f32(value: f32) -> Self {
                value as Self
            }
            #[inline(always)]
            fn count(value: usize) -> Self {
                value as Self
            }
            #[inline(always)]
            fn subtract(self, right: Self) -> Self {
                self - right
            }
            #[inline(always)]
            fn divide(self, right: Self) -> Self {
                self / right
            }
            #[inline(always)]
            fn abs(self) -> Self {
                self.abs()
            }
            #[inline(always)]
            fn power(self, order: Self) -> Self {
                self.powf(order)
            }
            #[inline(always)]
            fn sqrt(self) -> Self {
                self.sqrt()
            }
            #[inline(always)]
            fn exp(self) -> Self {
                $exp(self)
            }
            #[inline(always)]
            fn ln(self) -> Self {
                self.ln()
            }
            #[inline(always)]
            fn is_nan(self) -> bool {
                self.is_nan()
            }
        }
    };
}

fn exp_f32(value: f32) -> f32 {
    use crate::ops::shared::lanes::{F32x1, Lanes};
    let mut output = 0.0;

    // SAFETY: one initialized scalar output slot; scalar lanes need no ISA extension.
    unsafe { crate::ops::shared::math::exp::exp_lanes(F32x1::splat(value)).store(&mut output) };

    output
}

fn exp_f64(value: f64) -> f64 {
    use crate::ops::shared::lane_ops::LaneOps;
    use crate::ops::shared::lanes::F64x1;
    crate::ops::shared::math::exp_f64::exp_f64(F64x1::splat(value)).0
}

float_arithmetic!(f32, 64, exp_f32);
float_arithmetic!(f64, 32, exp_f64);

macro_rules! integer_arithmetic {
    ($($integer:ty),*) => {$(
        impl Arithmetic for $integer {
            const ZERO: Self = 0;
            const ONE: Self = 1;
            const LANES: usize = 64;
            #[inline(always)]
            fn add(self, right: Self) -> Self { self.wrapping_add(right) }
            #[inline(always)]
            fn multiply(self, right: Self) -> Self { self.wrapping_mul(right) }
            #[inline(always)]
            fn divide_count(self, count: usize) -> Self { self.wrapping_div(count as Self) }
            #[inline(always)]
            fn quotient(self, right: Self) -> Self { self.wrapping_div(right) }
        }
        impl Storage for $integer {
            type Accumulator = Self;
            type Carry = Self;
            #[inline(always)]
            fn widen(self) -> Self { self }
            #[inline(always)]
            fn narrow(value: Self) -> Self { value }
            #[inline(always)]
            fn carry(self) -> Self { self }
            #[inline(always)]
            fn publish(value: Self) -> Self { value }
        }
    )*};
}
integer_arithmetic!(i8, u8, i16, u16, i32, u32, i64, u64, i128, u128);

impl Arithmetic for bool {
    const ZERO: Self = false;
    const ONE: Self = true;
    const LANES: usize = 64;
    #[inline(always)]
    fn add(self, right: Self) -> Self {
        self || right
    }
    #[inline(always)]
    fn multiply(self, right: Self) -> Self {
        self && right
    }
    #[inline(always)]
    fn divide_count(self, count: usize) -> Self {
        self && count != 0
    }
    #[inline(always)]
    fn quotient(self, right: Self) -> Self {
        self && right
    }
}

impl Storage for Bool {
    type Accumulator = bool;
    type Carry = bool;
    #[inline(always)]
    fn widen(self) -> bool {
        self.to_bool()
    }
    #[inline(always)]
    fn narrow(value: bool) -> Self {
        Self::from_bool(value)
    }
    #[inline(always)]
    fn carry(self) -> bool {
        self.to_bool()
    }
    #[inline(always)]
    fn publish(value: bool) -> Self {
        Self::from_bool(value)
    }
}

macro_rules! complex_arithmetic {
    ($complex:ty, $float:ty, $lanes:expr, $carry:ty) => {
        impl Arithmetic for $complex {
            const ZERO: Self = Self::new(0.0, 0.0);
            const ONE: Self = Self::new(1.0, 0.0);
            const LANES: usize = $lanes;
            #[inline(always)]
            fn add(self, right: Self) -> Self {
                self + right
            }
            #[inline(always)]
            fn multiply(self, right: Self) -> Self {
                self * right
            }
            #[inline(always)]
            fn divide_count(self, count: usize) -> Self {
                Self::new(self.re / count as $float, self.im / count as $float)
            }
            #[inline(always)]
            fn quotient(self, right: Self) -> Self {
                crate::dtype::Complex::quotient(self, right)
            }
            #[inline(always)]
            fn conjugate(self) -> Self {
                self.conj()
            }
        }
        #[allow(clippy::unnecessary_cast)]
        impl Storage for $complex {
            type Accumulator = Self;
            type Carry = $carry;
            #[inline(always)]
            fn widen(self) -> Self {
                self
            }
            #[inline(always)]
            fn narrow(value: Self) -> Self {
                value
            }
            #[inline(always)]
            fn carry(self) -> $carry {
                <$carry>::new(self.re as f64, self.im as f64)
            }
            #[inline(always)]
            fn publish(value: $carry) -> Self {
                Self::new(value.re as $float, value.im as $float)
            }
        }
    };
}
complex_arithmetic!(C64, f32, 64, C128);
complex_arithmetic!(C128, f64, 32, C128);

impl Storage for f32 {
    type Accumulator = f32;
    type Carry = f64;
    #[inline(always)]
    fn widen(self) -> f32 {
        self
    }
    #[inline(always)]
    fn narrow(value: f32) -> Self {
        value
    }
    #[inline(always)]
    fn carry(self) -> f64 {
        f64::from(self)
    }
    #[inline(always)]
    fn publish(value: f64) -> Self {
        value as Self
    }
}

impl Storage for f64 {
    type Accumulator = f64;
    type Carry = f64;
    #[inline(always)]
    fn widen(self) -> f64 {
        self
    }
    #[inline(always)]
    fn narrow(value: f64) -> Self {
        value
    }
    #[inline(always)]
    fn carry(self) -> f64 {
        self
    }
    #[inline(always)]
    fn publish(value: f64) -> Self {
        value
    }
}

macro_rules! half_storage {
    ($half:ty) => {
        impl Storage for $half {
            type Accumulator = f32;
            type Carry = f32;
            #[inline(always)]
            fn widen(self) -> f32 {
                self.to_f32()
            }
            #[inline(always)]
            fn narrow(value: f32) -> Self {
                Self::from_f32(value)
            }
            #[inline(always)]
            fn carry(self) -> f32 {
                self.to_f32()
            }
            #[inline(always)]
            fn publish(value: f32) -> Self {
                Self::from_f32(value)
            }
            #[inline(always)]
            fn carry_accumulator(value: f32) -> f32 {
                value
            }
        }
    };
}
half_storage!(F16);
half_storage!(Bf16);

/// The canonical lane tree and streaming block tree; no scheduling-dependent grouping.
pub(in crate::ops::sum) fn tree<A: Arithmetic>(
    count: usize,
    product: bool,
    mut load: impl FnMut(usize) -> A,
) -> A {
    let identity = if product { A::ONE } else { A::ZERO };
    let combine = |left: A, right: A| {
        if product {
            left.multiply(right)
        } else {
            left.add(right)
        }
    };

    let mut stack = [identity; 64];
    let mut occupied = 0u64;
    let block_size = 16 * A::LANES;

    for block in 0..count.div_ceil(block_size) {
        let mut lanes = [identity; 64];
        let start = block * block_size;
        let end = count.min(start + block_size);

        for index in start..end {
            let lane = (index - start) % A::LANES;
            lanes[lane] = combine(lanes[lane], load(index));
        }

        let mut width = A::LANES / 2;
        while width != 0 {
            for lane in 0..width {
                lanes[lane] = combine(lanes[lane], lanes[lane + width]);
            }
            width /= 2;
        }

        let mut total = lanes[0];
        let mut slot = 0;
        while occupied & (1 << slot) != 0 {
            total = combine(total, stack[slot]);
            occupied &= !(1 << slot);
            slot += 1;
        }

        stack[slot] = total;
        occupied |= 1 << slot;
    }

    if occupied == 0 {
        return identity;
    }

    let mut slot = occupied.trailing_zeros() as usize;
    let mut total = stack[slot];
    occupied &= !(1 << slot);
    while occupied != 0 {
        slot = occupied.trailing_zeros() as usize;
        total = combine(total, stack[slot]);
        occupied &= !(1 << slot);
    }

    total
}
