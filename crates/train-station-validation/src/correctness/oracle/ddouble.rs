//! Double-double accumulation for F64 sums and dots (Dekker / Higham style).

/// Two-word unevaluated sum `hi + lo` with non-overlapping significands when finite.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct DoubleDouble {
    hi: f64,
    lo: f64,
}

impl DoubleDouble {
    #[inline]
    pub const fn zero() -> Self {
        Self { hi: 0.0, lo: 0.0 }
    }

    #[inline]
    pub const fn from_f64(value: f64) -> Self {
        Self { hi: value, lo: 0.0 }
    }

    #[inline]
    pub const fn hi(self) -> f64 {
        self.hi
    }

    #[inline]
    pub const fn lo(self) -> f64 {
        self.lo
    }

    /// Knuth two-sum: exact `left + right = hi + lo` in IEEE F64 when no overflow.
    #[inline]
    pub fn two_sum(left: f64, right: f64) -> Self {
        let hi = left + right;
        let right_virtual = hi - left;
        let left_virtual = hi - right_virtual;
        let right_round = right - right_virtual;
        let left_round = left - left_virtual;

        Self {
            hi,
            lo: left_round + right_round,
        }
    }

    /// Dekker split product: exact `left * right = hi + lo` when no overflow/underflow.
    #[inline]
    pub fn two_prod(left: f64, right: f64) -> Self {
        let hi = left * right;
        let lo = left.mul_add(right, -hi);
        Self { hi, lo }
    }

    #[inline]
    pub fn add(self, other: Self) -> Self {
        let high_sum = Self::two_sum(self.hi, other.hi);
        let low_sum = Self::two_sum(self.lo, other.lo);
        let merged = Self::two_sum(high_sum.hi, high_sum.lo + low_sum.hi);
        Self::two_sum(merged.hi, merged.lo + low_sum.lo)
    }

    #[inline]
    pub fn add_f64(self, value: f64) -> Self {
        self.add(Self::from_f64(value))
    }

    #[inline]
    pub fn add_product(self, left: f64, right: f64) -> Self {
        self.add(Self::two_prod(left, right))
    }

    #[inline]
    pub fn value(self) -> f64 {
        self.hi + self.lo
    }

    #[inline]
    pub const fn neg(self) -> Self {
        Self {
            hi: -self.hi,
            lo: -self.lo,
        }
    }

    #[inline]
    pub fn sub(self, other: Self) -> Self {
        self.add(other.neg())
    }

    /// Product of two double-doubles (`hi * hi` exact, plus the cross terms).
    #[inline]
    pub fn mul(self, other: Self) -> Self {
        let product = Self::two_prod(self.hi, other.hi);
        Self::two_sum(
            product.hi,
            product.lo + (self.hi * other.lo + self.lo * other.hi),
        )
    }

    /// Exact scaling by a power of two (or any value whose products are exact).
    #[inline]
    pub fn scale(self, factor: f64) -> Self {
        Self {
            hi: self.hi * factor,
            lo: self.lo * factor,
        }
    }

    /// Quotient by a small positive integer-valued divisor, accurate to about `2^-104`.
    #[inline]
    pub fn div_f64(self, divisor: f64) -> Self {
        let first = self.hi / divisor;
        let remainder = self.sub(Self::two_prod(first, divisor));
        let second = remainder.hi / divisor;
        let remainder = remainder.sub(Self::two_prod(second, divisor));
        Self::two_sum(first, second).add_f64(remainder.hi / divisor)
    }
}

/// Sequential double-double sum of F64 terms (row-major reduction estimate).
pub fn sum_dd(values: &[f64]) -> DoubleDouble {
    let mut acc = DoubleDouble::zero();

    for value in values {
        acc = acc.add_f64(*value);
    }

    acc
}

/// Sequential double-double dot of absolute products for contraction bounds.
pub fn abs_dot_dd(left: &[f64], right: &[f64]) -> DoubleDouble {
    let mut acc = DoubleDouble::zero();

    for (left_value, right_value) in left.iter().zip(right) {
        acc = acc.add_f64((left_value.abs()) * (right_value.abs()));
    }

    acc
}

/// Sequential double-double signed dot.
pub fn dot_dd(left: &[f64], right: &[f64]) -> DoubleDouble {
    let mut acc = DoubleDouble::zero();

    for (left_value, right_value) in left.iter().zip(right) {
        acc = acc.add_product(*left_value, *right_value);
    }

    acc
}

#[cfg(test)]
mod tests;
