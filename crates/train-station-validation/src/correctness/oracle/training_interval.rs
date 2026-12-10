//! Outward IEEE dataflow enclosures, independent of production normalization code.
//!
//! Includes real-operation endpoints and their nearest F64 results. Exact EFT
//! operations stay points; tiny residuals are widened instead of called exact.
const RESIDUAL_FLOOR: f64 = f64::from_bits(107u64 << 52); // 2^-916 = MIN_POSITIVE * 2^106.

#[derive(Clone, Copy, Debug)]
pub(super) struct Interval {
    pub lo: f64,
    pub hi: f64,
}

impl Interval {
    pub(super) const fn point(value: f64) -> Self {
        Self {
            lo: value,
            hi: value,
        }
    }

    pub(super) fn add(self, right: Self) -> Self {
        if self.point_nan() || right.point_nan() {
            return Self::point(f64::NAN);
        }

        let low = add_bounds(self.lo, right.lo);
        let high = add_bounds(self.hi, right.hi);

        if (low.lo.is_nan() || high.hi.is_nan()) && (self.lo != self.hi || right.lo != right.hi) {
            return unknown();
        }

        Self {
            lo: low.lo,
            hi: high.hi,
        }
    }

    pub(super) fn sub(self, right: Self) -> Self {
        self.add(Self {
            lo: -right.hi,
            hi: -right.lo,
        })
    }

    pub(super) fn mul(self, right: Self) -> Self {
        if (self.lo.is_nan() && self.hi.is_nan()) || (right.lo.is_nan() && right.hi.is_nan()) {
            return Self::point(f64::NAN);
        }

        if let Some(value) = infinite_product(self, right).or_else(|| infinite_product(right, self))
        {
            return value;
        }

        let points = self.lo == self.hi && right.lo == right.hi;
        if !points
            && [self.lo, self.hi, right.lo, right.hi]
                .iter()
                .any(|value| !value.is_finite())
        {
            return unknown();
        }

        hull([
            multiply_bounds(self.lo, right.lo),
            multiply_bounds(self.lo, right.hi),
            multiply_bounds(self.hi, right.lo),
            multiply_bounds(self.hi, right.hi),
        ])
    }

    pub(super) fn div(self, right: Self) -> Self {
        if (self.lo.is_nan() && self.hi.is_nan()) || (right.lo.is_nan() && right.hi.is_nan()) {
            return Self::point(f64::NAN);
        }

        if (right.lo > 0.0 || right.hi < 0.0)
            && let Some(value) = infinite_product(self, right)
        {
            return value;
        }

        if right.lo == right.hi
            && right.lo.is_infinite()
            && self.lo.is_finite()
            && self.hi.is_finite()
        {
            return Self::point(0.0);
        }

        let points = self.lo == self.hi && right.lo == right.hi;
        if !points
            && [self.lo, self.hi, right.lo, right.hi]
                .iter()
                .any(|value| !value.is_finite())
        {
            return unknown();
        }

        if right.lo <= 0.0 && right.hi >= 0.0 && right.lo != right.hi {
            return Self {
                lo: f64::NEG_INFINITY,
                hi: f64::INFINITY,
            };
        }

        hull([
            divide_bounds(self.lo, right.lo),
            divide_bounds(self.lo, right.hi),
            divide_bounds(self.hi, right.lo),
            divide_bounds(self.hi, right.hi),
        ])
    }

    fn point_nan(self) -> bool {
        self.lo.is_nan() && self.hi.is_nan()
    }

    pub(super) fn sqrt(self) -> Self {
        if self.lo < 0.0 && self.hi >= 0.0 {
            return unknown();
        }

        let low = sqrt_bounds(self.lo);
        let high = sqrt_bounds(self.hi);

        Self {
            lo: low.lo,
            hi: high.hi,
        }
    }

    pub(super) fn f32(self) -> Self {
        Self {
            lo: self.lo.min(f64::from(self.lo as f32)),
            hi: self.hi.max(f64::from(self.hi as f32)),
        }
    }

    pub(super) fn exp(self) -> Self {
        if self.lo.is_nan() && self.hi.is_nan() {
            return Self::point(f64::NAN);
        }

        if self.lo == 0.0 && self.hi == 0.0 {
            return Self::point(1.0);
        }

        let low = exp_truth(self.lo);
        let high = exp_truth(self.hi);

        if !self.lo.is_finite() && self.lo == self.hi {
            return low;
        }

        let lower = f64::from((low.lo as f32).next_down()).min(low.lo).max(0.0);
        let upper = f64::from((high.hi as f32).next_up()).max(high.hi);
        Self {
            lo: lower,
            hi: upper,
        }
    }

    pub(super) fn log(self) -> Self {
        if self.lo.is_nan() && self.hi.is_nan() {
            return Self::point(f64::NAN);
        }

        if self.lo == self.hi && (self.lo == 0.0 || !self.lo.is_finite()) {
            return Self::point(self.lo.ln());
        }

        if !(self.lo > 0.0 && self.hi.is_finite()) {
            return unknown();
        }

        let mut low = self.lo as f32;
        let mut high = self.hi as f32;
        if f64::from(low) < self.lo {
            low = low.next_up();
        }
        if f64::from(high) > self.hi {
            high = high.next_down();
        }

        let (first, last) = (low.to_bits(), high.to_bits());

        if first > last || last - first > 65_536 {
            return unknown();
        }

        let mut result = Self {
            lo: log_truth(self.lo).lo,
            hi: log_truth(self.hi).hi,
        };

        // No accuracy or monotonicity assumption about Rust's stdF32 ln: enumerate
        // every possible rounded S input and retain the actual called-body result.
        for bits in first..=last {
            let value = f64::from(f32::from_bits(bits).ln());
            if !value.is_finite() {
                return unknown();
            }
            result.lo = result.lo.min(value);
            result.hi = result.hi.max(value);
        }

        result
    }

    pub(super) fn exp_f64(self) -> Self {
        if self.lo.is_nan() && self.hi.is_nan() {
            return Self::point(f64::NAN);
        }

        let endpoint = |value: f64| {
            if value == f64::NEG_INFINITY || value < -745.0 {
                0.0
            } else {
                super::f64_targets::logsumexp::exponential(super::ddouble::DoubleDouble::from_f64(
                    value,
                ))
                .value()
            }
        };

        if self.lo == 0.0 && self.hi == 0.0 {
            return Self::point(1.0);
        }

        if self.hi > 0.0 {
            return unknown();
        }

        let (lower, upper) = (endpoint(self.lo), endpoint(self.hi));

        // Degree-24 DD series uncertainty, arithmetic error and exp-body rounding;
        // the gradual-underflow floor also covers the conservative -745 cutoff.
        let radius = super::f64_score::gamma_f64(64).expect("fixed depth") * upper.abs()
            + 64.0 * f64::from_bits(1);

        Self {
            lo: (lower - radius).next_down().max(0.0),
            hi: (upper + radius).next_up(),
        }
    }

    pub(super) fn log_f64(self) -> Self {
        if self.lo == self.hi && (self.lo <= 0.0 || !self.lo.is_finite()) {
            return Self::point(self.lo.ln());
        }

        if !(self.lo > 0.0 && self.hi.is_finite()) {
            return unknown();
        }

        let (first, last) = (self.lo.to_bits(), self.hi.to_bits());

        if last - first > 65_536 {
            return unknown();
        }

        let mut result = Self {
            lo: log_truth(self.lo).lo,
            hi: log_truth(self.hi).hi,
        };

        // Retain every possible stdF64 ln result instead of assuming its accuracy
        // or monotonicity. The independent real-log certificate remains included.
        for bits in first..=last {
            let value = f64::from_bits(bits).ln();
            result.lo = result.lo.min(value);
            result.hi = result.hi.max(value);
        }

        result
    }
}

/// Taylor remainder <= 2 |z|^17/17! at |z|<=1/32, since exp(|z|)<2.
/// Scaling by powers of two is exact; interval squares carry all rounding.
fn exp_truth(source: f64) -> Interval {
    if source == 0.0 {
        return Interval::point(1.0);
    }

    if source == f64::NEG_INFINITY {
        return Interval::point(0.0);
    }

    if !source.is_finite() {
        return Interval::point(source.exp());
    }

    if source < -104.0 {
        return Interval {
            lo: 0.0,
            hi: exp_truth(-104.0).hi,
        };
    }

    if source > 104.0 {
        return unknown();
    }

    let mut reduced = source;
    let mut doubles = 0;

    while reduced.abs() > 0.03125 {
        reduced *= 0.5;
        doubles += 1;
    }

    let argument = Interval::point(reduced);
    let mut term = Interval::point(1.0);
    let mut result = term;
    for order in 1..=16 {
        term = term.mul(argument).div(Interval::point(f64::from(order)));
        result = result.add(term);
    }

    let mut power = Interval::point(1.0);
    for _ in 0..17 {
        power = power.mul(Interval::point(reduced.abs()));
    }

    let tail = power
        .mul(Interval::point(2.0))
        .div(Interval::point(355_687_428_096_000.0))
        .hi;

    result = result.add(Interval {
        lo: -tail,
        hi: tail,
    });

    for _ in 0..doubles {
        result = result.mul(result);
        result.lo = result.lo.max(0.0);
    }

    result
}

/// ln(m)=2 sum(t^(2j+1)/(2j+1)), t=(m-1)/(m+1)<=1/3.
/// The positive geometric remainder after48terms is <=2t^97/(97(1-t²)).
fn logarithm_series(mantissa: f64) -> Interval {
    let value = Interval::point(mantissa);
    let ratio = value
        .sub(Interval::point(1.0))
        .div(value.add(Interval::point(1.0)));
    let square = ratio.mul(ratio);

    let mut power = ratio;
    let mut total = Interval::point(0.0);

    for order in 0..48 {
        total = total.add(power.div(Interval::point(f64::from(2 * order + 1))));
        power = power.mul(square);
    }

    let tail = power
        .mul(Interval::point(2.0))
        .div(Interval::point(97.0).mul(Interval::point(1.0).sub(square)))
        .hi;

    total
        .mul(Interval::point(2.0))
        .add(Interval { lo: 0.0, hi: tail })
}

fn log_truth(source: f64) -> Interval {
    let (scaled, adjustment) = if source < f64::MIN_POSITIVE {
        (source * 18_014_398_509_481_984.0, -54)
    } else {
        (source, 0)
    };

    let bits = scaled.to_bits();
    let exponent = ((bits >> 52) & 0x7ff) as i32 - 1023 + adjustment;
    let mantissa = f64::from_bits((bits & ((1u64 << 52) - 1)) | (1023u64 << 52));

    logarithm_series(mantissa).add(logarithm_series(2.0).mul(Interval::point(f64::from(exponent))))
}

/// Strict sign, not a midpoint guess, proves the IEEE class of every endpoint/interior.
/// A range touching zero can contain both NaN and Inf and stays uncertain.
fn infinite_product(fixed: Interval, range: Interval) -> Option<Interval> {
    if fixed.lo != fixed.hi
        || !fixed.lo.is_infinite()
        || !range.lo.is_finite()
        || !range.hi.is_finite()
    {
        return None;
    }

    if range.lo > 0.0 {
        Some(Interval::point(fixed.lo))
    } else if range.hi < 0.0 {
        Some(Interval::point(-fixed.lo))
    } else if range.lo == 0.0 && range.hi == 0.0 {
        Some(Interval::point(f64::NAN))
    } else {
        None
    }
}

fn hull(values: [Interval; 4]) -> Interval {
    if values
        .iter()
        .any(|value| value.lo.is_nan() || value.hi.is_nan())
    {
        return Interval::point(f64::NAN);
    }

    Interval {
        lo: values
            .iter()
            .map(|value| value.lo)
            .fold(f64::INFINITY, f64::min),
        hi: values
            .iter()
            .map(|value| value.hi)
            .fold(f64::NEG_INFINITY, f64::max),
    }
}

fn unknown() -> Interval {
    Interval {
        lo: f64::NEG_INFINITY,
        hi: f64::INFINITY,
    }
}

fn widen(value: f64) -> Interval {
    Interval {
        lo: value.next_down(),
        hi: value.next_up(),
    }
}

fn residual_bounds(value: f64, residual: f64) -> Interval {
    Interval {
        lo: if residual < 0.0 {
            value.next_down()
        } else {
            value
        },
        hi: if residual > 0.0 {
            value.next_up()
        } else {
            value
        },
    }
}

fn add_bounds(left: f64, right: f64) -> Interval {
    let value = left + right;

    if !value.is_finite() {
        return if left.is_finite() && right.is_finite() {
            unknown()
        } else {
            Interval::point(value)
        };
    }

    let virtual_right = value - left;
    let virtual_left = value - virtual_right;
    let error = (left - virtual_left) + (right - virtual_right);
    residual_bounds(value, error)
}

fn multiply_bounds(left: f64, right: f64) -> Interval {
    let value = left * right;

    if !value.is_finite() {
        return if left.is_finite() && right.is_finite() {
            unknown()
        } else {
            Interval::point(value)
        };
    }

    if left == 0.0 || right == 0.0 {
        return Interval::point(value);
    }

    // A product has at most 106 significant bits. Below this floor its exact
    // residual can underflow even when FMA returns zero.
    if value.abs() < RESIDUAL_FLOOR {
        return widen(value);
    }

    residual_bounds(value, left.mul_add(right, -value))
}

fn divide_bounds(left: f64, right: f64) -> Interval {
    let value = left / right;

    if !left.is_finite() || !right.is_finite() {
        return Interval::point(value);
    }

    if !value.is_finite() {
        return if left.is_finite() && right.is_finite() && right != 0.0 {
            unknown()
        } else {
            Interval::point(value)
        };
    }

    if left == 0.0 {
        return Interval::point(value);
    }

    let product = value * right;
    if !product.is_finite() || product.abs() < RESIDUAL_FLOOR {
        return widen(value);
    }

    let residual = (-value).mul_add(right, left);
    residual_bounds(
        value,
        if right.is_sign_negative() {
            -residual
        } else {
            residual
        },
    )
}

fn sqrt_bounds(source: f64) -> Interval {
    let value = source.sqrt();

    if !value.is_finite() || source == 0.0 {
        return Interval::point(value);
    }

    if source < RESIDUAL_FLOOR {
        return widen(value);
    }

    residual_bounds(value, (-value).mul_add(value, source))
}

/// Each F32 value as an exact point interval.
pub(super) fn points(values: &[f32]) -> Vec<Interval> {
    values
        .iter()
        .map(|&value| Interval::point(f64::from(value)))
        .collect()
}

pub(super) use super::training_statistics::{normalizer, statistics, sum, sum_f32, tree};
