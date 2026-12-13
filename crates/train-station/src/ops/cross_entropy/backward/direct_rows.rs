//! Packed F32 backward rows evaluated in vector lanes.
//!
//! Each lane runs the scalar formula with one IEEE operation at a time and the shared
//! exponential, so every ISA gives the scalar row's bits. A direct lane whose result is an exact
//! zero takes the caller's one-class path, which recovers the zero's sign.

use crate::ops::shared::lanes::{F32x4, F32x8, F32x16, LaneMask, Lanes};
use crate::ops::shared::math::exp::exp_lanes;
use crate::ops::shared::simd::Isa;

/// One finite unweighted row: `(exp(logit - maximum) / denominator - beta) * scale` per class.
#[derive(Clone, Copy)]
pub(super) struct DirectRow {
    pub source: *const f32,
    pub destination: *mut f32,
    pub classes: usize,
    pub maximum: f32,
    pub denominator: f32,
    pub beta: f32,
    pub scale: f32,
}

/// Writes every class of `row` as a non-target class; the caller rewrites the target class.
/// `exact` gives the final value of one class and replaces every exact zero.
///
/// # Safety
/// `row.source` addresses `row.classes` initialized packed logits, `row.destination` the same
/// number of exclusive slots, and the host supports `isa`.
pub(super) unsafe fn apply<F: FnMut(usize) -> f32>(isa: Isa, row: DirectRow, exact: &mut F) {
    // SAFETY: each arm's target features are the ones `isa` names.
    unsafe {
        match isa {
            Isa::Sse => sse(row, exact),
            Isa::Avx2 => avx2(row, exact),
            Isa::Avx512 => avx512(row, exact),
        }
    }
}

/// One finite row of the log-softmax backward: `exp(logit - maximum - shift)` per class.
#[derive(Clone, Copy)]
struct ExponentialRow {
    source: *const f32,
    destination: *mut f32,
    classes: usize,
    maximum: f32,
    shift: f32,
}

/// Packed logits and their destination, the class count, and `(maximum, shift)`.
pub(in crate::ops::cross_entropy) type Exponentials = ((*const f32, *mut f32), usize, (f32, f32));

/// Writes every class probability of one row; the caller combines it with the cotangent.
///
/// # Safety
/// The source addresses `classes` initialized packed logits, the destination the same number of
/// exclusive slots, and the host supports `isa`.
pub(in crate::ops::cross_entropy) unsafe fn exponentials(isa: Isa, row: Exponentials) {
    let ((source, destination), classes, (maximum, shift)) = row;
    let row = ExponentialRow {
        source,
        destination,
        classes,
        maximum,
        shift,
    };

    // SAFETY: each arm's target features are the ones `isa` names.
    unsafe {
        match isa {
            Isa::Sse => sse_exponentials(row),
            Isa::Avx2 => avx2_exponentials(row),
            Isa::Avx512 => avx512_exponentials(row),
        }
    }
}

macro_rules! isa_row {
    ($name:ident, $exponentials:ident, $feature:literal, $lanes:ty) => {
        /// # Safety
        /// As [`apply`], and the host has these features.
        #[target_feature(enable = $feature)]
        unsafe fn $name<F: FnMut(usize) -> f32>(row: DirectRow, exact: &mut F) {
            // SAFETY: the caller proved the row spans and the target features.
            unsafe { direct_lanes::<$lanes, F>(row, exact) }
        }

        /// # Safety
        /// As [`exponentials`], and the host has these features.
        #[target_feature(enable = $feature)]
        unsafe fn $exponentials(row: ExponentialRow) {
            // SAFETY: the caller proved the row spans and the target features.
            unsafe { exponential_lanes::<$lanes>(row) }
        }
    };
}

isa_row!(sse, sse_exponentials, "sse2", F32x4);
isa_row!(avx2, avx2_exponentials, "avx2,fma", F32x8);
isa_row!(avx512, avx512_exponentials, "avx512f", F32x16);

/// # Safety
/// As [`exponentials`]; the caller's target features cover `L`.
#[inline(always)]
unsafe fn exponential_lanes<L: Lanes>(row: ExponentialRow) {
    let maximum = L::splat(row.maximum);
    let shift = L::splat(row.shift);
    let mut class = 0;

    while class < row.classes {
        let active = (row.classes - class).min(L::WIDTH);
        let mask = L::Mask::first_n(active);

        // SAFETY: full registers stay inside the row, and the mask admits exactly the remaining
        // initialized logits and exclusive destination slots.
        unsafe {
            if active == L::WIDTH {
                let input = L::load(row.source.add(class));
                exp_lanes(input.sub(maximum).sub(shift)).store(row.destination.add(class));
            } else {
                let input = L::load_masked(row.source.add(class), mask);
                exp_lanes(input.sub(maximum).sub(shift))
                    .store_masked(row.destination.add(class), mask);
            }
        }

        class += active;
    }
}

/// # Safety
/// As [`apply`]; the caller's target features cover `L`.
#[inline(always)]
unsafe fn direct_lanes<L: Lanes, F: FnMut(usize) -> f32>(row: DirectRow, exact: &mut F) {
    let maximum = L::splat(row.maximum);
    let denominator = L::splat(row.denominator);
    let beta = L::splat(row.beta);
    let scale = L::splat(row.scale);
    let zero = L::splat(0.0);
    let mut class = 0;

    while class < row.classes {
        let active = (row.classes - class).min(L::WIDTH);
        let mask = L::Mask::first_n(active);

        // SAFETY: full registers stay inside the row, and the mask admits exactly the remaining
        // initialized logits and exclusive destination slots.
        unsafe {
            let input = if active == L::WIDTH {
                L::load(row.source.add(class))
            } else {
                L::load_masked(row.source.add(class), mask)
            };
            let probability = exp_lanes(input.sub(maximum)).div(denominator);
            let direct = probability.sub(beta).mul(scale);

            if active == L::WIDTH {
                direct.store(row.destination.add(class));
            } else {
                direct.store_masked(row.destination.add(class), mask);
            }

            if direct.cmpeq(zero).and(mask).any() {
                for index in class..class + active {
                    if row.destination.add(index).read() == 0.0 {
                        row.destination.add(index).write(exact(index));
                    }
                }
            }
        }

        class += active;
    }
}
