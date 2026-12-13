//! Register-resident packed optimizer arithmetic; coefficients are hoisted once.
use std::ops::{Add, Div, Mul, Sub};

use super::OptimizerKind;
trait Lane:
    Copy + Add<Output = Self> + Sub<Output = Self> + Mul<Output = Self> + Div<Output = Self>
{
    const WIDTH: usize;
    /// # Safety
    /// `pointer` contains `WIDTH` initialized readable F32 values.
    unsafe fn load(pointer: *const f32) -> Self;
    /// # Safety
    /// `pointer` contains `WIDTH` exclusive writable F32 values.
    unsafe fn store(self, pointer: *mut f32);
    fn splat(value: f32) -> Self;
    fn sqrt(self) -> Self;
    fn canonical_add(self, other: Self) -> Self;
    fn canonical_multiply(self, other: Self) -> Self;
}

impl Lane for f32 {
    const WIDTH: usize = 1;
    #[inline(always)]
    unsafe fn load(pointer: *const f32) -> Self {
        // SAFETY: caller supplies one initialized lane.
        unsafe { *pointer }
    }

    #[inline(always)]
    unsafe fn store(self, pointer: *mut f32) {
        // SAFETY: caller supplies one exclusive lane.
        unsafe {
            pointer.write(self);
        }
    }

    #[inline(always)]
    fn splat(value: f32) -> Self {
        value
    }

    #[inline(always)]
    fn sqrt(self) -> Self {
        self.sqrt()
    }

    #[inline(always)]
    fn canonical_add(self, other: Self) -> Self {
        crate::developer::fusion::sum(self, other)
    }

    #[inline(always)]
    fn canonical_multiply(self, other: Self) -> Self {
        product(self, other)
    }
}

#[inline(always)]
fn product(left: f32, right: f32) -> f32 {
    let result = left * right;
    if !result.is_nan() {
        return result;
    }

    if left.is_nan() {
        f32::from_bits(left.to_bits() | 0x400000)
    } else if right.is_nan() {
        f32::from_bits(right.to_bits() | 0x400000)
    } else {
        f32::from_bits(0xffc00000)
    }
}

#[cfg(target_arch = "x86_64")]
mod packed {
    use core::arch::x86_64::{
        __m128, _mm_add_ps, _mm_cmpunord_ps, _mm_div_ps, _mm_loadu_ps, _mm_movemask_ps, _mm_mul_ps,
        _mm_set1_ps, _mm_sqrt_ps, _mm_storeu_ps, _mm_sub_ps,
    };

    use super::Lane;
    #[derive(Clone, Copy)]
    pub(super) struct Packed(__m128);
    macro_rules! arithmetic {
        ($trait:ident, $method:ident, $intrinsic:ident) => {
            impl std::ops::$trait for Packed {
                type Output = Self;
                #[inline(always)]
                fn $method(self, other: Self) -> Self {
                    // SAFETY: SSE2 is the x86-64 deployment baseline.
                    Self(unsafe { $intrinsic(self.0, other.0) })
                }
            }
        };
    }
    arithmetic!(Add, add, _mm_add_ps);
    arithmetic!(Sub, sub, _mm_sub_ps);
    arithmetic!(Mul, mul, _mm_mul_ps);
    arithmetic!(Div, div, _mm_div_ps);
    impl Lane for Packed {
        const WIDTH: usize = 4;
        #[inline(always)]
        unsafe fn load(pointer: *const f32) -> Self {
            // SAFETY: four initialized unaligned lanes, established by caller.
            Self(unsafe { _mm_loadu_ps(pointer) })
        }

        #[inline(always)]
        unsafe fn store(self, pointer: *mut f32) {
            // SAFETY: four exclusive writable lanes, established by caller.
            unsafe {
                _mm_storeu_ps(pointer, self.0);
            }
        }

        #[inline(always)]
        fn splat(value: f32) -> Self {
            // SAFETY: SSE2 baseline.
            Self(unsafe { _mm_set1_ps(value) })
        }

        #[inline(always)]
        fn sqrt(self) -> Self {
            // SAFETY: SSE2 baseline.
            Self(unsafe { _mm_sqrt_ps(self.0) })
        }

        #[inline(always)]
        fn canonical_add(self, other: Self) -> Self {
            let result = self + other;
            // SAFETY: SSE2 baseline; temporary arrays have four initialized lanes.
            unsafe {
                if _mm_movemask_ps(_mm_cmpunord_ps(result.0, result.0)) == 0 {
                    return result;
                }
                let mut left = [0.0; 4];
                let mut right = [0.0; 4];
                _mm_storeu_ps(left.as_mut_ptr(), self.0);
                _mm_storeu_ps(right.as_mut_ptr(), other.0);
                let repaired = std::array::from_fn::<_, 4, _>(|index| {
                    crate::developer::fusion::sum(left[index], right[index])
                });
                Self(_mm_loadu_ps(repaired.as_ptr()))
            }
        }

        #[inline(always)]
        fn canonical_multiply(self, other: Self) -> Self {
            let result = self * other;
            // SAFETY: SSE2 baseline; temporary arrays have four initialized lanes.
            unsafe {
                if _mm_movemask_ps(_mm_cmpunord_ps(result.0, result.0)) == 0 {
                    return result;
                }
                let mut left = [0.0; 4];
                let mut right = [0.0; 4];
                _mm_storeu_ps(left.as_mut_ptr(), self.0);
                _mm_storeu_ps(right.as_mut_ptr(), other.0);
                let repaired = std::array::from_fn::<_, 4, _>(|index| {
                    super::product(left[index], right[index])
                });
                Self(_mm_loadu_ps(repaired.as_ptr()))
            }
        }
    }
}

/// # Safety
/// Inputs contain `work.1` initialized F32 values and outputs contain that many
/// exclusive writable values; outputs are disjoint from inputs and one another.
pub(super) unsafe fn run(
    kind: OptimizerKind,
    pointers: ([*const f32; 4], [*mut f32; 3]),
    work: (&[f32; 8], usize),
) {
    if kind == OptimizerKind::AdamW {
        // SAFETY: the caller established the same complete four-input/three-output spans.
        unsafe {
            run_adamw(pointers, work);
        }
        return;
    }

    let (coefficients, n) = work;
    let mut index = 0;

    #[cfg(target_arch = "x86_64")]
    while index + <packed::Packed as Lane>::WIDTH <= n {
        // SAFETY: four valid input and exclusive output lanes remain in every group.
        unsafe {
            step::<packed::Packed>(kind, (&pointers, coefficients), index);
        }
        index += <packed::Packed as Lane>::WIDTH;
    }

    while index < n {
        // SAFETY: exactly one valid tail lane remains in every group.
        unsafe {
            step::<f32>(kind, (&pointers, coefficients), index);
        }
        index += 1;
    }
}

/// # Safety
/// Every input/output pointer has `L::WIDTH` readable/exclusive writable values
/// starting at `index`, respectively; output spans are disjoint from inputs.
unsafe fn step<L: Lane>(
    kind: OptimizerKind,
    data: (&([*const f32; 4], [*mut f32; 3]), &[f32; 8]),
    index: usize,
) {
    let ((inputs, outputs), coefficients) = data;

    // SAFETY: run proves L::WIDTH valid lanes at this index for every pointer.
    unsafe {
        let parameter = L::load(inputs[0].add(index));
        let gradient = L::load(inputs[1].add(index));
        let first = L::load(inputs[2].add(index));
        let coefficient = |index| L::splat(coefficients[index]);

        if kind == OptimizerKind::Momentum {
            let momentum = coefficient(0)
                .canonical_multiply(first)
                .canonical_add(gradient);
            (parameter - coefficient(1).canonical_multiply(momentum)).store(outputs[0].add(index));
            momentum.store(outputs[1].add(index));
            return;
        }

        let first = coefficient(0)
            .canonical_multiply(first)
            .canonical_add(coefficient(2).canonical_multiply(gradient));
        let second = coefficient(1)
            .canonical_multiply(L::load(inputs[3].add(index)))
            .canonical_add(
                coefficient(3).canonical_multiply(gradient.canonical_multiply(gradient)),
            );

        let first_hat = first / coefficient(6);
        let second_hat = second / coefficient(7);
        let denominator = second_hat.sqrt().canonical_add(coefficient(5));

        (parameter - coefficient(4).canonical_multiply(first_hat / denominator))
            .store(outputs[0].add(index));
        first.store(outputs[1].add(index));
        second.store(outputs[2].add(index));
    }
}

/// # Safety
/// Four initialized input spans and three exclusive output spans contain `work.1` F32 cells.
unsafe fn run_adamw(pointers: ([*const f32; 4], [*mut f32; 3]), work: (&[f32; 8], usize)) {
    let (coefficients, count) = work;

    if count == 0 {
        return;
    }
    let mut index = 0;
    #[cfg(target_arch = "x86_64")]
    while index + <packed::Packed as Lane>::WIDTH <= count {
        // SAFETY: four valid initialized input and exclusive output lanes remain.
        unsafe {
            adamw_step::<packed::Packed>((&pointers, coefficients), index);
        }
        index += <packed::Packed as Lane>::WIDTH;
    }

    while index < count {
        // SAFETY: one valid initialized input and exclusive output lane remains.
        unsafe {
            adamw_step::<f32>((&pointers, coefficients), index);
        }
        index += 1;
    }
}

/// # Safety
/// `L::WIDTH` initialized input and exclusive output lanes exist at the supplied index.
unsafe fn adamw_step<L: Lane>(data: (&([*const f32; 4], [*mut f32; 3]), &[f32; 8]), index: usize) {
    let ((inputs, outputs), coefficients) = data;
    let coefficient = |index| L::splat(coefficients[index]);
    // SAFETY: run_adamw proves L::WIDTH complete input and output spans at index.
    unsafe {
        let parameter = L::load(inputs[0].add(index)).canonical_multiply(coefficient(4));
        let gradient = L::load(inputs[1].add(index));
        let first = coefficient(0)
            .canonical_multiply(L::load(inputs[2].add(index)))
            .canonical_add(coefficient(2).canonical_multiply(gradient));
        let second = coefficient(1)
            .canonical_multiply(L::load(inputs[3].add(index)))
            .canonical_add(
                coefficient(3).canonical_multiply(gradient.canonical_multiply(gradient)),
            );

        let denominator = (second.sqrt() / coefficient(6)).canonical_add(coefficient(5));
        let delta = (first / denominator).canonical_multiply(coefficient(7));

        (parameter - delta).store(outputs[0].add(index));
        first.store(outputs[1].add(index));
        second.store(outputs[2].add(index));
    }
}
