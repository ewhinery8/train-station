//! Fixed-tree centered moments avoid overflowing the sum of large constant rows.

use crate::ops::layer_norm::storage::Float;
use crate::ops::shared::canonical::CanonicalFloat;
#[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
use crate::ops::shared::canonical::reduce_blocks;
#[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
use crate::ops::shared::lane_ops::LaneOps;
use crate::ops::shared::simd::Isa;

#[derive(Clone, Copy)]
pub(super) struct Moments<F> {
    count: usize,
    mean: F,
    centered: F,
}

impl<F: Float> Moments<F> {
    #[inline]
    pub(super) const fn single(value: F) -> Self {
        Self {
            count: 1,
            mean: value,
            centered: F::ZERO,
        }
    }

    #[inline]
    pub(super) const fn mean(self) -> F {
        self.mean
    }

    #[inline]
    pub(super) fn variance(self) -> F {
        self.centered / F::from_f64(self.count as f64)
    }

    #[inline]
    fn combine(self, right: Self) -> Self {
        if self.count == 0 {
            return right;
        }
        if right.count == 0 {
            return self;
        }

        let count = self.count + right.count;
        let delta = right.mean - self.mean;
        let fraction = F::from_f64(right.count as f64) / F::from_f64(count as f64);
        let correction = (delta * delta) * (F::from_f64(self.count as f64) * fraction);
        Self {
            count,
            mean: self.mean + delta * fraction,
            centered: (self.centered + right.centered) + correction,
        }
    }
}

impl<F: Float> std::ops::Add for Moments<F> {
    type Output = Self;

    #[inline]
    fn add(self, right: Self) -> Self {
        self.combine(right)
    }
}

impl<F: Float> CanonicalFloat for Moments<F> {
    const ZERO: Self = Self {
        count: 0,
        mean: F::ZERO,
        centered: F::ZERO,
    };
}

pub(super) fn mapped<F: Float>(
    count: usize,
    isa: Option<Isa>,
    load: impl Fn(usize) -> F,
) -> Moments<F> {
    #[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
    {
        macro_rules! dispatch {
            ($runner:ident) => {
                reduce_blocks((0, count.div_ceil(F::LANES * 16)), |block| {
                    // SAFETY: the kernel registration proves the ISA; load covers this block.
                    unsafe { $runner(count, block, &load) }
                })
            };
        }

        match isa {
            Some(Isa::Sse) => return dispatch!(sse),
            Some(Isa::Avx2) => return dispatch!(avx2),
            Some(Isa::Avx512) => return dispatch!(avx512),
            None => {}
        }
    }

    let _ = isa;
    crate::ops::layer_norm::storage::sum(count, F::LANES, |index| Moments::single(load(index)))
}

macro_rules! moments_kernel {
    ($name:ident, $feature:literal, $lanes:ident, $registers:expr) => {
        /// # Safety
        /// The host supports the target features and load covers every logical input index.
        #[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
        #[target_feature(enable = $feature)]
        unsafe fn $name<F: Float>(
            count: usize,
            block: usize,
            load: &impl Fn(usize) -> F,
        ) -> Moments<F> {
            block_moments::<F, F::$lanes, $registers>(count, block, load)
        }
    };
}
moments_kernel!(sse, "sse2", Sse, 16);
moments_kernel!(avx2, "avx2", Avx2, 8);
moments_kernel!(avx512, "avx512f", Avx512, 4);

/// The full groups have equal counts in every lane. Merge each new singleton using
/// exactly the scalar expression, then restore scalar slots for the tail and tree.
#[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
#[inline(always)]
fn block_moments<F: Float, L: LaneOps<Elem = F>, const REGISTERS: usize>(
    count: usize,
    block: usize,
    load: &impl Fn(usize) -> F,
) -> Moments<F> {
    let start = block * F::LANES * 16;
    let limit = count.min(start + F::LANES * 16);
    let mut means = [L::splat(F::ZERO); REGISTERS];
    let mut centered = [L::splat(F::ZERO); REGISTERS];
    let mut cursor = start;
    let mut samples = 0;

    while cursor + F::LANES <= limit {
        let fraction = F::from_f64(1.0) / F::from_f64((samples + 1) as f64);
        let correction_scale = F::from_f64(samples as f64) * fraction;

        for register in 0..REGISTERS {
            let mut values = [F::ZERO; 16];

            for (lane, slot) in values.iter_mut().take(L::WIDTH).enumerate() {
                *slot = load(cursor + register * L::WIDTH + lane);
                if !slot.to_f64().is_finite() {
                    return crate::ops::layer_norm::storage::sum(
                        limit - start,
                        F::LANES,
                        |index| Moments::single(load(start + index)),
                    );
                }
            }

            // SAFETY: the initialized local array covers L, and the caller gates its ISA.
            let value = unsafe { L::load(values.as_ptr()) };

            if samples == 0 {
                means[register] = value;
            } else {
                let delta = value.sub(means[register]);
                means[register] = means[register].add(delta.mul(L::splat(fraction)));
                let correction = delta.mul(delta).mul(L::splat(correction_scale));
                centered[register] = centered[register].add(L::splat(F::ZERO)).add(correction);
            }
        }

        samples += 1;
        cursor += F::LANES;
    }

    let mut partials = [Moments::ZERO; 64];
    for register in 0..REGISTERS {
        let mut mean = [F::ZERO; 16];
        let mut center = [F::ZERO; 16];

        // SAFETY: both initialized local arrays cover L; its ISA is enabled by the caller.
        unsafe {
            means[register].store(mean.as_mut_ptr());
            centered[register].store(center.as_mut_ptr());
        }

        for lane in 0..L::WIDTH {
            partials[register * L::WIDTH + lane] = Moments {
                count: samples,
                mean: mean[lane],
                centered: center[lane],
            };
        }
    }

    for index in cursor..limit {
        let lane = (index - start) % F::LANES;
        partials[lane] = partials[lane] + Moments::single(load(index));
    }

    let mut width = F::LANES / 2;
    while width > 0 {
        for lane in 0..width {
            partials[lane] = partials[lane] + partials[lane + width];
        }
        width /= 2;
    }

    partials[0]
}

#[cfg(test)]
mod tests;
