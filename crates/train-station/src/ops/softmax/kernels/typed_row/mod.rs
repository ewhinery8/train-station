//! Ordered max-sum and packed normalization for F64 and widened half storage.

use std::ops::Add;

use crate::ops::shared::canonical::{CanonicalFloat, reduce_blocks};
#[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
use crate::ops::shared::lane_ops::{LaneElement, LaneOps};
use crate::ops::shared::simd::Isa;

#[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
use super::float::{Exponential, FirstMaximum};
use super::float::{RowFloat, RowStorage, first_maximum, read, write};

#[derive(Clone, Copy, Debug)]
pub(in crate::ops::softmax) struct Statistics<F> {
    maximum: F,
    sum: F,
}

impl<F: RowFloat> CanonicalFloat for Statistics<F> {
    const ZERO: Self = Self {
        maximum: F::NEG_INFINITY,
        sum: F::ZERO,
    };
}

impl<F: RowFloat> Add for Statistics<F> {
    type Output = Self;

    #[inline]
    fn add(self, right: Self) -> Self {
        let maximum = first_maximum(self.maximum, right.maximum);
        let sum = if maximum == F::NEG_INFINITY {
            F::ZERO
        } else {
            self.sum * (self.maximum - maximum).exp() + right.sum * (right.maximum - maximum).exp()
        };

        Self { maximum, sum }
    }
}

pub(in crate::ops::softmax) fn statistics<F: RowFloat>(
    count: usize,
    load: impl Fn(usize) -> F,
) -> Statistics<F> {
    reduce_blocks((0, count.div_ceil(F::BLOCK)), |block| {
        scalar_block(count, block, &load)
    })
}

/// Packed statistics without materializing log-softmax. The caller owns the ISA gate.
///
/// # Safety
/// `source` covers `count` initialized storage elements and the host supports `isa`.
pub(crate) unsafe fn packed_statistics<S: RowStorage>(
    isa: Option<Isa>,
    source: *const S,
    count: usize,
) -> (S::Float, S::Float) {
    #[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
    {
        // SAFETY: the caller proves the complete row span and selected ISA.
        let result = unsafe {
            match isa {
                Some(Isa::Sse) => statistics_sse::<S>(source, count),
                Some(Isa::Avx2) => statistics_avx2::<S>(source, count),
                Some(Isa::Avx512) => statistics_avx512::<S>(source, count),
                None => statistics(count, |index| {
                    read::<S>(source.cast(), index * size_of::<S>())
                }),
            }
        };
        (result.maximum, result.sum)
    }
    #[cfg(not(any(target_arch = "x86", target_arch = "x86_64")))]
    {
        let _ = isa;
        let result = statistics(count, |index| {
            read::<S>(source.cast(), index * size_of::<S>())
        });
        (result.maximum, result.sum)
    }
}

macro_rules! statistics_kernel {
    ($name:ident, $feature:literal, $lanes:ident, $registers:expr) => {
        /// # Safety
        /// The caller proves the initialized row span and the named target features.
        #[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
        #[target_feature(enable = $feature)]
        unsafe fn $name<S: RowStorage>(source: *const S, count: usize) -> Statistics<S::Float> {
            reduce_blocks((0, count.div_ceil(S::Float::BLOCK)), |block| {
                // SAFETY: this block is bounded by the initialized row; this function gates L.
                unsafe {
                    packed_block::<S, <S::Float as LaneElement>::$lanes, $registers>(
                        source, count, block,
                    )
                }
            })
        }
    };
}
statistics_kernel!(statistics_sse, "sse2", Sse, 16);
statistics_kernel!(statistics_avx2, "avx2,fma", Avx2, 8);
statistics_kernel!(statistics_avx512, "avx512f", Avx512, 4);

fn scalar_block<F: RowFloat>(
    count: usize,
    block: usize,
    load: &impl Fn(usize) -> F,
) -> Statistics<F> {
    let start = block * F::BLOCK;
    let limit = count.min(start + F::BLOCK);
    let mut maximum = load(start);

    for index in start + 1..limit {
        maximum = first_maximum(maximum, load(index));
    }

    if maximum == F::NEG_INFINITY {
        return Statistics {
            maximum,
            sum: F::ZERO,
        };
    }

    let mut lanes = [F::ZERO; 64];
    for index in start..limit {
        let lane = (index - start) % F::LANES;
        lanes[lane] = lanes[lane] + (load(index) - maximum).exp();
    }

    Statistics {
        maximum,
        sum: fold::<F>(&mut lanes),
    }
}

#[inline(always)]
fn fold<F: RowFloat>(lanes: &mut [F; 64]) -> F {
    let mut width = F::LANES / 2;
    while width != 0 {
        for index in 0..width {
            lanes[index] = lanes[index] + lanes[index + width];
        }
        width /= 2;
    }
    lanes[0]
}

#[inline(always)]
fn result<F: RowFloat, const LOG: bool>(value: F, statistics: Statistics<F>, shift: F) -> F {
    if !statistics.maximum.is_finite() {
        F::NAN
    } else if LOG {
        value - statistics.maximum - shift
    } else {
        (value - statistics.maximum).exp() / statistics.sum
    }
}

/// # Safety
/// The pointers and strides cover a live initialized source row and an exclusive output row;
/// the spans do not overlap, and the host supports `isa`.
#[allow(clippy::too_many_arguments)]
pub(in crate::ops::softmax) unsafe fn run<S: RowStorage, const LOG: bool>(
    isa: Option<Isa>,
    pointers: (*const u8, *mut u8),
    strides: (isize, isize),
    count: usize,
) {
    #[cfg(not(any(target_arch = "x86", target_arch = "x86_64")))]
    let _ = isa;
    #[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
    if strides == (size_of::<S>() as isize, size_of::<S>() as isize) {
        // SAFETY: row binding proves both packed spans and the selected ISA.
        unsafe {
            match isa {
                #[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
                Some(Isa::Sse) => return sse::<S, LOG>(pointers, count),
                #[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
                Some(Isa::Avx2) => return avx2::<S, LOG>(pointers, count),
                #[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
                Some(Isa::Avx512) => return avx512::<S, LOG>(pointers, count),
                _ => (),
            }
        }
    }

    let statistics = statistics(count, |index| {
        read::<S>(
            pointers
                .0
                .wrapping_offset((index as isize).wrapping_mul(strides.0)),
            0,
        )
    });
    let shift = statistics.sum.ln();

    for index in 0..count {
        let value = read::<S>(
            pointers
                .0
                .wrapping_offset((index as isize).wrapping_mul(strides.0)),
            0,
        );
        write::<S>(
            pointers
                .1
                .wrapping_offset((index as isize).wrapping_mul(strides.1)),
            0,
            result::<_, LOG>(value, statistics, shift),
        );
    }
}

macro_rules! packed_kernel {
    ($name:ident, $feature:literal, $lanes:ident, $registers:expr, $statistics:ident) => {
        /// # Safety
        /// The host supports the target features and both pointers cover `count` disjoint
        /// initialized source and exclusive destination storage elements.
        #[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
        #[target_feature(enable = $feature)]
        unsafe fn $name<S: RowStorage, const LOG: bool>(
            pointers: (*const u8, *mut u8),
            count: usize,
        ) {
            // SAFETY: the caller proves the packed spans; this region supplies the lane ISA.
            // The statistics come from the function gated on the same features: a block
            // closure made in `packed` would carry none of them.
            unsafe {
                let source = pointers.0.cast::<S>();
                let destination = pointers.1.cast::<S>();

                // A softmax row of one block whose storage holds its float keeps each
                // term as the statistics pass forms it, and forms none twice.
                if !LOG && S::KEEPS && count != 0 && count <= S::Float::BLOCK {
                    let (statistics, kept) = kept_block::<
                        S,
                        <S::Float as LaneElement>::$lanes,
                        $registers,
                        true,
                    >((source, destination), count, 0);

                    if kept {
                        scaled::<S, <S::Float as LaneElement>::$lanes>(
                            destination,
                            count,
                            statistics.sum,
                        );
                    } else {
                        packed::<S, <S::Float as LaneElement>::$lanes, LOG>(
                            pointers, count, statistics,
                        );
                    }
                    return;
                }

                let statistics = $statistics::<S>(source, count);
                packed::<S, <S::Float as LaneElement>::$lanes, LOG>(pointers, count, statistics)
            };
        }
    };
}
packed_kernel!(sse, "sse2", Sse, 16, statistics_sse);
packed_kernel!(avx2, "avx2,fma", Avx2, 8, statistics_avx2);
packed_kernel!(avx512, "avx512f", Avx512, 4, statistics_avx512);

/// Divides `count` kept `exp(x - max)` terms by the row sum, in place: the quotient
/// [`packed`] forms, without forming the exponential again.
///
/// # Safety
/// `destination` covers `count` initialized exclusive storage slots and the host supports `L`.
#[inline(always)]
#[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
unsafe fn scaled<S: RowStorage, L: LaneOps<Elem = S::Float>>(
    destination: *mut S,
    count: usize,
    sum: S::Float,
) {
    let mut index = 0;

    // SAFETY: full-width loads and stores stay inside the caller's slots.
    unsafe {
        while index + L::WIDTH <= count {
            let slot = destination.add(index);
            S::store(slot, S::load::<L>(slot).div(L::splat(sum)));
            index += L::WIDTH;
        }
    }

    for position in index..count {
        let offset = position * size_of::<S>();
        let term = read::<S>(destination.cast::<u8>(), offset);
        write::<S>(destination.cast::<u8>(), offset, term / sum);
    }
}

/// # Safety
/// Both pointers cover `count` disjoint initialized input and exclusive output elements;
/// the host supports `L`, and `statistics` are the row's.
#[inline(always)]
#[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
unsafe fn packed<S: RowStorage, L: LaneOps<Elem = S::Float>, const LOG: bool>(
    pointers: (*const u8, *mut u8),
    count: usize,
    statistics: Statistics<S::Float>,
) {
    let source = pointers.0.cast::<S>();
    let destination = pointers.1.cast::<S>();
    let shift = statistics.sum.ln();
    let mut index = 0;

    // Exceptional rows use the scalar result's fixed NaN bits at every width.
    if statistics.maximum.is_finite() {
        // SAFETY: full-width loads and stores stay inside the initialized and exclusive spans.
        unsafe {
            while index + L::WIDTH <= count {
                let shifted = S::load::<L>(source.add(index)).sub(L::splat(statistics.maximum));
                let output = if LOG {
                    shifted.sub(L::splat(shift))
                } else {
                    L::run_unary(Exponential, shifted).div(L::splat(statistics.sum))
                };
                S::store(destination.add(index), output);
                index += L::WIDTH;
            }
        }
    }

    for position in index..count {
        let value = read::<S>(pointers.0, position * size_of::<S>());
        write::<S>(
            pointers.1,
            position * size_of::<S>(),
            result::<_, LOG>(value, statistics, shift),
        );
    }
}

/// # Safety
/// The source covers `count` initialized storage elements, `block` is in range,
/// the host supports `L`, and `REGISTERS * L::WIDTH == S::Float::LANES`.
#[inline(always)]
#[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
unsafe fn packed_block<S: RowStorage, L: LaneOps<Elem = S::Float>, const REGISTERS: usize>(
    source: *const S,
    count: usize,
    block: usize,
) -> Statistics<S::Float> {
    // SAFETY: the caller's proof; nothing is written without `STORE`.
    let (statistics, _) = unsafe {
        kept_block::<S, L, REGISTERS, false>((source, std::ptr::null_mut()), count, block)
    };

    statistics
}

/// One vector of `exp(x - max)` terms at `position`, kept in the destination with `STORE`.
/// A function and not a closure: a closure made in a lane-generic body has none of the
/// caller's target features.
///
/// # Safety
/// As for [`kept_block`], with one full vector at `position` in both spans.
#[inline(always)]
#[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
unsafe fn terms<S: RowStorage, L: LaneOps<Elem = S::Float>, const STORE: bool>(
    (source, destination): (*const S, *mut S),
    position: usize,
    maximum: S::Float,
) -> L {
    // SAFETY: the caller proves one full vector at `position` in both spans.
    unsafe {
        let values = S::load::<L>(source.add(position));
        let terms = L::run_unary(Exponential, values.sub(L::splat(maximum)));
        if STORE {
            S::store(destination.add(position), terms);
        }

        terms
    }
}

/// [`packed_block`] that, with `STORE`, also writes every `exp(x - max)` term it sums to
/// its slot of the destination; the flag says whether it did. The ordered walk writes none.
///
/// # Safety
/// As for [`packed_block`]. With `STORE`, the destination covers `count` exclusive slots
/// apart from the source, and a slot holds the float exactly ([`RowStorage::KEEPS`]).
#[inline(always)]
#[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
unsafe fn kept_block<
    S: RowStorage,
    L: LaneOps<Elem = S::Float>,
    const REGISTERS: usize,
    const STORE: bool,
>(
    pointers: (*const S, *mut S),
    count: usize,
    block: usize,
) -> (Statistics<S::Float>, bool) {
    let (source, destination) = pointers;
    let start = block * S::Float::BLOCK;
    let limit = count.min(start + S::Float::BLOCK);
    let load = |index| read::<S>(source.cast(), index * size_of::<S>());

    // SAFETY: each scalar and complete register load is bounded by this initialized block.
    unsafe {
        let mut maxima = L::splat(S::Float::NEG_INFINITY);
        let mut index = start;
        while index + L::WIDTH <= limit {
            maxima = L::run_binary(FirstMaximum, maxima, S::load::<L>(source.add(index)));
            index += L::WIDTH;
        }

        let mut lanes = [S::Float::ZERO; 64];
        maxima.store(lanes.as_mut_ptr());
        let mut maximum = lanes[..L::WIDTH]
            .iter()
            .copied()
            .fold(S::Float::NEG_INFINITY, first_maximum);
        for position in index..limit {
            maximum = first_maximum(maximum, load(position));
        }

        if !maximum.is_finite() || maximum == S::Float::ZERO {
            return (scalar_block(count, block, &load), false);
        }

        let mut sums = [L::splat(S::Float::ZERO); REGISTERS];
        index = start;

        while index + S::Float::LANES <= limit {
            for (register, sum) in sums.iter_mut().enumerate() {
                let position = index + register * L::WIDTH;
                *sum = sum.add(terms::<S, L, STORE>(pointers, position, maximum));
            }
            index += S::Float::LANES;
        }

        for (register, sum) in sums.iter_mut().enumerate() {
            let position = index + register * L::WIDTH;
            if position + L::WIDTH <= limit {
                *sum = sum.add(terms::<S, L, STORE>(pointers, position, maximum));
            }
            sum.store(lanes.as_mut_ptr().add(register * L::WIDTH));
        }

        let tail = index + (limit - index) / L::WIDTH * L::WIDTH;
        for position in tail..limit {
            let lane = (position - start) % S::Float::LANES;
            let term = (load(position) - maximum).exp();
            if STORE {
                write::<S>(destination.cast::<u8>(), position * size_of::<S>(), term);
            }
            lanes[lane] = lanes[lane] + term;
        }

        let sum = fold::<S::Float>(&mut lanes);
        (Statistics { maximum, sum }, STORE)
    }
}

#[cfg(all(test, any(target_arch = "x86", target_arch = "x86_64")))]
mod tests;
