//! Half class-index publication boundaries and fixed NLL loss reduction.

use crate::ops::shared::canonical::{CanonicalFloat, reduce_blocks};

use super::typed_float::Storage;
use crate::ops::cross_entropy::operand::{ClassWeights, Targets};

#[inline]
pub(in crate::ops::cross_entropy) fn serves<S: Storage>(
    targets: Targets<'_, S>,
    weights: ClassWeights<'_, S>,
) -> bool {
    size_of::<S>() == 2 && !targets.is_probability() && !weights.is_present()
}

#[inline]
pub(in crate::ops::cross_entropy) fn rounded<S: Storage>(value: S::Float) -> S::Float {
    S::narrow(value).widen()
}

#[inline]
pub(in crate::ops::cross_entropy) fn combine<S: Storage>(
    terms: (S::Float, S::Float),
    factors: (S::Float, S::Float),
) -> S::Float {
    rounded::<S>(rounded::<S>(factors.0 * terms.0) + rounded::<S>(factors.1 * terms.1))
}

/// One source-row pass feeds the fixed half NLL cascade and canonical F32 smoothing sum.
/// Neither accumulator depends on the row team's completion order.
pub(in crate::ops::cross_entropy) fn losses<S: Storage>(
    count: usize,
    mut load: impl FnMut(usize) -> Option<(S::Float, S::Float)>,
) -> (S::Float, S::Float) {
    let logarithm = if count <= 1 {
        0
    } else {
        count.saturating_sub(1).ilog2() + 1
    };
    let power = 4usize.max(logarithm as usize / 8);
    let mask = (1usize << power) - 1;
    let mut partials = [S::Float::ZERO; 8];

    let smoothing = reduce_blocks((0, count.div_ceil(1024)), |block| {
        let mut lanes = [S::Float::ZERO; 64];

        for row in block * 1024..count.min((block + 1) * 1024) {
            let Some((nll, smooth)) = load(row) else {
                continue;
            };
            partials[0] = rounded::<S>(partials[0] + nll);

            for level in 0..7 {
                if row & (mask << (level * power)) != 0 {
                    break;
                }
                partials[level + 1] = rounded::<S>(partials[level + 1] + partials[level]);
                partials[level] = S::Float::ZERO;
            }

            lanes[row % 64] = lanes[row % 64] + smooth;
        }

        for width in [32, 16, 8, 4, 2, 1] {
            for lane in 0..width {
                lanes[lane] = lanes[lane] + lanes[lane + width];
            }
        }

        lanes[0]
    });

    let nll = partials
        .into_iter()
        .fold(S::Float::ZERO, |sum, value| rounded::<S>(sum + value));

    (nll, rounded::<S>(smoothing))
}

#[cfg(test)]
mod tests;
