use crate::ops::layer_norm::moments::{Moments, mapped};
use crate::ops::layer_norm::storage::{Float, sum};
use crate::ops::shared::simd::Isa;

fn parity<F: Float>() {
    for count in [
        0, 1, 3, 7, 16, 17, 31, 32, 33, 63, 64, 65, 511, 512, 513, 1023, 1024, 1025, 2049,
    ] {
        for fixture in 0..6 {
            let load = |index| {
                let maximum = if size_of::<F>() == 4 {
                    f64::from(f32::MAX)
                } else {
                    f64::MAX
                };

                F::from_f64(match fixture {
                    0 => ((index * 7919 % 65521) as f64 - 32760.0) / 4096.0,
                    1 => [0.0, -0.0, f64::INFINITY, f64::NEG_INFINITY, f64::NAN][index % 5],
                    2 => maximum,
                    3 => {
                        if index % 3 == 0 {
                            -maximum
                        } else {
                            maximum
                        }
                    }
                    4 => [0.0, -0.0][index % 2],
                    _ => f64::from(f32::from_bits((index % 19) as u32)),
                })
            };

            let scalar = sum(count, F::LANES, |index| Moments::single(load(index)));
            for isa in [None, Some(Isa::Sse), Some(Isa::Avx2), Some(Isa::Avx512)] {
                if !Isa::optional_available(isa) {
                    continue;
                }

                let vector = mapped(count, isa, load);
                assert_eq!(vector.count, scalar.count);
                assert_eq!(
                    published(vector.mean),
                    published(scalar.mean),
                    "mean {count} {fixture} {isa:?}"
                );
                assert_eq!(
                    published(vector.centered),
                    published(scalar.centered),
                    "centered {count} {fixture} {isa:?}"
                );
            }
        }
    }
}

/// A moment's bits as layer norm publishes them: every NaN is one pattern (`Output::store`).
/// A merge that meets infinities and NaNs subtracts and multiplies NaNs, whose sign and
/// payload IEEE 754 and Rust leave to the compiled operand order, so only the class is fixed.
fn published<F: Float>(value: F) -> u64 {
    if value.is_nan() {
        f64::NAN.to_bits()
    } else {
        value.to_f64().to_bits()
    }
}

#[test]
fn vector_moments_preserve_the_incumbent_singleton_merge_tree() {
    parity::<f32>();
    parity::<f64>();
}
