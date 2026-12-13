//! Shared word helpers of the complex LibTorch-table tests: the complex and real element traits,
//! the class and ULP comparison of probe words, and tensor builders over words.
#![allow(clippy::min_ident_chars, dead_code)]
use train_station::{BackwardOptions, C64, C128, Tensor};

pub(crate) type Functional = fn(&Tensor) -> Result<Tensor, train_station::TensorError>;

/// A complex element whose components are the probe's words.
pub(crate) trait Complex: train_station::Element + Copy {
    const NAME: &'static str;
    /// Allowed distance, in units in the last place, from LibTorch for a finite component.
    const ULPS: u64;
    const BITS: u32;

    fn from_words(real: u64, imaginary: u64) -> Self;
    fn to_words(self) -> (u64, u64);
}

impl Complex for C64 {
    const NAME: &'static str = "c64";
    const ULPS: u64 = 8;
    const BITS: u32 = 32;

    fn from_words(real: u64, imaginary: u64) -> Self {
        C64::new(
            f32::from_bits(real as u32),
            f32::from_bits(imaginary as u32),
        )
    }

    fn to_words(self) -> (u64, u64) {
        (u64::from(self.re.to_bits()), u64::from(self.im.to_bits()))
    }
}

impl Complex for C128 {
    const NAME: &'static str = "c128";
    const ULPS: u64 = 8;
    const BITS: u32 = 64;

    fn from_words(real: u64, imaginary: u64) -> Self {
        C128::new(f64::from_bits(real), f64::from_bits(imaginary))
    }

    fn to_words(self) -> (u64, u64) {
        (self.re.to_bits(), self.im.to_bits())
    }
}

/// A real element for the `abs` rows.
pub(crate) trait Real: train_station::Element + Copy {
    fn from_word(word: u64) -> Self;
    fn to_word(self) -> u64;
}

impl Real for f32 {
    fn from_word(word: u64) -> Self {
        f32::from_bits(word as u32)
    }

    fn to_word(self) -> u64 {
        u64::from(self.to_bits())
    }
}

impl Real for f64 {
    fn from_word(word: u64) -> Self {
        f64::from_bits(word)
    }

    fn to_word(self) -> u64 {
        self.to_bits()
    }
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub(crate) enum Class {
    Nan,
    Infinite(bool),
    Zero(bool),
    Finite,
}

pub(crate) fn class(word: u64, bits: u32) -> Class {
    let fraction_bits = if bits == 64 { 52 } else { 23 };
    let exponent_bits = bits - 1 - fraction_bits;
    let exponent = (word >> fraction_bits) & ((1_u64 << exponent_bits) - 1);
    let fraction = word & ((1_u64 << fraction_bits) - 1);
    let negative = word & (1_u64 << (bits - 1)) != 0;

    match (
        exponent == (1_u64 << exponent_bits) - 1,
        exponent == 0 && fraction == 0,
        fraction,
    ) {
        (true, _, 0) => Class::Infinite(negative),
        (true, _, _) => Class::Nan,
        (_, true, _) => Class::Zero(negative),
        _ => Class::Finite,
    }
}

/// Distance in ULPs between two words through the monotone integer order of the format.
pub(crate) fn ulps(left: u64, right: u64, bits: u32) -> u64 {
    let sign = 1_u64 << (bits - 1);
    let mask = if bits == 64 {
        u64::MAX
    } else {
        (1_u64 << bits) - 1
    };

    let ordered = |word: u64| {
        if word & sign != 0 {
            !word & mask
        } else {
            word | sign
        }
    };

    ordered(left).abs_diff(ordered(right))
}

/// The magnitude of a finite word as `f64`, for the larger-component bound.
pub(crate) fn magnitude(word: u64, bits: u32) -> f64 {
    if bits == 64 {
        f64::from_bits(word).abs()
    } else {
        f64::from(f32::from_bits(word as u32)).abs()
    }
}

/// The value of a word as `f64`.
pub(crate) fn signed(word: u64, bits: u32) -> f64 {
    if bits == 64 {
        f64::from_bits(word)
    } else {
        f64::from(f32::from_bits(word as u32))
    }
}

/// One ULP of the format at `value`, as `f64`.
pub(crate) fn unit_in_last_place(value: f64, bits: u32) -> f64 {
    if bits == 64 {
        f64::from_bits(value.to_bits() + 1) - value
    } else {
        f64::from(f32::from_bits((value as f32).to_bits() + 1)) - value
    }
}

/// Whether this host's math library is the one the LibTorch tables were recorded with (glibc).
/// Complex components call the platform's real functions, so elsewhere words are compared only
/// as numbers or not: a finite word may differ by more than the bound, a zero in sign, and an
/// overflow may give infinity where glibc gives NaN.
const RECORDING_HOST: bool = cfg!(all(target_os = "linux", target_env = "gnu"));

/// The bound of [`assert_words`].
#[derive(Clone, Copy)]
pub(crate) struct Tolerance {
    pub(crate) bits: u32,
    pub(crate) ulp_limit: u64,
    pub(crate) group: usize,
    pub(crate) floor: f64,
}

/// Words in groups (a complex pair, or one real word): the same class, and, on the recording host,
/// a finite word within the ULP bound of its own value or of the largest word of its group (and
/// of `floor`, the magnitude a cancelling sum starts from).
pub(crate) fn assert_words(label: &str, (actual, wanted): (&[u64], &[u64]), tolerance: Tolerance) {
    let Tolerance {
        bits,
        ulp_limit,
        group,
        floor,
    } = tolerance;

    assert_eq!(actual.len(), wanted.len(), "{label}: length");
    let mut wrong = Vec::new();

    for start in (0..actual.len()).step_by(group) {
        let large = wanted[start..start + group]
            .iter()
            .map(|&word| magnitude(word, bits))
            .fold(floor, f64::max)
            .min(f64::MAX);

        for index in start..start + group {
            let (got, want) = (actual[index], wanted[index]);
            let (got_class, want_class) = (class(got, bits), class(want, bits));
            let numbers = |class: Class| matches!(class, Class::Finite | Class::Zero(_));
            let agrees = if !RECORDING_HOST {
                numbers(got_class) == numbers(want_class)
            } else if numbers(got_class) && numbers(want_class) {
                // Two zeros agree in sign; otherwise a ULP bound of the value or of the group.
                let both_zero = matches!((got_class, want_class), (Class::Zero(_), Class::Zero(_)));
                let absolute = (signed(got, bits) - signed(want, bits)).abs();

                if both_zero {
                    got_class == want_class
                } else {
                    ulps(got, want, bits) <= ulp_limit
                        || absolute <= ulp_limit as f64 * unit_in_last_place(large, bits)
                }
            } else {
                got_class == want_class
            };

            if !agrees {
                wrong.push(format!(
                    "[{index}]: {got:#x}, LibTorch {want:#x} ({} ULP)",
                    ulps(got, want, bits)
                ));
            }
        }
    }

    assert!(wrong.is_empty(), "{label}: {}", wrong.join("; "));
}

pub(crate) fn complex_tensor<C: Complex>(words: &[u64], shape: &[usize]) -> Tensor {
    let values: Vec<C> = words
        .chunks(2)
        .map(|pair| C::from_words(pair[0], pair[1]))
        .collect();
    Tensor::from_slice(&values).unwrap().reshape(shape).unwrap()
}

pub(crate) fn real_tensor<R: Real>(words: &[u64], shape: &[usize]) -> Tensor {
    let values: Vec<R> = words.iter().map(|&word| R::from_word(word)).collect();
    Tensor::from_slice(&values).unwrap().reshape(shape).unwrap()
}

pub(crate) fn complex_words<C: Complex>(tensor: &Tensor) -> Vec<u64> {
    tensor
        .contiguous()
        .unwrap()
        .to_vec::<C>()
        .unwrap()
        .into_iter()
        .flat_map(|value| {
            let (real, imaginary) = value.to_words();
            [real, imaginary]
        })
        .collect()
}

pub(crate) fn real_words<R: Real>(tensor: &Tensor) -> Vec<u64> {
    tensor
        .contiguous()
        .unwrap()
        .to_vec::<R>()
        .unwrap()
        .into_iter()
        .map(R::to_word)
        .collect()
}

pub(crate) fn backward(output: &Tensor, seed: Tensor) {
    output
        .backward_with(BackwardOptions::new().with_seed(seed).with_retain(false))
        .unwrap();
}

pub(crate) fn real_bytes(tensor: &Tensor, bits: u32) -> Vec<u64> {
    if bits == 64 {
        real_words::<f64>(tensor)
    } else {
        real_words::<f32>(tensor)
    }
}
