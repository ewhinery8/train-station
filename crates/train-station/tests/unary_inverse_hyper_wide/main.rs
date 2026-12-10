//! R03.03c06a: `asin`, `acos`, `atan`, `sinh`, `cosh`, `tanh`, `asinh`, `acosh`, `atanh` and their
//! underscore forms on F64, F16 and BF16, and the functional promotion of Bool and every integer to
//! F32, against LibTorch 2.14 at the public contract. The tables are the bit words of the native
//! probe `r03-03c06a-probe.cpp` over a 64-value grid (infinities, both NaN signs, both zeros,
//! subnormals, the neighbors of +-1, the overflow and saturation arguments of the hyperbolic
//! functions and the largest finite values) at six seeds. A finite value or gradient agrees within
//! a few ULP of its format; zeros (with their sign), infinities and NaN agree exactly.
//!
//! Also here: the in-place forms equal the functional forms, every prefix of the grid (each vector
//! tail) and a transposed view equal the full grid bit for bit, the empty shape keeps its shape,
//! integers are converted to F32 and refuse the in-place form, the F64 values follow the host's
//! functions over sweeps, and the F64 gradients follow their closed forms.
//!
//! Two retained differences on F64 gradients (accuracy over parity, as the F32 audit of c06): where
//! `x * x` overflows (`|x| >= 1e154`) `atan`, `asinh` and `acosh` return the exact `seed / x^2` or
//! `seed / |x|` where ATen's `1 / (x * x + 1)` is zero or NaN, and the `tanh` gradient keeps the
//! factor `(1 - y) (1 + y)` where ATen's rounded `1 - y * y` loses up to a hundred ULP; each is
//! pinned against an independent value.
#![allow(clippy::min_ident_chars)]
#[rustfmt::skip]
mod table_bf16;
#[rustfmt::skip]
mod table_f16;
#[rustfmt::skip]
mod table_f64;
#[rustfmt::skip]
mod table_int;
mod host;
mod integers;

use train_station::{
    BOOL_DTYPE, BackwardOptions, Bf16, ErrorKind, F16, F32_DTYPE, I8_DTYPE, I16_DTYPE, I32_DTYPE,
    I64_DTYPE, Tensor, TensorError, U8_DTYPE, U16_DTYPE, U32_DTYPE, U64_DTYPE, no_grad,
};

type Functional = fn(&Tensor) -> Result<Tensor, TensorError>;
type InPlace = fn(&mut Tensor) -> Result<(), TensorError>;

/// An element type whose bit pattern is the probe's word.
trait Word: train_station::Element + Copy {
    const NAME: &'static str;
    const ONE: u64;
    /// Allowed distance, in units in the last place, from LibTorch for a finite value.
    const ULPS: u64;
    /// Width of the bit pattern.
    const BITS: u32;

    fn from_word(word: u64) -> Self;
    fn to_word(self) -> u64;
}

macro_rules! word {
    ($type:ty, $name:literal, $one:literal, $ulps:literal, $bits:literal, $from:expr, $to:expr) => {
        impl Word for $type {
            const NAME: &'static str = $name;
            const ONE: u64 = $one;
            const ULPS: u64 = $ulps;
            const BITS: u32 = $bits;

            fn from_word(word: u64) -> Self {
                $from(word)
            }

            fn to_word(self) -> u64 {
                $to(self)
            }
        }
    };
}
word!(
    f64,
    "f64",
    0x3ff0_0000_0000_0000,
    4,
    64,
    f64::from_bits,
    f64::to_bits
);
word!(
    f32,
    "f32",
    0x3f80_0000,
    4,
    32,
    |word| f32::from_bits(word as u32),
    |value: f32| u64::from(value.to_bits())
);
word!(
    F16,
    "f16",
    0x3c00,
    1,
    16,
    |word| F16::from_bits(word as u16),
    |value: F16| u64::from(value.to_bits())
);
word!(
    Bf16,
    "bf16",
    0x3f80,
    1,
    16,
    |word| Bf16::from_bits(word as u16),
    |value: Bf16| u64::from(value.to_bits())
);

/// How a word reads: the classes that must agree exactly.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
enum Class {
    Nan,
    Infinite(bool),
    Zero(bool),
    Finite,
}

fn class<T: Word>(word: u64) -> Class {
    let (fraction_bits, sign) = match T::BITS {
        64 => (52, 1_u64 << 63),
        32 => (23, 1_u64 << 31),
        16 if T::NAME == "f16" => (10, 1_u64 << 15),
        _ => (7, 1_u64 << 15),
    };

    let exponent_bits = T::BITS - 1 - fraction_bits;
    let exponent = (word >> fraction_bits) & ((1_u64 << exponent_bits) - 1);
    let fraction = word & ((1_u64 << fraction_bits) - 1);
    let negative = word & sign != 0;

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

/// Distance in ULPs between two finite words, through the monotone integer order of the format.
fn ulps<T: Word>(left: u64, right: u64) -> u64 {
    let sign = 1_u64 << (T::BITS - 1);
    let mask = if T::BITS == 64 {
        u64::MAX
    } else {
        (1_u64 << T::BITS) - 1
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

/// Whether `actual` is LibTorch's `wanted`: the same class and, for a finite word, within `T::ULPS`.
fn agrees<T: Word>(actual: u64, wanted: u64) -> bool {
    let (actual_class, wanted_class) = (class::<T>(actual), class::<T>(wanted));
    actual_class == wanted_class
        && (actual_class != Class::Finite || ulps::<T>(actual, wanted) <= T::ULPS)
}

/// Every entry agrees with LibTorch, or is accepted by `retained` (index and actual word).
fn assert_words<T: Word>(
    label: &str,
    (actual, wanted): (&[u64], &[u64]),
    retained: &dyn Fn(usize, u64) -> bool,
) {
    assert_eq!(actual.len(), wanted.len(), "{label}: length");

    let wrong: Vec<String> = (0..actual.len())
        .filter(|&index| {
            !agrees::<T>(actual[index], wanted[index]) && !retained(index, actual[index])
        })
        .map(|index| {
            format!(
                "[{index}]: {:#x}, LibTorch {:#x} ({} ULP)",
                actual[index],
                wanted[index],
                ulps::<T>(actual[index], wanted[index])
            )
        })
        .collect();

    assert!(wrong.is_empty(), "{label}: {}", wrong.join("; "));
}

/// How a gradient may differ from LibTorch (F64 only; see the module comment).
#[derive(Clone, Copy, PartialEq)]
enum Retained {
    None,
    /// `|x| >= 1e154`: the library keeps the exact quotient where ATen's square overflows.
    LargeInput,
    /// The exact `seed * sech^2(x)` within the format's ULPs.
    Tanh,
}

/// The probe rows of one operation: the value and the gradient at each seed.
struct Rows {
    name: &'static str,
    apply: Functional,
    apply_in_place: InPlace,
    value: &'static [u64],
    grads: &'static [&'static [u64]; 6],
    retained: Retained,
}

/// The probe tables of one dtype.
struct Tables {
    values: &'static [u64],
    seeds: &'static [u64],
    rows: [Rows; 9],
}

macro_rules! row {
    ($module:ident, $name:literal, $apply:expr, $in_place:expr, $value:ident, $grads:ident, $retained:expr) => {
        Rows {
            name: $name,
            apply: $apply,
            apply_in_place: $in_place,
            value: $module::$value,
            grads: &$module::$grads,
            retained: $retained,
        }
    };
}

macro_rules! tables {
    ($module:ident, $wide:expr) => {
        Tables {
            values: $module::VALUES,
            seeds: $module::SEEDS,
            rows: [
                row!(
                    $module,
                    "asin",
                    Tensor::asin,
                    Tensor::asin_,
                    ASIN_VALUE,
                    ASIN_GRADS,
                    Retained::None
                ),
                row!(
                    $module,
                    "acos",
                    Tensor::acos,
                    Tensor::acos_,
                    ACOS_VALUE,
                    ACOS_GRADS,
                    Retained::None
                ),
                row!(
                    $module,
                    "atan",
                    Tensor::atan,
                    Tensor::atan_,
                    ATAN_VALUE,
                    ATAN_GRADS,
                    if $wide {
                        Retained::LargeInput
                    } else {
                        Retained::None
                    }
                ),
                row!(
                    $module,
                    "sinh",
                    Tensor::sinh,
                    Tensor::sinh_,
                    SINH_VALUE,
                    SINH_GRADS,
                    Retained::None
                ),
                row!(
                    $module,
                    "cosh",
                    Tensor::cosh,
                    Tensor::cosh_,
                    COSH_VALUE,
                    COSH_GRADS,
                    Retained::None
                ),
                row!(
                    $module,
                    "tanh",
                    Tensor::tanh,
                    Tensor::tanh_,
                    TANH_VALUE,
                    TANH_GRADS,
                    if $wide {
                        Retained::Tanh
                    } else {
                        Retained::None
                    }
                ),
                row!(
                    $module,
                    "asinh",
                    Tensor::asinh,
                    Tensor::asinh_,
                    ASINH_VALUE,
                    ASINH_GRADS,
                    if $wide {
                        Retained::LargeInput
                    } else {
                        Retained::None
                    }
                ),
                row!(
                    $module,
                    "acosh",
                    Tensor::acosh,
                    Tensor::acosh_,
                    ACOSH_VALUE,
                    ACOSH_GRADS,
                    if $wide {
                        Retained::LargeInput
                    } else {
                        Retained::None
                    }
                ),
                row!(
                    $module,
                    "atanh",
                    Tensor::atanh,
                    Tensor::atanh_,
                    ATANH_VALUE,
                    ATANH_GRADS,
                    Retained::None
                ),
            ],
        }
    };
}

mod forms;
mod hyperbolic_dispatch;

fn tensor<T: Word>(words: &[u64], shape: &[usize]) -> Tensor {
    let values: Vec<T> = words.iter().map(|&word| T::from_word(word)).collect();
    Tensor::from_slice(&values).unwrap().reshape(shape).unwrap()
}

fn words_of<T: Word>(tensor: &Tensor) -> Vec<u64> {
    tensor
        .contiguous()
        .unwrap()
        .to_vec::<T>()
        .unwrap()
        .into_iter()
        .map(T::to_word)
        .collect()
}

fn backward<T: Word>(output: &Tensor, seed: u64) {
    let seed = tensor::<T>(&vec![seed; output.numel()], output.shape());
    output
        .backward_with(BackwardOptions::new().with_seed(seed).with_retain(false))
        .unwrap();
}

fn gradient<T: Word>(leaf: &Tensor) -> Vec<u64> {
    words_of::<T>(&leaf.grad().expect("gradient"))
}

/// The exact `seed * sech^2(x)` of a finite input, from the host's `exp`.
fn tanh_gradient_exact(x: f64, seed: f64) -> f64 {
    let decay = (-2.0 * x.abs()).exp();
    seed * (4.0 * decay / ((1.0 + decay) * (1.0 + decay)))
}

/// Whether an F64 gradient entry that differs from LibTorch is the retained difference of `rule`.
fn retained_f64(rule: Retained, (x_word, seed_word): (u64, u64), actual: u64) -> bool {
    let (x, seed) = (f64::from_bits(x_word), f64::from_bits(seed_word));
    match rule {
        Retained::None => false,
        Retained::LargeInput => x.is_finite() && x.abs() >= 1e154,
        Retained::Tanh => {
            if !x.is_finite() {
                return false;
            }

            let wanted = tanh_gradient_exact(x, seed).to_bits();
            agrees::<f64>(actual, wanted)
        }
    }
}

/// The value and the gradient at each of the six seeds over the grid agree with LibTorch.
fn grid_matches<T: Word>(tables: &Tables) {
    let width = tables.values.len();

    for rows in &tables.rows {
        let label = format!("{} {}", T::NAME, rows.name);
        let input = tensor::<T>(tables.values, &[width]);
        let value = (rows.apply)(&input).unwrap();

        assert_eq!(
            value.dtype().identity(),
            input.dtype().identity(),
            "{label}"
        );
        assert_words::<T>(&label, (&words_of::<T>(&value), rows.value), &|_, _| false);

        for (index, &seed) in tables.seeds.iter().enumerate() {
            let leaf = tensor::<T>(tables.values, &[width])
                .requires_grad(true)
                .unwrap();
            backward::<T>(&(rows.apply)(&leaf).unwrap(), seed);
            let retained = |position: usize, actual: u64| {
                T::BITS == 64
                    && retained_f64(rows.retained, (tables.values[position], seed), actual)
            };

            assert_words::<T>(
                &format!("{label} gradient at seed {index}"),
                (&gradient::<T>(&leaf), rows.grads[index]),
                &retained,
            );
        }
    }
}

#[test]
fn grid_values_and_seeded_gradients_match_libtorch() {
    grid_matches::<f64>(&tables!(table_f64, true));
    grid_matches::<F16>(&tables!(table_f16, false));
    grid_matches::<Bf16>(&tables!(table_bf16, false));
}
