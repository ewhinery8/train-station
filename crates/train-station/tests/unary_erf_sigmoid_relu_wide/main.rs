//! R03.03c09a: `erf`, `erfc`, `sigmoid`, `silu`, `relu` and their underscore forms on F64, F16 and
//! BF16, the functional promotion of Bool and every integer to F32 (`erf`, `erfc`, `sigmoid`), the
//! integer refusal of `silu`, and `relu` keeping `i8`, `i16`, `i32`, `i64` and `u8` (Bool, `u16`,
//! `u32`, `u64` refused), against LibTorch 2.14 at the public contract. The tables are the bit words
//! of the native probe `r03-03c09a-probe.cpp` over a 64-value grid (infinities, both NaN signs, both
//! zeros, subnormals, the `erf` and `erfc` tails and the `erfc` underflow edge, the `sigmoid` and
//! `silu` saturation arguments and the largest finite values) at six seeds. A finite value or
//! gradient agrees within a few ULP of its format; zeros (with their sign), infinities and NaN
//! agree exactly.
//!
//! Retained F64 differences (accuracy over parity, as the F32 audit of c09): ATen forms the
//! `erf`/`erfc` slope from the rounded `x * x` and the `sigmoid`/`silu` slopes from the rounded
//! saved sigmoid (`1 - y` cancels), which are tens of ULP off from `|x| = 2` and flush where the
//! exact slope is still representable, and ATen's `1 / (1 + exp(-x))` overflows for `x <= -709.78`
//! where the library returns the exact value. Each is accepted only inside its named region and
//! only when the library is within a few ULP of an independent host value. ATen's BF16 `erf`
//! (an absolute-error approximation) and F32 `sigmoid` (`x <= -88`) flush tiny results the same way.
#![allow(clippy::min_ident_chars)]
#[rustfmt::skip]
mod table_bf16;
#[rustfmt::skip]
mod table_f16;
#[rustfmt::skip]
mod table_f64;
#[rustfmt::skip]
mod table_int;
mod f64_sweeps;
mod host;
mod integers;

use train_station::{
    BOOL_DTYPE, BackwardOptions, Bf16, C64_DTYPE, C128_DTYPE, ErrorKind, F16, F32_DTYPE, I8_DTYPE,
    I16_DTYPE, I32_DTYPE, I64_DTYPE, Tensor, TensorError, U8_DTYPE, U16_DTYPE, U32_DTYPE,
    U64_DTYPE, no_grad,
};

use host::{host_slope, host_value, slope_region, value_region};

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

/// The probe rows of one operation: the value and the gradient at each seed.
struct Rows {
    name: &'static str,
    apply: Functional,
    apply_in_place: InPlace,
    value: &'static [u64],
    grads: &'static [&'static [u64]; 6],
}

/// The probe tables of one dtype.
struct Tables {
    values: &'static [u64],
    seeds: &'static [u64],
    rows: [Rows; 5],
}

macro_rules! tables {
    ($module:ident) => {
        Tables {
            values: $module::VALUES,
            seeds: $module::SEEDS,
            rows: [
                Rows {
                    name: "erf",
                    apply: Tensor::erf,
                    apply_in_place: Tensor::erf_,
                    value: $module::ERF_VALUE,
                    grads: &$module::ERF_GRADS,
                },
                Rows {
                    name: "erfc",
                    apply: Tensor::erfc,
                    apply_in_place: Tensor::erfc_,
                    value: $module::ERFC_VALUE,
                    grads: &$module::ERFC_GRADS,
                },
                Rows {
                    name: "sigmoid",
                    apply: Tensor::sigmoid,
                    apply_in_place: Tensor::sigmoid_,
                    value: $module::SIGMOID_VALUE,
                    grads: &$module::SIGMOID_GRADS,
                },
                Rows {
                    name: "silu",
                    apply: Tensor::silu,
                    apply_in_place: Tensor::silu_,
                    value: $module::SILU_VALUE,
                    grads: &$module::SILU_GRADS,
                },
                Rows {
                    name: "relu",
                    apply: Tensor::relu,
                    apply_in_place: Tensor::relu_,
                    value: $module::RELU_VALUE,
                    grads: &$module::RELU_GRADS,
                },
            ],
        }
    };
}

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

/// The F64 value differs from LibTorch inside the retained region and is the host's value.
fn retained_value(name: &str, x_word: u64, actual: u64) -> bool {
    let x = f64::from_bits(x_word);

    x.is_finite() && value_region(name, x) && agrees::<f64>(actual, host_value(name, x).to_bits())
}

/// The BF16 word of `value`, rounded to nearest even through F32.
fn bf16_word(value: f64) -> u64 {
    let bits = u64::from((value as f32).to_bits());
    (bits + 0x7fff + ((bits >> 16) & 1)) >> 16
}

/// ATen's BF16 `erf` is an approximation with an absolute error near `1.5e-7` (an F32 `1 - p exp(-x^2)`),
/// which flushes `erf(x)` to zero for `|x|` below about `1e-7`; the library returns the correctly
/// rounded value (the host's, rounded to BF16).
fn retained_bf16_erf(x_word: u64, actual: u64) -> bool {
    let x = f64::from(f32::from_bits((x_word as u32) << 16));
    x.abs() < 1e-6 && actual == bf16_word(host_value("erf", x))
}

/// The F64 gradient differs from LibTorch inside the retained region and is the exact slope
/// times the seed.
fn retained_gradient(name: &str, (x_word, seed_word): (u64, u64), actual: u64) -> bool {
    let (x, seed) = (f64::from_bits(x_word), f64::from_bits(seed_word));
    x.is_finite()
        && slope_region(name, x)
        && agrees::<f64>(actual, (seed * host_slope(name, x)).to_bits())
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
        assert_words::<T>(
            &label,
            (&words_of::<T>(&value), rows.value),
            &|position, actual| {
                let x_word = tables.values[position];
                match T::NAME {
                    "f64" => retained_value(rows.name, x_word, actual),
                    "bf16" => rows.name == "erf" && retained_bf16_erf(x_word, actual),
                    _ => false,
                }
            },
        );

        for (index, &seed) in tables.seeds.iter().enumerate() {
            let leaf = tensor::<T>(tables.values, &[width])
                .requires_grad(true)
                .unwrap();
            backward::<T>(&(rows.apply)(&leaf).unwrap(), seed);
            let retained = |position: usize, actual: u64| {
                T::BITS == 64
                    && retained_gradient(rows.name, (tables.values[position], seed), actual)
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
    grid_matches::<f64>(&tables!(table_f64));
    grid_matches::<F16>(&tables!(table_f16));
    grid_matches::<Bf16>(&tables!(table_bf16));
}

/// The in-place form publishes the functional bits and the functional gradient, and a tracked
/// leaf is refused unless gradients are off.
fn in_place_equals_functional<T: Word>(tables: &Tables) {
    let width = tables.values.len();
    for rows in &tables.rows {
        let label = format!("{} {}", T::NAME, rows.name);
        let input = tensor::<T>(tables.values, &[width]);
        let functional = words_of::<T>(&(rows.apply)(&input).unwrap());
        let mut target = tensor::<T>(tables.values, &[width]);
        (rows.apply_in_place)(&mut target).unwrap();
        assert_eq!(words_of::<T>(&target), functional, "{label}");

        let source = tensor::<T>(tables.values, &[width])
            .requires_grad(true)
            .unwrap();
        let one = Tensor::scalar(T::from_word(T::ONE)).unwrap();
        let mut live = source.mul(&one).unwrap();
        (rows.apply_in_place)(&mut live).unwrap();
        backward::<T>(&live, tables.seeds[0]);
        let leaf_functional = tensor::<T>(tables.values, &[width])
            .requires_grad(true)
            .unwrap();
        backward::<T>(&(rows.apply)(&leaf_functional).unwrap(), tables.seeds[0]);
        assert_eq!(
            gradient::<T>(&source),
            gradient::<T>(&leaf_functional),
            "{label} in-place gradient"
        );

        let mut leaf = tensor::<T>(&tables.values[..4], &[4])
            .requires_grad(true)
            .unwrap();
        assert_eq!(
            (rows.apply_in_place)(&mut leaf).expect_err("leaf").kind(),
            ErrorKind::Gradient,
            "{label}"
        );
        assert_eq!(words_of::<T>(&leaf), tables.values[..4], "{label}");

        {
            let _guard = no_grad();
            (rows.apply_in_place)(&mut leaf).unwrap();
        }

        assert_eq!(words_of::<T>(&leaf), functional[..4], "{label}");
    }
}

#[test]
fn in_place_forms_equal_the_functional_forms() {
    in_place_equals_functional::<f64>(&tables!(table_f64));
    in_place_equals_functional::<F16>(&tables!(table_f16));
    in_place_equals_functional::<Bf16>(&tables!(table_bf16));
}

/// Every prefix of the grid (each vector width and tail) and a transposed view give the grid's
/// bits, and the empty shapes keep their shape.
fn layouts_follow_the_grid<T: Word>(tables: &Tables) {
    let width = tables.values.len();
    for rows in &tables.rows {
        let label = format!("{} {}", T::NAME, rows.name);
        let full = words_of::<T>(&(rows.apply)(&tensor::<T>(tables.values, &[width])).unwrap());

        for length in 1..=width {
            let input = tensor::<T>(&tables.values[..length], &[length]);
            let actual = words_of::<T>(&(rows.apply)(&input).unwrap());
            assert_eq!(actual, full[..length], "{label} prefix {length}");
        }

        let columns = width / 2;
        let rank_two = tensor::<T>(&tables.values[..2 * columns], &[2, columns]);
        let view = rank_two.transpose(0, 1).unwrap();
        let value = (rows.apply)(&view).unwrap();
        let wanted: Vec<u64> = (0..columns)
            .flat_map(|column| [full[column], full[columns + column]])
            .collect();
        assert_eq!(words_of::<T>(&value), wanted, "{label} transposed");

        let empty = tensor::<T>(&[], &[0, 3]).requires_grad(true).unwrap();
        let output = (rows.apply)(&empty).unwrap();
        assert_eq!(output.shape(), [0, 3], "{label}");
        assert_eq!(output.numel(), 0, "{label}");
    }
}

#[test]
fn prefixes_views_and_empty_shapes_follow_the_grid() {
    layouts_follow_the_grid::<f64>(&tables!(table_f64));
    layouts_follow_the_grid::<F16>(&tables!(table_f16));
    layouts_follow_the_grid::<Bf16>(&tables!(table_bf16));
}
