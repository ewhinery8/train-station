//! R03.03c12a: `gelu` (both approximations) and `leaky_relu` and their underscore forms on F64,
//! F16 and BF16 against LibTorch 2.14 at the public contract (Bool, integers and complex stay
//! refused). The tables are the bit words of the native probe `r03-03c12a-probe.cpp` (ATen's own
//! CPU kernels; oneDNN is disabled in the probe) over a 64-value grid (infinities, both NaN signs,
//! both zeros, subnormals, both tails to the underflow edge, the derivative zero near -0.7518 and
//! the largest finite values): `gelu` at six seeds per approximation, `leaky_relu` for eleven slope
//! classes at four seeds. A finite value or gradient agrees within a few ULP of its format; zeros
//! (with their sign), infinities and NaN agree exactly.
//!
//! Retained differences (accuracy over parity, as the F32 audit of c12) are accepted only inside a
//! named region and only when the library is within a few ULP of an independent oracle (see
//! `oracle`).
#![allow(clippy::min_ident_chars)]
mod oracle;
#[rustfmt::skip]
mod table_bf16;
#[rustfmt::skip]
mod table_f16;
#[rustfmt::skip]
mod table_f64;
mod f64_gelu;

use train_station::{
    BOOL_DTYPE, BackwardOptions, Bf16, C64_DTYPE, C128_DTYPE, ErrorKind, F16, GeluApproximation,
    I8_DTYPE, I16_DTYPE, I32_DTYPE, I64_DTYPE, Tensor, TensorError, U8_DTYPE, U16_DTYPE, U32_DTYPE,
    U64_DTYPE, no_grad,
};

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
    /// The value of a word in f64.
    fn widen(word: u64) -> f64;
    /// The word nearest an f64 (ties to even).
    fn narrow(value: f64) -> u64;
}

macro_rules! word {
    (
        $type:ty, $name:literal, $one:literal, $ulps:literal, $bits:literal,
        ($from:expr, $to:expr), ($widen:expr, $narrow:expr)
    ) => {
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

            fn widen(word: u64) -> f64 {
                $widen(word)
            }

            fn narrow(value: f64) -> u64 {
                $narrow(value)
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
    (f64::from_bits, f64::to_bits),
    (f64::from_bits, f64::to_bits)
);
word!(
    F16,
    "f16",
    0x3c00,
    1,
    16,
    (
        |word| F16::from_bits(word as u16),
        |value: F16| u64::from(value.to_bits())
    ),
    (
        |word| f64::from(F16::from_bits(word as u16).to_f32()),
        |value| u64::from(F16::from_f64(value).to_bits())
    )
);
word!(
    Bf16,
    "bf16",
    0x3f80,
    1,
    16,
    (
        |word| Bf16::from_bits(word as u16),
        |value: Bf16| u64::from(value.to_bits())
    ),
    (
        |word| f64::from(Bf16::from_bits(word as u16).to_f32()),
        |value| u64::from(Bf16::from_f64(value).to_bits())
    )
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
fn mismatches<T: Word>(
    label: &str,
    (actual, wanted): (&[u64], &[u64]),
    retained: &dyn Fn(usize, u64) -> bool,
) -> Option<String> {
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

    (!wrong.is_empty()).then(|| format!("{label}: {}", wrong.join("; ")))
}

type Apply = Box<dyn Fn(&Tensor) -> Result<Tensor, TensorError>>;
type ApplyInPlace = Box<dyn Fn(&mut Tensor) -> Result<(), TensorError>>;

/// Which function a row is, for the retained regions.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
enum Kind {
    Erf,
    Tanh,
    Leaky,
}

/// One probe row: an operation over the grid with its LibTorch value and seeded gradients.
struct Rows {
    label: String,
    kind: Kind,
    apply: Apply,
    apply_in_place: ApplyInPlace,
    value: &'static [u64],
    grads: Vec<&'static [u64]>,
    seeds: &'static [u64],
}

/// The probe tables of one dtype.
struct Tables {
    values: &'static [u64],
    slopes: &'static [u64],
    gelu_seeds: &'static [u64],
    leaky_seeds: &'static [u64],
    erf: (&'static [u64], [&'static [u64]; 6]),
    tanh: (&'static [u64], [&'static [u64]; 6]),
    leaky: (&'static [u64], [&'static [u64]; 4]),
}

macro_rules! tables {
    ($module:ident) => {
        Tables {
            values: $module::VALUES,
            slopes: $module::SLOPES,
            gelu_seeds: $module::SEEDS,
            leaky_seeds: $module::LEAKY_SEEDS,
            erf: ($module::GELU_ERF_VALUE, $module::GELU_ERF_GRADS),
            tanh: ($module::GELU_TANH_VALUE, $module::GELU_TANH_GRADS),
            leaky: ($module::LEAKY_VALUE, $module::LEAKY_GRADS),
        }
    };
}

mod refused;

fn slope_of(word: u64) -> f32 {
    f64::from_bits(word) as f32
}

impl Tables {
    /// The thirteen rows: both `gelu` approximations and `leaky_relu` per slope class.
    fn rows(&self) -> Vec<Rows> {
        let width = self.values.len();
        let mut rows = Vec::new();

        for (name, kind, approximate, (value, grads)) in [
            ("gelu erf", Kind::Erf, GeluApproximation::Erf, &self.erf),
            ("gelu tanh", Kind::Tanh, GeluApproximation::Tanh, &self.tanh),
        ] {
            rows.push(Rows {
                label: name.to_string(),
                kind,
                apply: Box::new(move |input| input.gelu(approximate)),
                apply_in_place: Box::new(move |target| target.gelu_(approximate)),
                value,
                grads: grads.to_vec(),
                seeds: self.gelu_seeds,
            });
        }

        for (index, &word) in self.slopes.iter().enumerate() {
            let slope = slope_of(word);
            let range = index * width..(index + 1) * width;

            rows.push(Rows {
                label: format!("leaky_relu slope {slope:e}"),
                kind: Kind::Leaky,
                apply: Box::new(move |input| input.leaky_relu(slope)),
                apply_in_place: Box::new(move |target| target.leaky_relu_(slope)),
                value: &self.leaky.0[range.clone()],
                grads: self
                    .leaky
                    .1
                    .iter()
                    .map(|grad| &grad[range.clone()])
                    .collect(),
                seeds: self.leaky_seeds,
            });
        }

        rows
    }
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

/// Whether `actual` is the oracle's `expected` rounded to the format (within `T::ULPS`, or for F64
/// within a few units of the magnitude `scale` of the terms the oracle sums).
fn near_oracle<T: Word>(actual: u64, expected: f64, scale: f64) -> bool {
    let narrowed = T::narrow(expected);
    agrees::<T>(actual, narrowed)
        || (T::BITS == 64
            && class::<T>(actual) == Class::Finite
            && (T::widen(actual) - expected).abs() <= 16.0 * f64::EPSILON * scale)
}

/// The value of the row at `x`, where ATen's chain loses it (the cancellation of `1 + erf` for the
/// negative tail of the Erf form and of `1 + tanh` for the Tanh form), and the library is the
/// oracle's value.
fn retained_value<T: Word>(kind: Kind, x_word: u64, actual: u64) -> bool {
    let x = T::widen(x_word);
    match kind {
        Kind::Erf if x.is_finite() && x < -2.0 => {
            near_oracle::<T>(actual, oracle::erf_value(x), oracle::erf_value(x).abs())
        }
        Kind::Tanh if x.is_finite() && x <= -2.0 => {
            near_oracle::<T>(actual, oracle::tanh_value(x), oracle::tanh_value(x).abs())
        }
        _ => false,
    }
}

/// The gradient of the row at `x` for `seed`: ATen's rounded `1 + erf` chain cancels for the
/// negative tail (and the zero crossing near -0.7518) of the Erf form, and its Tanh chain
/// cancels below -0.7 and overflows to NaN from 3.5 (and for an infinite or huge `x`); the
/// library is the oracle's `seed * slope` (an infinite seed times a slope that is tiny but not
/// zero is infinite, where ATen's underflowed slope gives NaN).
fn retained_gradient<T: Word>(kind: Kind, (x_word, seed_word): (u64, u64), actual: u64) -> bool {
    let (x, seed) = (T::widen(x_word), T::widen(seed_word));

    if seed.is_nan() || x.is_nan() {
        return false;
    }

    let (slope, scale) = match kind {
        Kind::Erf if x.is_finite() && x <= -0.5 => oracle::erf_slope(x),
        Kind::Tanh if x.is_finite() && (x <= -0.7 || x >= 3.5) => oracle::tanh_slope(x),
        Kind::Tanh if x.is_infinite() => (if x > 0.0 { 1.0 } else { 0.0 }, 1.0),
        _ => return false,
    };

    near_oracle::<T>(actual, seed * slope, (seed * scale).abs())
}

/// The value and the gradient at each seed over the grid agree with LibTorch.
fn grid_matches<T: Word>(tables: &Tables) -> Vec<String> {
    let mut wrong = Vec::new();
    let width = tables.values.len();

    for rows in tables.rows() {
        let label = format!("{} {}", T::NAME, rows.label);
        let input = tensor::<T>(tables.values, &[width]);
        let value = (rows.apply)(&input).unwrap();

        assert_eq!(
            value.dtype().identity(),
            input.dtype().identity(),
            "{label}"
        );

        wrong.extend(mismatches::<T>(
            &label,
            (&words_of::<T>(&value), rows.value),
            &|position, actual| retained_value::<T>(rows.kind, tables.values[position], actual),
        ));

        for (index, &seed) in rows.seeds.iter().enumerate() {
            let leaf = tensor::<T>(tables.values, &[width])
                .requires_grad(true)
                .unwrap();
            backward::<T>(&(rows.apply)(&leaf).unwrap(), seed);

            wrong.extend(mismatches::<T>(
                &format!("{label} gradient at seed {index}"),
                (&gradient::<T>(&leaf), rows.grads[index]),
                &|position, actual| {
                    retained_gradient::<T>(rows.kind, (tables.values[position], seed), actual)
                },
            ));
        }
    }

    wrong
}

#[test]
fn grid_values_and_seeded_gradients_match_libtorch() {
    let mut wrong = grid_matches::<f64>(&tables!(table_f64));
    wrong.extend(grid_matches::<F16>(&tables!(table_f16)));
    wrong.extend(grid_matches::<Bf16>(&tables!(table_bf16)));

    assert!(wrong.is_empty(), "{}", wrong.join("\n"));
}

/// The in-place form publishes the functional bits and the functional gradient, and a tracked
/// leaf is refused unless gradients are off.
fn in_place_equals_functional<T: Word>(tables: &Tables) {
    let width = tables.values.len();

    for rows in tables.rows() {
        let label = format!("{} {}", T::NAME, rows.label);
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
        backward::<T>(&live, rows.seeds[0]);
        let leaf_functional = tensor::<T>(tables.values, &[width])
            .requires_grad(true)
            .unwrap();
        backward::<T>(&(rows.apply)(&leaf_functional).unwrap(), rows.seeds[0]);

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

    for rows in tables.rows() {
        let label = format!("{} {}", T::NAME, rows.label);
        let full = words_of::<T>(&(rows.apply)(&tensor::<T>(tables.values, &[width])).unwrap());

        for length in 1..=width {
            let input = tensor::<T>(&tables.values[..length], &[length]);
            let actual = words_of::<T>(&(rows.apply)(&input).unwrap());
            assert_eq!(actual, full[..length], "{label} prefix {length}");
        }

        let columns = width / 2;
        let rank_two = tensor::<T>(&tables.values[..2 * columns], &[2, columns]);
        let view = rank_two.transpose(0, 1).unwrap();
        let wanted: Vec<u64> = (0..columns)
            .flat_map(|column| [full[column], full[columns + column]])
            .collect();
        assert_eq!(
            words_of::<T>(&(rows.apply)(&view).unwrap()),
            wanted,
            "{label} transposed"
        );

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
