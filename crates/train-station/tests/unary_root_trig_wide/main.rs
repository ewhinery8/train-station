//! R03.03c04a: `sqrt`, `rsqrt`, `reciprocal`, `sin`, `cos`, `tan` and their underscore forms on F64, F16
//! and BF16, and the functional promotion of Bool and every integer to F32, against LibTorch 2.14 at
//! the public contract. The tables are the bit words of the native probe `r03-03c04a-probe.cpp`
//! over a 64-value grid (infinities, both NaN signs, both zeros, subnormals, multiples of pi, the
//! tan poles, arguments up to the largest finite value and the overflow edges of each format) at six
//! seeds. A finite value or gradient agrees within a few ULP of its format; zeros (with their sign),
//! infinities and NaN agree exactly.
//!
//! Also here: the in-place forms equal the functional forms, every prefix of the grid (each
//! vector tail) and a transposed view equal the full grid bit for bit, the empty shape keeps its
//! shape, integers are converted to F32 and refuse the in-place form, and the F64 results are
//! checked against the host's `sqrt`, `sin`, `cos` and `tan` over sweeps and against exact squares.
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

/// Same class, and a finite word within `T::ULPS`.
fn assert_words<T: Word>(label: &str, actual: &[u64], wanted: &[u64]) {
    assert_eq!(actual.len(), wanted.len(), "{label}: length");

    let wrong: Vec<String> = (0..actual.len())
        .filter(|&index| {
            let (got, want) = (actual[index], wanted[index]);
            let (got_class, want_class) = (class::<T>(got), class::<T>(want));
            got_class != want_class
                || (got_class == Class::Finite && ulps::<T>(got, want) > T::ULPS)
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
    rows: [Rows; 6],
}

macro_rules! tables {
    ($module:ident) => {
        Tables {
            values: $module::VALUES,
            seeds: $module::SEEDS,
            rows: [
                Rows {
                    name: "sqrt",
                    apply: Tensor::sqrt,
                    apply_in_place: Tensor::sqrt_,
                    value: $module::SQRT_VALUE,
                    grads: &$module::SQRT_GRADS,
                },
                Rows {
                    name: "rsqrt",
                    apply: Tensor::rsqrt,
                    apply_in_place: Tensor::rsqrt_,
                    value: $module::RSQRT_VALUE,
                    grads: &$module::RSQRT_GRADS,
                },
                Rows {
                    name: "reciprocal",
                    apply: Tensor::reciprocal,
                    apply_in_place: Tensor::reciprocal_,
                    value: $module::RECIPROCAL_VALUE,
                    grads: &$module::RECIPROCAL_GRADS,
                },
                Rows {
                    name: "sin",
                    apply: Tensor::sin,
                    apply_in_place: Tensor::sin_,
                    value: $module::SIN_VALUE,
                    grads: &$module::SIN_GRADS,
                },
                Rows {
                    name: "cos",
                    apply: Tensor::cos,
                    apply_in_place: Tensor::cos_,
                    value: $module::COS_VALUE,
                    grads: &$module::COS_GRADS,
                },
                Rows {
                    name: "tan",
                    apply: Tensor::tan,
                    apply_in_place: Tensor::tan_,
                    value: $module::TAN_VALUE,
                    grads: &$module::TAN_GRADS,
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
        assert_words::<T>(&label, &words_of::<T>(&value), rows.value);

        for (index, &seed) in tables.seeds.iter().enumerate() {
            let leaf = tensor::<T>(tables.values, &[width])
                .requires_grad(true)
                .unwrap();
            backward::<T>(&(rows.apply)(&leaf).unwrap(), seed);

            assert_words::<T>(
                &format!("{label} gradient at seed {index}"),
                &gradient::<T>(&leaf),
                rows.grads[index],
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

        assert_words::<T>(
            &format!("{label} in-place gradient"),
            &gradient::<T>(&source),
            rows.grads[0],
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

macro_rules! integer_cases {
    ($($module:ident: $dtype:ident),+ $(,)?) => {
        /// An integer or Bool input gives the F32 result of LibTorch from the converted value;
        /// the in-place form is a `Dtype` error that leaves the target whole.
        #[test]
        fn integers_and_bool_promote_to_f32() {
            $(
                let values = table_int::$module::VALUES;
                let build = || Tensor::from_slice(values).unwrap().cast(&$dtype).unwrap();

                let wanted = [
                    ("sqrt", Tensor::sqrt as Functional, Tensor::sqrt_ as InPlace, table_int::$module::SQRT_VALUE),
                    ("rsqrt", Tensor::rsqrt, Tensor::rsqrt_, table_int::$module::RSQRT_VALUE),
                    ("reciprocal", Tensor::reciprocal, Tensor::reciprocal_, table_int::$module::RECIPROCAL_VALUE),
                    ("sin", Tensor::sin, Tensor::sin_, table_int::$module::SIN_VALUE),
                    ("cos", Tensor::cos, Tensor::cos_, table_int::$module::COS_VALUE),
                    ("tan", Tensor::tan, Tensor::tan_, table_int::$module::TAN_VALUE),
                ];

                for (name, apply, apply_in_place, words) in wanted {
                    let label = format!("{} {name}", stringify!($module));
                    let output = apply(&build()).unwrap();
                    assert_eq!(output.dtype().identity(), F32_DTYPE.identity(), "{label}");
                    assert_words::<f32>(&label, &words_of::<f32>(&output), words);

                    let mut target = build();
                    assert_eq!(
                        apply_in_place(&mut target).expect_err("in place").kind(),
                        ErrorKind::Dtype,
                        "{label} in place"
                    );
                    assert_eq!(target.dtype().identity(), $dtype.identity(), "{label}");
                    let kept = target.cast(&I64_DTYPE).unwrap().to_vec::<i64>().unwrap();
                    assert_eq!(kept, values, "{label}: refused update changed the target");
                }
            )+
        }
    };
}
integer_cases!(
    i8_table: I8_DTYPE,
    i16_table: I16_DTYPE,
    i32_table: I32_DTYPE,
    i64_table: I64_DTYPE,
    u8_table: U8_DTYPE,
    u16_table: U16_DTYPE,
    u32_table: U32_DTYPE,
    u64_table: U64_DTYPE,
    bool_table: BOOL_DTYPE,
);
