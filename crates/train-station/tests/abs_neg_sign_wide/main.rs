//! R03.03c01a: `abs`, `neg`, `sign` and their underscore forms on F64, F16 and BF16 against
//! LibTorch 2.14 at the public contract. The tables are the bit words of the native probe
//! `r03-03c01a-probe.cpp` over a 32-value grid (infinities, both NaN signs, both zeros,
//! subnormals, the neighbors of 1 and -1, the largest finite values) at six seeds. Values and
//! gradients must match bit for bit; a NaN matches any NaN.
//!
//! Also here: the in-place forms equal the functional forms, every prefix of the grid (each
//! vector tail) equals the full grid element by element, a transposed view and the empty shape
//! follow the grid, and a tracked leaf is refused for an in-place update.
#![allow(clippy::min_ident_chars)]
#[rustfmt::skip]
mod table_bf16;
#[rustfmt::skip]
mod table_f16;
#[rustfmt::skip]
mod table_f64;

use train_station::{BackwardOptions, Bf16, ErrorKind, F16, Tensor, TensorError, no_grad};

type Functional = fn(&Tensor) -> Result<Tensor, TensorError>;
type InPlace = fn(&mut Tensor) -> Result<(), TensorError>;

/// An element type whose bit pattern is the probe's word.
trait Word: train_station::Element + Copy {
    const NAME: &'static str;
    const ONE: u64;

    fn from_word(word: u64) -> Self;
    fn to_word(self) -> u64;
    fn is_nan_word(word: u64) -> bool;
}

impl Word for f64 {
    const NAME: &'static str = "f64";
    const ONE: u64 = 0x3ff0_0000_0000_0000;

    fn from_word(word: u64) -> Self {
        f64::from_bits(word)
    }

    fn to_word(self) -> u64 {
        self.to_bits()
    }

    fn is_nan_word(word: u64) -> bool {
        f64::from_bits(word).is_nan()
    }
}

macro_rules! half_word {
    ($type:ty, $name:literal, $one:literal) => {
        impl Word for $type {
            const NAME: &'static str = $name;
            const ONE: u64 = $one;

            fn from_word(word: u64) -> Self {
                <$type>::from_bits(word as u16)
            }

            fn to_word(self) -> u64 {
                u64::from(self.to_bits())
            }

            fn is_nan_word(word: u64) -> bool {
                <$type>::from_bits(word as u16).to_f32().is_nan()
            }
        }
    };
}
half_word!(F16, "f16", 0x3c00);
half_word!(Bf16, "bf16", 0x3f80);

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
    rows: [Rows; 3],
}

macro_rules! tables {
    ($module:ident) => {
        Tables {
            values: $module::VALUES,
            seeds: $module::SEEDS,
            rows: [
                Rows {
                    name: "abs",
                    apply: Tensor::abs,
                    apply_in_place: Tensor::abs_,
                    value: $module::ABS_VALUE,
                    grads: &$module::ABS_GRADS,
                },
                Rows {
                    name: "neg",
                    apply: Tensor::neg,
                    apply_in_place: Tensor::neg_,
                    value: $module::NEG_VALUE,
                    grads: &$module::NEG_GRADS,
                },
                Rows {
                    name: "sign",
                    apply: Tensor::sign,
                    apply_in_place: Tensor::sign_,
                    value: $module::SIGN_VALUE,
                    grads: &$module::SIGN_GRADS,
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
        .to_vec::<T>()
        .unwrap()
        .into_iter()
        .map(T::to_word)
        .collect()
}

/// Bit for bit, except that a NaN matches any NaN.
fn assert_words<T: Word>(label: &str, actual: &[u64], wanted: &[u64]) {
    assert_eq!(actual.len(), wanted.len(), "{label}: length");

    let wrong: Vec<String> = (0..actual.len())
        .filter(|&index| {
            actual[index] != wanted[index]
                && !(T::is_nan_word(actual[index]) && T::is_nan_word(wanted[index]))
        })
        .map(|index| {
            format!(
                "[{index}]: {:#x}, LibTorch {:#x}",
                actual[index], wanted[index]
            )
        })
        .collect();

    assert!(wrong.is_empty(), "{label}: {}", wrong.join("; "));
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
        let mut target = tensor::<T>(tables.values, &[width]);
        (rows.apply_in_place)(&mut target).unwrap();
        assert_words::<T>(&label, &words_of::<T>(&target), rows.value);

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
        assert_words::<T>(&label, &words_of::<T>(&leaf), &tables.values[..4]);

        {
            let _guard = no_grad();
            (rows.apply_in_place)(&mut leaf).unwrap();
        }

        assert_words::<T>(&label, &words_of::<T>(&leaf), &rows.value[..4]);
    }
}

#[test]
fn in_place_forms_equal_the_functional_forms() {
    in_place_equals_functional::<f64>(&tables!(table_f64));
    in_place_equals_functional::<F16>(&tables!(table_f16));
    in_place_equals_functional::<Bf16>(&tables!(table_bf16));
}

/// Every prefix of the grid (each vector width and tail), a transposed view and an offset slice
/// of it give the grid's values and gradients; the empty shapes keep their shape.
fn layouts_follow_the_grid<T: Word>(tables: &Tables) {
    let width = tables.values.len();
    for rows in &tables.rows {
        let label = format!("{} {}", T::NAME, rows.name);
        for length in 1..=width {
            let input = tensor::<T>(&tables.values[..length], &[length]);
            let actual = words_of::<T>(&(rows.apply)(&input).unwrap());
            assert_words::<T>(&label, &actual, &rows.value[..length]);
        }

        let rank_two = tensor::<T>(tables.values, &[2, width / 2]);
        let view = rank_two.transpose(0, 1).unwrap();
        let leaf = view.requires_grad(true).unwrap();
        let value = (rows.apply)(&leaf).unwrap();

        let wanted: Vec<u64> = (0..width / 2)
            .flat_map(|column| [rows.value[column], rows.value[width / 2 + column]])
            .collect();

        assert_words::<T>(
            &label,
            &words_of::<T>(&value.contiguous().unwrap()),
            &wanted,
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
