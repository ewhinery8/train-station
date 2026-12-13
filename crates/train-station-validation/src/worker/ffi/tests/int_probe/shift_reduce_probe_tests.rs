//! The shifts of every count, the integer sums and products and the refusal of a Bool
//! difference, observed in
//! LibTorch 2.14 through the shim. Each assertion is a claim about LibTorch. The shim
//! hands the shift operands to ATen unchanged (no precheck of the count); the expected values below
//! are written from the documented rule with `i128` arithmetic and never call the workspace.

use train_station::ReduceOptions;

use crate::worker::RecipeId;
use crate::worker::ffi::tests::probe_support::{Packed, code_of, packed, run_typed};

/// `(bits, signed)` of the integer dtypes LibTorch has the shifts on.
const TORCH_SHIFT_DTYPES: [(&str, u32, bool); 5] = [
    ("i8", 8, true),
    ("u8", 8, false),
    ("i16", 16, true),
    ("i32", 32, true),
    ("i64", 64, true),
];

/// The value reduced into the dtype by two's complement.
fn wrap(value: i128, bits: u32, signed: bool) -> i128 {
    let modulus = 1i128 << bits;
    let reduced = value.rem_euclid(modulus);

    if signed && reduced >= modulus / 2 {
        reduced - modulus
    } else {
        reduced
    }
}

/// One shift of one integer dtype: its direction, its width in bits and its signedness.
#[derive(Clone, Copy)]
struct Shift {
    left: bool,
    bits: u32,
    signed: bool,
}

impl Shift {
    /// ATen's rule (`lshift_kernel`, `rshift_kernel`): a count in `0..bits` shifts; every other
    /// count gives 0 for a left shift and the sign (floor of the value over 2^bits) for a right
    /// shift.
    fn expected(self, value: i128, count: i128) -> i128 {
        let in_range = (0..i128::from(self.bits)).contains(&count);
        match (self.left, in_range) {
            (true, true) => wrap(value << count, self.bits, self.signed),
            (true, false) => 0,
            (false, true) => value.div_euclid(1i128 << count),
            (false, false) => value.div_euclid(1i128 << self.bits),
        }
    }
}

fn little_endian(values: &[i128], width: usize) -> Vec<u8> {
    values
        .iter()
        .flat_map(|value| value.to_le_bytes()[..width].to_vec())
        .collect()
}

/// A grid of values by counts, flattened into two equal-length operands.
fn grid(bits: u32, signed: bool) -> (Vec<i128>, Vec<i128>) {
    let top = (1i128 << (bits - 1)) - 1;
    let mut values = vec![0, 1, 2, 3, top, top - 1];
    let bound = 1i128 << (bits - 1);

    if signed {
        values.extend([-1, -2, -3, -bound, -bound + 1]);
    } else {
        values.extend([bound, bound + 1, (1i128 << bits) - 1]);
    }

    let width = i128::from(bits);
    let mut counts = vec![
        0,
        1,
        width / 2,
        width - 1,
        width,
        width + 1,
        2 * width,
        100,
        127,
    ];

    if signed {
        counts.extend([-1, -2, -width, -width - 1, -bound, bound - 1]);
    } else {
        counts.extend([128, 200, (1i128 << bits) - 1]);
    }
    counts.retain(|count| wrap(*count, bits, signed) == *count);

    let mut left = Vec::new();
    let mut right = Vec::new();

    for value in &values {
        for count in &counts {
            left.push(*value);
            right.push(*count);
        }
    }

    (left, right)
}

/// Every count of every LibTorch integer dtype, in a long call (the vector loop of ATen) and in
/// calls of three elements (its scalar loop).
#[test]
fn libtorch_defines_the_result_of_every_shift_count() {
    for (recipe, left) in [(RecipeId::ShiftLeft, true), (RecipeId::ShiftRight, false)] {
        for (dtype, bits, signed) in TORCH_SHIFT_DTYPES {
            let width = (bits / 8) as usize;
            let (values, counts) = grid(bits, signed);
            let want: Vec<i128> = values
                .iter()
                .zip(&counts)
                .map(|(value, count)| Shift { left, bits, signed }.expected(*value, *count))
                .collect();

            let (code, bytes) = run_typed(
                recipe,
                &[packed(dtype, &values), packed(dtype, &counts)],
                &[],
            )
            .unwrap_or_else(|error| panic!("{recipe:?} {dtype}: {error:?}"));

            assert_eq!(code, code_of(dtype), "{recipe:?} {dtype}");
            assert_eq!(
                bytes,
                little_endian(&want, width),
                "{recipe:?} {dtype} long"
            );

            for start in (0..values.len()).step_by(3) {
                let end = (start + 3).min(values.len());
                let (code, bytes) = run_typed(
                    recipe,
                    &[
                        packed(dtype, &values[start..end]),
                        packed(dtype, &counts[start..end]),
                    ],
                    &[],
                )
                .unwrap();
                assert_eq!(code, code_of(dtype));
                assert_eq!(
                    bytes,
                    little_endian(&want[start..end], width),
                    "{recipe:?} {dtype} short at {start}"
                );
            }
        }
    }
}

/// `(bits, signed)` of a LibTorch integer dtype or Bool (`bool` is one byte, unsigned).
fn torch_width(dtype: &str) -> (u32, bool) {
    match dtype {
        "bool" | "u8" => (8, false),
        "i8" => (8, true),
        "i16" => (16, true),
        "i32" => (32, true),
        "i64" => (64, true),
        other => panic!("{other} has no LibTorch shift"),
    }
}

/// A shift of two dtypes: the shim hands the pair to ATen, which promotes it (`i8 << i32` is
/// `i32`, `u8 >> i8` is `i16`) and shifts at the promoted width, so the result has the promoted
/// dtype and every negative, wide and huge count still gives the defined result.
/// A Bool operand promotes to the other dtype in ATen (`bool << i8` is `i8`).
#[test]
fn libtorch_shifts_of_different_dtypes_return_the_promoted_dtype() {
    let pairs = [
        ("i8", "i32", "i32"),
        ("i32", "i8", "i32"),
        ("i8", "i64", "i64"),
        ("u8", "i8", "i16"),
        ("i8", "u8", "i16"),
        ("u8", "i32", "i32"),
        ("u8", "i64", "i64"),
        ("i16", "u8", "i16"),
        ("i16", "i64", "i64"),
        ("i32", "i16", "i32"),
        ("u8", "bool", "u8"),
        ("bool", "u8", "u8"),
        ("i32", "bool", "i32"),
        ("bool", "i8", "i8"),
        ("bool", "i32", "i32"),
    ];

    for (recipe, left_shift) in [(RecipeId::ShiftLeft, true), (RecipeId::ShiftRight, false)] {
        for (left, right, promoted) in pairs {
            let (bits, signed) = torch_width(promoted);
            let (value_bits, value_signed) = torch_width(left);
            let (count_bits, count_signed) = torch_width(right);

            // Values and counts spanning each dtype's own range; the promoted dtype holds them all.
            let values: Vec<i128> = if left == "bool" {
                vec![0, 1, 1, 0, 1, 0]
            } else if value_signed {
                let bound = 1i128 << (value_bits - 1);
                vec![-bound, -1, 0, 1, 77, bound - 1]
            } else {
                vec![0, 1, 77, 128, 200, 255]
            };
            let counts: Vec<i128> = if right == "bool" {
                vec![1, 0, 1, 1, 0, 1]
            } else if count_signed {
                let bound = 1i128 << (count_bits - 1);
                vec![-bound, -1, 0, 7, 31, bound - 1]
            } else {
                vec![0, 1, 7, 31, 128, 255]
            };

            let want: Vec<i128> = values
                .iter()
                .zip(&counts)
                .map(|(value, count)| {
                    Shift {
                        left: left_shift,
                        bits,
                        signed,
                    }
                    .expected(*value, *count)
                })
                .collect();

            let (code, bytes) = run_typed(
                recipe,
                &[packed(left, &values), packed(right, &counts)],
                &[],
            )
            .unwrap_or_else(|error| panic!("{recipe:?} {left} and {right}: {error:?}"));

            assert_eq!(code, code_of(promoted), "{recipe:?} {left} and {right}");
            assert_eq!(
                bytes,
                little_endian(&want, (bits / 8) as usize),
                "{recipe:?} {left} and {right}"
            );
        }
    }
}

/// A rank-zero operand does not outrank a dimensioned one inside its category: an `i32` vector
/// shifted by an `i64` scalar is `i32` and the scalar is converted to `i32` (wrapping), while an
/// `i64` scalar shifted by an `i16` vector is `i16`. A float operand is the workspace's `Dtype`
/// error, and so is a promotion LibTorch cannot form (an `i32` with a `u16`); `u16` has no shift
/// kernel in LibTorch at all. Both shifts follow the one rule.
#[test]
fn libtorch_shifts_with_a_rank_zero_operand_and_a_refused_pair() {
    let scalar = |dtype: &str, value: i128| Packed {
        shape: Vec::new(),
        strides: Vec::new(),
        ..packed(dtype, &[value])
    };

    for (recipe, left_shift) in [(RecipeId::ShiftLeft, true), (RecipeId::ShiftRight, false)] {
        let (code, bytes) = run_typed(
            recipe,
            &[packed("i32", &[1, 2, -3]), scalar("i64", (1 << 32) + 3)],
            &[],
        )
        .expect("i32 shifted by a rank-zero i64");

        let want: Vec<i128> = [1, 2, -3]
            .iter()
            .map(|value| {
                Shift {
                    left: left_shift,
                    bits: 32,
                    signed: true,
                }
                .expected(*value, 3)
            })
            .collect();

        assert_eq!(code, code_of("i32"), "{recipe:?}");
        assert_eq!(bytes, little_endian(&want, 4), "{recipe:?}");

        let (code, bytes) = run_typed(
            recipe,
            &[scalar("i64", 1), packed("i16", &[0, 15, 16])],
            &[],
        )
        .expect("rank-zero i64 shifted by an i16 vector");

        let want: Vec<i128> = [0, 15, 16]
            .iter()
            .map(|count| {
                Shift {
                    left: left_shift,
                    bits: 16,
                    signed: true,
                }
                .expected(1, *count)
            })
            .collect();

        assert_eq!(code, code_of("i16"), "{recipe:?}");
        assert_eq!(bytes, little_endian(&want, 2), "{recipe:?}");

        for (value, count) in [("i32", "f32"), ("f32", "i32")] {
            let error = run_typed(recipe, &[packed(value, &[1]), packed(count, &[1])], &[]);
            assert!(error.is_err(), "{recipe:?} {value} by {count}");
        }

        // ATen's `promoteTypes` has no rule for `u16`, `u32` and `u64` beside another dtype: the
        // pair of one rank class, or a dimensioned Bool with a rank-zero one, is refused while the
        // result type is computed, and the shim classifies that as the workspace's Dtype error.
        let vector = |dtype: &str| packed(dtype, &[1, 2]);
        for (left, right) in [
            (vector("i32"), vector("u16")),
            (vector("u16"), vector("i32")),
            (vector("u8"), vector("u64")),
            (vector("i64"), vector("u32")),
            (vector("bool"), vector("u16")),
            (vector("bool"), scalar("u16", 1)),
            (scalar("i32", 1), scalar("u16", 1)),
        ] {
            let label = format!("{recipe:?} {} and {}", left.code, right.code);
            let error = run_typed(recipe, &[left, right], &[]).expect_err(&label);
            assert_eq!(
                error.operation_kind(),
                Some(train_station::ErrorKind::Dtype),
                "{label}"
            );
        }

        // A rank-zero unsigned operand beside a dimensioned integer is not converted: the
        // dimensioned dtype is the result.
        let (code, bytes) = run_typed(recipe, &[vector("i32"), scalar("u16", 3)], &[])
            .expect("i32 shifted by a rank-zero u16");
        let want: Vec<i128> = [1, 2]
            .iter()
            .map(|value| {
                Shift {
                    left: left_shift,
                    bits: 32,
                    signed: true,
                }
                .expected(*value, 3)
            })
            .collect();

        assert_eq!(code, code_of("i32"), "{recipe:?}");
        assert_eq!(bytes, little_endian(&want, 4), "{recipe:?}");

        // The result dtype `u16` has no LibTorch shift kernel (a `LIBTORCH_GAPS` entry): the
        // failure is ATen's own, not a promotion refusal.
        for (left, right) in [
            (scalar("i32", 1), vector("u16")),
            (vector("u16"), vector("u16")),
        ] {
            let error = run_typed(recipe, &[left, right], &[]).expect_err("no u16 kernel");
            assert_ne!(
                error.operation_kind(),
                Some(train_station::ErrorKind::Dtype),
                "{recipe:?}"
            );
        }
    }
}

fn all_axes() -> Vec<u8> {
    ReduceOptions::all().encode()
}

/// Sum, sum along an axis and product of Bool and of every integer LibTorch has up to 64 bits give
/// `i64`, with the total reduced modulo 2^64 (a `u64` total of 2^63 or more is a negative `i64`).
#[test]
fn libtorch_sums_and_multiplies_bool_and_every_integer_to_i64() {
    let axis = ReduceOptions::new([0isize], false).encode();

    for dtype in ["bool", "i8", "u8", "i16", "u16", "i32", "u32", "i64", "u64"] {
        for (recipe, attributes, want) in [
            (RecipeId::Sum, Vec::new(), 3i64),
            (RecipeId::SumDims, axis.clone(), 3),
            (RecipeId::Product, all_axes(), 1),
        ] {
            let (code, bytes) = run_typed(recipe, &[packed(dtype, &[1, 1, 1])], &attributes)
                .unwrap_or_else(|error| panic!("{recipe:?} {dtype}: {error:?}"));
            assert_eq!(code, code_of("i64"), "{recipe:?} {dtype}");
            assert_eq!(bytes, want.to_le_bytes(), "{recipe:?} {dtype}");
        }
    }

    // The total is modular: a u64 sum reaching 2^63 reads as a negative i64, and one reaching 2^64
    // wraps to a small value; a narrow signed sum is not wrapped at its own width.
    let sum = |dtype: &str, values: &[i128], recipe: RecipeId, attributes: &[u8]| -> Vec<u8> {
        run_typed(recipe, &[packed(dtype, values)], attributes)
            .unwrap()
            .1
    };

    let big = [1i128 << 63, 0];
    assert_eq!(sum("u64", &big, RecipeId::Sum, &[]), i64::MIN.to_le_bytes());
    assert_eq!(
        sum("u64", &[u64::MAX as i128, 3], RecipeId::Sum, &[]),
        2i64.to_le_bytes()
    );
    assert_eq!(
        sum("i8", &[127, 127, 127], RecipeId::Sum, &[]),
        381i64.to_le_bytes()
    );
    assert_eq!(
        sum("u8", &[255, 255, 255], RecipeId::Sum, &[]),
        765i64.to_le_bytes()
    );
    assert_eq!(
        sum(
            "u32",
            &[u32::MAX as i128, 2],
            RecipeId::Product,
            &all_axes()
        ),
        (u32::MAX as i64 * 2).to_le_bytes()
    );

    // Empty reductions: the identity, still i64.
    for (recipe, want) in [(RecipeId::Sum, 0i64), (RecipeId::Product, 1)] {
        let attributes = if recipe == RecipeId::Sum {
            Vec::new()
        } else {
            all_axes()
        };
        let (code, bytes) = run_typed(recipe, &[packed("u8", &[])], &attributes).unwrap();
        assert_eq!((code, bytes), (code_of("i64"), want.to_le_bytes().to_vec()));
    }
}

/// `sub` refuses a Bool operand whatever the other operand is (`sub_check`, either side, rank zero
/// or not, integers and floats): the shim classifies ATen's refusal as `Dtype`. The pairs of
/// `result_type_probe_tests::libtorch_refuses_every_bool_subtraction` are extended here.
#[test]
fn libtorch_refuses_a_bool_difference_with_every_other_operand() {
    let scalar = |dtype: &str, bytes: Vec<u8>| Packed {
        code: code_of(dtype),
        shape: Vec::new(),
        strides: Vec::new(),
        bytes,
    };
    let flag = || scalar("bool", vec![1]);
    let float = || Packed {
        code: code_of("f32"),
        shape: vec![2],
        strides: vec![4],
        bytes: [1.0f32, 2.0]
            .iter()
            .flat_map(|value| value.to_le_bytes())
            .collect(),
    };

    let mut pairs: Vec<[Packed; 2]> = Vec::new();
    for other in ["i16", "i64", "u16", "u64"] {
        pairs.push([packed("bool", &[1, 0]), packed(other, &[1, 1])]);
        pairs.push([packed(other, &[1, 1]), packed("bool", &[1, 0])]);
    }

    pairs.extend([
        [packed("i32", &[1, 2]), flag()],
        [flag(), packed("i32", &[1, 2])],
        [flag(), flag()],
        [
            packed("bool", &[1, 0]),
            scalar("i64", 3i64.to_le_bytes().to_vec()),
        ],
        [float(), flag()],
        [flag(), float()],
        [packed("bool", &[1, 0]), float()],
    ]);

    for pair in pairs {
        let error = run_typed(RecipeId::Sub, &pair, &[]).expect_err("a Bool subtraction");
        assert_eq!(
            error.operation_kind(),
            Some(train_station::ErrorKind::Dtype),
            "{error:?}"
        );
    }
}
