//! The fixture families of the half `div_trunc` oracle: one builder per risk group.

use super::{Rounding, Spec, pair, scenario};
use crate::correctness::dtype_half::equality::{Operand, common, laid_out, pair_fixture};
use crate::correctness::dtype_half::{decode, encode};
use crate::{Fixture, FixtureTensor, StorageBase, TensorIdentity, TensorLayout, ViewRecipe};

const INTEGERS: [&str; 11] = [
    "bool", "i8", "u8", "i16", "u16", "i32", "u32", "i64", "u64", "i128", "u128",
];

/// Divisors whose quotients cross integers under half rounding, per half format.
const CONTRAST_DIVISORS: [f64; 3] = [0.7, 3.0, 5.5];

/// Dividend count of a contrast fixture: more than one eight-lane vector plus a tail.
const CONTRAST_LANES: usize = 37;

/// Every integer/Bool-half pair/rank/order cell, the common-half rank-rule cells, IEEE tails,
/// rounding-class contrasts, zero divisors, wide-integer conversions and layouts, as operand
/// specifications that each operation turns into its own scenario.
pub(in super::super) fn specs() -> Vec<Spec> {
    let mut rows = Vec::new();

    for half in ["f16", "bf16"] {
        rows.extend(integer_rows(half));
        rows.extend(floating_rows(half));
        rows.extend(boundary_rows(half));
        rows.extend(contrast_rows(half));
        rows.extend(scalar_divisor_rows(half));
        rows.extend(zero_divisor_rows(half));
        rows.extend(midpoint_rows(half));
        rows.extend(layout_rows(half));
    }

    rows
}

fn integer_rows(half: &'static str) -> Vec<Spec> {
    let mut rows = Vec::new();
    let threshold = if half == "f16" { 2048.0 } else { 256.0 };

    for integer in INTEGERS {
        let boundary = if matches!(integer, "bool" | "i8" | "u8") {
            1.0
        } else {
            threshold + 1.0
        };

        for (int_zero, half_zero) in [(false, false), (true, true), (false, true), (true, false)] {
            for reverse in [false, true] {
                let integral = Operand::new(
                    integer,
                    if int_zero { &[] } else { &[3] },
                    &[boundary, 7.0, 0.0],
                );
                let floating = Operand::new(
                    half,
                    if half_zero { &[] } else { &[3] },
                    &[threshold, 3.0, -0.0],
                );

                let name = format!(
                    "half_quotient_{integer}_{half}_z{int_zero}_z{half_zero}_reverse{reverse}"
                );
                let (left, right) = if reverse {
                    (&floating, &integral)
                } else {
                    (&integral, &floating)
                };

                rows.push(pair(name, left, right));
            }
        }
    }

    rows
}

/// Half with a second float dtype; only the cells whose result is still a half are fixtures (the
/// rank-zero rule), because the rest keep their F32/F64 result.
fn floating_rows(half: &'static str) -> Vec<Spec> {
    let mut rows = Vec::new();

    for other in ["f16", "bf16", "f32", "f64"] {
        for (first_zero, second_zero) in
            [(false, false), (true, true), (false, true), (true, false)]
        {
            for reverse in [false, true] {
                let first =
                    Operand::new(half, if first_zero { &[] } else { &[3] }, &[5.5, -7.0, 0.0]);
                let second = Operand::new(
                    other,
                    if second_zero { &[] } else { &[3] },
                    &[0.3, 2.0, -0.0],
                );
                let (left, right) = if reverse {
                    (&second, &first)
                } else {
                    (&first, &second)
                };

                if !matches!(common(left, right, false), "f16" | "bf16") {
                    continue;
                }

                let name = format!(
                    "half_quotient_{half}_{other}_z{first_zero}_z{second_zero}_reverse{reverse}"
                );
                rows.push(pair(name, left, right));
            }
        }
    }

    rows
}

fn boundary_rows(half: &'static str) -> Vec<Spec> {
    let brain = half == "bf16";
    let tiny = decode(1, brain);
    let dividends = [
        f64::NAN,
        f64::INFINITY,
        f64::NEG_INFINITY,
        0.0,
        -0.0,
        tiny,
        1.0,
        7.5,
        -7.5,
        65504.0,
    ];
    // Nine divisors against ten dividends: every pair appears within ninety elements.
    let divisors = [
        f64::NAN,
        f64::INFINITY,
        f64::NEG_INFINITY,
        0.0,
        -0.0,
        tiny,
        1.0,
        3.0,
        0.1,
    ];
    let mut rows = Vec::new();

    for count in [0, 1, 7, 8, 9, 15, 16, 17, 33, 65] {
        rows.push(pair(
            format!("half_quotient_{half}_ieee_tail{count}"),
            &Operand::new(half, &[count], &dividends),
            &Operand::new(half, &[count], &divisors),
        ));
    }

    let varied = [7.0, -7.0, 0.5];
    let steps = [3.0, 0.7, -0.0];
    for shape in [vec![0, 3], vec![2, 3], vec![1, 1, 1, 1, 1, 1, 1, 2, 3]] {
        rows.push(pair(
            format!("half_quotient_{half}_broadcast_{shape:?}"),
            &Operand::new(half, &shape, &varied),
            &Operand::new(half, &[1, 3], &steps),
        ));
    }

    // A divisor of one element broadcast against a vector takes the single-element class.
    for (name, left, right) in [
        ("one_by_one", vec![2, 3], vec![1, 1]),
        ("one", vec![5], vec![1]),
        ("one_dividend", vec![1], vec![5]),
    ] {
        rows.push(pair(
            format!("half_quotient_{half}_broadcast_{name}"),
            &Operand::new(half, &left, &varied),
            &Operand::new(half, &right, &[3.0, 0.7]),
        ));
    }

    rows
}

/// Dividends whose quotient by `divisor` rounds differently under the two classes, spread over the
/// finite range and alternating in sign.
pub fn contrast_dividends(half: &str, divisor: f64) -> Vec<f64> {
    let brain = half == "bf16";
    let infinity = if brain { 0x7f80 } else { 0x7c00 };
    let divisor = decode(encode(divisor, brain), brain);
    let differing: Vec<f64> = (1..infinity)
        .map(|bits| decode(bits, brain))
        .filter(|&dividend| {
            Rounding::General.element(half, dividend, divisor)
                != Rounding::SingleElement.element(half, dividend, divisor)
        })
        .collect();
    let stride = differing.len().div_ceil(CONTRAST_LANES).max(1);

    differing
        .into_iter()
        .step_by(stride)
        .take(CONTRAST_LANES)
        .enumerate()
        .map(|(index, dividend)| if index % 2 == 0 { dividend } else { -dividend })
        .collect()
}

/// The same dividends and divisor value under both classes: a divisor vector (general), a
/// rank-zero, one-element and expanded divisor (single-element), and integer divisors.
fn contrast_rows(half: &'static str) -> Vec<Spec> {
    let mut rows = Vec::new();

    for divisor in CONTRAST_DIVISORS {
        let dividends = contrast_dividends(half, divisor);
        let count = dividends.len();
        let left = Operand::new(half, &[count], &dividends);
        let label = format!("{divisor}").replace('.', "p");
        let prefix = format!("half_quotient_{half}_contrast_{label}");
        let vector = Operand::new(half, &[count], &[divisor]);
        rows.push(pair(format!("{prefix}_general"), &left, &vector));

        for (kind, shape) in [("rank0", vec![]), ("one", vec![1])] {
            let right = Operand::new(half, &shape, &[divisor]);
            rows.push(pair(format!("{prefix}_single_{kind}"), &left, &right));
        }

        let base = Operand::new(half, &[1], &[divisor]);
        let expanded = expanded_divisor(&left, &base, count);
        rows.push(scenario(
            format!("{prefix}_single_expand"),
            (&left, &vector),
            expanded,
        ));

        if divisor == 3.0 {
            rows.extend(integer_divisor_rows(half, &left));
        }
    }

    rows
}

/// Half dividends over a rank-zero divisor of another dtype whose value is not a half: the
/// scalar path keeps its F32 value, so the quotient differs from dividing by its half rounding.
fn scalar_divisor_rows(half: &'static str) -> Vec<Spec> {
    let dividends = contrast_dividends(half, 3.0);
    let left = Operand::new(half, &[dividends.len()], &dividends);
    let threshold = if half == "f16" { 2048.0 } else { 256.0 };
    let mut rows = Vec::new();

    for (other, value) in [
        ("f32", 0.1),
        ("f64", 0.7),
        ("i32", threshold + 1.0),
        ("u64", threshold + 3.0),
        ("bool", 1.0),
    ] {
        rows.push(pair(
            format!("half_quotient_{half}_scalar_divisor_{other}"),
            &left,
            &Operand::new(other, &[], &[value]),
        ));
    }
    // The same integer values as a vector are converted to the half first (general path).
    rows.push(pair(
        format!("half_quotient_{half}_vector_divisor_i32"),
        &left,
        &Operand::new("i32", &[dividends.len()], &[threshold + 1.0]),
    ));

    rows
}

/// A half dividend vector over the integer `3`: a rank-zero divisor (single-element) and a vector
/// divisor (general), whose zero-free value converts exactly.
fn integer_divisor_rows(half: &'static str, left: &Operand) -> Vec<Spec> {
    let count = left.shape[0];
    let mut rows = Vec::new();

    for integer in ["i32", "u64"] {
        rows.push(pair(
            format!("half_quotient_{half}_contrast_3_int_{integer}_scalar"),
            left,
            &Operand::new(integer, &[], &[3.0]),
        ));
        rows.push(pair(
            format!("half_quotient_{half}_contrast_3_int_{integer}_vector"),
            left,
            &Operand::new(integer, &[count], &[3.0]),
        ));
    }

    rows
}

/// The fixture of `left / right` whose divisor is one stored element expanded to `count`.
fn expanded_divisor(left: &Operand, base: &Operand, count: usize) -> Fixture {
    let stored = StorageBase::typed(
        "right",
        base.dtype,
        (base.shape.clone(), base.bytes.clone()),
    );
    let tensor = FixtureTensor::new(
        "right",
        TensorLayout {
            shape: vec![count],
            byte_strides: vec![0],
            byte_offset: 0,
        },
        TensorIdentity {
            base_id: "right".to_string(),
            leaf_id: None,
            view_recipe: ViewRecipe::Expand { shape: vec![count] },
        },
    );
    let contiguous = pair_fixture(left, base);

    Fixture::new(
        vec![contiguous.bases()[0].clone(), stored],
        vec![contiguous.tensors()[0].clone(), tensor],
    )
}

/// Floating zero divisors, from a half and from an integer or Bool: infinities and NaN, never an
/// Execution error.
fn zero_divisor_rows(half: &'static str) -> Vec<Spec> {
    let dividends = Operand::new(
        half,
        &[9],
        &[
            -2.0,
            -1.0,
            -0.0,
            0.0,
            1.0,
            2.0,
            f64::NAN,
            f64::INFINITY,
            f64::NEG_INFINITY,
        ],
    );
    let mut rows = vec![
        pair(
            format!("half_quotient_{half}_zero_vector"),
            &dividends,
            &Operand::new(half, &[9], &[0.0, -0.0]),
        ),
        pair(
            format!("half_quotient_{half}_zero_positive"),
            &dividends,
            &Operand::new(half, &[], &[0.0]),
        ),
        pair(
            format!("half_quotient_{half}_zero_negative"),
            &dividends,
            &Operand::new(half, &[], &[-0.0]),
        ),
    ];

    for integer in ["bool", "u8", "i32", "u64"] {
        for (kind, shape) in [("scalar", vec![]), ("vector", vec![9])] {
            rows.push(pair(
                format!("half_quotient_{half}_zero_{integer}_{kind}"),
                &dividends,
                &Operand::new(integer, &shape, &[0.0]),
            ));
        }
    }

    rows
}

/// Integers whose conversion to the half is a rounding midpoint, divided by one: the quotient is
/// the converted value, so the native conversion through F32 is observable.
fn midpoint_rows(half: &'static str) -> Vec<Spec> {
    let mut rows = Vec::new();

    for integer in ["i64", "u64", "i128", "u128"] {
        let power = if matches!(integer, "i128" | "u128") {
            100
        } else {
            55
        };
        let precision = if half == "f16" { 11 } else { 8 };
        let midpoint = (1u128 << power) + (1u128 << (power - precision));
        let width = crate::fixture::FixtureDtype::named(integer).unwrap().width;
        let mut integral = Operand::new(integer, &[3], &[0.0]);
        integral.bytes = [midpoint - 1, midpoint, midpoint + 1]
            .iter()
            .flat_map(|value| value.to_le_bytes()[..width].to_vec())
            .collect();

        rows.push(pair(
            format!("half_quotient_{integer}_{half}_exact_integer_midpoint"),
            &integral,
            &Operand::new(half, &[3], &[1.0]),
        ));
    }

    rows
}

/// A dividend or divisor that is sliced at a two-byte offset, transposed or expanded: the divisor
/// classes follow its strides.
fn layout_rows(half: &'static str) -> Vec<Spec> {
    let mut rows = Vec::new();

    for slot in [0, 1] {
        for recipe in [
            ViewRecipe::Slice {
                dim: 0,
                start: 1,
                end: 18,
            },
            ViewRecipe::Transpose { dim0: 0, dim1: 1 },
            ViewRecipe::Expand { shape: vec![2, 3] },
        ] {
            let shape: &[usize] = if matches!(recipe, ViewRecipe::Slice { .. }) {
                &[17]
            } else {
                &[2, 3]
            };
            let (left, right) = (
                Operand::new(half, shape, &[7.0, -5.5, 0.1]),
                Operand::new(half, shape, &[3.0, 0.7, -0.0]),
            );
            let fixture = laid_out(&pair_fixture(&left, &right), slot, recipe.clone());
            let operand = ["dividend", "divisor"][slot];

            rows.push(scenario(
                format!("half_quotient_{half}_layout_{operand}_{recipe:?}"),
                (&left, &right),
                fixture,
            ));
        }
    }

    rows
}
