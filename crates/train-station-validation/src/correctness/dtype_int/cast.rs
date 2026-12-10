//! Scenario tables of `cast_int` (every conversion pair, every mode, the F16, BF16, C64 and C128
//! sources) and `promote_int`.

use train_station::ErrorKind;

use super::{Expect, Operand, Scenario};
use super::{bf16_float, bf16_source, c64_float, c64_source, c128_source, half_float, half_source};
use crate::correctness::dtype_int::values::boundary;
use crate::correctness::oracle::int_cast::{
    Class, Mode, NUMERICS, Numeric, Rejection, convert_all, numeric, verdict,
};
use crate::correctness::oracle::int_cast_f16::numeric_or_half;
use crate::correctness::oracle::int_exact::Wide;
use crate::correctness::oracle::int_promote::promotion;
use crate::fixture::FixtureDtype;

/// Whether LibTorch has an equivalent for the conversion of a vector that converts cleanly:
/// `Tensor::to` is the Truncate conversion, and the other modes agree with it only where the
/// conversion cannot depend on the mode (to a float, from Bool, a range-preserving widening).
fn reference_answers(from: &Numeric, to: &Numeric, mode: Mode) -> bool {
    if matches!(from.name, "i128" | "u128") || matches!(to.name, "i128" | "u128") {
        return false;
    }
    mode == Mode::Truncate || always_defined(from, to)
}

fn always_defined(from: &Numeric, to: &Numeric) -> bool {
    if matches!(to.class, Class::Float(_)) || matches!(from.class, Class::Bool) {
        return true;
    }
    let (Some(source), Some(target)) = (from.int_spec(), to.int_spec()) else {
        return false;
    };
    if matches!(to.class, Class::Bool) {
        return false;
    }
    if source.signed == target.signed {
        target.bits >= source.bits
    } else {
        !source.signed && target.bits > source.bits
    }
}

/// The attribute bytes of a cast: target dtype code and mode word, little endian.
fn attributes(to: &Numeric, mode: Mode) -> Vec<u8> {
    attribute_bytes(to.name, mode)
}

/// The attribute bytes of a cast to the manifest dtype `target`.
pub(super) fn attribute_bytes(target: &str, mode: Mode) -> Vec<u8> {
    let code = FixtureDtype::named(target).expect("a fixture dtype").code;
    [code.to_le_bytes(), mode.word().to_le_bytes()].concat()
}

pub(super) fn pairs() -> impl Iterator<Item = (&'static Numeric, &'static Numeric)> {
    NUMERICS.iter().flat_map(|from| {
        NUMERICS
            .iter()
            .filter(move |to| from.name != to.name)
            .filter(|to| {
                !(matches!(from.class, Class::Float(_)) && matches!(to.class, Class::Float(_)))
            })
            .map(move |to| (from, to))
    })
}

pub(super) fn scenario(
    name: String,
    operand: Operand,
    conversion: (&'static Numeric, &'static Numeric, Mode),
) -> Scenario {
    let (from, to, mode) = conversion;
    let expect = match convert_all(from, to, mode, &operand.logical().concat()) {
        Ok(bytes) => Expect::Value {
            shape: operand.view_shape(),
            bytes,
        },
        Err(index) => Expect::Error {
            kind: ErrorKind::Execution,
            index: Some(index),
        },
    };
    let reference = matches!(expect, Expect::Value { .. }) && reference_answers(from, to, mode);
    Scenario::new(
        (name, from.name),
        (vec![operand], attributes(to, mode)),
        (expect, reference),
    )
}

fn vector(from: &Numeric, elements: &[Vec<u8>]) -> Operand {
    Operand::new("input", from.name, &[elements.len()], elements)
}

/// One single-element row for each way the mode rejects a value: the rejected boundary element
/// nearest the limit (smallest magnitude beyond it), alone, so a bound that is wrong by one
/// element is not masked by an earlier rejection in a longer vector.
fn rejection_scenarios(
    stem: &str,
    conversion: (&'static Numeric, &'static Numeric, Mode),
) -> Vec<Scenario> {
    let (from, to, mode) = conversion;
    let mut nearest: Vec<(&'static str, Wide, Vec<u8>)> = Vec::new();

    for element in boundary(from.name) {
        let Err(reason) = verdict(from, to, mode, &element) else {
            continue;
        };

        let (class, magnitude) = match reason {
            Rejection::NotANumber => ("nan", Wide::ZERO),
            Rejection::Infinite { negative: false } => ("positive_infinity", Wide::ZERO),
            Rejection::Infinite { negative: true } => ("negative_infinity", Wide::ZERO),
            Rejection::Fraction => ("fraction", Wide::ZERO),
            Rejection::TooHigh(value) => ("above_range", value),
            Rejection::TooLow(value) => ("below_range", value.negated()),
            Rejection::NotBoolean => ("not_boolean", Wide::ZERO),
        };

        match nearest.iter_mut().find(|entry| entry.0 == class) {
            Some(entry) if magnitude < entry.1 => *entry = (class, magnitude, element),
            Some(_) => {}
            None => nearest.push((class, magnitude, element)),
        }
    }

    nearest
        .into_iter()
        .map(|(class, _, element)| {
            scenario(
                format!("{stem}_reject_{class}"),
                vector(from, std::slice::from_ref(&element)),
                conversion,
            )
        })
        .collect()
}

/// A pair and mode on the boundary vector, its clean subset when the full vector fails, and
/// each way the mode rejects a value on its own.
pub(super) fn pair_scenarios(
    from: &'static Numeric,
    to: &'static Numeric,
    mode: Mode,
) -> Vec<Scenario> {
    let all = boundary(from.name);
    let stem = format!("{}_{}_{}", from.name, to.name, mode.name());
    let mut out = vec![scenario(stem.clone(), vector(from, &all), (from, to, mode))];

    if matches!(out[0].expect, Expect::Error { .. }) {
        let clean: Vec<Vec<u8>> = all
            .into_iter()
            .filter(|element| convert_all(from, to, mode, element).is_ok())
            .collect();
        if !clean.is_empty() {
            out.push(scenario(
                format!("{stem}_valid"),
                vector(from, &clean),
                (from, to, mode),
            ));
        }

        out.extend(rejection_scenarios(&stem, (from, to, mode)));
    }

    out
}

/// Layout, tail and partition scenarios on representative pairs.
fn layout_scenarios() -> Vec<Scenario> {
    let mut out: Vec<Scenario> = [
        ("f32", "i32"),
        ("i64", "f32"),
        ("u8", "f64"),
        ("i32", "i64"),
        ("i16", "bool"),
        ("u128", "f64"),
    ]
    .into_iter()
    .flat_map(|(from_name, to_name)| pair_layouts(from_name, to_name))
    .collect();
    out.extend(failure_scenarios());

    out
}

/// The transposed, offset, expanded and width rows of one pair in the Truncate mode, on
/// elements of the boundary vector the mode converts.
pub(super) fn pair_layouts(from_name: &'static str, to_name: &'static str) -> Vec<Scenario> {
    let (from, to) = (numeric_or_half(from_name), numeric_or_half(to_name));
    let mode = Mode::Truncate;
    let clean: Vec<Vec<u8>> = boundary(from_name)
        .into_iter()
        .filter(|element| convert_all(from, to, mode, element).is_ok())
        .collect();

    let pick = |count: usize| -> Vec<Vec<u8>> {
        (0..count)
            .map(|index| clean[index % clean.len()].clone())
            .collect()
    };
    let tag = format!("{from_name}_{to_name}");
    let mut out = vec![
        scenario(
            format!("{tag}_view"),
            Operand::new("input", from_name, &[3, 4], &pick(12)).transposed(),
            (from, to, mode),
        ),
        scenario(
            format!("{tag}_offset"),
            Operand::new("input", from_name, &[17], &pick(17)).offset(1),
            (from, to, mode),
        ),
        scenario(
            format!("{tag}_expanded"),
            Operand::new("input", from_name, &[1, 5], &pick(5)).expanded(&[4, 5]),
            (from, to, mode),
        ),
    ];

    for count in [0usize, 1, 3, 7, 8, 9, 15, 16, 17, 1023, 1024, 1025, 2049] {
        out.push(scenario(
            format!("{tag}_width_{count}"),
            Operand::new("input", from_name, &[count], &pick(count)),
            (from, to, mode),
        ));
    }

    out
}

/// Exact failures at the first element, the last of a block tail, and in a late partition.
fn failure_scenarios() -> Vec<Scenario> {
    let (from, to) = (numeric("f32"), numeric("i32"));
    let ordinary = |count: usize| -> Vec<Vec<u8>> {
        (0..count)
            .map(|index| (index as f32).to_le_bytes().to_vec())
            .collect()
    };
    let with = |count: usize, bad: &[(usize, f32)]| -> Vec<Vec<u8>> {
        let mut elements = ordinary(count);
        for (index, value) in bad {
            elements[*index] = value.to_le_bytes().to_vec();
        }
        elements
    };

    let mut out = Vec::new();
    for (name, count, bad) in [
        ("first", 8usize, vec![(0usize, 0.5f32)]),
        ("tail_1025", 1025, vec![(1024, 0.5)]),
        ("tail_2049", 2049, vec![(2048, f32::NAN)]),
        ("block_edge", 2048, vec![(1023, 2147483648.0), (1024, 0.5)]),
        (
            "lowest_of_three",
            3000,
            vec![(2999, 0.25), (1500, 1.5), (2048, f32::INFINITY)],
        ),
    ] {
        out.push(scenario(
            format!("fail_{name}"),
            Operand::new("input", "f32", &[count], &with(count, &bad)),
            (from, to, Mode::Exact),
        ));
    }

    let count = 200_000;
    let late = with(
        count,
        &[
            (171_000, f32::NAN),
            (100_001, 1.5),
            (199_999, f32::INFINITY),
        ],
    );
    out.push(
        scenario(
            "fail_late_partition".to_string(),
            Operand::new("input", "f32", &[count], &late),
            (from, to, Mode::Exact),
        )
        .invariant(),
    );
    out.push(
        scenario(
            "large_team".to_string(),
            Operand::new("input", "f32", &[count], &ordinary(count)),
            (from, to, Mode::Exact),
        )
        .invariant(),
    );

    out
}

/// Every pair under every mode, then the layout and failure scenarios.
pub(super) fn cast() -> Vec<Scenario> {
    let mut out: Vec<Scenario> = pairs()
        .flat_map(|(from, to)| {
            Mode::ALL
                .into_iter()
                .flat_map(move |mode| pair_scenarios(from, to, mode))
        })
        .collect();
    out.extend(layout_scenarios());
    let (from, to) = (numeric("f32"), numeric("i32"));
    out.push(
        scenario(
            "automatic".to_string(),
            vector(
                from,
                &[1.0f32, -2.5, 7.0].map(|value| value.to_le_bytes().to_vec()),
            ),
            (from, to, Mode::Truncate),
        )
        .dispatch(),
    );

    out.extend(half_source::scenarios());
    out.extend(half_float::scenarios());
    out.extend(bf16_source::scenarios());
    out.extend(bf16_float::scenarios());
    out.extend(c64_source::scenarios());
    out.extend(c64_float::scenarios());
    out.extend(c128_source::scenarios());
    out.extend(c128_source::float::scenarios());

    out
}

/// One row per unordered dtype pair: the promoted dtype's fixture code twice (both operand
/// orders), or a `Dtype` error where no rule exists. Oracle only: LibTorch has no promotion
/// recipe and promotes Bool with I8 and I16 to the narrower dtype (the i16 promotion divergence).
pub(super) fn promote() -> Vec<Scenario> {
    let mut out = Vec::new();

    for (index, first) in NUMERICS.iter().enumerate() {
        for second in &NUMERICS[index + 1..] {
            let operands = vec![
                Operand::new("left", first.name, &[1], &[vec![0; first.width()]]),
                Operand::new("right", second.name, &[1], &[vec![0; second.width()]]),
            ];

            let (name, expect) = match promotion(first, second) {
                Some(result) => {
                    let code = FixtureDtype::named(result.name)
                        .expect("a fixture dtype")
                        .code;
                    (
                        format!("{}_{}", first.name, second.name),
                        Expect::Value {
                            shape: vec![2],
                            bytes: vec![code as u8; 2],
                        },
                    )
                }
                None => (
                    format!("no_rule_{}_{}", first.name, second.name),
                    Expect::Error {
                        kind: ErrorKind::Dtype,
                        index: None,
                    },
                ),
            };

            let divergent = matches!((first.name, second.name), ("bool", "i8") | ("bool", "i16"));
            let row = Scenario::new((name, first.name), (operands, Vec::new()), (expect, false));
            out.push(if divergent { row.divergent() } else { row });
        }
    }

    out
}
