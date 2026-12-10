//! The independent half `div_floor` expectations: literal hand-derived cells, class and fixture
//! accounting, the native-conversion contrast, and fault sensitivity at every rounding barrier,
//! divisor class and original-value choice.

pub(super) mod extents;

use super::{Rounding, Scenario, Step, element, general_with, matches, narrowed, result_with};
use super::{decode, encode, scenarios, specs};

fn named<'a>(rows: &'a [Scenario], name: &str) -> &'a Scenario {
    rows.iter()
        .find(|row| row.name == name)
        .unwrap_or_else(|| panic!("fixture {name}"))
}

fn bits(row: &Scenario) -> Vec<u16> {
    let (pairs, _) = row.expected.bytes().as_chunks::<2>();

    pairs.iter().map(|pair| u16::from_le_bytes(*pair)).collect()
}

/// Half bits of `value` through the independent codec.
fn half_bits(half: &str, value: f64) -> u16 {
    encode(value, half == "bf16")
}

#[test]
fn half_div_floor_literal_cells_follow_the_pinned_kernel() {
    for name in ["f16", "bf16"] {
        for rounding in [Rounding::General, Rounding::SingleElement] {
            let floor = |dividend: f64, divisor: f64| element(rounding, name, dividend, divisor);
            // Exact and negative quotients, the sign correction on a nonzero remainder.
            assert_eq!(floor(7.0, 2.0), half_bits(name, 3.0));
            assert_eq!(floor(-7.0, 2.0), half_bits(name, -4.0));
            assert_eq!(floor(7.0, -2.0), half_bits(name, -4.0));
            assert_eq!(floor(-7.0, -2.0), half_bits(name, 3.0));
            assert_eq!(floor(-0.5, 1.0), half_bits(name, -1.0));
            // Zero results take the sign of the quotient, including a negative zero dividend.
            assert_eq!(floor(-0.0, 3.0), 0x8000);
            assert_eq!(floor(0.0, -3.0), 0x8000);
            assert_eq!(floor(1.0, f64::INFINITY), 0);
            assert_eq!(floor(-1.0, f64::INFINITY), half_bits(name, -1.0));
            // A zero divisor is the IEEE quotient.
            assert_eq!(floor(5.0, 0.0), half_bits(name, f64::INFINITY));
            assert_eq!(floor(-5.0, 0.0), half_bits(name, f64::NEG_INFINITY));
            assert!(decode(floor(0.0, 0.0), name == "bf16").is_nan());
            assert!(decode(floor(f64::NAN, 2.0), name == "bf16").is_nan());
            // An infinite dividend has no finite floor.
            assert!(decode(floor(f64::INFINITY, 2.0), name == "bf16").is_nan());
        }
    }
}

#[test]
fn half_div_floor_classes_differ_where_half_rounding_crosses_an_integer() {
    // bf16 -1744 / 3: the general body rounds every step (-581.33 and -581 to -580, a multiple of
    // four) while the F32 body floors to -582 and narrows once, a tie that rounds to even -584.
    assert_eq!(element(Rounding::General, "bf16", -1744.0, 3.0), 0xc411);
    assert_eq!(
        element(Rounding::SingleElement, "bf16", -1744.0, 3.0),
        0xc412
    );
}

#[test]
fn half_div_floor_fixture_accounting_and_classes() {
    let rows = scenarios();
    let names: std::collections::BTreeSet<_> = rows.iter().map(|row| &row.name).collect();
    assert_eq!(names.len(), rows.len(), "unique fixture names");
    assert_eq!(rows.len(), specs().len());
    assert!(rows.iter().all(|row| matches!(row.half, "f16" | "bf16")));
    assert!(
        rows.iter()
            .all(|row| row.name.starts_with("half_div_floor_"))
    );

    let general = rows
        .iter()
        .filter(|row| row.rounding == Rounding::General)
        .count();
    let wide = rows.iter().filter(|row| row.native.is_none()).count();
    let views = rows
        .iter()
        .filter(|row| row.native.is_none() && row.name.ends_with("_single_expand"))
        .count();
    // 36 I128/U128 fixtures and the six zero-stride divisor views the harness materializes.
    assert_eq!((rows.len(), general, wide, views), (366, 184, 42, 6));
}

#[test]
fn half_div_floor_covers_every_layout_and_divisor_class() {
    let rows = scenarios();

    for half in ["f16", "bf16"] {
        for (name, rounding) in [
            ("ieee_tail1", Rounding::SingleElement),
            ("ieee_tail7", Rounding::General),
            ("broadcast_one", Rounding::SingleElement),
            ("broadcast_[2, 3]", Rounding::General),
            ("zero_positive", Rounding::SingleElement),
            ("zero_vector", Rounding::General),
            ("layout_divisor_Expand { shape: [2, 3] }", Rounding::General),
            (
                "layout_divisor_Transpose { dim0: 0, dim1: 1 }",
                Rounding::General,
            ),
        ] {
            let row = named(&rows, &format!("half_div_floor_{half}_{name}"));
            assert_eq!(row.rounding, rounding, "{}", row.name);
        }
    }

    // Rank-zero, one-element and expanded divisors against a general vector divisor.
    let general = named(&rows, "half_div_floor_f16_contrast_3_general");
    for single in ["single_rank0", "single_one", "single_expand"] {
        let other = named(&rows, &format!("half_div_floor_f16_contrast_3_{single}"));
        assert_eq!(other.rounding, Rounding::SingleElement);
        assert_eq!(other.expected.shape(), general.expected.shape());
    }
}

#[test]
fn half_div_floor_native_conversion_differs_only_on_integer_detours() {
    let rows = scenarios();
    let mut disagreements = 0;

    for row in rows.iter().filter(|row| row.native.is_some()) {
        let native = row.native.as_ref().unwrap();
        let integer = row.fixture.bases().iter().any(|base| {
            !matches!(
                base.dtype(),
                "f16" | "bf16" | "f32" | "f64" | "bool" | "u8" | "i8"
            )
        });
        let same = matches(&row.expected, row.half, row.half, native);

        // A half operand converts identically under both conversions.
        assert!(
            same || integer,
            "{} differs without a wide integer",
            row.name
        );

        disagreements += usize::from(!same);
    }

    assert!(
        disagreements > 0,
        "the native F32 detour changes some integer cells"
    );
}

/// Rows whose expectation differs from the recomputation with `fault`.
fn rejected(fault: impl Fn(&str, Rounding, f64, f64) -> u16) -> usize {
    specs()
        .iter()
        .zip(scenarios())
        .filter(|(spec, row)| {
            let faulty = result_with(spec, false, |rounding, a, b| {
                fault(row.half, rounding, a, b)
            });

            !matches(&row.expected, row.half, row.half, &faulty)
        })
        .count()
}

#[test]
#[allow(clippy::print_stdout)]
fn half_div_floor_oracle_faults_are_rejected() {
    // The unfaulted recomputation reproduces every row.
    assert_eq!(
        rejected(|half, rounding, a, b| element(rounding, half, a, b)),
        0
    );

    // Skipping the half rounding at one barrier is a fault on the rows that reach it.
    let skipped = |step: Step| {
        move |half: &str, rounding: Rounding, a: f64, b: f64| match rounding {
            Rounding::General => general_with(half, (a, b), |at, value| {
                if at == step {
                    value
                } else {
                    narrowed(half, value)
                }
            }),
            Rounding::SingleElement => element(rounding, half, a, b),
        }
    };
    let steps = [Step::Difference, Step::Rebuilt];
    let barriers: Vec<_> = steps.map(|step| rejected(skipped(step))).to_vec();
    println!("half_div_floor barrier faults rejected by fixtures: {barriers:?}");

    for (step, count) in steps.iter().zip(&barriers) {
        assert!(*count > 0, "{step:?} rounding is not exercised");
    }

    let swapped = |half: &str, rounding: Rounding, a: f64, b: f64| {
        let other = match rounding {
            Rounding::General => Rounding::SingleElement,
            Rounding::SingleElement => Rounding::General,
        };
        element(other, half, a, b)
    };
    let always_general =
        |half: &str, _: Rounding, a: f64, b: f64| element(Rounding::General, half, a, b);
    let always_single =
        |half: &str, _: Rounding, a: f64, b: f64| element(Rounding::SingleElement, half, a, b);
    // The scalar lane dividing by the half conversion instead of the original value.
    let converted_original = |half: &str, rounding: Rounding, a: f64, b: f64| {
        let divisor = if rounding == Rounding::SingleElement {
            narrowed(half, b)
        } else {
            b
        };
        element(rounding, half, a, divisor)
    };
    // Flooring a half quotient instead of rebuilding it from the remainder.
    let plain_floor = |half: &str, _: Rounding, a: f64, b: f64| {
        let quotient = narrowed(half, a / b);
        let floor = quotient.floor();
        if b == 0.0 {
            element(Rounding::General, half, a, b)
        } else {
            half_bits(half, floor)
        }
    };
    let unsigned_zero = |half: &str, rounding: Rounding, a: f64, b: f64| {
        let bits = element(rounding, half, a, b);
        if decode(bits, half == "bf16") == 0.0 {
            0
        } else {
            bits
        }
    };
    let flushed_nan = |half: &str, rounding: Rounding, a: f64, b: f64| {
        let bits = element(rounding, half, a, b);
        if decode(bits, half == "bf16").is_nan() {
            0
        } else {
            bits
        }
    };
    let negated_infinity = |half: &str, rounding: Rounding, a: f64, b: f64| {
        let bits = element(rounding, half, a, b);
        if decode(bits, half == "bf16").is_infinite() {
            bits ^ 0x8000
        } else {
            bits
        }
    };

    let counts = [
        rejected(swapped),
        rejected(always_general),
        rejected(always_single),
        rejected(converted_original),
        rejected(plain_floor),
        rejected(unsigned_zero),
        rejected(flushed_nan),
        rejected(negated_infinity),
    ];

    println!("half_div_floor class and value faults rejected by fixtures: {counts:?}");
    assert!(counts.iter().all(|&count| count > 0), "{counts:?}");
}

#[test]
fn half_div_floor_rows_split_the_classes_they_name() {
    let rows = scenarios();

    // Every contrast row separates the two classes of one divisor on some dividend.
    for half in ["f16", "bf16"] {
        for divisor in ["0p7", "3", "5p5"] {
            let prefix = format!("half_div_floor_{half}_contrast_{divisor}");
            let general = bits(named(&rows, &format!("{prefix}_general")));
            let single = bits(named(&rows, &format!("{prefix}_single_one")));
            assert_eq!(general.len(), single.len());

            assert!(
                general
                    .iter()
                    .zip(&single)
                    .any(|(left, right)| left != right)
            );
        }
    }
}

/// The quotient, remainder, decrement, fraction and increment barriers cannot change a result:
/// fmod and the fraction of a half are exactly representable, `floor + 1` is exact wherever a
/// fraction exists, a rounded `div - 1` (an integer once `div` is large) rounds identically in the
/// final narrowing, and a rounded infinite quotient only redirects `a - mod`, whose quotient
/// overflows either way. A dense sample of dividend patterns against nonzero, zero and nonfinite
/// half divisors confirms it, so a fault there is an equivalent mutant rather than an unexercised
/// barrier.
#[test]
fn half_div_floor_exact_barriers_never_change_a_result() {
    let divisors = [
        0.0,
        -0.0,
        1.0,
        -1.0,
        3.0,
        -3.0,
        0.7,
        5.5,
        0.1,
        11.0,
        300.0,
        0.004,
        65504.0,
        -65504.0,
        f64::INFINITY,
        f64::NEG_INFINITY,
        f64::NAN,
    ];

    for name in ["f16", "bf16"] {
        let brain = name == "bf16";
        let top: u16 = if brain { 0x7f80 } else { 0x7c00 };
        for bits in (0..=top).chain(0x8000..=0x8000 + top).step_by(31) {
            let dividend = decode(bits, brain);
            for divisor in divisors.map(|value| narrowed(name, value)) {
                let exact = element(Rounding::General, name, dividend, divisor);

                for skipped in [
                    Step::Quotient,
                    Step::Remainder,
                    Step::Fraction,
                    Step::Increment,
                ] {
                    let faulty = general_with(name, (dividend, divisor), |at, value| {
                        if at == skipped {
                            value
                        } else {
                            narrowed(name, value)
                        }
                    });

                    assert!(
                        faulty == exact
                            || (decode(faulty, brain).is_nan() && decode(exact, brain).is_nan()),
                        "{name} {skipped:?} {dividend} / {divisor}"
                    );
                }
            }
        }
    }
}
