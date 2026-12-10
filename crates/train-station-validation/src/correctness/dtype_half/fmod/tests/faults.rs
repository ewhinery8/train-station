//! The independent `fmod` checkers reject structure, value and oracle faults.

use crate::correctness::dtype_half::fmod::{
    Cotangent, Operand, Rounding, Scenario, Spec, decode, encode, fmod_result, half_values,
    matches, matches_cotangent, number, products, reduced, scenarios, specs,
};
use crate::worker::EncodedTensor;

#[test]
#[allow(clippy::print_stdout)]
fn half_fmod_checker_rejects_structure_and_value_faults() {
    let mut faults = 0;
    for row in scenarios() {
        let (expected, half) = (&row.expected, row.half);
        assert!(matches(expected, half, half, expected));
        assert!(!matches(expected, half, "f32", expected));
        let mut shape = expected.shape().to_vec();
        shape.push(1);
        assert!(!matches(
            expected,
            half,
            half,
            &EncodedTensor::new(shape, expected.bytes().to_vec())
        ));
        faults += 2;

        for vjp in &row.vjps {
            for cotangent in [&vjp.dividend, &vjp.divisor].into_iter().flatten() {
                faults += check_cotangent(cotangent);
            }
        }
    }

    println!("half_fmod checker rejected faults={faults}");
}

/// Rejections of a wrong dtype, shape and flipped sign for one cotangent.
fn check_cotangent(cotangent: &Cotangent) -> usize {
    let expected = &cotangent.expected;
    assert!(matches_cotangent(cotangent, cotangent.dtype, expected));
    let other = if cotangent.dtype == "f64" {
        "f32"
    } else {
        "f64"
    };
    assert!(!matches_cotangent(cotangent, other, expected));
    let mut shape = expected.shape().to_vec();
    shape.push(1);
    assert!(!matches_cotangent(
        cotangent,
        cotangent.dtype,
        &EncodedTensor::new(shape, expected.bytes().to_vec())
    ));

    let mut faults = 3;
    let width = bits_per_element(cotangent.dtype);
    let sign_of = |index: usize| index * width + width - 1;

    if let Some(index) = (0..expected.bytes().len() / width).find(|&index| {
        !number(
            cotangent.dtype,
            &expected.bytes()[index * width..(index + 1) * width],
        )
        .is_nan()
    }) {
        let mut flipped = expected.bytes().to_vec();
        flipped[sign_of(index)] ^= 0x80;
        assert!(!matches_cotangent(
            cotangent,
            cotangent.dtype,
            &EncodedTensor::new(expected.shape().to_vec(), flipped)
        ));
        faults += 1;
    }

    faults
}

fn bits_per_element(dtype: &str) -> usize {
    match dtype {
        "f16" | "bf16" => 2,
        "f32" => 4,
        _ => 8,
    }
}

/// Rows whose operands are both stored contiguously as the row's half and whose values the fault
/// recomputations can rebuild.
fn recomputable(row: &Scenario) -> bool {
    row.fixture
        .bases()
        .iter()
        .all(|base| base.dtype() == row.half)
        && ["contrast_", "ieee_tail", "zero_vector", "wide_quotient"]
            .iter()
            .any(|group| row.name.contains(group))
}

fn operand_of(row: &Scenario, slot: usize) -> Operand {
    Operand {
        dtype: row.half,
        shape: row.fixture.tensors()[slot].shape().to_vec(),
        bytes: row.fixture.bases()[slot].bytes().to_vec(),
    }
}

/// The forward of `row` recomputed with `element` instead of `fmod`.
fn rejected_forward(element: impl Fn(bool, f32, f32) -> f32) -> usize {
    scenarios()
        .iter()
        .filter(|row| recomputable(row))
        .filter(|row| {
            let brain = row.half == "bf16";
            let shapes = [0, 1].map(|slot| row.fixture.tensors()[slot].shape().to_vec());
            // A stored base may be smaller than its logical shape (an expanded view): cycle it.
            let values = [0, 1].map(|slot| {
                let stored = operand_of(row, slot).values(row.half, false);
                (0..shapes[slot].iter().product::<usize>())
                    .map(|index| stored[index % stored.len()])
                    .collect::<Vec<_>>()
            });

            let faulty = {
                let [dividends, divisors] = &values;
                let mut bytes = Vec::new();
                crate::correctness::oracle::for_each_broadcast(&shapes, |_, first, second| {
                    let result = element(brain, dividends[first] as f32, divisors[second] as f32);
                    let word = if result.is_nan() {
                        encode(f64::NAN, brain)
                    } else {
                        encode(f64::from(result), brain)
                    };
                    bytes.extend(word.to_le_bytes());
                });
                EncodedTensor::new(row.expected.shape().to_vec(), bytes)
            };
            let honest = fmod_result(row.half, &shapes, &values);
            assert!(matches(&row.expected, row.half, row.half, &honest));

            !matches(&row.expected, row.half, row.half, &faulty)
        })
        .count()
}

#[test]
#[allow(clippy::print_stdout)]
fn half_fmod_forward_oracle_faults_are_rejected() {
    // The unfaulted recomputation reproduces every checked fixture.
    assert_eq!(rejected_forward(|_, a, b| a % b), 0);

    let floor_sign = |_, a: f32, b: f32| {
        let fmod = a % b;
        if fmod != 0.0 && (fmod < 0.0) != (b < 0.0) {
            fmod + b
        } else {
            fmod
        }
    };
    let unsigned_zero = |_, a: f32, b: f32| {
        let fmod = a % b;
        if fmod == 0.0 { 0.0 } else { fmod }
    };
    let flushed_nan = |_, a: f32, b: f32| {
        let fmod = a % b;
        if fmod.is_nan() { 0.0 } else { fmod }
    };
    let zero_for_infinity = |_, a: f32, b: f32| if b.is_infinite() { 0.0 } else { a % b };
    let composed = |_, a: f32, b: f32| a - (a / b).trunc() * b;
    let double_rounded = |brain: bool, a: f32, b: f32| {
        let quotient = decode(
            if (a / b).is_nan() {
                encode(f64::NAN, brain)
            } else {
                encode(f64::from(a / b), brain)
            },
            brain,
        );
        a - quotient.trunc() as f32 * b
    };

    let counts = [
        rejected_forward(floor_sign),
        rejected_forward(unsigned_zero),
        rejected_forward(flushed_nan),
        rejected_forward(zero_for_infinity),
        rejected_forward(composed),
        rejected_forward(double_rounded),
    ];

    println!("half_fmod forward faults rejected by fixtures: {counts:?}");
    assert!(counts.iter().all(|&count| count > 0), "{counts:?}");
}

/// Divisor gradients of the recomputable contrast rows with `contributions` instead of the honest
/// `-seed * quotient` products, counting the rows whose gradient changes.
fn rejected_gradient(contributions: impl Fn(&Scenario, &[f64], &Spec) -> Vec<f64>) -> usize {
    let all = specs();
    scenarios()
        .iter()
        .zip(&all)
        .filter(|(row, _)| {
            recomputable(row) && row.name.contains("contrast_") && !row.vjps.is_empty()
        })
        .filter(|(row, spec)| {
            let shapes = spec.shapes();
            let vjp = &row.vjps[0];
            let seed = half_values(row.half, &vjp.seed);
            let faulty = reduced(
                row.half,
                &spec.right,
                1,
                (&shapes, &contributions(row, &seed, spec)),
            );
            let honest = vjp.divisor.as_ref().unwrap();

            !matches_cotangent(honest, row.half, &faulty)
        })
        .count()
}

#[test]
#[allow(clippy::print_stdout)]
fn half_fmod_gradient_oracle_faults_are_rejected() {
    let quotient = |row: &Scenario, spec: &Spec, rounding: Rounding| {
        let shapes = spec.shapes();
        let (dividends, divisors) = (
            spec.left.values(row.half, false),
            spec.right.values(row.half, false),
        );
        let mut bytes = Vec::new();
        crate::correctness::oracle::for_each_broadcast(&shapes, |_, first, second| {
            bytes.extend(
                rounding
                    .element(row.half, dividends[first], divisors[second])
                    .to_le_bytes(),
            );
        });

        EncodedTensor::new(row.expected.shape().to_vec(), bytes)
    };
    let honest_class = |row: &Scenario| row.rounding;
    let other_class = |row: &Scenario| match row.rounding {
        Rounding::General => Rounding::SingleElement,
        Rounding::SingleElement => Rounding::General,
    };
    // The honest recomputation reproduces every checked gradient.
    assert_eq!(
        rejected_gradient(|row, seed, spec| products(
            row.half,
            seed,
            &quotient(row, spec, honest_class(row))
        )),
        0
    );

    let swapped_class = rejected_gradient(|row, seed, spec| {
        products(row.half, seed, &quotient(row, spec, other_class(row)))
    });
    let missing_negation = rejected_gradient(|row, seed, spec| {
        products(row.half, seed, &quotient(row, spec, honest_class(row)))
            .iter()
            .map(|value| -value)
            .collect()
    });
    let unrounded_product = rejected_gradient(|row, seed, spec| {
        let quotient = half_values(row.half, &quotient(row, spec, honest_class(row)));
        seed.iter()
            .zip(&quotient)
            .map(|(&seed, &quotient)| f64::from(-(seed as f32) * quotient as f32))
            .collect()
    });
    let dividend_slot = rejected_gradient(|_, seed, _| seed.to_vec());

    let counts = [
        swapped_class,
        missing_negation,
        unrounded_product,
        dividend_slot,
    ];

    println!("half_fmod gradient faults rejected by fixtures: {counts:?}");
    assert!(counts.iter().all(|&count| count > 0), "{counts:?}");
}
