//! Extent and original-divisor oracle controls for functional half fmod.

use super::super::Rounding;
use super::super::{
    Cotangent, Operand, Spec, half_values, matches, matches_cotangent, products, scenario,
    scenarios,
};
use crate::worker::EncodedTensor;

#[test]
#[allow(clippy::print_stdout)]
fn extent_oracles_reject_sign_class_shape_and_dtype_faults() {
    let rows = scenarios();
    let mut counts = [0usize; 4];
    for row in rows.iter().filter(|row| row.name.contains("_extent_")) {
        assert!(matches(&row.expected, row.half, row.half, &row.expected));
        for (index, value) in half_values(row.half, &row.expected).iter().enumerate() {
            let mut bytes = row.expected.bytes().to_vec();
            if value.is_nan() {
                bytes[index * 2..index * 2 + 2].fill(0);
                counts[1] += 1;
            } else {
                bytes[index * 2 + 1] ^= 0x80;
                counts[0] += 1;
            }
            let faulty = EncodedTensor::new(row.expected.shape().to_vec(), bytes);
            assert!(
                !matches(&row.expected, row.half, row.half, &faulty),
                "{}",
                row.name
            );
        }
        for vjp in &row.vjps {
            for cotangent in [&vjp.dividend, &vjp.divisor].into_iter().flatten() {
                let expected = &cotangent.expected;
                assert!(matches_cotangent(cotangent, cotangent.dtype, expected));
                let wrong_shape = EncodedTensor::new(vec![999], expected.bytes().to_vec());
                assert!(!matches_cotangent(cotangent, cotangent.dtype, &wrong_shape));
                assert!(!matches_cotangent(cotangent, "f64", expected));
                counts[2] += 2;
                for (index, value) in half_values(row.half, expected).iter().enumerate() {
                    let mut bytes = expected.bytes().to_vec();
                    if value.is_nan() {
                        bytes[index * 2..index * 2 + 2].fill(0);
                    } else {
                        bytes[index * 2 + 1] ^= 0x80;
                    }
                    let faulty = EncodedTensor::new(expected.shape().to_vec(), bytes);
                    assert!(!matches_cotangent(cotangent, cotangent.dtype, &faulty));
                    counts[3] += 1;
                }
            }
        }
    }
    assert_eq!(
        rows.iter()
            .filter(|row| row.name.contains("_extent_"))
            .count(),
        32
    );
    assert_eq!(counts, [260, 174, 256, 876]);
    println!(
        "half fmod extent checker faults: forward sign/class, gradient structure/value={counts:?}"
    );
}

#[test]
fn original_wide_scalar_divisor_controls_reject_premature_narrowing() {
    let rows = scenarios();
    for half in ["f16", "bf16"] {
        for dtype in ["f32", "f64"] {
            let name = format!("half_fmod_{half}_scalar_divisor_{dtype}");
            let existing = rows.iter().find(|row| row.name == name).unwrap();
            assert_eq!(existing.rounding, Rounding::SingleElement);
            // These exact half dividends put the original and narrowed divisors on opposite
            // sides of a truncation boundary, before the final quotient is rounded to half.
            let dividend = match (half, dtype) {
                ("f16", "f32") => 102.375,
                ("bf16", "f32") => 1.0,
                ("f16", "f64") => 7.0,
                ("bf16", "f64") => 89.5,
                _ => unreachable!(),
            };
            let row = scenario(&Spec::of(
                format!("half_quotient_{half}_original_boundary_{dtype}"),
                Operand::new(half, &[1], &[dividend]),
                Operand {
                    dtype,
                    shape: Vec::new(),
                    bytes: existing.fixture.bases()[1].bytes().to_vec(),
                },
            ));
            let dividends = EncodedTensor::new(Vec::new(), row.fixture.bases()[0].bytes().to_vec());
            let values = half_values(half, &dividends);
            let raw = row.fixture.bases()[1].bytes();
            let divisor = if dtype == "f32" {
                f32::from_le_bytes(raw.try_into().unwrap())
            } else {
                f64::from_le_bytes(raw.try_into().unwrap()) as f32
            };
            let narrow = super::super::decode(
                super::super::encode(f64::from(divisor), half == "bf16"),
                half == "bf16",
            ) as f32;
            assert_ne!(divisor, narrow);
            let quotient = EncodedTensor::new(
                row.expected.shape().to_vec(),
                values
                    .iter()
                    .flat_map(|&value| {
                        super::super::encode(
                            f64::from((value as f32 / narrow).trunc()),
                            half == "bf16",
                        )
                        .to_le_bytes()
                    })
                    .collect(),
            );
            let seed = &row.vjps[0];
            let wrong = products(half, &half_values(half, &seed.seed), &quotient);
            let expected = seed.divisor.as_ref().unwrap();
            let operand = super::super::Operand {
                dtype,
                shape: Vec::new(),
                bytes: raw.to_vec(),
            };
            let shapes = [row.fixture.tensors()[0].shape().to_vec(), Vec::new()];
            let faulty = super::super::reduced(half, &operand, 1, (&shapes, &wrong));
            let gate = Cotangent {
                dtype,
                expected: expected.expected.clone(),
                native: None,
            };
            assert!(
                !matches_cotangent(&gate, dtype, &faulty),
                "{name}: narrowing must change the gradient"
            );
        }
    }
}
