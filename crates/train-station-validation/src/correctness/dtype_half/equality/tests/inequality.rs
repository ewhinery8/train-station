//! The `ne` fixtures are the exact logical inverse of the `eq` fixtures, production accepts every
//! one (F32-promoted calls equal the incumbent) and the checker rejects plants.

#![allow(clippy::print_stdout)]

use train_station::{Bool, Tensor};

use super::super::{Comparison, matches, scenarios, scenarios_for};
use crate::worker::EncodedTensor;
use crate::worker::process::encode_tensor_bytes;

fn inverse(bytes: &[u8]) -> Vec<u8> {
    bytes.iter().map(|byte| byte ^ 1).collect()
}

fn inverted(eq: &Option<EncodedTensor>, ne: &Option<EncodedTensor>) -> bool {
    match (eq, ne) {
        (Some(eq), Some(ne)) => eq.shape() == ne.shape() && inverse(eq.bytes()) == ne.bytes(),
        (None, None) => true,
        _ => false,
    }
}

#[test]
fn half_inequality_fixtures_are_the_exact_inverse_of_equality() {
    let (eq_rows, ne_rows) = (scenarios(), scenarios_for(Comparison::Ne));
    assert_eq!(eq_rows.len(), 280);
    assert_eq!(ne_rows.len(), 280);

    let mut names = std::collections::HashSet::new();
    for (eq, ne) in eq_rows.iter().zip(&ne_rows) {
        assert_eq!(eq.comparison, Comparison::Eq);
        assert_eq!(ne.comparison, Comparison::Ne);
        assert_eq!(
            eq.name.strip_prefix("half_equality_"),
            ne.name.strip_prefix("half_ne_"),
            "{}",
            ne.name
        );
        assert!(names.insert(ne.name.clone()), "{} repeats", ne.name);
        assert_eq!(eq.common, ne.common, "{}", ne.name);
        assert_eq!(
            eq.fixture.encode().unwrap(),
            ne.fixture.encode().unwrap(),
            "{} operands",
            ne.name
        );
        assert!(
            inverted(
                &Some(eq.mathematical.clone()),
                &Some(ne.mathematical.clone())
            ),
            "{} mathematical",
            ne.name
        );
        assert!(inverted(&eq.native, &ne.native), "{} native", ne.name);
        assert!(
            inverted(&eq.incumbent, &ne.incumbent),
            "{} incumbent",
            ne.name
        );
    }

    println!(
        "half_inequality inverse of equality: fixtures={}",
        ne_rows.len()
    );
}

#[test]
fn half_inequality_ieee_rounding_and_empty_expectations_are_independent() {
    let rows = scenarios_for(Comparison::Ne);
    for (half, threshold) in [("f16", 2048.0), ("bf16", 256.0)] {
        let find = |name: String| rows.iter().find(|row| row.name == name).unwrap();
        // The integer one above the half's contiguous range rounds onto the threshold natively
        // and stays distinct in the F32-promoted incumbent.
        let row = find(format!("half_ne_i32_{half}_zfalse_zfalse_reversefalse"));
        assert_eq!(row.native.as_ref().unwrap().bytes(), [0, 0, 1]);
        assert_eq!(row.incumbent.as_ref().unwrap().bytes(), [1, 0, 1]);
        assert!(threshold > 0.0);
        let row = find(format!("half_ne_{half}_broadcast_[0, 3]"));
        assert_eq!(row.mathematical.shape(), [0, 3]);
        assert!(row.mathematical.bytes().is_empty());
        // NaN differs from everything including itself; infinities and signed zeros are equal.
        let row = find(format!("half_ne_{half}_ieee_tail7"));
        assert_eq!(row.mathematical.bytes(), [1, 0, 0, 0, 0, 0, 0]);
    }
}

#[test]
fn half_inequality_wide_integer_midpoints_distinguish_native_rounding() {
    for row in scenarios_for(Comparison::Ne)
        .into_iter()
        .filter(|row| row.name.ends_with("exact_integer_midpoint"))
    {
        if row.name.contains("bf16") {
            assert_eq!(row.mathematical.bytes(), [1, 1, 0], "{}", row.name);
            if let Some(native) = &row.native {
                assert_eq!(native.bytes(), [1, 1, 1], "{}", row.name);
            }
        } else {
            assert_eq!(row.mathematical.bytes(), [0, 0, 0], "{}", row.name);
            if let Some(native) = &row.native {
                assert_eq!(native.bytes(), row.mathematical.bytes(), "{}", row.name);
            }
        }
    }
}

/// Production accepts every fixture: an F32-promoted call equals the incumbent and a common-half
/// call equals the independent single-round mathematical result.
#[test]
fn half_inequality_incumbent_matrix_and_faults() {
    let (mut accepted, mut common_half, mut faults) = (0, 0, 0);
    for row in scenarios_for(Comparison::Ne) {
        let inputs = row.fixture.import().unwrap();
        let before: Vec<_> = inputs
            .iter()
            .map(|input| encode_tensor_bytes(input).unwrap())
            .collect();

        let result = inputs[0]
            .ne(&inputs[1])
            .unwrap_or_else(|error| panic!("{}: {error}", row.name));
        let actual = EncodedTensor::new(
            result.shape().iter().map(|&dim| dim as u64).collect(),
            encode_tensor_bytes(&result).unwrap(),
        );

        assert!(
            matches(row.accepted(), result.dtype().name(), &actual),
            "{}",
            row.name
        );
        assert!(result.retain_grad().is_err(), "{} detached", row.name);

        accepted += 1;
        common_half += usize::from(row.incumbent.is_none());

        for (input, bytes) in inputs.iter().zip(before) {
            assert_eq!(
                encode_tensor_bytes(input).unwrap(),
                bytes,
                "{} input changed",
                row.name
            );
        }

        let independent = &row.mathematical;
        assert!(matches(independent, "bool", independent));
        assert!(!matches(independent, "u8", independent));
        let mut shape = independent.shape().to_vec();
        shape.push(1);
        assert!(!matches(
            independent,
            "bool",
            &EncodedTensor::new(shape, independent.bytes().to_vec())
        ));
        faults += 2;

        if !independent.bytes().is_empty() {
            let mut bytes = independent.bytes().to_vec();
            bytes[0] ^= 1;
            assert!(!matches(
                independent,
                "bool",
                &EncodedTensor::new(independent.shape().to_vec(), bytes)
            ));
            faults += 1;
        }
    }

    assert_eq!((accepted, common_half), (280, 108));

    println!(
        "half_inequality accepted: accepted={accepted} common_half={common_half} rejected_faults={faults}"
    );
}

#[test]
fn half_inequality_unchanged_controls_and_tracked_state() {
    let controls = [
        (
            Tensor::from_slice(&[0.0f32, -0.0, f32::NAN, 0.1]).unwrap(),
            Tensor::from_slice(&[-0.0f32, 0.0, f32::NAN, 0.1]).unwrap(),
        ),
        (
            Tensor::from_slice(&[0.0f64, -0.0, f64::NAN, 0.1]).unwrap(),
            Tensor::from_slice(&[-0.0f64, 0.0, f64::NAN, 0.1]).unwrap(),
        ),
        (
            Tensor::from_slice(&[1i64, 2, i64::MAX, i64::MIN]).unwrap(),
            Tensor::from_slice(&[1i64, 2, 0, 0]).unwrap(),
        ),
    ];

    for (left, right) in controls {
        assert_eq!(
            left.ne(&right).unwrap().to_vec::<Bool>().unwrap(),
            [
                Bool(0),
                Bool(0),
                Bool(1),
                Bool(u8::from(left.dtype().name() == "i64"))
            ]
        );
    }

    for row in scenarios_for(Comparison::Ne) {
        let mut inputs = row.fixture.import().unwrap();
        for input in &mut inputs {
            if matches!(input.dtype().name(), "f16" | "bf16" | "f32" | "f64") {
                *input = input.clone().requires_grad(true).unwrap();
            }
        }

        let aliases = inputs.clone();
        let before: Vec<_> = inputs
            .iter()
            .map(|input| encode_tensor_bytes(input).unwrap())
            .collect();

        let output = inputs[0].ne(&inputs[1]).unwrap();
        assert_eq!(
            encode_tensor_bytes(&output).unwrap(),
            row.accepted().bytes(),
            "{}",
            row.name
        );
        assert!(output.retain_grad().is_err());

        for (alias, bytes) in aliases.iter().zip(before) {
            assert_eq!(encode_tensor_bytes(alias).unwrap(), bytes, "{}", row.name);
            assert!(alias.grad().is_none());
        }
    }
}
