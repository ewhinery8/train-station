//! Production accepts every fixture; the independent expectations check exact Bool results.

#![allow(clippy::print_stdout)]

pub(super) mod greater;
pub(super) mod greater_equal;
pub(super) mod inequality;
pub(super) mod less;
pub(super) mod less_equal;
pub(super) mod support;

use train_station::{Bool, Tensor};

use super::{matches, scenarios};
use crate::worker::EncodedTensor;
use crate::worker::process::encode_tensor_bytes;

#[test]
fn half_equality_incumbent_matrix_and_faults() {
    let mut accepted = 0;
    let mut common_half = 0;
    let mut divergent = 0;
    let mut faults = 0;

    let rows = scenarios();
    assert_eq!(rows.len(), 280);

    for row in rows {
        let inputs = row.fixture.import().unwrap();
        let before: Vec<_> = inputs
            .iter()
            .map(|input| encode_tensor_bytes(input).unwrap())
            .collect();

        let result = inputs[0]
            .eq(&inputs[1])
            .unwrap_or_else(|error| panic!("{}: {error}", row.name));
        let expected = row.accepted();
        let actual = EncodedTensor::new(
            result.shape().iter().map(|&dim| dim as u64).collect(),
            encode_tensor_bytes(&result).unwrap(),
        );

        assert!(
            matches(expected, result.dtype().name(), &actual),
            "{}",
            row.name
        );
        assert!(
            result.retain_grad().is_err(),
            "{} must be detached",
            row.name
        );

        accepted += 1;
        common_half += usize::from(row.incumbent.is_none());
        divergent += usize::from(
            row.native
                .as_ref()
                .is_some_and(|native| expected.bytes() != native.bytes()),
        );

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

    assert_eq!(accepted, 280);
    assert!(common_half > 0 && divergent > 0);

    println!(
        "half_equality accepted: accepted={accepted} common_half={common_half} H11_disagreements={divergent} rejected_faults={faults}"
    );
}

#[test]
fn half_equality_rounding_and_empty_expectations_are_independent() {
    for (half, threshold) in [("f16", 2048.0), ("bf16", 256.0)] {
        assert_eq!(
            super::decode(
                super::encode(threshold + 1.0, half == "bf16"),
                half == "bf16"
            ),
            threshold
        );

        let rows = scenarios();
        let row = rows
            .iter()
            .find(|row| row.name == format!("half_equality_i32_{half}_zfalse_zfalse_reversefalse"))
            .unwrap();
        assert_eq!(row.native.as_ref().unwrap().bytes(), [1, 1, 0]);
        assert_eq!(row.incumbent.as_ref().unwrap().bytes(), [0, 1, 0]);
        let row = rows
            .iter()
            .find(|row| row.name == format!("half_equality_{half}_broadcast_[0, 3]"))
            .unwrap();
        assert_eq!(row.mathematical.shape(), [0, 3]);
        assert!(row.mathematical.bytes().is_empty());
        let row = rows
            .iter()
            .find(|row| row.name == format!("half_equality_{half}_ieee_tail7"))
            .unwrap();
        assert_eq!(row.mathematical.bytes(), [0, 1, 1, 1, 1, 1, 1]);
    }
}

#[test]
fn half_equality_wide_integer_midpoints_distinguish_native_rounding() {
    for row in scenarios()
        .into_iter()
        .filter(|row| row.name.ends_with("exact_integer_midpoint"))
    {
        if row.name.contains("bf16") {
            assert_eq!(row.mathematical.bytes(), [0, 0, 1], "{}", row.name);
            if let Some(native) = &row.native {
                assert_eq!(native.bytes(), [0, 0, 0], "{}", row.name);
            }
        } else {
            assert_eq!(
                row.mathematical.bytes(),
                [1, 1, 1],
                "F16 overflow: {}",
                row.name
            );
            if let Some(native) = &row.native {
                assert_eq!(native.bytes(), row.mathematical.bytes());
            }
        }
    }
}

#[test]
fn half_equality_unchanged_eq_controls_and_tracked_state() {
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
        let result = left.eq(&right).unwrap();
        assert_eq!(
            result.to_vec::<Bool>().unwrap(),
            [
                Bool(1),
                Bool(1),
                Bool(0),
                Bool(u8::from(left.dtype().name() != "i64"))
            ]
        );
    }

    for row in scenarios() {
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

        let output = inputs[0].eq(&inputs[1]).unwrap();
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

#[test]
fn half_equality_preserves_aliases_and_preexisting_saved_generations() {
    for half in ["f16", "bf16"] {
        let row = super::scenario(
            super::Comparison::Eq,
            "half_equality_saved_generation".to_string(),
            super::Operand::new(half, &[2], &[1.0, 2.0]),
            super::Operand::new("i32", &[2], &[1.0, 3.0]),
        );

        let mut inputs = row.fixture.import().unwrap();
        inputs[0] = inputs[0].clone().requires_grad(true).unwrap();
        let alias = inputs[0].clone();
        let loss = inputs[0].square().unwrap().sum().unwrap();
        let output = inputs[0].eq(&inputs[1]).unwrap();

        assert_eq!(output.to_vec::<Bool>().unwrap(), [Bool(1), Bool(0)]);
        assert!(output.retain_grad().is_err());
        assert_eq!(
            inputs[0].eq(&inputs[0]).unwrap().to_vec::<Bool>().unwrap(),
            [Bool(1), Bool(1)],
            "common-half domain accepted"
        );
        assert!(alias.grad().is_none());

        loss.backward().unwrap();
        let expected: Vec<_> = [2.0, 4.0]
            .into_iter()
            .flat_map(|value| super::encode(value, half == "bf16").to_le_bytes())
            .collect();

        assert_eq!(
            encode_tensor_bytes(&alias.grad().unwrap()).unwrap(),
            expected
        );
        assert_eq!(
            encode_tensor_bytes(&inputs[0].grad().unwrap()).unwrap(),
            expected
        );
        assert_eq!(
            encode_tensor_bytes(&alias).unwrap(),
            row.fixture.bases()[0].bytes()
        );
    }
}
