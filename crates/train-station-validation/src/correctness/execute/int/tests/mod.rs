use super::{CheckStatus, EncodedTensor, Expect, Floats, first_disagreement, judge};

#[test]
fn clamp_checker_rejects_value_shape_and_width_faults_for_every_integer_cell() {
    let mut cells = std::collections::HashSet::new();
    for scenario in crate::correctness::dtype_int::scenarios("clamp_int")
        .into_iter()
        .filter(|scenario| scenario.name.ends_with("_boundary_0"))
    {
        let Expect::Value { shape, bytes } = &scenario.expect else {
            panic!("a clamp boundary expects a value");
        };

        let shape: Vec<u64> = shape.iter().map(|&extent| extent as u64).collect();
        let output = |bytes| EncodedTensor::new(shape.clone(), bytes);
        assert_eq!(
            judge(&scenario.expect, None, &output(bytes.clone())).0,
            CheckStatus::Pass
        );

        let mut wrong = bytes.clone();
        wrong[0] ^= 1;
        for fault in [wrong, bytes[..bytes.len() - 1].to_vec()] {
            assert_eq!(
                judge(&scenario.expect, None, &output(fault)).0,
                CheckStatus::Fail
            );
        }

        let mut wrong_shape = shape.clone();
        wrong_shape.push(1);
        assert_eq!(
            judge(
                &scenario.expect,
                None,
                &EncodedTensor::new(wrong_shape, bytes.clone())
            )
            .0,
            CheckStatus::Fail
        );

        if scenario.dtype == "bool" {
            assert_eq!(bytes.len(), 16);
            assert_eq!(
                judge(&scenario.expect, None, &output(vec![0, 1])).0,
                CheckStatus::Fail
            );
        }

        cells.insert(scenario.dtype);
    }
    assert_eq!(cells.len(), 11);
}

#[test]
fn integer_unary_checker_rejects_wrong_values_shapes_and_widths() {
    let mut cells = 0;
    for family in ["abs_int", "neg_int", "sign_int", "square_int", "relu_int"] {
        for scenario in crate::correctness::dtype_int::scenarios(family)
            .into_iter()
            .filter(|scenario| scenario.name.ends_with("_boundary"))
        {
            let Expect::Value { shape, bytes } = &scenario.expect else {
                panic!("a unary boundary expects a value");
            };

            let shape: Vec<u64> = shape.iter().map(|&extent| extent as u64).collect();
            let output = |bytes| EncodedTensor::new(shape.clone(), bytes);
            assert_eq!(
                judge(&scenario.expect, None, &output(bytes.clone())).0,
                CheckStatus::Pass
            );

            let mut wrong = bytes.clone();
            wrong[0] ^= 1;
            for fault in [wrong, bytes[..bytes.len() - 1].to_vec()] {
                assert_eq!(
                    judge(&scenario.expect, None, &output(fault)).0,
                    CheckStatus::Fail,
                    "{family}/{}",
                    scenario.name
                );
            }

            let mut wrong_shape = shape.clone();
            wrong_shape.push(1);
            assert_eq!(
                judge(
                    &scenario.expect,
                    None,
                    &EncodedTensor::new(wrong_shape, bytes.clone())
                )
                .0,
                CheckStatus::Fail
            );

            if family == "abs_int" && scenario.dtype == "i8" {
                let mut saturated = bytes.clone();
                let minimum = saturated.iter().position(|&byte| byte == 0x80).unwrap();
                saturated[minimum] = 0x7f;
                assert_eq!(
                    judge(&scenario.expect, None, &output(saturated)).0,
                    CheckStatus::Fail
                );
            }

            if family == "square_int" && scenario.dtype == "bool" {
                assert_eq!(bytes.len(), 16);
                assert_eq!(
                    judge(&scenario.expect, None, &output(vec![0, 1])).0,
                    CheckStatus::Fail
                );
            }

            cells += 1;
        }
    }
    assert_eq!(cells, 27);
}

#[test]
fn a_nan_agrees_with_any_nan_and_nothing_else_is_relaxed() {
    let bytes = |values: &[f32]| -> Vec<u8> {
        values
            .iter()
            .flat_map(|value| value.to_le_bytes())
            .collect()
    };

    let negative_nan = f32::from_bits(0xffc0_0000);
    let positive_nan = f32::from_bits(0x7fc0_1234);
    let ours = bytes(&[1.0, negative_nan, 0.0, 3.0]);
    let theirs = bytes(&[1.0, positive_nan, 0.0, 3.0]);
    assert_eq!(
        first_disagreement(Floats::real_of_width(4), &ours, &theirs),
        None
    );

    // The same bytes are different as plain bytes (integers).
    assert_eq!(first_disagreement(None, &ours, &theirs), Some(4));

    // A NaN against a number, a signed zero and a one-ulp difference all disagree.
    assert_eq!(
        first_disagreement(
            Floats::real_of_width(4),
            &ours,
            &bytes(&[1.0, 2.0, 0.0, 3.0])
        ),
        Some(4)
    );
    assert_eq!(
        first_disagreement(
            Floats::real_of_width(4),
            &ours,
            &bytes(&[1.0, positive_nan, -0.0, 3.0])
        ),
        Some(8)
    );

    let next = f32::from_bits(3.0f32.to_bits() + 1);
    assert_eq!(
        first_disagreement(
            Floats::real_of_width(4),
            &ours,
            &bytes(&[1.0, positive_nan, 0.0, next])
        ),
        Some(12)
    );

    // F64 elements.
    let wide = |value: f64| value.to_le_bytes().to_vec();
    assert_eq!(
        first_disagreement(Floats::real_of_width(8), &wide(f64::NAN), &wide(-f64::NAN)),
        None
    );
    assert_eq!(
        first_disagreement(
            Floats::real_of_width(8),
            &wide(f64::INFINITY),
            &wide(f64::NAN)
        ),
        Some(0)
    );
}

#[test]
fn floor_division_encoded_checker_keeps_shape_length_zero_and_nonfinite_bits_exact() {
    let expect = Expect::Value {
        shape: vec![1],
        bytes: f32::NAN.to_le_bytes().to_vec(),
    };

    let tensor =
        |shape: Vec<u64>, value: f32| EncodedTensor::new(shape, value.to_le_bytes().to_vec());
    assert_eq!(
        judge(
            &expect,
            Floats::real_of_width(4),
            &tensor(vec![1], -f32::NAN)
        )
        .0,
        CheckStatus::Pass
    );

    for malformed in [
        tensor(vec![1], f32::INFINITY),
        tensor(vec![], f32::NAN),
        EncodedTensor::new(vec![1], vec![]),
    ] {
        assert_eq!(
            judge(&expect, Floats::real_of_width(4), &malformed).0,
            CheckStatus::Fail
        );
    }

    let zero = Expect::Value {
        shape: vec![1],
        bytes: 0f64.to_le_bytes().to_vec(),
    };
    assert_eq!(
        judge(
            &zero,
            Floats::real_of_width(8),
            &EncodedTensor::new(vec![1], (-0f64).to_le_bytes().to_vec())
        )
        .0,
        CheckStatus::Fail
    );
}

#[test]
fn fmod_extent_classes_reject_a_flushed_subnormal_wrong_sign_or_nan_class() {
    for width in [4, 8] {
        let tiny = if width == 4 {
            f64::from(f32::from_bits(1))
        } else {
            f64::from_bits(1)
        };
        let values = [1.5, -1.5, 0.0, -0.0, tiny, -tiny, 1.0, -1.0, f64::NAN];

        let bytes: Vec<u8> = values
            .iter()
            .flat_map(|&value| {
                if width == 4 {
                    (value as f32).to_le_bytes().to_vec()
                } else {
                    value.to_le_bytes().to_vec()
                }
            })
            .collect();

        let expected = Expect::Value {
            shape: vec![9],
            bytes: bytes.clone(),
        };
        let rule = Floats::real_of_width(width);
        assert_eq!(
            judge(&expected, rule, &EncodedTensor::new(vec![9], bytes.clone())).0,
            CheckStatus::Pass
        );

        for (index, value) in values.iter().enumerate() {
            let mut fault = bytes.clone();
            if value.is_nan() || matches!(index, 4 | 5) {
                fault[index * width..(index + 1) * width].fill(0);
            } else {
                fault[(index + 1) * width - 1] ^= 0x80;
            }
            assert_eq!(
                judge(&expected, rule, &EncodedTensor::new(vec![9], fault)).0,
                CheckStatus::Fail,
                "width {width}, lane {index}"
            );
        }
    }
}

#[test]
fn integer_fmod_extents_reject_changed_bits_shapes_and_missing_elements() {
    use crate::correctness::dtype_int::scenarios;

    let mut values = 0;
    let mut nonempty = 0;

    for scenario in scenarios("fmod_int") {
        if scenario.float_width != 0 || scenario.floats.is_some() {
            continue;
        }
        if !(scenario.name.contains("rank9") || scenario.name.contains("empty_")) {
            continue;
        }

        let expect = scenario.expect;
        let Expect::Value { shape, bytes } = &expect else {
            continue;
        };
        let shape: Vec<_> = shape.iter().map(|axis| *axis as u64).collect();
        let correct = EncodedTensor::new(shape.clone(), bytes.clone());
        assert_eq!(judge(&expect, None, &correct).0, CheckStatus::Pass);

        let mut wrong_shape = shape.clone();
        wrong_shape.push(1);
        assert_eq!(
            judge(
                &expect,
                None,
                &EncodedTensor::new(wrong_shape, bytes.clone())
            )
            .0,
            CheckStatus::Fail
        );

        let mut wrong_bytes = bytes.clone();
        if let Some(first) = wrong_bytes.first_mut() {
            *first ^= 1;
            nonempty += 1;
            assert_eq!(
                judge(&expect, None, &EncodedTensor::new(shape.clone(), vec![])).0,
                CheckStatus::Fail
            );
        } else {
            wrong_bytes.push(0);
        }

        assert_eq!(
            judge(&expect, None, &EncodedTensor::new(shape, wrong_bytes)).0,
            CheckStatus::Fail
        );
        values += 1;
    }
    assert_eq!((values, nonempty), (55, 15));
}

#[test]
fn reciprocal_integer_checker_rejects_an_unrounded_input_or_ulp_fault() {
    use crate::correctness::dtype_int::scenarios;

    let expectation = scenarios("reciprocal_int")
        .into_iter()
        .find(|scenario| scenario.name == "i32_rounding")
        .expect("rounding fixture")
        .expect;

    let Expect::Value { shape, bytes } = &expectation else {
        panic!("a value fixture");
    };

    let output_shape: Vec<u64> = shape.iter().map(|&size| size as u64).collect();
    let output = |bytes| EncodedTensor::new(output_shape.clone(), bytes);
    assert_eq!(
        judge(&expectation, None, &output(bytes.clone())).0,
        CheckStatus::Pass
    );

    let rounded = f32::from_le_bytes(bytes[..4].try_into().unwrap());
    let unrounded = (1.0f64 / 16_777_217.0) as f32;
    assert_ne!(rounded.to_bits(), unrounded.to_bits());
    for fault in [unrounded, f32::from_bits(rounded.to_bits() + 1)] {
        let mut faulty = bytes.clone();
        faulty[..4].copy_from_slice(&fault.to_le_bytes());
        assert_eq!(
            judge(&expectation, None, &output(faulty)).0,
            CheckStatus::Fail
        );
    }
}

#[test]
fn product_and_mean_integer_checkers_reject_faults_in_every_dtype() {
    for family in ["product_int", "mean_int"] {
        let mut cells = std::collections::HashSet::new();
        for scenario in crate::correctness::dtype_int::scenarios(family)
            .into_iter()
            .filter(|scenario| scenario.name.ends_with("_boundaries"))
        {
            let Expect::Value { shape, bytes } = &scenario.expect else {
                panic!("an integer reduction boundary expects a value");
            };

            let shape: Vec<_> = shape.iter().map(|&extent| extent as u64).collect();
            let rule = (family == "mean_int").then(|| Floats::real_of_width(4).unwrap());

            assert_eq!(
                judge(
                    &scenario.expect,
                    rule,
                    &EncodedTensor::new(shape.clone(), bytes.clone())
                )
                .0,
                CheckStatus::Pass
            );

            let mut corrupt = bytes.clone();
            corrupt[0] ^= 1;
            assert_eq!(
                judge(&scenario.expect, rule, &EncodedTensor::new(shape, corrupt)).0,
                CheckStatus::Fail
            );
            assert_eq!(
                judge(
                    &scenario.expect,
                    rule,
                    &EncodedTensor::new(vec![2], bytes.clone())
                )
                .0,
                CheckStatus::Fail
            );

            cells.insert(scenario.dtype);
        }
        assert_eq!(cells.len(), 11);
    }
}

/// The second output of a paired extremum is judged beside the first, exactly.
#[test]
fn paired_extrema_checker_rejects_index_shape_and_missing_output_faults() {
    for family in ["min_dim_int", "max_dim_int"] {
        for case in crate::correctness::dtype_int::family_cases(family)
            .unwrap()
            .into_iter()
            .filter(|case| case.scenario.ends_with("_ties") && !case.expected_error)
        {
            let expect = crate::correctness::dtype_int::expected(&case).unwrap();
            let indices = crate::correctness::dtype_int::companion(&case).expect("indices");
            let Expect::Value { shape, bytes } = &expect else {
                panic!("a tie row expects a value");
            };
            let shape: Vec<u64> = shape.iter().map(|&extent| extent as u64).collect();
            let values = EncodedTensor::new(shape.clone(), bytes.clone());
            let pair =
                |indices: Vec<u8>| vec![values.clone(), EncodedTensor::new(shape.clone(), indices)];
            let verdict = |outputs: &[EncodedTensor]| {
                super::paired::judge_second_output(
                    judge(&expect, None, &outputs[0]),
                    (&case, &expect),
                    outputs,
                )
                .0
            };

            assert_eq!(verdict(&pair(indices.clone())), CheckStatus::Pass);

            let mut wrong = indices.clone();
            wrong[0] ^= 1;
            assert_eq!(verdict(&pair(wrong)), CheckStatus::Fail, "{}", case.case_id);

            assert_eq!(
                verdict(std::slice::from_ref(&values)),
                CheckStatus::Fail,
                "a missing second output"
            );

            let mut stretched = shape.clone();
            stretched.push(1);
            let reshaped = [values.clone(), EncodedTensor::new(stretched, indices)];
            assert_eq!(verdict(&reshaped), CheckStatus::Fail);
        }
    }
}
