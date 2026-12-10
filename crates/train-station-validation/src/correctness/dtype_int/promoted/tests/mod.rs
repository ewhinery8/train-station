use super::*;

const FAMILIES: [&str; 24] = [
    "sqrt_int",
    "rsqrt_int",
    "exp_int",
    "exp2_int",
    "expm1_int",
    "log_int",
    "log2_int",
    "log10_int",
    "log1p_int",
    "sin_int",
    "cos_int",
    "tan_int",
    "asin_int",
    "acos_int",
    "atan_int",
    "sinh_int",
    "cosh_int",
    "tanh_int",
    "asinh_int",
    "acosh_int",
    "atanh_int",
    "erf_int",
    "erfc_int",
    "sigmoid_int",
];

#[test]
fn int_promote_math_cells_have_edges_layouts_reference_gaps_and_no_derivatives() {
    for family in FAMILIES {
        let rows = super::super::scenarios(family);
        assert_eq!(
            super::super::contract_of(family)
                .unwrap()
                .derivative_order_value(),
            0
        );

        for dtype in DTYPES {
            let for_dtype: Vec<_> = rows.iter().filter(|row| row.dtype == dtype).collect();
            assert!(for_dtype.len() >= 3, "{family}/{dtype}");

            let boundary = for_dtype
                .iter()
                .find(|row| row.name.ends_with("boundary"))
                .unwrap();
            let case = super::super::seed_case(family, boundary).unwrap();
            let paths = super::super::paths_for_case(&case).unwrap();
            let operation = base(family).unwrap();
            assert_eq!(paths.len(), 2, "{family}/{dtype}");

            for lane in ["portable", "avx2"] {
                assert!(
                    paths
                        .iter()
                        .any(|path| path.name == format!("{operation}_int_cpu_{lane}")),
                    "{family}/{dtype}/{lane}"
                );
            }

            let configs = super::super::force_configs(&case);
            assert!(
                configs.iter().any(|config| config.available
                    && config.name == format!("{operation}_int_cpu_portable")),
                "{family}/{dtype} needs an executable forced configuration"
            );
            assert!(
                configs
                    .iter()
                    .all(|config| config.name.contains("_int_cpu_"))
            );

            for path in &paths {
                if super::super::serves(&case, path)
                    && crate::correctness::cases_catalog::host_has_feature(path.feature.as_deref())
                {
                    assert!(
                        configs
                            .iter()
                            .any(|config| config.available && config.name == path.name),
                        "{family}/{dtype}/{}",
                        path.name
                    );
                }
            }

            for suffix in [
                "boundary",
                "empty",
                "scalar",
                "offset",
                "transposed",
                "large",
            ] {
                assert!(
                    for_dtype
                        .iter()
                        .any(|row| row.name == format!("{dtype}_{suffix}")),
                    "{family}/{dtype}/{suffix}"
                );
            }

            for row in for_dtype {
                let wide = matches!(dtype, "i128" | "u128");
                assert_eq!(row.reference, !wide);
                assert_eq!(row.kind == ObligationKind::ReferenceGap, wide);

                if dtype == "bool" {
                    assert!(
                        row.operands[0]
                            .logical()
                            .iter()
                            .all(|element| matches!(element.as_slice(), [0] | [1]))
                    );
                }

                if row.name.ends_with("boundary")
                    || row.name.ends_with("offset")
                    || row.name.ends_with("large")
                {
                    assert!(row.invariance);
                }
            }
        }
    }
}

#[test]
fn int_promote_math_values_satisfy_the_independent_oracle_for_every_cell() {
    for family in FAMILIES {
        let cases = super::super::family_cases(family).unwrap();
        let rows = super::super::scenarios(family);
        assert_eq!(cases.len(), rows.len(), "{family}");

        for (case, row) in cases.into_iter().zip(rows) {
            assert_eq!(case.scenario, row.name, "{family}");

            let bytes = super::super::tests::run(&case).unwrap();
            let Expect::Value { shape, .. } = row.expect else {
                panic!("value fixture")
            };

            let output =
                EncodedTensor::new(shape.iter().map(|&extent| extent as u64).collect(), bytes);
            let (status, reason) = accuracy(&case, &output);

            assert_eq!(status, CheckStatus::Pass, "{}: {reason:?}", case.case_id);
        }
    }
}

#[test]
fn int_promote_math_checker_rejects_a_planted_fault_for_every_cell() {
    for family in FAMILIES {
        for dtype in DTYPES {
            let row = super::super::scenarios(family)
                .into_iter()
                .find(|row| row.dtype == dtype && row.name.ends_with("boundary"))
                .unwrap();
            let case = super::super::seed_case(family, &row).unwrap();

            let Expect::Value { shape, bytes } = row.expect else {
                panic!("value fixture")
            };

            let output_shape = shape
                .iter()
                .map(|&extent| extent as u64)
                .collect::<Vec<_>>();

            assert_eq!(
                accuracy(
                    &case,
                    &EncodedTensor::new(output_shape.clone(), bytes.clone())
                )
                .0,
                CheckStatus::Pass,
                "{family}/{dtype}"
            );

            let finite_at = bytes
                .as_chunks::<4>()
                .0
                .iter()
                .position(|element| {
                    let value = f32::from_le_bytes(*element);
                    value.is_finite() && value != 0.0
                })
                .or_else(|| {
                    bytes
                        .as_chunks::<4>()
                        .0
                        .iter()
                        .position(|element| f32::from_le_bytes(*element).is_finite())
                })
                .expect("every dtype has a finite result");
            let finite =
                f32::from_le_bytes(bytes[finite_at * 4..finite_at * 4 + 4].try_into().unwrap());
            let wrong = if finite == 0.0 {
                1.0
            } else {
                f32::from_bits(finite.to_bits() + 4)
            };

            let mut ulp_fault = bytes.clone();
            ulp_fault[finite_at * 4..finite_at * 4 + 4].copy_from_slice(&wrong.to_le_bytes());

            assert_eq!(
                accuracy(&case, &EncodedTensor::new(output_shape.clone(), ulp_fault)).0,
                CheckStatus::Fail,
                "ULP fault {family}/{dtype}"
            );

            let mut fault = bytes;
            // Replacing the first IEEE result with an incompatible class defeats any finite tolerance.
            let first = f32::from_le_bytes(fault[..4].try_into().unwrap());
            let wrong = if first.is_nan() { 1.0f32 } else { f32::NAN };
            fault[..4].copy_from_slice(&wrong.to_le_bytes());

            assert_eq!(
                accuracy(&case, &EncodedTensor::new(output_shape, fault)).0,
                CheckStatus::Fail,
                "{family}/{dtype}"
            );
        }
    }
}

#[test]
fn int_promote_math_oracle_rounds_wide_inputs_before_the_operation() {
    let integer = u128::MAX.to_le_bytes();
    assert!(convert(numeric("u128"), &integer).is_infinite());

    let input = convert(numeric("i32"), &16_777_217i32.to_le_bytes());
    assert_eq!(input, 16_777_216.0);
    assert_eq!(score("sqrt", &[input], &[4096.0]).0, CheckStatus::Pass);
    assert_eq!(
        score("sqrt", &[input], &[f32::from_bits(4096.0f32.to_bits() + 1)]).0,
        CheckStatus::Fail
    );
}
