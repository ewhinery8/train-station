use super::*;

#[test]
fn promoted_binary_cells_cover_edges_paths_and_reference_refusals() {
    for family in ["atan2_int", "logaddexp_int"] {
        assert_eq!(
            super::super::contract_of(family)
                .unwrap()
                .derivative_order_value(),
            0
        );
        assert_eq!(
            crate::correctness::value_policy(family),
            crate::correctness::value_policy(base(family).unwrap())
        );

        let rows = super::super::scenarios(family);
        for dtype in DTYPES {
            let cells: Vec<_> = rows.iter().filter(|row| row.dtype == dtype).collect();

            for suffix in [
                "boundary",
                "empty",
                "scalar",
                "offset",
                "transposed",
                "broadcast",
                "large",
            ] {
                assert!(
                    cells
                        .iter()
                        .any(|row| row.name == format!("{dtype}_{suffix}")),
                    "{family}/{dtype}/{suffix}"
                );
            }

            for row in cells {
                let reference = family == "atan2_int" && !matches!(dtype, "i128" | "u128");
                assert_eq!(row.reference, reference, "{family}/{dtype}");
                assert_eq!(row.kind == ObligationKind::ReferenceGap, !reference);

                if dtype == "bool" {
                    assert!(
                        row.operands
                            .iter()
                            .flat_map(Operand::logical)
                            .all(|element| matches!(element.as_slice(), [0] | [1]))
                    );
                }

                let case = super::super::seed_case(family, row).unwrap();
                assert_eq!(super::super::result_dtype(&case), Some("f32"));
                let paths = super::super::paths_for_case(&case).unwrap();
                assert_eq!(paths.len(), 1, "{family}/{dtype}");
                assert_eq!(
                    paths[0].name,
                    format!("{}_int_cpu_portable", base(family).unwrap())
                );
                assert!(
                    super::super::force_configs(&case)
                        .iter()
                        .any(|config| config.available)
                );
            }
        }
    }
}

#[test]
fn promoted_binary_values_meet_independent_accuracy_for_every_cell() {
    for family in ["atan2_int", "logaddexp_int"] {
        for (case, row) in super::super::family_cases(family)
            .unwrap()
            .into_iter()
            .zip(super::super::scenarios(family))
        {
            let bytes = super::super::tests::run(&case).unwrap();
            let Expect::Value { shape, .. } = row.expect else {
                panic!("value fixture")
            };

            let output = EncodedTensor::new(
                shape.into_iter().map(|extent| extent as u64).collect(),
                bytes,
            );
            let (status, reason) = accuracy(&case, &output);

            assert_eq!(status, CheckStatus::Pass, "{}: {reason:?}", case.case_id);
        }
    }
}

#[test]
fn promoted_binary_checker_rejects_planted_faults_for_every_dtype() {
    for family in ["atan2_int", "logaddexp_int"] {
        for row in super::super::scenarios(family)
            .into_iter()
            .filter(|row| row.name.ends_with("boundary"))
        {
            let case = super::super::seed_case(family, &row).unwrap();
            let Expect::Value { shape, mut bytes } = row.expect else {
                panic!("value fixture")
            };
            let shape: Vec<_> = shape.into_iter().map(|extent| extent as u64).collect();

            assert_eq!(
                accuracy(&case, &EncodedTensor::new(shape.clone(), bytes.clone())).0,
                CheckStatus::Pass
            );

            bytes[..4].copy_from_slice(&f32::NAN.to_le_bytes());
            assert_eq!(
                accuracy(&case, &EncodedTensor::new(shape, bytes)).0,
                CheckStatus::Fail,
                "{family}/{}",
                row.dtype
            );
        }
    }
}
