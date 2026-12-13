use super::{compare, compare_gradients, encode_values, expected, value, width};
use crate::correctness::dtype_half::scan;
use crate::correctness::{CheckStatus, SeedCase};
use crate::worker::{EncodedTensor, GradSlot};

fn case(base: &str, dtype: &str, scenario: &str, order: u32) -> SeedCase {
    scan::cases(base)
        .into_iter()
        .find(|case| {
            case.family == format!("{base}_{dtype}")
                && case.scenario == scenario
                && case.derivative_order == order
        })
        .expect("declared scan case")
}

#[test]
fn typed_scan_oracle_rejects_value_and_seeded_gradient_faults_for_all_six_cells() {
    for base in ["cumsum", "cumprod"] {
        for dtype in ["f64", "f16", "bf16"] {
            let (truth, _) = expected(&case(base, dtype, "precision", 0)).unwrap();
            let mut bytes = truth.bytes().to_vec();
            bytes[..width(dtype)].copy_from_slice(&encode_values(&[42.0], dtype));
            let faulty = EncodedTensor::new(truth.shape().to_vec(), bytes);
            assert_eq!(
                compare(&[faulty], &[truth], dtype).status(),
                CheckStatus::Fail
            );

            let (_, gradients) = expected(&case(base, dtype, "seeded_zero_rows", 1)).unwrap();
            let GradSlot::Defined(truth) = &gradients[0] else {
                panic!("requested gradient");
            };
            let mut bytes = truth.bytes().to_vec();
            bytes[..width(dtype)].copy_from_slice(&encode_values(&[42.0], dtype));
            let faulty = GradSlot::Defined(EncodedTensor::new(truth.shape().to_vec(), bytes));
            assert_eq!(
                compare_gradients(&[faulty], &gradients, dtype).status(),
                CheckStatus::Fail
            );
        }
    }
}

#[test]
fn typed_scan_prefixes_and_jacobians_are_exact_on_finite_seeded_sources() {
    assert_eq!(
        super::prefix("cumprod", &[1.0, -2.0, 0.5, -1.0], "f64"),
        1.0
    );
    assert_eq!(
        super::jacobian("cumprod", &[2.0, 0.0, 3.0], &[-0.25, 0.5, 1.0], 1).unwrap(),
        7.0
    );
    assert_eq!(
        super::jacobian("cumprod", &[2.0, 0.0, 3.0], &[-0.25, 0.5, 1.0], 2).unwrap(),
        0.0
    );
    assert_eq!(
        super::jacobian("cumsum", &[2.0, 0.0, 3.0], &[-0.25, 0.5, 1.0], 0).unwrap(),
        1.25
    );

    for base in ["cumsum", "cumprod"] {
        for case in scan::cases(base)
            .into_iter()
            .filter(|case| case.derivative_order == 1)
        {
            let (truth, gradients) = expected(&case).unwrap();
            let dtype = super::family(&case.family).unwrap().1;
            assert_eq!(
                compare(
                    std::slice::from_ref(&truth),
                    std::slice::from_ref(&truth),
                    dtype
                )
                .status(),
                CheckStatus::Pass
            );
            assert_eq!(
                compare_gradients(&gradients, &gradients, dtype).status(),
                CheckStatus::Pass
            );
        }
    }
}

#[test]
fn typed_scan_half_publication_keeps_live_carry_and_scalar_zero_sign() {
    for dtype in ["f16", "bf16"] {
        let (sum, _) = expected(&case("cumsum", dtype, "carry_recovery", 0)).unwrap();
        let values: Vec<_> = sum
            .bytes()
            .chunks_exact(width(dtype))
            .map(|bytes| value(bytes, dtype))
            .collect();
        assert_eq!(values[1], values[0]);
        assert_eq!(values[2], 1.0);
        assert_eq!(values[3], 2.0);

        let (product, _) = expected(&case("cumprod", dtype, "underflow", 0)).unwrap();
        let values: Vec<_> = product
            .bytes()
            .chunks_exact(width(dtype))
            .map(|bytes| value(bytes, dtype))
            .collect();
        assert_eq!(values[1], 0.0);
        assert!(values[2] > 0.0);
    }

    for dtype in ["f64", "f16", "bf16"] {
        let (scalar, gradient) = expected(&case("cumprod", dtype, "scalar", 1)).unwrap();
        assert!(value(scalar.bytes(), dtype).is_sign_negative());
        let GradSlot::Defined(gradient) = &gradient[0] else {
            panic!("scalar seed identity");
        };
        assert_eq!(value(gradient.bytes(), dtype), -0.375);
    }
}

#[test]
fn typed_scan_views_keep_leaf_gradient_shapes_and_empty_seeds() {
    for base in ["cumsum", "cumprod"] {
        for dtype in ["f64", "f16", "bf16"] {
            for (name, shape) in [("transposed", vec![17, 19]), ("offset", vec![17, 21])] {
                let (_, gradients) = expected(&case(base, dtype, name, 1)).unwrap();
                let GradSlot::Defined(gradient) = &gradients[0] else {
                    panic!("view gradient");
                };
                assert_eq!(gradient.shape(), shape);
            }

            let empty = case(base, dtype, "rows_1_extent_0", 1);
            assert_eq!(empty.seed_wide, Some(vec![]));
            let (output, _) = expected(&empty).unwrap();
            assert!(output.bytes().is_empty());
        }
    }
}

#[test]
fn typed_scan_catalog_sources_have_a_bijection_with_the_ledger() {
    let rows = scan::ledger_rows();
    let cases: Vec<_> = ["cumsum", "cumprod"]
        .into_iter()
        .flat_map(scan::cases)
        .collect();
    let obligations: std::collections::BTreeSet<_> = rows.iter().map(|row| row.id()).collect();
    let identifiers: std::collections::BTreeSet<_> =
        cases.iter().map(|case| &case.case_id).collect();
    assert_eq!(rows.len(), obligations.len());
    assert_eq!(cases.len(), identifiers.len());
    assert_eq!(cases.len(), rows.len());

    for case in &cases {
        assert_eq!(case.obligation_ids.len(), 1);
        assert!(obligations.contains(case.obligation_ids[0].as_str()));
        assert_eq!(case.attributes.len(), 8);
        let reference = format!("torch.{}@2.14.0", super::family(&case.family).unwrap().0);
        assert_eq!(case.contract.reference_recipe(), Some(reference.as_str()));
    }
}

#[test]
fn typed_scan_team_fixtures_advertise_dtype_correct_concrete_schedules() {
    for base in ["cumsum", "cumprod"] {
        for case in scan::cases(base).into_iter().filter(|case| {
            matches!(case.scenario.as_str(), "team_rows" | "team_columns")
                && case.derivative_order == 0
        }) {
            let dtype = super::family(&case.family).unwrap().1;
            let prefix = if dtype == "f64" {
                format!("{base}_f64_cpu_")
            } else {
                format!("{base}_cpu_")
            };

            let configs = crate::correctness::oracle::enumerate_force_configs_with(
                &case.family,
                4,
                &case.fixture,
                &case.attributes,
            )
            .expect("typed scan schedules");

            assert!(configs.iter().any(|config| config.available));

            for path in configs
                .iter()
                .filter(|config| config.available && config.configuration.is_none())
            {
                assert!(path.name.starts_with(&prefix), "{}: {path:?}", case.family);

                let concrete: Vec<_> = configs
                    .iter()
                    .filter(|config| {
                        config.available
                            && config.name == path.name
                            && config.configuration.as_deref().is_some_and(|name| {
                                name != "opaque-serial" && !name.contains("narrower-vector")
                            })
                    })
                    .collect();

                assert!(!concrete.is_empty(), "{}: {configs:?}", path.name);
                assert!(concrete.iter().any(|config| config.workers == Some(1)));
                #[cfg(feature = "parallel")]
                for workers in [2, 4] {
                    assert!(
                        concrete
                            .iter()
                            .any(|config| config.workers == Some(workers)),
                        "{}/{} omitted team{workers}: {configs:?}",
                        case.family,
                        case.scenario
                    );
                }
            }
        }
    }
}
