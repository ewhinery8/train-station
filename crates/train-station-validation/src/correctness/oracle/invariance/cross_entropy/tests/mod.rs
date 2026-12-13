//! Forward schedules, existing ledger coverage and independent normalizer faults.

use super::super::enumerate_force_configs_with;
use crate::contract::CrossEntropyWords;
use crate::correctness::oracle::invariance::tests::force_work::{open_worker, run_family_attrs};
use crate::correctness::oracle::{OracleStatus, score_forward};
use crate::correctness::{seed_cases_for, shipping_ledger};
use crate::{Fixture, FixtureTensor, StorageBase, TensorIdentity, TensorLayout, ViewRecipe};

fn packed_rows(rows: usize, classes: usize) -> Fixture {
    let bases = vec![
        StorageBase::new(
            "logits",
            vec![rows, classes],
            (0..rows * classes)
                .flat_map(|index| ((index % 97) as f32 * 0.0625 - 2.0).to_le_bytes())
                .collect(),
        ),
        StorageBase::typed(
            "target",
            "i64",
            (
                vec![rows],
                (0..rows)
                    .flat_map(|index| {
                        if index % 3 == 1 {
                            -100i64
                        } else {
                            (index % classes) as i64
                        }
                        .to_le_bytes()
                    })
                    .collect(),
            ),
        ),
    ];

    let tensors = [
        (
            "logits",
            vec![rows, classes],
            vec![(classes * 4) as isize, 4],
        ),
        ("target", vec![rows], vec![8]),
    ]
    .into_iter()
    .map(|(name, shape, byte_strides)| {
        FixtureTensor::new(
            name,
            TensorLayout {
                shape,
                byte_strides,
                byte_offset: 0,
            },
            TensorIdentity {
                base_id: name.into(),
                leaf_id: None,
                view_recipe: ViewRecipe::Identity,
            },
        )
    })
    .collect();

    Fixture::new(bases, tensors)
}

#[test]
fn every_forward_kernel_lists_real_loss_and_statistics_schedules() {
    for (rows, classes) in [(1, 1), (3, 65), (128, 1025)] {
        let fixture = packed_rows(rows, classes);

        for reduction in 0..3 {
            for smoothing in [0.0f64, 0.2, 1.0] {
                let attributes =
                    CrossEntropyWords([reduction, (-100i64) as u64, smoothing.to_bits()]).encode();
                let configs =
                    enumerate_force_configs_with("cross_entropy", 4, &fixture, &attributes)
                        .unwrap();
                for suffix in ["scalar", "sse", "avx2", "avx512"] {
                    let name = format!("cross_entropy_cpu_{suffix}");
                    let path = configs.iter().find(|config| config.name == name).unwrap();
                    let scheduled: Vec<_> = configs
                        .iter()
                        .filter(|config| config.name == name && config.configuration.is_some())
                        .collect();

                    if !path.available {
                        assert!(scheduled.is_empty());
                        continue;
                    }
                    assert!(scheduled.iter().any(|config| config.workers == Some(1)));
                    if rows == 1 {
                        assert!(scheduled.iter().all(|config| config.workers == Some(1)));
                    }
                    #[cfg(feature = "parallel")]
                    if rows == 128 {
                        for workers in [2, 4] {
                            assert!(
                                scheduled
                                    .iter()
                                    .any(|config| config.workers == Some(workers))
                            );
                        }
                    }
                }
            }
        }
    }
}

#[test]
fn weighted_and_probability_fixtures_enumerate_typed_vector_schedules() {
    let cases = seed_cases_for("cross_entropy_f64", false).unwrap();

    for scenario in [
        "form_weight_mean",
        "form_probability",
        "form_probability_weight",
    ] {
        let case = cases
            .iter()
            .find(|case| case.scenario == scenario && case.derivative_order == 0)
            .unwrap();

        let configs =
            enumerate_force_configs_with("cross_entropy", 4, &case.fixture, &case.attributes)
                .unwrap();

        for suffix in ["sse", "avx2", "avx512"] {
            let name = format!("cross_entropy_cpu_{suffix}");
            let path = configs.iter().find(|config| config.name == name).unwrap();
            if path.available {
                assert!(
                    configs.iter().any(|config| {
                        config.name == name
                            && config.configuration.as_deref() == Some("typed-vector-serial")
                            && config.workers == Some(1)
                    }),
                    "{scenario}: {configs:?}"
                );
            }
        }
    }
}

#[test]
fn existing_cases_preserve_forward_vjp_ledger_obligations() {
    let ledger = shipping_ledger();

    for case in seed_cases_for("cross_entropy", false).unwrap() {
        let row = ledger
            .rows()
            .iter()
            .find(|row| {
                row.family() == "cross_entropy"
                    && row.scenario() == case.scenario
                    && row.derivative_order() == case.derivative_order
            })
            .unwrap();
        assert_eq!(case.checks, row.checks());
    }
}

#[test]
fn independent_uniform_loss_oracle_rejects_a_wrong_normalizer() {
    let attributes = CrossEntropyWords([0, (-100i64) as u64, 0.0f64.to_bits()]).encode();
    let values = [vec![0.0; 65], vec![0.0]];
    let shapes = [vec![1, 65], vec![1]];
    let expected = [65.0f32.ln()];

    assert_eq!(
        score_forward(
            "cross_entropy",
            &values,
            &shapes,
            &attributes,
            &expected,
            None,
        )
        .status(),
        OracleStatus::Pass
    );
    assert_eq!(
        score_forward(
            "cross_entropy",
            &values,
            &shapes,
            &attributes,
            &[expected[0] + 0.25],
            None,
        )
        .status(),
        OracleStatus::Fail
    );
}

#[test]
fn forced_forward_rows_preserve_existing_layout_edges_and_team_bits() {
    let mut worker = open_worker();

    for case in seed_cases_for("cross_entropy", false)
        .unwrap()
        .iter()
        .filter(|case| case.derivative_order == 0 && !case.expected_error)
    {
        let report = run_family_attrs(
            &mut worker,
            "cross_entropy",
            &case.fixture,
            &case.attributes,
        );
        assert_eq!(
            report.status(),
            OracleStatus::Pass,
            "{}: {report:?}",
            case.scenario
        );
        assert_eq!(report.ineligible(), 0, "{}: {report:?}", case.scenario);
    }

    let fixture = packed_rows(128, 1025);
    let attributes = CrossEntropyWords([0, (-100i64) as u64, 0.2f64.to_bits()]).encode();
    let report = run_family_attrs(&mut worker, "cross_entropy", &fixture, &attributes);
    assert_eq!(report.status(), OracleStatus::Pass, "{report:?}");
    assert_eq!(report.ineligible(), 0, "{report:?}");
}

#[test]
fn weighted_loss_oracle_accepts_its_formula_and_rejects_a_shift() {
    let words = [2u64, (-100i64) as u64, 0.0f64.to_bits()];
    let attributes = CrossEntropyWords(words).encode();
    let values = [vec![1.0f32, -1.0], vec![0.0], vec![0.5, 2.0]];
    let shapes = [vec![1, 2], vec![1], vec![2]];

    let wide: Vec<Vec<f64>> = values
        .iter()
        .map(|row| row.iter().copied().map(f64::from).collect())
        .collect();
    let point = super::super::super::cross_entropy_forms::point(&wide, &shapes, (words, None))
        .expect("weight formula");
    let expected: Vec<f32> = point.output.iter().map(|value| *value as f32).collect();

    assert_eq!(
        score_forward(
            "cross_entropy",
            &values,
            &shapes,
            &attributes,
            &expected,
            None,
        )
        .status(),
        OracleStatus::Pass
    );
    assert_eq!(
        score_forward(
            "cross_entropy",
            &values,
            &shapes,
            &attributes,
            &[expected[0] + 0.25],
            None,
        )
        .status(),
        OracleStatus::Fail
    );
}
