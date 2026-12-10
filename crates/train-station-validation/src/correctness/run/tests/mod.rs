pub(super) mod matmul_benchmark;

use super::*;

#[test]
fn combined_dtype_rows_require_every_declared_forward_dispatch_and_vjp_check() {
    use crate::correctness::{CheckStatus, cases::dtype_arg};

    let rows = dtype_arg::ledger_rows();
    for family in dtype_arg::families() {
        for case in dtype_arg::cases(family) {
            let row = rows
                .iter()
                .find(|row| case.obligation_ids.contains(&row.id().to_string()))
                .unwrap();

            let observed: Vec<_> = case
                .checks
                .iter()
                .copied()
                .filter(|&kind| matches_row(row, &case, kind))
                .map(|kind| ObservedCheck {
                    kind,
                    status: CheckStatus::Pass,
                    allowance: None,
                    certified: None,
                })
                .collect();

            let counts = reconcile(&[row], std::slice::from_ref(&observed)).unwrap();
            assert!(
                counts.validated_supported_domain(),
                "{}: {counts:?}",
                case.case_id
            );

            for omitted in 0..observed.len() {
                let mut incomplete = observed.clone();
                incomplete.remove(omitted);
                let counts = reconcile(&[row], &[incomplete]).unwrap();
                assert_eq!(
                    counts.pending(),
                    1,
                    "{}: {:?}",
                    case.case_id,
                    observed[omitted].kind
                );
                assert!(!counts.validated_supported_domain());
            }

            for kind in [CheckKind::Dispatch, CheckKind::ForwardValues] {
                let mut wrong = case.clone();
                wrong.family.push_str("_other");
                assert!(!matches_row(row, &wrong, kind));

                let mut wrong = case.clone();
                wrong.path.push_str("_other");
                assert!(!matches_row(row, &wrong, kind));

                let mut wrong = case.clone();
                wrong.derivative_order += 1;

                if kind == CheckKind::Dispatch || case.derivative_order == 1 {
                    assert!(!matches_row(row, &wrong, kind));
                }

                let mut undeclared = case.clone();
                undeclared.checks.retain(|&check| check != kind);

                if kind == CheckKind::Dispatch || case.derivative_order == 1 {
                    assert!(!matches_row(row, &undeclared, kind));
                }
            }
        }
    }
}

#[test]
fn coverage_keeps_dtype_and_seeded_invariance_obligations_distinct() {
    use crate::correctness::{LedgerRow, ObligationKind, ReferenceNote};

    let case = super::super::seed_cases_for("lerp", false)
        .unwrap()
        .into_iter()
        .find(|case| case.scenario == "contiguous" && case.derivative_order == 0)
        .unwrap();

    let row = |dtype, order, checks: &'static [CheckKind]| {
        LedgerRow::new_typed(
            ("lerp", order, "lerp_cpu_scalar", "contiguous", dtype),
            ObligationKind::SupportedDomain,
            (ReferenceNote::Available, checks),
        )
    };

    assert!(matches_row(
        &row("f32", 0, &[CheckKind::ForwardValues]),
        &case,
        CheckKind::ForwardValues
    ));
    assert!(!matches_row(
        &row("f64", 0, &[CheckKind::ForwardValues]),
        &case,
        CheckKind::ForwardValues
    ));
    assert!(!matches_row(
        &row("f32", 1, &[CheckKind::CanonicalInvariance]),
        &case,
        CheckKind::CanonicalInvariance
    ));
}

#[test]
fn joint_invariance_binds_only_exact_owned_forward_requirements() {
    use std::io::Write;

    let stdout = std::io::stdout();
    let ledger = shipping_ledger();
    let mut count = 0;

    for family in [
        "where_cond",
        "masked_select",
        "masked_fill",
        "masked_scatter",
    ] {
        for case in seed_cases_for(family, false).unwrap() {
            if case.derivative_order != 1 {
                continue;
            }

            for row in ledger.for_family(family).filter(|row| {
                row.derivative_order() == 0
                    && row.checks().contains(&CheckKind::CanonicalInvariance)
                    && case.obligation_ids.iter().any(|id| id == row.id())
            }) {
                assert!(matches_row(row, &case, CheckKind::CanonicalInvariance));

                for fault in 0..7 {
                    let mut altered = case.clone();
                    match fault {
                        0 => altered.obligation_ids.retain(|id| id != row.id()),
                        1 => altered.derivative_order = 2,
                        2 => altered.family.push_str("_other"),
                        3 => altered.path.push_str("_other"),
                        4 => altered.scenario.push_str("_other"),
                        5 => altered
                            .checks
                            .retain(|kind| *kind != CheckKind::CanonicalInvariance),
                        _ => altered
                            .obligation_ids
                            .iter_mut()
                            .for_each(|id| *id = id.replace("/cpu/", "/other/")),
                    }

                    assert!(
                        !matches_row(row, &altered, CheckKind::CanonicalInvariance),
                        "{} fault {fault}",
                        row.id()
                    );
                }

                writeln!(
                    stdout.lock(),
                    "joint-binding\t{}\t{}",
                    row.id(),
                    case.case_id
                )
                .unwrap();
                count += 1;
            }
        }
    }

    assert_eq!(count, 114);
}

#[test]
fn combined_selection_deduplicates_expanded_families_and_rejects_unknown_selectors() {
    let selected = operations("mean,mean_int,mean,lerp").unwrap();
    let mut expected = operations("mean").unwrap();
    expected.push("lerp");
    assert_eq!(selected, expected);

    for selector in ["", "mean,", ",mean", "mean,unknown"] {
        assert!(operations(selector).is_err(), "{selector}");
    }
}

#[test]
fn complex_pow_alias_remains_selectable_outside_the_canonical_seed_census() {
    for selector in ["pow_complex", "pow_complex@1.0.0"] {
        assert_eq!(operations(selector).unwrap(), vec!["pow_complex"]);
    }

    let selected = operations("seed").unwrap();
    assert_eq!(selected, shipped_operations());
    assert!(selected.contains(&"pow"));
    assert!(selected.contains(&"pow_scalar"));
    assert!(!selected.contains(&"pow_complex"));
}

#[test]
fn product_and_mean_selection_includes_integer_obligations() {
    for base in ["product", "mean"] {
        let typed = format!("{base}_int");
        let selected = operations(base).unwrap();
        assert!(selected.contains(&base));
        assert!(selected.contains(&typed.as_str()));
        assert!(selected.contains(&format!("{base}_with_dtype").as_str()));
        assert_eq!(selected.len(), 3);
        assert_eq!(operations(&typed).unwrap(), vec![typed.as_str()]);
    }
}

#[test]
fn projection_selection_includes_integer_obligations() {
    for base in ["matmul", "bmm", "linear"] {
        let typed = format!("{base}_int");
        let selected = operations(base).unwrap();
        assert!(selected.contains(&base));
        assert!(selected.contains(&typed.as_str()));
        assert_eq!(selected.len(), 2);
        assert_eq!(operations(&typed).unwrap(), vec![typed.as_str()]);
    }
}

#[test]
fn integer_vector_selection_includes_elementwise_and_every_extrema_form() {
    for base in [
        "abs", "neg", "sign", "square", "relu", "clamp", "maximum", "minimum", "min", "max",
        "argmin", "argmax", "min_dim", "max_dim", "min_all", "max_all",
    ] {
        let typed = format!("{base}_int");
        let selected = operations(base).unwrap();
        assert_eq!(selected, vec![base, typed.as_str()], "{base}");
        assert_eq!(operations(&typed).unwrap(), vec![typed.as_str()]);

        let cases = seed_cases_for(&typed, true).unwrap();
        assert!(!cases.is_empty(), "{typed}");
        assert!(
            cases
                .iter()
                .any(|case| case.family == typed && case.force_path.is_none())
        );
        assert!(
            cases
                .iter()
                .any(|case| case.family == typed && case.force_path.is_some())
        );
    }
}

#[test]
fn join_selection_includes_typed_forward_and_vjp_fixtures_once() {
    for base in ["concatenate", "stack", "compact"] {
        let typed = format!("{base}_host");
        let selected = operations(base).unwrap();
        assert_eq!(selected, vec![base, typed.as_str()]);
        assert_eq!(operations(&typed).unwrap(), vec![typed.as_str()]);

        let cases: Vec<_> = selected
            .iter()
            .flat_map(|family| seed_cases_for(family, false).unwrap())
            .collect();
        let ids: std::collections::BTreeSet<_> = cases.iter().map(|case| &case.case_id).collect();
        assert_eq!(ids.len(), cases.len());

        for dtype in ["f64", "f16", "bf16", "c64", "c128"] {
            assert!(cases.iter().any(|case| case.family == typed
                && case.derivative_order == 0
                && case.scenario == format!("{dtype}_special_values")));
            assert!(cases.iter().any(|case| case.family == typed
                && case.derivative_order == 1
                && case.scenario.starts_with(&format!("typed_join_{dtype}_"))));
        }
    }
}

#[test]
fn scan_selection_includes_every_typed_ledger_family_once() {
    for base in ["cumsum", "cumprod"] {
        let selected = super::operations(base).unwrap();
        assert_eq!(selected.len(), 6);
        assert_eq!(selected[0], base);
        assert_eq!(selected[5], format!("{base}_with_dtype").as_str());

        for dtype in ["f64", "f16", "bf16", "int"] {
            let family = format!("{base}_{dtype}");
            assert!(selected.contains(&family.as_str()));
            assert_eq!(super::operations(&family).unwrap(), vec![family.as_str()]);
        }

        let cases: Vec<_> = selected
            .iter()
            .flat_map(|family| super::seed_cases_for(family, false).unwrap())
            .collect();
        let ids: std::collections::BTreeSet<_> = cases.iter().map(|case| &case.case_id).collect();
        assert_eq!(ids.len(), cases.len());

        for family in &selected {
            assert!(cases.iter().any(|case| case.family == *family));
        }
    }
}

#[test]
fn moment_and_norm_selection_includes_typed_cells_without_duplicate_cases() {
    for base in [
        "var",
        "std",
        "norm",
        "logsumexp",
        "softmax",
        "log_softmax",
        "cross_entropy",
    ] {
        let selected = super::operations(base).unwrap();
        let f64_family = format!("{base}_f64");
        let dtype_family = format!("{base}_with_dtype");
        let mut expected = vec![base, f64_family.as_str()];
        if matches!(base, "norm" | "softmax" | "log_softmax") {
            expected.push(dtype_family.as_str());
        }
        assert_eq!(selected, expected);

        let cases: Vec<_> = selected
            .iter()
            .flat_map(|family| super::seed_cases_for(family, false).unwrap())
            .collect();
        let ids: std::collections::BTreeSet<_> = cases.iter().map(|case| &case.case_id).collect();
        assert_eq!(ids.len(), cases.len());

        for dtype in ["f64", "f16", "bf16"] {
            for order in [0, 1] {
                assert!(cases.iter().any(|case| {
                    case.derivative_order == order
                        && case
                            .fixture
                            .bases()
                            .first()
                            .is_some_and(|base| base.dtype() == dtype)
                }));
            }
        }
    }
}

#[test]
fn cross_entropy_selection_includes_weight_byte_and_probability_forms() {
    let selected = super::operations("cross_entropy").unwrap();
    assert_eq!(selected, vec!["cross_entropy", "cross_entropy_f64"]);
    for family in selected {
        let cases = super::seed_cases_for(family, false).unwrap();
        for name in [
            "form_weight_mean",
            "form_weight_none",
            "form_byte_smooth",
            "form_probability",
            "form_probability_weight",
        ] {
            assert!(
                cases
                    .iter()
                    .any(|case| case.scenario == name && case.derivative_order == 0),
                "{family} {name}"
            );
            assert!(
                cases
                    .iter()
                    .any(|case| case.scenario == name && case.derivative_order == 1),
                "{family} {name} vjp"
            );
        }
    }
}

#[test]
fn exhaustive_activation_report_requires_full_coverage_and_every_gate() {
    let report = super::super::oracle::ExhaustiveReport {
        operation: "sigmoid",
        tested_count: 1u64 << 32,
        shard_count: 4096,
        max_ulp: 1,
        unresolved_oracle: 0,
        class_failures: 0,
        outside_domain: 0,
        complete: true,
        contract_identity: "sigmoid@f32/exhaustive-tensor-v1",
        ulp_histogram: super::super::oracle::UlpHistogram::default(),
        wall_time_ns: 0,
        kernel: "sigmoid_cpu_scalar".to_string(),
        isa: "scalar".to_string(),
        unresolved_inputs: Vec::new(),
        bitwise_mismatch_count: 0,
        bitwise_examples: Vec::new(),
        inplace_mismatch_count: 0,
        artifact_sha256: String::new(),
    };

    require_exhaustive(&report, 1).unwrap();

    for fault in 0..7 {
        let mut rejected = report.clone();
        match fault {
            0 => rejected.complete = false,
            1 => rejected.tested_count -= 1,
            2 => rejected.max_ulp += 1,
            3 => rejected.unresolved_oracle = 1,
            4 => rejected.class_failures = 1,
            5 => rejected.bitwise_mismatch_count = 1,
            _ => rejected.inplace_mismatch_count = 1,
        }
        assert!(require_exhaustive(&rejected, 1).is_err(), "fault {fault}");
    }
}

#[test]
fn higher_order_verdicts_reconcile_only_their_derivative_order() {
    let case = super::super::seed_graphs::higher_cases().unwrap().remove(0);
    for order in [0, 1, 2] {
        let row = super::super::LedgerRow::new(
            (&case.family, order, &case.path, &case.scenario),
            super::super::ObligationKind::SupportedDomain,
            (
                super::super::ReferenceNote::Available,
                &[CheckKind::HigherOrder, CheckKind::AnalyticIdentity],
            ),
        );
        for kind in [CheckKind::HigherOrder, CheckKind::AnalyticIdentity] {
            assert_eq!(matches_row(&row, &case, kind), order == 2);
        }
    }
}
