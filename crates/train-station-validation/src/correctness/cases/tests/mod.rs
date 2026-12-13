pub(super) mod narrow;

use std::collections::{BTreeSet, HashSet};

use crate::ViewRecipe;
use crate::correctness::cases::{
    SeedCase, registered_kernel_paths, seed_cases_for, shipped_operations,
};

#[test]
fn all_dispatch_paths_come_from_the_catalog() {
    let paths = registered_kernel_paths("add").unwrap();
    assert!(
        paths
            .iter()
            .any(|path| path.name == "add_cpu_scalar" && path.version == "1.0.0")
    );
    assert!(paths.iter().any(|path| path.name == "add_cpu_avx2"));
    assert!(paths.iter().any(|path| path.name == "add_cpu_avx512"));
    assert!(paths.iter().any(|path| path.name == "add_cpu_sse"));
    assert!(!paths.is_empty());
    assert!(
        paths
            .iter()
            .all(|path| path.domain != train_station::kernel::KernelDomain::Complex)
    );

    let copy = registered_kernel_paths("copy").unwrap();
    assert!(copy.iter().any(|path| path.name == "copy_f32_cpu"));
    let fill = registered_kernel_paths("fill").unwrap();
    assert!(fill.iter().any(|path| path.name == "fill_cpu_scalar"));
}

#[test]
fn seed_cases_have_unique_ids_and_visible_negative_stride_gap() {
    let mut case_ids = HashSet::new();
    let mut saw_gap = false;
    for operation in shipped_operations() {
        let cases = seed_cases_for(operation, true).unwrap();
        // Promotion, functional AD and snapshot copy delegate to existing numeric kernels;
        // eager constant/allocation constructors have no registry kernel.
        assert!(
            cases.iter().any(|case| case.force_path.is_some())
                || integer_family_has_invariance_paths(operation, &cases)
                || iteration_has_direct_view_cases(operation, &cases)
                || scalar_overload_has_invariance_paths(operation, &cases)
                // The `dtype=` families force their one scalar kernel inside the executor.
                || super::dtype_arg::families().contains(operation)
                || matches!(
                    *operation,
                    "promote_int"
                        | "higher_order"
                        | "copy_public"
                        | "ones"
                        | "full"
                        | "empty"
                        | "empty_like"
                        | "zeros_like"
                        | "ones_like"
                        | "full_like"
                ),
            "{operation} must enumerate catalog paths"
        );
        if matches!(*operation, "ones" | "full") || super::allocation::FAMILIES.contains(operation)
        {
            assert!(cases.iter().all(|case| case.force_path.is_none()));
            assert!(registered_kernel_paths(operation).unwrap().is_empty());
        }

        for case in cases {
            assert_seed_case_identity(&mut case_ids, &case);
            if case.scenario == "negative_stride" {
                saw_gap = true;
                assert!(case.gap);
                assert_eq!(case.equivalence, "normalized");

                let imported = case.fixture.import().unwrap();
                assert!(
                    imported[0]
                        .layout()
                        .byte_strides()
                        .iter()
                        .any(|stride| *stride < 0),
                    "{operation} imported without a negative stride"
                );

                assert!(
                    case.fixture
                        .tensors()
                        .iter()
                        .any(|tensor| matches!(tensor.view_recipe(), ViewRecipe::Reverse { .. }))
                );
            }
        }
    }

    assert!(saw_gap);
}

// Scalar overloads sweep their typed configurations inside the executor.
fn scalar_overload_has_invariance_paths(operation: &str, cases: &[SeedCase]) -> bool {
    use crate::correctness::scalar_rhs::{FAMILIES, contract, scenarios};

    if !FAMILIES.contains(&operation) || cases.is_empty() {
        return false;
    }

    let scenarios = scenarios(operation);
    // Unlike the generic F32 forced-copy list, these cases also sweep wide paths.
    let runtime = train_station::Runtime::builder()
        .install(train_station::BuiltinCpuProvider)
        .unwrap()
        .build()
        .unwrap();
    cases.iter().all(|case| {
        let Some(scenario) = scenarios
            .iter()
            .find(|scenario| scenario.name() == case.scenario)
        else {
            return false;
        };
        case.family == operation
            && case.contract == contract(operation)
            && case.path == scenario.path()
            && case.derivative_order == u32::from(scenario.gradient)
            && case.expected_error_kind == scenario.error()
            && case.expected_error == scenario.error().is_some()
            && !case.gap
            && case.force_path.is_none()
            && case.checks == scenario.row().checks()
            && (case.expected_error || {
                let configs = scenario.configs();
                !configs.is_empty()
                    && configs.iter().all(|config| {
                        runtime.catalog().kernels().iter().any(|kernel| {
                            kernel.operation().name == operation
                                && kernel.identity().name == config.name
                                && kernel.identity().version == config.version
                        })
                    })
            })
    })
}

#[test]
fn scalar_overload_census_requires_typed_invariance_paths_and_declared_checks() {
    use std::io::Write;

    use crate::correctness::{CheckKind, scalar_rhs};

    for family in scalar_rhs::FAMILIES {
        let cases = seed_cases_for(family, true).unwrap();
        assert_eq!(cases.len(), scalar_rhs::scenarios(family).len());
        assert!(scalar_overload_has_invariance_paths(family, &cases));
        assert!(!scalar_overload_has_invariance_paths(family, &[]));
        assert!(!scalar_overload_has_invariance_paths("add", &cases));
        for order in [0, 1] {
            let index = cases
                .iter()
                .position(|case| !case.expected_error && case.derivative_order == order)
                .unwrap();
            for fault in 0..7 {
                let mut changed = cases.clone();
                let case = &mut changed[index];
                match fault {
                    0 => case
                        .checks
                        .retain(|check| *check != CheckKind::CanonicalInvariance),
                    1 => case.family = "add".into(),
                    2 => case.path = "unregistered".into(),
                    3 => case.scenario = "unknown".into(),
                    4 => case.force_path = Some((case.path.clone(), "1.0.0".into())),
                    5 => case.gap = true,
                    _ => case.expected_error = true,
                }
                assert!(!scalar_overload_has_invariance_paths(family, &changed));
            }
        }

        writeln!(
            std::io::stdout().lock(),
            "scalar overload census: {family}, {} cases, 14 faults rejected",
            cases.len()
        )
        .unwrap();
    }
}

// Iteration publishes a selected view; its executor rejects forced compute paths.
fn iteration_has_direct_view_cases(operation: &str, cases: &[SeedCase]) -> bool {
    use crate::ValidationOperation;
    use crate::correctness::CheckKind;
    use crate::correctness::cases::tracked_views::{IterAxisValidation, PREFIX};

    if operation != "iter_axis" || cases.is_empty() {
        return false;
    }
    let contract = IterAxisValidation::contract();
    registered_kernel_paths(operation).unwrap().is_empty()
        && cases.iter().all(|case| {
            let checks: &[CheckKind] = match case.derivative_order {
                0 => &[
                    CheckKind::ForwardStructure,
                    CheckKind::ForwardValues,
                    CheckKind::AccuracyOracle,
                ],
                1 => &[
                    CheckKind::Vjp,
                    CheckKind::GradientState,
                    CheckKind::GradientOracle,
                ],
                _ => return false,
            };
            case.family == operation
                && case.path == "iter_axis_view"
                && case.contract == contract
                && case.scenario.starts_with(PREFIX)
                && case.force_path.is_none()
                && !case.expected_error
                && !case.gap
                && case.checks == checks
        })
}

#[test]
fn iteration_census_requires_direct_view_cases_and_declared_checks() {
    let mut cases = seed_cases_for("iter_axis", true).unwrap();
    assert_eq!(cases.len(), 50);
    assert_eq!(
        cases
            .iter()
            .filter(|case| case.derivative_order == 0)
            .count(),
        25
    );
    assert_eq!(
        cases
            .iter()
            .filter(|case| case.derivative_order == 1)
            .count(),
        25
    );
    assert!(iteration_has_direct_view_cases("iter_axis", &cases));
    assert!(!iteration_has_direct_view_cases("iter_axis", &[]));
    assert!(!iteration_has_direct_view_cases("add", &cases));

    let original = cases[0].clone();
    cases[0].family = "add".into();
    assert!(!iteration_has_direct_view_cases("iter_axis", &cases));
    cases[0] = original.clone();
    cases[0].path = "select_view".into();
    assert!(!iteration_has_direct_view_cases("iter_axis", &cases));
    cases[0] = original.clone();
    cases[0].contract = crate::OperationContract::new("select", "1.0.0");
    assert!(!iteration_has_direct_view_cases("iter_axis", &cases));
    cases[0] = original.clone();
    cases[0].scenario = "unrelated_scenario".into();
    assert!(!iteration_has_direct_view_cases("iter_axis", &cases));
    cases[0] = original.clone();
    cases[0].force_path = Some(("iter_axis_view".into(), "1.0.0".into()));
    assert!(!iteration_has_direct_view_cases("iter_axis", &cases));
    cases[0] = original;

    for order in [0, 1] {
        let case = cases
            .iter_mut()
            .find(|case| case.derivative_order == order)
            .unwrap();
        let check = case.checks.pop().unwrap();
        assert!(!iteration_has_direct_view_cases("iter_axis", &cases));
        cases
            .iter_mut()
            .find(|case| case.derivative_order == order)
            .unwrap()
            .checks
            .push(check);
    }

    assert!(iteration_has_direct_view_cases("iter_axis", &cases));
}

// These integer families force their paths inside the invariance sweep, without cloned cases.
fn integer_family_has_invariance_paths(operation: &str, cases: &[SeedCase]) -> bool {
    use crate::correctness::{CheckKind, dtype_int};

    if !matches!(
        operation,
        "matmul_int" | "bmm_int" | "linear_int" | "logsumexp_int"
    ) {
        return false;
    }
    let paths = registered_kernel_paths(operation).unwrap();
    let executable: Vec<_> = cases
        .iter()
        .filter(|case| !case.expected_error && !case.gap)
        .collect();

    !executable.is_empty()
        && executable.iter().all(|case| {
            let configs = dtype_int::force_configs(case);
            case.family == operation
                && (case.checks.contains(&CheckKind::CanonicalInvariance)
                    || (case.checks == [CheckKind::Dispatch]
                        && (operation != "logsumexp_int" || case.scenario == "automatic")))
                && !configs.is_empty()
                && configs.iter().all(|config| {
                    paths
                        .iter()
                        .any(|path| path.name == config.name && path.version == config.version)
                })
        })
}

#[test]
fn integer_contraction_census_requires_invariance_owned_catalog_paths() {
    use std::io::Write;

    use crate::correctness::CheckKind;

    for family in ["matmul_int", "bmm_int", "linear_int"] {
        let mut cases = seed_cases_for(family, true).unwrap();
        assert!(cases.iter().all(|case| case.force_path.is_none()));
        assert!(integer_family_has_invariance_paths(family, &cases));
        assert!(!integer_family_has_invariance_paths(family, &[]));
        assert!(!integer_family_has_invariance_paths("add", &cases));
        let executable = cases
            .iter_mut()
            .find(|case| !case.expected_error && !case.gap)
            .unwrap();
        executable
            .checks
            .retain(|check| *check != CheckKind::CanonicalInvariance);
        assert!(!integer_family_has_invariance_paths(family, &cases));

        writeln!(
            std::io::stdout().lock(),
            "integer contraction census: {family}, {} cases, missing-invariance fault rejected",
            cases.len()
        )
        .unwrap();
    }
}

#[test]
fn promoted_logsumexp_census_requires_invariance_owned_catalog_paths() {
    use std::io::Write;

    use crate::correctness::{CheckKind, dtype_int};

    let family = "logsumexp_int";
    let mut cases = seed_cases_for(family, true).unwrap();
    assert_eq!(cases.len(), 188);
    let dtypes: BTreeSet<_> = cases
        .iter()
        .map(|case| case.fixture.bases()[0].dtype())
        .collect();
    assert_eq!(dtypes.len(), 11);

    for dtype in dtypes {
        assert_eq!(
            cases
                .iter()
                .filter(|case| case.fixture.bases()[0].dtype() == dtype)
                .count(),
            if dtype == "i32" { 18 } else { 17 }
        );
    }

    assert!(cases.iter().all(|case| {
        case.force_path.is_none()
            && !case.expected_error
            && !case.gap
            && case.derivative_order == 0
            && Some(case.contract) == dtype_int::contract_of(family)
            && case.path == "logsumexp_cpu_scalar"
            && (case.checks.contains(&CheckKind::AccuracyOracle)
                || (case.scenario == "automatic" && case.checks == [CheckKind::Dispatch]))
    }));

    assert!(integer_family_has_invariance_paths(family, &cases));
    assert!(!integer_family_has_invariance_paths(family, &[]));
    assert!(!integer_family_has_invariance_paths("add", &cases));
    let original = cases[0].clone();
    for fault in 0..3 {
        cases[0] = original.clone();
        match fault {
            0 => cases[0]
                .checks
                .retain(|check| *check != CheckKind::CanonicalInvariance),
            1 => cases[0].checks = vec![CheckKind::Dispatch],
            _ => cases[0].family = "matmul_int".into(),
        }
        assert!(!integer_family_has_invariance_paths(family, &cases));
    }

    cases[0] = original;
    assert!(integer_family_has_invariance_paths(family, &cases));

    writeln!(
        std::io::stdout().lock(),
        "promoted-logsumexp-census: {} cases, 11 dtypes, 3 rejected faults",
        cases.len()
    )
    .unwrap();
}

fn assert_seed_case_identity(case_ids: &mut HashSet<String>, case: &SeedCase) {
    assert!(
        case_ids.insert(case.case_id.clone()),
        "duplicate case_id {}",
        case.case_id
    );

    // Distinct fixture witnesses may refer to the same obligation declaration.
    let mut obligation_ids = HashSet::new();
    for id in &case.obligation_ids {
        assert!(
            obligation_ids.insert(id),
            "duplicate obligation_id {id} within {}",
            case.case_id
        );
    }
}

#[test]
fn seed_identity_accepts_distinct_parity_witnesses_for_unique_obligations() {
    let cases = crate::correctness::parity_rows::cases("logaddexp");
    let mut rows = Vec::new();
    crate::correctness::parity_rows::push(&mut rows);
    rows.retain(|row| row.family() == "logaddexp");
    assert_eq!(cases.len(), 12);
    assert_eq!(rows.len(), 4);

    let mut declarations = HashSet::new();
    for row in &rows {
        assert!(
            declarations.insert(row.id()),
            "duplicate ledger declaration"
        );
        let witnesses: Vec<_> = cases
            .iter()
            .filter(|case| case.obligation_ids.iter().any(|id| id == row.id()))
            .collect();
        assert_eq!(witnesses.len(), 3);
        let fixtures: BTreeSet<_> = witnesses
            .iter()
            .map(|case| case.fixture.encode().unwrap())
            .collect();
        assert_eq!(fixtures.len(), 3);
    }
    // A second declaration of any real obligation still fails the uniqueness predicate.
    for row in &rows {
        assert!(!declarations.insert(row.id()));
    }

    let mut case_ids = HashSet::new();
    for case in &cases {
        assert_seed_case_identity(&mut case_ids, case);
        assert!(
            case.obligation_ids
                .iter()
                .all(|id| declarations.contains(id.as_str()))
        );
    }
    assert_eq!(case_ids.len(), 12);
}

#[test]
#[should_panic(expected = "duplicate case_id")]
fn seed_identity_rejects_duplicate_case_ids() {
    let cases = crate::correctness::parity_rows::cases("logaddexp");
    let mut case_ids = HashSet::new();
    assert_seed_case_identity(&mut case_ids, &cases[0]);
    assert_seed_case_identity(&mut case_ids, &cases[0]);
}

#[test]
#[should_panic(expected = "duplicate obligation_id")]
fn seed_identity_rejects_duplicate_references_within_a_case() {
    let mut case = crate::correctness::parity_rows::cases("logaddexp").remove(0);
    case.obligation_ids.push(case.obligation_ids[0].clone());
    assert_seed_case_identity(&mut HashSet::new(), &case);
}

#[test]
fn complex_pow_alias_preserves_canonical_cases_and_ledger_ids_without_an_extra_census_entry() {
    let ledger = crate::correctness::dtype_complex::ledger_rows();
    assert!(!shipped_operations().contains(&"pow_complex"));
    for all_dispatch_paths in [false, true] {
        let canonical: Vec<_> = ["pow", "pow_scalar"]
            .into_iter()
            .flat_map(|family| seed_cases_for(family, all_dispatch_paths).unwrap())
            .filter(|case| case.scenario.starts_with("complex_"))
            .collect();
        let alias = seed_cases_for("pow_complex", all_dispatch_paths).unwrap();
        assert_eq!(alias.len(), if all_dispatch_paths { 96 } else { 48 });
        assert_eq!(alias.len(), canonical.len());
        for family in ["pow", "pow_scalar"] {
            for dtype in ["c64", "c128"] {
                for order in [0, 1] {
                    assert!(alias.iter().any(|case| case.family == family
                        && case.fixture.bases()[0].dtype() == dtype
                        && case.derivative_order == order));
                }
            }
        }

        let mut case_ids: HashSet<_> = canonical.iter().map(|case| case.case_id.clone()).collect();
        let mut obligation_ids: HashSet<_> = canonical
            .iter()
            .flat_map(|case| case.obligation_ids.iter().cloned())
            .collect();
        assert_eq!(case_ids.len(), canonical.len());
        assert_eq!(
            alias
                .iter()
                .map(|case| case.case_id.clone())
                .collect::<HashSet<_>>(),
            case_ids
        );
        assert_eq!(
            obligation_ids.len(),
            canonical
                .iter()
                .map(|case| case.obligation_ids.len())
                .sum::<usize>()
        );
        for case in &alias {
            let original = canonical
                .iter()
                .find(|original| original.case_id == case.case_id)
                .unwrap();
            assert_eq!(case.family, original.family);
            assert_eq!(case.path, original.path);
            assert_eq!(case.contract, original.contract);
            assert_eq!(case.fixture, original.fixture);
            assert_eq!(case.attributes, original.attributes);
            assert_eq!(case.scenario, original.scenario);
            assert_eq!(case.obligation_ids, original.obligation_ids);
            assert_eq!(case.derivative_order, original.derivative_order);
            assert_eq!(case.expected_error, original.expected_error);
            assert_eq!(case.expected_error_kind, original.expected_error_kind);
            assert_eq!(case.seed, original.seed);
            assert_eq!(case.seed_wide, original.seed_wide);
            assert_eq!(case.force_path, original.force_path);
            assert_eq!(case.checks, original.checks);
            assert_eq!(case.equivalence, original.equivalence);
            assert_eq!(case.gap, original.gap);

            // Reintroducing the alias into the census must fail both uniqueness checks.
            assert!(!case_ids.insert(case.case_id.clone()));
            for id in &case.obligation_ids {
                assert!(!obligation_ids.insert(id.clone()));
            }
        }

        let forced = alias
            .iter()
            .filter(|case| case.force_path.is_some())
            .count();
        if all_dispatch_paths {
            assert_eq!(forced, 48);
        } else {
            let required: BTreeSet<_> = ledger
                .iter()
                .filter(|row| {
                    matches!(row.family(), "pow" | "pow_scalar")
                        && matches!(row.dtype(), "c64" | "c128")
                })
                .map(|row| row.id().to_string())
                .collect();
            assert!(!required.is_empty());
            assert_eq!(
                obligation_ids.into_iter().collect::<BTreeSet<_>>(),
                required
            );
            assert_eq!(forced, 0);
        }
    }
}

#[test]
fn unavailable_isa_force_paths_are_recorded_gaps() {
    let host = train_station::runtime::CpuFeatures::detect();
    let cases = seed_cases_for("add", true).unwrap();
    assert!(cases.iter().any(|case| case.scenario.starts_with("width_")));
    assert!(cases.iter().any(|case| case.scenario == "offset"));

    for case in cases {
        let Some((name, _)) = &case.force_path else {
            continue;
        };
        let missing = (name.contains("avx512") && !host.avx512f())
            || (name.contains("avx2") && !host.avx2())
            || (name.ends_with("_sse") && !host.sse2());
        if missing {
            assert!(case.gap, "{name} must be a gap on this host");
        } else {
            assert!(!case.gap, "{name} must execute on this host");
        }
    }
}

/// A selection or join scenario cannot be tested without being required, or required
/// without being tested: the seed cases and the shipping ledger name the same rows.
#[test]
fn selection_seed_cases_and_ledger_rows_are_the_same_set() {
    let ledger = crate::correctness::shipping_ledger();
    for family in [
        "gather",
        "index_select",
        "masked_select",
        "masked_fill",
        "scatter",
        "scatter_add",
        "masked_scatter",
        "stack",
        "concatenate",
        "compact",
    ] {
        let required: std::collections::BTreeSet<String> = ledger
            .for_family(family)
            .map(|row| row.id().to_string())
            .collect();
        let seeded: std::collections::BTreeSet<String> = seed_cases_for(family, false)
            .unwrap()
            .iter()
            .flat_map(|case| case.obligation_ids.clone())
            .collect();
        assert!(!required.is_empty());
        assert_eq!(required, seeded, "{family}");
    }
}

#[test]
fn complex_force_inventory_follows_domain_and_packed_layout() {
    use train_station::kernel::DispatchMode;
    use train_station::{BuiltinCpuProvider, Runtime, Tensor};
    let paths = crate::correctness::cases_catalog::registered_complex_kernel_paths("add").unwrap();
    assert!(!paths.is_empty());
    for case in seed_cases_for("add", true)
        .unwrap()
        .into_iter()
        .filter(|case| case.scenario.starts_with("complex_"))
    {
        if let Some((name, _)) = &case.force_path {
            let path = paths
                .iter()
                .find(|path| &path.name == name)
                .expect("complex domain path");
            assert!(
                path.feature.is_none()
                    || crate::correctness::dtype_complex::packed_pointwise(&case)
            );
        }
    }

    let runtime = Runtime::builder()
        .dispatch_mode(DispatchMode::force("add_complex_cpu", "1.0.0"))
        .install(BuiltinCpuProvider)
        .unwrap()
        .build()
        .unwrap();

    runtime.enter(|| {
        let input = Tensor::scalar(1.0f32).unwrap();
        assert!(input.add(&input).unwrap().eval().is_err());
    });
}

#[test]
fn floor_division_cli_cases_keep_every_fixture_and_force_only_the_promoted_dtype() {
    use crate::correctness::dtype_int::{self, floor_division};

    let cases = seed_cases_for("div_floor_int", true).unwrap();
    let base: Vec<_> = cases
        .iter()
        .filter(|case| case.force_path.is_none())
        .collect();
    assert_floor_division_seed_inventory(&base);
    assert!(shipped_operations().contains(&"div_floor_int"));
    assert_eq!(
        dtype_int::contract_of("div_floor_int")
            .unwrap()
            .derivative_order_value(),
        0
    );

    for fixture in floor_division::rows() {
        let case = base
            .iter()
            .find(|case| format!("floor_division_int_{}", case.scenario) == fixture.name)
            .unwrap();
        assert_eq!(
            case.fixture.encode().unwrap(),
            fixture.fixture.encode().unwrap()
        );
        assert_eq!(case.derivative_order, 0);
    }

    let mut forced = [0; 3];
    for case in &cases {
        let Some((path, _)) = &case.force_path else {
            continue;
        };
        let fixture = floor_division::rows()
            .iter()
            .find(|fixture| format!("floor_division_int_{}", case.scenario) == fixture.name)
            .unwrap();
        let floor_division::Outcome::Value {
            float_width: width, ..
        } = fixture.expected
        else {
            panic!("forced value fixture");
        };

        let slot = match width {
            4 => 1,
            8 => 2,
            _ => 0,
        };

        if width == 0 {
            assert_eq!(path, "div_floor_int_cpu_portable");
        } else {
            assert!(!path.contains("_int_"));
            assert_eq!(path.contains("_f64_"), width == 8);
        }

        if width != 0 {
            let dtype = if width == 8 { "f64" } else { "f32" };
            assert_eq!(dtype_int::result_dtype(case), Some(dtype));
            if case.gap {
                assert_eq!(case.obligation_ids[0].split('/').nth(1), Some(dtype));
            }
        }

        forced[slot] += 1;
    }
    assert!(forced.iter().all(|count| *count > 0), "{forced:?}");

    for dtype in [
        "i8", "u8", "i16", "u16", "i32", "u32", "i64", "u64", "i128", "u128",
    ] {
        let case = cases
            .iter()
            .find(|case| {
                case.scenario == format!("{dtype}_zero_with_one") && case.force_path.is_none()
            })
            .unwrap();
        let configs = dtype_int::force_configs(case);
        assert!(configs.iter().any(|config| config.configuration.is_some()));
        assert!(
            configs
                .iter()
                .all(|config| config.name == "div_floor_int_cpu_portable")
        );
    }
}

fn assert_floor_division_seed_inventory(base: &[&SeedCase]) {
    use crate::correctness::dtype_int::floor_division;

    let fixtures = floor_division::rows();
    let mut expected: BTreeSet<_> = fixtures
        .iter()
        .map(|row| {
            row.name
                .strip_prefix("floor_division_int_")
                .unwrap()
                .to_string()
        })
        .collect();
    assert_eq!(expected.len(), fixtures.len(), "unique fixture scenarios");

    // 85 extent rows join the 735 base fixtures:
    // 10 * (rank nine + four empty shapes + two refused broadcasts + zero divisor)
    // plus five signed MIN/-1 rows. Bool still has its separate dtype-refusal row.
    let mut added = BTreeSet::new();
    for dtype in [
        "i8", "u8", "i16", "u16", "i32", "u32", "i64", "u64", "i128", "u128",
    ] {
        for scenario in [
            "rank9",
            "empty_vector_one",
            "empty_inner_one",
            "empty_outer_one",
            "empty_scalar_left",
            "invalid_broadcast",
            "invalid_team",
            "rank9_zero_divisor",
        ] {
            added.insert(format!("{dtype}_{scenario}"));
        }
        if dtype.starts_with('i') {
            added.insert(format!("{dtype}_rank9_min_over_minus_one"));
        }
    }
    assert_eq!(added.len(), 85);
    assert!(added.is_subset(&expected), "missing extent fixture IDs");
    assert_eq!(expected.difference(&added).count(), 735);
    assert!(expected.insert("automatic".to_string()));

    let actual: BTreeSet<_> = base.iter().map(|case| case.scenario.clone()).collect();
    assert_eq!(base.len(), expected.len(), "one seed per scenario");
    assert_eq!(actual, expected, "fixture and automatic seed membership");

    let ledger = crate::correctness::shipping_ledger();
    let required: BTreeSet<_> = ledger
        .for_family("div_floor_int")
        .map(|row| row.id().to_string())
        .collect();
    let mut seeded: BTreeSet<_> = base
        .iter()
        .flat_map(|case| case.obligation_ids.iter().cloned())
        .collect();
    assert!(base.iter().all(|case| case.obligation_ids.len() == 1));
    assert_eq!(seeded.len(), base.len(), "unique seed obligations");
    assert_eq!(seeded, required, "shipping ledger membership");

    // Exercise the same equality check with every required row omitted, then with
    // a replacement that preserves the count but loses the required identity.
    for id in &required {
        assert!(seeded.remove(id));
        assert_ne!(seeded, required, "omitting {id} must fail membership");
        seeded.insert(id.clone());
    }
    let replaced = required.first().unwrap();
    assert!(seeded.remove(replaced));
    assert!(seeded.insert(format!("{replaced}/unexpected")));
    assert_eq!(seeded.len(), required.len());
    assert_ne!(
        seeded, required,
        "a count-preserving substitution must fail"
    );
}
