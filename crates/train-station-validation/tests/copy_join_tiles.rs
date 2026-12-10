//! Source-owned catalog, fixture and schedule obligations for byte-copy tiles.

use train_station::{BuiltinCpuProvider, Runtime};
use train_station_validation::correctness::oracle::enumerate_force_configs_with;
use train_station_validation::correctness::{CheckKind, seed_cases_for, shipping_ledger};

#[test]
fn copy_join_catalog_keeps_baseline_and_two_transpose_specialists() {
    let runtime = Runtime::builder()
        .install(BuiltinCpuProvider)
        .unwrap()
        .build()
        .unwrap();
    for (operation, prefix) in [
        ("copy_f32", "copy_f32_cpu"),
        ("copy_f64", "copy_f64_cpu"),
        ("copy_host", "copy_host_cpu"),
        ("stack", "stack_cpu"),
        ("concatenate", "concatenate_cpu"),
        ("compact", "compact_cpu"),
    ] {
        let names: Vec<_> = runtime
            .catalog()
            .kernels()
            .iter()
            .filter(|kernel| kernel.operation().name == operation)
            .map(|kernel| kernel.identity().name)
            .collect();
        assert_eq!(names.len(), 3, "{operation}: {names:?}");
        for suffix in ["", "_sse", "_avx2"] {
            assert!(names.contains(&format!("{prefix}{suffix}").as_str()));
        }
    }

    let ledger = shipping_ledger();
    let rows = ledger.rows();
    for family in ["stack", "concatenate", "compact"] {
        assert!(
            rows.iter()
                .any(|row| row.family() == family && row.scenario() == "transpose_tile_team")
        );
        let typed = format!("{family}_host");
        let cases = seed_cases_for(&typed, false).unwrap();
        assert_eq!(
            cases
                .iter()
                .filter(|case| case.scenario.starts_with("typed_join_")
                    && case.scenario.contains("_transpose_"))
                .count(),
            10
        );
    }
}

#[test]
fn forced_copy_join_cases_filter_geometry_and_enumerate_real_tile_teams() {
    for family in ["stack", "concatenate", "compact"] {
        let expanded = seed_cases_for(family, true).unwrap();
        for case in expanded
            .iter()
            .filter(|case| case.derivative_order == 0 && !case.gap)
        {
            if let Some((path, _)) = &case.force_path
                && (path.ends_with("_sse") || path.ends_with("_avx2"))
            {
                assert!(
                    case.scenario.starts_with("transpose_tile_"),
                    "{}",
                    case.case_id
                );
            }
        }

        let case = expanded
            .iter()
            .find(|case| {
                case.scenario == "transpose_tile_team"
                    && case.force_path.is_none()
                    && case.derivative_order == 0
            })
            .unwrap();
        assert!(case.checks.contains(&CheckKind::CanonicalInvariance));

        let configs =
            enumerate_force_configs_with(family, 4, &case.fixture, &case.attributes).unwrap();

        for name in ["copy-tile-serial", "copy-tile-team2", "copy-tile-team4"] {
            assert!(
                configs
                    .iter()
                    .any(|config| config.configuration.as_deref() == Some(name)),
                "{family}: {name}"
            );
        }

        let tiny = expanded
            .iter()
            .find(|case| {
                case.scenario == "transposed"
                    && case.force_path.is_none()
                    && case.derivative_order == 0
            })
            .unwrap();

        let configs =
            enumerate_force_configs_with(family, 4, &tiny.fixture, &tiny.attributes).unwrap();

        assert!(
            configs
                .iter()
                .all(|config| !config.name.ends_with("_sse") && !config.name.ends_with("_avx2"))
        );
    }
}

#[test]
fn copy_geometry_uses_the_source_and_join_tiles_require_the_promoted_dtype() {
    use train_station_validation::{
        Fixture, FixtureTensor, StorageBase, TensorIdentity, TensorLayout, ViewRecipe,
    };

    let cases = seed_cases_for("copy", false).unwrap();
    let case = cases
        .iter()
        .find(|case| case.scenario == "transpose_tile_tail" && case.derivative_order == 0)
        .unwrap();
    let configs = enumerate_force_configs_with("copy", 4, &case.fixture, &case.attributes).unwrap();
    assert!(
        configs
            .iter()
            .any(|config| config.name == "copy_f32_cpu_sse")
    );

    let swapped = Fixture::new(
        case.fixture.bases().to_vec(),
        case.fixture.tensors().iter().rev().cloned().collect(),
    );
    let configs = enumerate_force_configs_with("copy", 4, &swapped, &[]).unwrap();
    assert!(
        configs
            .iter()
            .all(|config| !config.name.ends_with("_sse") && !config.name.ends_with("_avx2"))
    );

    for (source_dtype, other_dtype, eligible) in [("f32", "f64", false), ("f64", "f32", true)] {
        let mut bases = Vec::new();
        let mut tensors = Vec::new();
        for (ordinal, dtype) in [source_dtype, other_dtype].into_iter().enumerate() {
            let width = if dtype == "f64" { 8 } else { 4 };
            let id = ordinal.to_string();
            bases.push(StorageBase::typed(
                &id,
                dtype,
                (
                    if ordinal == 0 {
                        vec![17, 5]
                    } else {
                        vec![5, 17]
                    },
                    vec![0; 85 * width],
                ),
            ));
            tensors.push(FixtureTensor::new(
                &id,
                TensorLayout {
                    shape: vec![5, 17],
                    byte_strides: if ordinal == 0 {
                        vec![width as isize, (5 * width) as isize]
                    } else {
                        vec![(17 * width) as isize, width as isize]
                    },
                    byte_offset: 0,
                },
                TensorIdentity {
                    base_id: id.clone(),
                    leaf_id: None,
                    view_recipe: if ordinal == 0 {
                        ViewRecipe::Transpose { dim0: 0, dim1: 1 }
                    } else {
                        ViewRecipe::Identity
                    },
                },
            ));
        }

        let fixture = Fixture::new(bases, tensors);

        let configs =
            enumerate_force_configs_with("concatenate", 4, &fixture, &(-1i64).to_le_bytes())
                .unwrap();

        assert_eq!(
            configs
                .iter()
                .any(|config| config.name == "concatenate_cpu_sse"),
            eligible
        );
    }
}
