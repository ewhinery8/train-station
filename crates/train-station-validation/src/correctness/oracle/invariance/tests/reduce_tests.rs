//! The reduction kernels list their schedules from the case's own options and published output.

use train_station::ReduceOptions;

use super::super::enumerate_force_configs_with;
use crate::fixture::{
    Fixture, FixtureTensor, StorageBase, TensorIdentity, TensorLayout, ViewRecipe,
};

/// A packed F32 matrix of ones.
fn matrix(rows: usize, columns: usize) -> Fixture {
    let bytes: Vec<u8> = (0..rows * columns)
        .flat_map(|_| 1.0f32.to_le_bytes())
        .collect();

    let base = StorageBase::new("input", vec![rows, columns], bytes);
    let tensor = FixtureTensor::new(
        "input",
        TensorLayout {
            shape: vec![rows, columns],
            byte_strides: vec![columns as isize * 4, 4],
            byte_offset: 0,
        },
        TensorIdentity {
            base_id: "input".to_string(),
            leaf_id: None,
            view_recipe: ViewRecipe::Identity,
        },
    );

    Fixture::new(vec![base], vec![tensor])
}

fn labels(family: &str, fixture: &Fixture, options: &ReduceOptions) -> Vec<String> {
    enumerate_force_configs_with(family, 4, fixture, &options.encode())
        .expect("configs")
        .into_iter()
        .filter(|config| config.available)
        .filter_map(|config| {
            config
                .configuration
                .map(|name| format!("{}:{name}:w{}", config.name, config.workers.unwrap_or(0)))
        })
        .collect()
}

/// A column of 16384 values has one output over axis 0 and 16384 over axis -1, which changes
/// the schedules each kernel lists. A fixed last-axis default would list only the second.
#[test]
fn the_reduced_axis_comes_from_the_case_options() {
    let fixture = matrix(1 << 14, 1);

    for family in [
        "sum_dims", "product", "mean", "min", "max", "argmin", "argmax",
    ] {
        let rows = labels(family, &fixture, &ReduceOptions::new([0isize], false));
        let columns = labels(family, &fixture, &ReduceOptions::new([-1isize], false));

        assert!(!rows.is_empty() && !columns.is_empty(), "{family}");
        assert_ne!(rows, columns, "{family} ignored its axis");
    }
}

/// The Bool mask and I64 index outputs are listed with their own width: a 3 x 10922 mask and an
/// 8192 x 2 index reduction change schedule with the axis, as the operation's real output does.
#[test]
fn index_and_mask_reductions_list_their_published_output() {
    for (family, rows, columns) in [("any", 10922, 3), ("all", 10922, 3), ("argmin", 8192, 2)] {
        let fixture = matrix(rows, columns);
        let over_rows = labels(family, &fixture, &ReduceOptions::new([0isize], false));
        let over_columns = labels(family, &fixture, &ReduceOptions::new([-1isize], false));

        assert!(
            !over_rows.is_empty() && !over_columns.is_empty(),
            "{family}"
        );
        assert_ne!(over_rows, over_columns, "{family}");
    }
}

/// Attributes that do not decode keep the last-axis default instead of listing nothing.
#[test]
fn undecodable_attributes_keep_the_default_axis() {
    let fixture = matrix(1 << 14, 1);
    let default = labels("min", &fixture, &ReduceOptions::new([-1isize], false));
    let configs = enumerate_force_configs_with("min", 4, &fixture, &[]).expect("configs");

    let listed: Vec<String> = configs
        .into_iter()
        .filter(|config| config.available)
        .filter_map(|config| {
            config
                .configuration
                .map(|name| format!("{}:{name}:w{}", config.name, config.workers.unwrap_or(0)))
        })
        .collect();

    assert_eq!(listed, default);
}

#[test]
fn integer_extrema_candidates_emit_only_concrete_schedules_when_available() {
    let shape = vec![16, 4097];
    let bytes = (0..shape.iter().product::<usize>())
        .flat_map(|index| (index as i64 % 17 - 8).to_le_bytes())
        .collect();
    let base = StorageBase::typed("input", "i64", (shape.clone(), bytes));

    let tensor = FixtureTensor::new(
        "input",
        TensorLayout {
            shape,
            byte_strides: vec![4097 * 8, 8],
            byte_offset: 0,
        },
        TensorIdentity {
            base_id: "input".into(),
            leaf_id: None,
            view_recipe: ViewRecipe::Identity,
        },
    );

    let fixture = Fixture::new(vec![base], vec![tensor]);
    let host = train_station::runtime::CpuFeatures::detect();

    for family in [
        "min", "max", "argmin", "argmax", "min_dim", "max_dim", "min_all", "max_all",
    ] {
        let configs = enumerate_force_configs_with(
            family,
            4,
            &fixture,
            &ReduceOptions::new([-1isize], false).encode(),
        )
        .unwrap();

        assert!(
            configs
                .iter()
                .any(|config| config.name == format!("{family}_cpu_scalar"))
        );

        for (isa, available) in [("sse", host.sse2()), ("avx2", host.avx2() && host.fma())] {
            let name = if matches!(family, "min_dim" | "max_dim" | "min_all" | "max_all") {
                format!("{family}_int_cpu_{isa}")
            } else {
                format!("{family}_cpu_{isa}")
            };

            let selected: Vec<_> = configs
                .iter()
                .filter(|config| config.name == name)
                .collect();

            assert!(!selected.is_empty(), "{name}");
            assert!(selected.iter().all(|config| config.available == available));

            if available {
                assert!(
                    selected.iter().all(|config| config.configuration.is_some()),
                    "{name}"
                );
                assert!(
                    selected.iter().any(|config| config.workers == Some(1)),
                    "{name}"
                );
            } else {
                assert!(
                    selected.iter().all(|config| config.configuration.is_none()),
                    "{name}"
                );
            }
        }
    }
}
