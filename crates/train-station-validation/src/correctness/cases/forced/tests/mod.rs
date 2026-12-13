pub(super) mod scalar_sum;

#[test]
fn cast_forcing_keeps_typed_seed_identity_and_excludes_ineligible_pairs() {
    let cases = crate::correctness::cases::seed_cases_for("cast_int", true).unwrap();
    let gradients: Vec<_> = cases
        .iter()
        .filter(|case| case.derivative_order == 1)
        .collect();
    assert_eq!(gradients.len(), 2040);
    assert!(gradients.iter().all(|case| case.force_path.is_none()));

    let mut sse = 0;
    let mut avx2 = 0;
    for case in cases.iter().filter(|case| case.derivative_order == 0) {
        let Some((name, _)) = &case.force_path else {
            continue;
        };
        let dtype = case.fixture.bases()[0].dtype();
        let code = u32::from_le_bytes(case.attributes[..4].try_into().unwrap());
        let target = crate::fixture::FixtureDtype::coded(code).unwrap().name;

        if name == "cast_cpu_sse" {
            assert_eq!(dtype, "i32");
            assert!(matches!(target, "f32" | "f64"));
            sse += 1;
        }

        if name == "cast_cpu_avx2" {
            assert_ne!(dtype, target);
            assert!(!matches!(dtype, "f64" | "c64" | "c128" | "i128" | "u128"));
            assert!(!matches!(target, "bool" | "c64" | "c128" | "i128" | "u128"));
            avx2 += 1;
        }
    }

    assert!(sse > 0);
    assert!(avx2 > 0);
}

#[test]
fn real_linear_forcing_and_invariance_keep_complex_only_kernels_separate() {
    use crate::correctness::cases_catalog::{
        registered_complex_kernel_paths, registered_kernel_paths,
    };
    use crate::correctness::oracle::enumerate_force_configs_with;

    let complex = registered_complex_kernel_paths("linear").unwrap();
    assert!(complex.iter().any(|path| path.name == "linear_complex_cpu"));
    assert!(
        complex
            .iter()
            .all(|path| path.domain == train_station::kernel::KernelDomain::Complex)
    );

    let real = registered_kernel_paths("linear").unwrap();
    assert!(!real.is_empty());
    assert!(
        real.iter()
            .all(|path| path.domain != train_station::kernel::KernelDomain::Complex)
    );

    let cases = crate::correctness::seed_cases_for("linear", true).unwrap();
    assert!(cases.iter().any(|case| case.force_path.is_some()));

    for case in &cases {
        if let Some((name, _)) = &case.force_path {
            assert!(
                complex.iter().all(|path| path.name != *name),
                "{}",
                case.case_id
            );
        }
    }

    let prototype = cases
        .iter()
        .find(|case| case.case_id == "linear-matrix-0")
        .unwrap();
    let configurations =
        enumerate_force_configs_with("linear", 4, &prototype.fixture, &prototype.attributes)
            .unwrap();
    assert!(!configurations.is_empty());
    assert!(
        configurations
            .iter()
            .all(|configuration| complex.iter().all(|path| path.name != configuration.name))
    );
}
