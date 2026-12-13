#[test]
fn typed_normalization_paths_stay_with_the_wide_dtype_catalog() {
    for family in ["layer_norm", "rms_norm"] {
        let real = super::registered_kernel_paths(family).unwrap();
        let wide = super::registered_kernel_paths(&format!("{family}_f64")).unwrap();
        for suffix in ["", "_sse", "_avx2", "_avx512"] {
            let name = format!("{family}_cpu_typed{suffix}");
            assert!(real.iter().all(|path| path.name != name));
            assert!(wide.iter().any(|path| path.name == name));
        }
    }
}

#[test]
fn bmm_complex_kernel_is_separate_from_real_forced_paths() {
    let real = super::registered_kernel_paths("bmm").unwrap();
    assert!(real.iter().any(|path| path.name == "bmm_cpu_scalar"));
    assert!(real.iter().all(|path| path.name != "bmm_complex_cpu"));
    let complex = super::registered_complex_kernel_paths("bmm").unwrap();
    assert!(complex.iter().any(|path| path.name == "bmm_complex_cpu"));
    assert!(complex.iter().all(|path| path.name != "bmm_cpu_scalar"));
}

#[test]
fn predicate_forcing_separates_f32_integer_and_wide_float_operands() {
    for family in ["isnan", "isinf", "isfinite"] {
        let wide = format!("{family}_wide_cpu");
        let cases = crate::correctness::seed_cases_for(family, true).unwrap();

        for case in &cases {
            if case
                .force_path
                .as_ref()
                .is_some_and(|(name, _)| name == &wide)
            {
                assert!(
                    matches!(case.fixture.bases()[0].dtype(), "f64" | "f16" | "bf16"),
                    "{}",
                    case.case_id
                );
            }
        }

        assert!(
            super::registered_float_paths(family)
                .unwrap()
                .iter()
                .any(|path| path.name == wide)
        );

        // Wide predicate rows retain their logical scalar ledger identity; their
        // actual operand dtype selects the separate wide or complex kernel.
        for dtype in ["f64", "f16", "bf16", "c64", "c128"] {
            assert!(
                cases.iter().any(|case| {
                    case.fixture.bases()[0].dtype() == dtype
                        && case.scenario.starts_with("wide_predicate_")
                }),
                "{family}/{dtype} lost its wide predicate fixture"
            );
        }

        assert!(
            cases
                .iter()
                .any(|case| case.fixture.bases()[0].dtype() == "f32" && case.force_path.is_some())
        );

        let integers = crate::correctness::seed_cases_for(&format!("{family}_int"), true).unwrap();
        assert!(!integers.is_empty());
        assert!(integers.iter().any(|case| case.force_path.is_some()));
        assert!(integers.iter().all(|case| {
            case.force_path
                .as_ref()
                .is_none_or(|(name, _)| name != &wide)
        }));
    }
}
