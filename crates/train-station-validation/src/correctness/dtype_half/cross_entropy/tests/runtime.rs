//! The half class-loss catalog keeps its index and probability shape populations.

use crate::correctness::seed_cases_for;

fn half_cases() -> Vec<crate::correctness::SeedCase> {
    let cases: Vec<_> = seed_cases_for("cross_entropy", true)
        .unwrap()
        .into_iter()
        .filter(|case| case.scenario.starts_with("half_") && !case.gap)
        .collect();

    // Twelve original fixtures and 36 shape fixtures, two dtypes and both derivative orders.
    let boundary = 2 * 2;
    let baseline = (12 + 36) * 2 * 2 + boundary;
    let available = crate::correctness::cases_catalog::registered_kernel_paths("cross_entropy")
        .unwrap()
        .iter()
        .filter(|path| crate::correctness::cases_catalog::host_has_feature(path.feature.as_deref()))
        .count();

    assert_eq!(
        cases
            .iter()
            .filter(|case| case.force_path.is_none())
            .count(),
        baseline
    );
    assert_eq!(cases.len(), baseline * (1 + available));
    assert_eq!(
        cases.iter().map(|case| case.checks.len()).sum::<usize>(),
        baseline * (4 + 5 * available)
    );

    cases
}

#[test]
fn half_class_loss_catalog_keeps_index_and_probability_shape_populations() {
    let cases = half_cases();
    let baseline: Vec<_> = cases
        .iter()
        .filter(|case| case.force_path.is_none())
        .collect();

    for prefix in ["_shape_index_", "_form_probability_weight_"] {
        assert_eq!(
            baseline
                .iter()
                .filter(|case| case.scenario.contains(prefix)
                    && !case.scenario.contains("_mean_three_rows_"))
                .count(),
            18 * 2 * 2
        );
    }

    assert_eq!(
        baseline
            .iter()
            .filter(|case| case.scenario.contains("_mean_three_rows_"))
            .count(),
        2 * 2
    );

    for case in baseline {
        let probability = case.scenario.contains("_form_probability_weight_");
        assert_eq!(
            case.fixture.tensors().len(),
            if probability { 3 } else { 2 }
        );
        for (slot, tensor) in case.fixture.tensors().iter().enumerate() {
            assert_eq!(tensor.leaf_id().is_some(), slot == 0 || probability);
        }
    }
}
