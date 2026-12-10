//! The half normalization catalog keeps every typed vector identity.

use crate::correctness::seed_cases_for;

#[cfg(feature = "libtorch-reference")]
mod raw_probe;

fn half_cases(family: &str) -> Vec<crate::correctness::SeedCase> {
    let cases: Vec<_> = seed_cases_for(family, true)
        .unwrap()
        .into_iter()
        .filter(|case| {
            case.scenario.starts_with("half_")
                && !super::super::mixed::is_mixed(&case.scenario)
                && !case.gap
                && (case.derivative_order == 1
                    || (family == "layer_norm" && case.scenario == "half_bf16_large_constant"))
        })
        .collect();

    let base = if family == "rms_norm" { 30 } else { 31 };
    let paths =
        crate::correctness::cases_catalog::registered_kernel_paths(&format!("{family}_f64"))
            .unwrap();
    let available = paths
        .iter()
        .filter(|path| crate::correctness::cases_catalog::host_has_feature(path.feature.as_deref()))
        .count();

    assert_eq!(cases.len(), base * (1 + available));
    assert_eq!(
        cases.iter().map(|case| case.checks.len()).sum::<usize>(),
        base * (4 + 5 * available)
    );

    cases
}

#[test]
fn half_normalization_catalog_keeps_every_typed_vector_identity() {
    for family in ["layer_norm", "rms_norm"] {
        let cases = half_cases(family);
        let base = cases
            .iter()
            .filter(|case| case.force_path.is_none())
            .count();

        for path in
            crate::correctness::cases_catalog::registered_kernel_paths(&format!("{family}_f64"))
                .unwrap()
        {
            if !crate::correctness::cases_catalog::host_has_feature(path.feature.as_deref()) {
                continue;
            }

            let name = path.name;
            assert_eq!(
                cases
                    .iter()
                    .filter(|case| {
                        case.force_path
                            .as_ref()
                            .is_some_and(|(path, version)| path == &name && version == "1.0.0")
                    })
                    .count(),
                base
            );
        }
    }
}
