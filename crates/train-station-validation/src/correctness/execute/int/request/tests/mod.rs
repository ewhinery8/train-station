use super::forward_request;
use crate::correctness::cases_catalog::{host_has_feature, registered_kernel_paths};
use crate::correctness::{dtype_int, seed_cases_for};

#[test]
fn forced_integer_candidates_resolve_actual_boundary_tail_and_offset_schedules() {
    for family in [
        "abs_int",
        "neg_int",
        "sign_int",
        "square_int",
        "relu_int",
        "clamp_int",
        "maximum_int",
        "minimum_int",
        "min_int",
        "max_int",
        "argmin_int",
        "argmax_int",
        "min_dim_int",
        "max_dim_int",
        "min_all_int",
        "max_all_int",
    ] {
        let cases = seed_cases_for(family, true).unwrap();
        let mut configured = 0;
        let mut offset = 0;
        let mut tail = 0;
        let mut small = 0;

        for case in cases.iter().filter(|case| !case.gap) {
            let Some((kernel, _)) = &case.force_path else {
                continue;
            };
            if !matches!(kernel.rsplit('_').next(), Some("sse" | "avx2")) {
                continue;
            }
            let request = forward_request(case).unwrap();
            let forced = request.force_path().unwrap();
            let schedule = forced.configuration().expect("force-only schedule");
            assert_eq!(forced.workers(), Some(1));
            assert!(
                dtype_int::force_configs(case).iter().any(|configuration| {
                    configuration.name == *kernel
                        && configuration.available
                        && configuration.configuration.as_deref() == Some(schedule)
                        && configuration.workers == Some(1)
                }),
                "{}",
                case.case_id
            );

            configured += 1;
            offset += usize::from(case.scenario.ends_with("_offset"));
            tail += usize::from(case.scenario.contains("_tail_"));
            small += usize::from(case.fixture.tensors()[0].shape().iter().product::<usize>() <= 17);
        }

        assert!(
            configured > 0 && offset > 0 && tail > 0 && small > 0,
            "{family}"
        );
    }
}

#[test]
fn absent_integer_candidate_isas_keep_gap_cases_instead_of_requests() {
    for family in [
        "abs_int",
        "neg_int",
        "sign_int",
        "square_int",
        "relu_int",
        "clamp_int",
        "maximum_int",
        "minimum_int",
    ] {
        let paths = registered_kernel_paths(family).unwrap();
        let cases = seed_cases_for(family, true).unwrap();

        for path in paths
            .iter()
            .filter(|path| !host_has_feature(path.feature.as_deref()))
        {
            let forced: Vec<_> = cases
                .iter()
                .filter(|case| {
                    case.force_path
                        .as_ref()
                        .is_some_and(|(name, _)| name == &path.name)
                })
                .collect();
            assert!(!forced.is_empty(), "{}", path.name);
            assert!(forced.iter().all(|case| case.gap), "{}", path.name);
        }
    }
}
