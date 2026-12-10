use train_station::CpuFeatures;

use super::super::{CaseRequest, candidate_runtime};

#[test]
fn forced_validation_opts_in_while_automatic_keeps_the_default_feature_policy() {
    let request = CaseRequest::new("e3-policy", ("add", "1.0.0"), (vec![], vec![]));
    let automatic = candidate_runtime(&request).unwrap();
    assert_eq!(
        automatic.cpu_features(),
        CpuFeatures::detect().with_avx512f(false)
    );

    let forced = candidate_runtime(&request.with_force_path("add_cpu_avx512", "1.0.0")).unwrap();
    assert_eq!(forced.cpu_features(), CpuFeatures::detect());

    let scheduled = candidate_runtime(
        &CaseRequest::new("e3-policy-schedule", ("add", "1.0.0"), (vec![], vec![]))
            .with_force_schedule(("add_cpu_avx512", "1.0.0"), ("serial", 1)),
    )
    .unwrap();
    assert_eq!(scheduled.cpu_features(), CpuFeatures::detect());
}
