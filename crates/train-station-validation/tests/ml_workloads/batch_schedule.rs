//! A changing batch schedule uses the established native and independent trajectory budgets.

use train_station_examples::layers::Activation;
use train_station_validation::ml_workload::{Workload, WorkloadSpec};

#[test]
fn changing_batches_match_native_and_independent_state_through_four_updates() {
    let mut body = super::rows::mlp(Activation::Relu, Vec::new());
    body.update_batches = vec![5, 3, 5, 1];
    let row = super::rows::network_row("b3_mlp_changing_batches", Workload::Mlp(body));

    let mut harness = super::Harness::new();
    let prepared = [super::prepare(&mut harness, row)];

    let factors = super::calibrate(&prepared);
    assert!(factors.values().all(|&factor| factor == super::A_PRIORI_C));

    let (mut failures, packs) = super::candidate_phase(&mut harness, &prepared, &factors);
    failures.extend(super::adaptive::check(&prepared, &packs));
    assert!(failures.is_empty(), "{failures:?}");

    let spec: &WorkloadSpec = &prepared[0].row.spec;
    let mut wrong = spec.clone();
    let Workload::Mlp(body) = &mut wrong.workload else {
        unreachable!()
    };
    body.update_batches.swap(0, 3);
    let outcome = super::execute(
        &mut harness.candidate,
        "b3_wrong_batch_lifecycle",
        (&wrong, &prepared[0].data),
    );
    assert!(matches!(outcome, super::Outcome::Failed { .. }));
}
