use super::{EXPERIMENTS, admit, controls};
use crate::benchmark::preflight::census::Census;
use crate::benchmark::preflight::matrix::{Definition, Matrix};
use crate::worker::{CaseRequest, TimingScope, TimingTicket};

#[test]
fn experiment_admission_rejects_an_incumbent_even_when_renamed_as_a_trial() {
    let definition = Definition {
        id: "trial-shell".into(),
        selector: "definition:workload-linear-bias".into(),
        case_filter: "trial-shell-".into(),
        layout_dtype: "f32".into(),
        residency: "cpu->cpu".into(),
        lifecycle: "construct-through-drop".into(),
        source: "crates/train-station/src/execution/dispatch/mod.rs::deferred_recipe".into(),
        references: vec!["workload-linear-bias".into()],
    };
    let mut census = Census::default();

    for id in ["workload-linear-bias-control", "trial-shell-trial-fake"] {
        let request = CaseRequest::new(id, ("linear", "1.0.0"), (vec![], vec![]))
            .with_timing(TimingTicket::new(TimingScope::ForwardWarm, 1, 1));
        census.insert(&request, "workload-linear-bias").unwrap();
    }
    let controls = controls(&definition, &census);
    assert_eq!(controls.len(), 1);
    assert_eq!(controls[0].case_id, "workload-linear-bias-control");

    let matrix = Matrix {
        definitions: vec![definition],
        files: vec![],
    };
    admit(&matrix, &mut census);

    assert!(census.unresolved["trial-shell"].contains("no independently admitted"));
    assert!(census.rows.values().all(|row| !row.completed));
}

#[test]
fn experiment_inventory_covers_the_seventeen_frozen_trials_without_construction() {
    let matrix = Matrix::read(&[crate::benchmark::preflight::catalog_path()]).unwrap();

    let mut census = Census::default();
    admit(&matrix, &mut census);

    assert_eq!(census.unresolved.len(), 17);
    for id in EXPERIMENTS {
        assert!(census.unresolved.contains_key(id), "{id}");
    }

    assert!(!census.unresolved.contains_key("trial-ingest-fill"));
}
