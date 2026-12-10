use super::Census;
use crate::worker::{CaseRequest, TimingPattern, TimingScope, TimingTicket};

#[test]
fn census_unions_real_aliases_rejects_changed_bytes_and_counts_unselected_rows() {
    let request = CaseRequest::new("add-tiny", ("add", "1.0.0"), (vec![], vec![]))
        .with_timing(TimingTicket::new(TimingScope::ForwardWarm, 1, 1));
    let mut census = Census::default();
    census.insert(&request, "family-add").unwrap();
    census.insert(&request, "literal-control").unwrap();
    assert_eq!(census.rows.len(), 1);
    assert_eq!(census.alias_entries, 1);
    let changed = CaseRequest::new("add-tiny", ("add", "1.0.0"), (vec![], vec![1]))
        .with_timing(request.timing().unwrap());
    assert!(census.insert(&changed, "changed-lifecycle").is_err());
    let row = census.rows.values().next().unwrap();
    assert!(Census::selected(row, &[TimingScope::ForwardWarm], &[]));
    assert!(!Census::selected(row, &[TimingScope::BackwardOnly], &[]));
    assert!(!Census::selected(
        row,
        &[TimingScope::ForwardWarm],
        &["mul-".into()]
    ));
}

#[test]
fn quick_census_skips_unselected_decode_but_keeps_selected_derived_rows() {
    let scope = TimingScope::BackwardOnly;
    let binding = ("trial-conv-pack", "trial", "arm-conv-pack-run");
    let source = CaseRequest::new("conv2d-source", ("conv2d", "1.0.0"), (vec![], vec![]))
        .with_timing(
            TimingTicket::new(scope, 1, 1)
                .with_tracking(1)
                .with_pattern(TimingPattern::ConvChannelsLast),
        );
    let derived = super::super::experiment::requests::bind(&source, binding);
    let malformed = CaseRequest::new("unrelated", ("add", "1.0.0"), (vec![], b"TSPF".to_vec()))
        .with_timing(TimingTicket::new(scope, 1, 1));
    let mut subset = Census {
        subset: Some((vec![scope], vec![derived.case_id().into()])),
        ..Census::default()
    };
    subset.insert(&malformed, "literal-arithmetic").unwrap();
    subset.insert(&source, "workload-conv-layouts").unwrap();
    subset
        .insert(
            &source
                .clone()
                .with_timing(TimingTicket::new(TimingScope::ForwardWarm, 1, 1)),
            "workload-conv-layouts",
        )
        .unwrap();
    let mut full = Census::default();
    assert!(full.insert(&malformed, "literal-arithmetic").is_err());
    full.insert(&source, "workload-conv-layouts").unwrap();

    assert!(full.rows.len() > 1);
    assert_eq!(subset.rows.len(), 1);
    let (key, row) = subset.rows.first_key_value().unwrap();
    assert_eq!(row.case_id, derived.case_id());
    assert_eq!(row.force, binding.2);
    assert_eq!(row.payload_sha256, full.rows[key].payload_sha256);
    assert_eq!(row.aliases, full.rows[key].aliases);
}
