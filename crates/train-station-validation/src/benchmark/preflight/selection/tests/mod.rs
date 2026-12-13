use super::*;

fn inputs() -> PreflightRequest {
    let matrices = [crate::benchmark::preflight::catalog_path()];
    PreflightRequest {
        execute: false,
        matrices: matrices.into(),
        scopes: super::super::ALL_SCOPES.to_vec(),
        cases: vec![],
        output: PathBuf::new(),
        candidate: PathBuf::new(),
        reference: PathBuf::new(),
        python: PathBuf::new(),
        wheel: PathBuf::new(),
        workload_fixtures: None,
    }
}

#[test]
fn catalog_lists_large_experiments_cuda_and_external_lifecycles_without_admission() {
    let inputs = inputs();
    let matrix = Matrix::read(&inputs.matrices).unwrap();
    let census = resolve::resolve_into(
        (&inputs, &matrix),
        &HardwareProfile::detect(),
        Census::catalog(),
    )
    .unwrap();
    assert!(
        census
            .unresolved
            .keys()
            .all(|id| !id.starts_with("resolver:") && !id.starts_with("unfrozen:")),
        "{:?}",
        census.unresolved
    );
    assert!(
        census
            .rows
            .values()
            .all(|row| row.payload_sha256.is_empty() && !row.admitted)
    );
    assert!(
        census
            .rows
            .values()
            .any(|row| { row.force == "arm-stream-store" && row.case_id.contains("-n16777216-") })
    );
    assert!(
        census
            .rows
            .values()
            .any(|row| row.aliases.contains("panel-training-epochs"))
    );
    assert!(census.rows.iter().any(|(key, row)| {
        row.backend == "cuda:0"
            && census
                .catalog_disposition(key, row)
                .starts_with("conditional")
    }));
    assert!(census.unresolved.contains_key("workload-compositions"));

    let mut output = Vec::new();
    write::catalog(&mut output, &census, (&inputs, Some(1), Some("cuda:0"))).unwrap();
    let output = String::from_utf8(output).unwrap();
    assert_eq!(output.lines().skip(1).count(), 11);
    assert!(
        output
            .lines()
            .skip(1)
            .all(|row| row.contains("\t1\tcuda:0\t"))
    );
}

#[test]
fn exact_resolution_does_not_accept_a_prefix_or_mismatched_ticket() {
    let inputs = inputs();
    let matrix = Matrix::read(&inputs.matrices).unwrap();
    let hardware = HardwareProfile::detect();
    let mut cell = ExactCell {
        case_id: "add_f64-tiny-serial".into(),
        scope: TimingScope::ForwardWarm,
        workers: 1,
    };
    let (census, request) = resolve_exact((&inputs, &matrix), &hardware, &cell).unwrap();
    assert_eq!(census.rows.len(), 1);
    assert!(!census.rows.values().next().unwrap().admitted);
    assert!(cell.matches(request.case_id(), request.timing().unwrap()));
    for (case_id, workers) in [("add_f64-tiny", 1), ("add_f64-tiny-serial", 123)] {
        cell.case_id = case_id.into();
        cell.workers = workers;
        let error = resolve_exact((&inputs, &matrix), &hardware, &cell)
            .err()
            .unwrap();
        assert!(
            error.message().contains("no exact benchmark cell"),
            "{error}"
        );
    }

    cell.case_id = "trial-shell-trial-arm-shell-on-workload-deferred-chain-n16-length1-fusionfalse-forward_warm-caller-only-w1".into();
    cell.workers = 1;
    let (_, request) = resolve_exact((&inputs, &matrix), &hardware, &cell).unwrap();
    assert_eq!(request.force_path().unwrap().name(), "arm-shell-on");
    assert!(!request.fixture().is_empty());
    cell.scope = TimingScope::ForwardCold;
    assert!(resolve_exact((&inputs, &matrix), &hardware, &cell).is_err());
}

#[test]
fn exact_resolution_checks_late_producers_and_unions_only_identical_aliases() {
    let cell = ExactCell {
        case_id: "selected".into(),
        scope: TimingScope::ForwardWarm,
        workers: 1,
    };
    let ticket = TimingTicket::new(cell.scope, 1, cell.workers);
    let request = |attributes| {
        CaseRequest::new("selected", ("add", "1.0.0"), (attributes, vec![])).with_timing(ticket)
    };
    let mut census = Census::exact(cell.clone());
    census.insert(&request(vec![]), "first").unwrap();
    census.insert(&request(vec![]), "identical").unwrap();
    assert_eq!(census.rows.values().next().unwrap().aliases.len(), 2);

    let error = census.insert(&request(vec![1]), "conflicting").unwrap_err();
    assert!(error.message().contains("conflicting frozen payload"));
    census
        .unresolved
        .insert("resolver:late".into(), error.to_string());
    assert!(census.take_exact(&cell).is_err());
}
