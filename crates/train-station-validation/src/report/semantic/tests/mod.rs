//! Report ledger family selection and exact coverage regressions.

use super::*;

#[test]
fn gelu_tanh_alias_preserves_allowances_failures_and_required_checks() {
    let identity = "gelu/f32/cpu/0/gelu_cpu_scalar/special_values/accuracy_oracle+forward_values";
    let expected = [(identity.to_string(), vec!["accuracy_oracle".to_string()])];

    for case_identity in [identity.to_string(), legacy_identity(identity).unwrap()] {
        let tanh_identity = format!("{case_identity}/tanh");
        let mut obligations = HashMap::new();

        for (case, identity) in [("erf", case_identity.as_str()), ("tanh", &tanh_identity)] {
            obligations
                .entry(ledger_identity("gelu", identity))
                .or_insert_with(Vec::new)
                .push(case);
        }

        for status in ["pass", "inconclusive", "fail", "missing"] {
            let baseline = crate::report::parse_json(
                br#"{"check_id":"erf","check_kind":"accuracy_oracle","status":"pass"}"#,
            )
            .unwrap();
            let variant = crate::report::parse_json(
                format!(
                    "{{\"check_id\":\"tanh\",\"check_kind\":\"accuracy_oracle\",\"status\":\"{status}\",\"reason\":\"oracle-inconclusive rounding midpoint\"}}"
                )
                .as_bytes(),
            )
            .unwrap();

            let checks = if status == "missing" {
                HashMap::new()
            } else {
                HashMap::from([
                    ("erf", vec![object_of(&baseline).unwrap()]),
                    ("tanh", vec![object_of(&variant).unwrap()]),
                ])
            };

            let observed = RecordIndex {
                obligations: obligations.clone(),
                checks,
                ..Default::default()
            };

            let tally = tally_requirements(&expected, &observed, &HashSet::new()).unwrap();
            assert_eq!(tally.allowances, [u64::from(status == "inconclusive"), 0]);
            assert_eq!(
                tally.outcomes,
                match status {
                    "fail" => [0, 1, 0, 0, 0, 0, 0],
                    "missing" => [0, 0, 0, 0, 0, 0, 1],
                    _ => [1, 0, 0, 0, 0, 0, 0],
                }
            );

            let midpoint = u64::from(status == "inconclusive");
            let coverage = crate::report::parse_json(
                format!(
                    "{{\"required\":1,\"workspace_divergence\":0,\"passed\":{},\"failed\":{},\"unsupported\":0,\"skipped\":0,\"inconclusive\":0,\"harness_errors\":0,\"pending\":{},\"allowed_midpoint\":{midpoint},\"allowed_nonsmooth\":0}}",
                    tally.outcomes[0], tally.outcomes[1], tally.outcomes[6]
                )
                .as_bytes(),
            )
            .unwrap();

            verify_coverage(object_of(&coverage).unwrap(), (&expected, 0), &tally).unwrap();

            let mut fields = object_of(&coverage).unwrap().fields().to_vec();
            fields
                .iter_mut()
                .find(|(name, _)| name == "allowed_midpoint")
                .unwrap()
                .1 = JsonValue::Number(
                crate::report::JsonNumber::integer((midpoint + 1) as i64).unwrap(),
            );
            let wrong = JsonValue::object(fields).unwrap();
            assert!(verify_coverage(object_of(&wrong).unwrap(), (&expected, 0), &tally).is_err());
        }

        assert_eq!(ledger_identity("silu", &tanh_identity), tanh_identity);
        let forced = format!("{tanh_identity}/force/gelu_cpu_scalar@1.0.0");
        assert_eq!(ledger_identity("gelu", &forced), forced);
    }

    assert_eq!(ledger_identity("gelu", "other/tanh"), "other/tanh");
}

#[test]
#[ignore = "requires TS_T2E_SAVED_RUN and the recorded worker/library paths"]
fn saved_full_seed_verifies_the_gelu_variant_without_rewriting_raw_evidence() {
    let root = std::path::PathBuf::from(std::env::var_os("TS_T2E_SAVED_RUN").unwrap());
    let records =
        crate::report::bundle::load_records(&root.join("report.incomplete.jsonl")).unwrap();

    assert_eq!(
        records
            .iter()
            .filter(
                |record| string(object_of(record).unwrap(), "kind").unwrap() == "case_definition"
            )
            .count(),
        174_617
    );
    assert_eq!(
        records
            .iter()
            .filter(|record| {
                string(object_of(record).unwrap(), "kind").unwrap() == "validation_result"
                    && string(payload(record).unwrap(), "status").unwrap() == "fail"
            })
            .count(),
        42
    );

    let summary = payload(records.last().unwrap()).unwrap();
    let coverage = object_of(get(summary, "coverage").unwrap()).unwrap();
    assert_eq!(integer(coverage, "required").unwrap(), 182_763);
    assert_eq!(integer(coverage, "passed").unwrap(), 182_763);
    assert_eq!(integer(coverage, "allowed_midpoint").unwrap(), 2);

    crate::report::bundle::verify_records(&root, &records).unwrap();
    assert!(!root.join("report.jsonl").exists());
}

#[test]
fn shared_obligation_requires_every_fixture_to_pass() {
    let cases = ["baseline", "singleton", "boundary"];
    let obligations = HashMap::from([("shared", cases.to_vec())]);
    let expected = [("shared".into(), vec!["forward_values".into()])];

    for fault in [None, Some(0), Some(1), Some(2)] {
        let observations: Vec<_> = (0..3)
            .map(|index| {
                let status = if fault == Some(index) { "fail" } else { "pass" };
                super::super::parse_json(
                    format!(
                        "{{\"check_kind\":\"forward_values\",\"check_id\":\"check-{index}\",\"status\":\"{status}\"}}"
                    )
                    .as_bytes(),
                )
                .unwrap()
            })
            .collect();

        let checks = cases
            .iter()
            .zip(&observations)
            .map(|(&case, check)| (case, vec![object_of(check).unwrap()]))
            .collect();
        let index = RecordIndex {
            obligations: obligations.clone(),
            checks,
            ..Default::default()
        };

        let tally = tally_requirements(&expected, &index, &HashSet::new()).unwrap();
        assert_eq!(
            tally.outcomes,
            if fault.is_some() {
                [0, 1, 0, 0, 0, 0, 0]
            } else {
                [1, 0, 0, 0, 0, 0, 0]
            },
            "fault={fault:?}"
        );
    }
}

#[test]
fn empty_gap_check_cells_do_not_hide_malformed_required_rows() {
    let case =
        super::super::parse_json(br#"{"operation":"add","obligation_ids":["add/first"]}"#).unwrap();
    let cases = HashMap::from([("first", object_of(&case).unwrap())]);
    let header = "obligation_id family dtype device order path scenario kind reference checks\n";
    let required =
        "add/first add f32 cpu 0 scalar first supported_domain available forward_values\n";
    let gaps = "logical_and/gap logical_and u16 cpu 0 scalar native reference_gap unavailable \n\
        future/gap future f32 cpu 0 scalar future future_gap unavailable \n";
    let ledger = format!("{header}{required}{gaps}");

    let parsed = ledger_requirements(&ledger, &cases).unwrap();
    assert_eq!(
        parsed.requirements,
        vec![("add/first".into(), vec!["forward_values".into()])]
    );

    for kind in ["supported_domain", "workspace_divergence", "unknown"] {
        let malformed = format!("{header}add/first add f32 cpu 0 scalar first {kind} available \n");
        assert!(ledger_requirements(&malformed, &cases).is_err(), "{kind}");
    }
}

#[test]
fn graph_recipe_requires_the_whole_declared_ledger_family() {
    let case = super::super::parse_json(
        br#"{"operation":"graph_probe","obligation_ids":["higher_order/first"]}"#,
    )
    .unwrap();
    let cases = HashMap::from([("first", object_of(&case).unwrap())]);

    let ledger = "obligation_id family dtype device order path scenario kind reference checks\n\
        higher_order/first higher_order f32 cpu 2 functional first supported_domain available higher_order,analytic_identity\n\
        higher_order/missing higher_order f32 cpu 2 functional missing supported_domain available higher_order,analytic_identity\n\
        add/other add f32 cpu 0 scalar other supported_domain available forward_values\n";

    let required = ledger_requirements(ledger, &cases).unwrap();
    assert_eq!(required.requirements.len(), 2);
    assert_eq!(required.requirements[0].0, "higher_order/first");
    assert_eq!(required.requirements[1].0, "higher_order/missing");
    assert_eq!(required.requirements[1].1.len(), 2);

    assert!(ledger_requirements(ledger, &HashMap::new()).is_err());
}
#[test]
fn typed_recipe_keeps_missing_family_obligations_without_selecting_the_base_dtype() {
    let half = super::super::parse_json(
        br#"{"operation":"cumsum","obligation_ids":["cumsum_f16/first"]}"#,
    )
    .unwrap();
    let legacy =
        super::super::parse_json(br#"{"operation":"cumsum","obligation_ids":[]}"#).unwrap();
    let mut cases = HashMap::from([("first", object_of(&half).unwrap())]);

    let ledger = "obligation_id family dtype device order path scenario kind reference checks\n\
        cumsum_f16/first cumsum_f16 f16 cpu 1 scalar first supported_domain available vjp,gradient_state\n\
        cumsum_f16/missing cumsum_f16 f16 cpu 1 scalar missing supported_domain available vjp,gradient_state\n\
        cumsum/base cumsum f32 cpu 1 scalar base supported_domain available vjp,gradient_state\n";

    let parsed = ledger_requirements(ledger, &cases).unwrap();
    assert_eq!(parsed.requirements.len(), 2);
    assert_eq!(parsed.requirements[0].0, "cumsum_f16/first");
    assert_eq!(parsed.requirements[1].0, "cumsum_f16/missing");
    assert!(
        parsed
            .requirements
            .iter()
            .all(|(_, checks)| checks.len() == 2)
    );

    let tally = tally_requirements(
        &parsed.requirements,
        &RecordIndex::default(),
        &HashSet::new(),
    )
    .unwrap();
    assert_eq!(tally.outcomes, [0, 0, 0, 0, 0, 0, 4]);

    cases.insert("legacy", object_of(&legacy).unwrap());
    let with_base = ledger_requirements(ledger, &cases).unwrap();
    assert_eq!(with_base.requirements.len(), 3);
    assert_eq!(with_base.requirements[2].0, "cumsum/base");
}
