use std::path::{Path, PathBuf};
use std::time::{SystemTime, UNIX_EPOCH};

use crate::correctness::artifacts::ArtifactBinder;
use crate::correctness::cases::{
    SeedCase, copy_public, dtype_arg, join_typed, scatter_typed, seed_cases_for, selection_typed,
    set_index_typed, tracked_views, where_typed,
};
use crate::correctness::gather_mask_matrix::masked_scenarios;
use crate::correctness::report::{ReportProvenance, ReportWriter};
use crate::report::{JsonValue, ReportFile, parse_json, validate_jsonl_record_schema, write_json};
use crate::worker::EncodedTensor;

#[test]
fn typed_fill_backward_seeds_include_empty_cotangents_and_roundtrip_exactly() {
    let root = temporary_directory();
    let mut writer = writer(&root);
    let mut count = 0;
    for scenario in crate::correctness::construction::constant_scenarios()
        .into_iter()
        .filter(|scenario| scenario.gradient)
    {
        let case = public_case("fill", &scenario.name(), 1);
        let expected = scenario.seed();
        assert_eq!(super::scenario_seed(&case), Some(expected.clone()));

        writer.write_case(&case).unwrap();
        let record = last_record(&root);
        let payload = record.as_object().unwrap().get("payload").unwrap();
        let seed = payload.as_object().unwrap().get("seed_fixture").unwrap();
        let seed = seed.as_object().unwrap();
        let path = seed.get("path").unwrap().as_str().unwrap();
        assert_eq!(std::fs::read(root.join(path)).unwrap(), expected.bytes());
        assert_backward_null_rejected(&record);

        let mut wrong_version = case.clone();
        wrong_version.contract = crate::OperationContract::new("fill", "1.0.0");
        assert!(super::scenario_seed(&wrong_version).is_none());
        count += 1;
    }

    assert_eq!(count, 6 * 3);

    drop(writer);
    std::fs::remove_dir_all(root).unwrap();
}

#[test]
fn synthesized_backward_seeds_roundtrip_with_exact_executor_bytes() {
    let root = temporary_directory();
    let mut writer = writer(&root);
    for (family, scenario, expected) in backward_samples() {
        let case = public_case(family, &scenario, 1);
        assert!(case.seed.is_none() && case.seed_wide.is_none());

        writer.write_case(&case).unwrap();
        let record = last_record(&root);
        let payload = record.as_object().unwrap().get("payload").unwrap();
        let seed = payload.as_object().unwrap().get("seed_fixture").unwrap();
        let relative = seed
            .as_object()
            .unwrap()
            .get("path")
            .unwrap()
            .as_str()
            .unwrap();

        assert_eq!(
            std::fs::read(root.join(relative)).unwrap(),
            expected.bytes(),
            "{}",
            case.case_id
        );
        assert_backward_null_rejected(&record);
    }

    let scenario = dtype_arg::scenarios("sum_dims_with_dtype")
        .into_iter()
        .find(|scenario| !scenario.gradient && scenario.layout == "tail")
        .unwrap();
    let forward = public_case(scenario.family(), &scenario.name(), 0);
    writer.write_case(&forward).unwrap();

    let record = last_record(&root);
    let payload = record.as_object().unwrap().get("payload").unwrap();

    assert_eq!(
        payload.as_object().unwrap().get("seed_fixture"),
        Some(&JsonValue::Null)
    );
    assert!(
        !root
            .join(format!("cases/{}/seed.bin", forward.case_id))
            .exists()
    );

    drop(writer);
    std::fs::remove_dir_all(root).unwrap();
}

#[test]
fn synthesized_seeds_require_the_actual_backward_scenario() {
    let scenario = dtype_arg::scenarios("sum_dims_with_dtype")
        .into_iter()
        .find(|scenario| scenario.gradient)
        .unwrap();
    let case = public_case(scenario.family(), &scenario.name(), 1);
    assert!(super::scenario_seed(&case).is_some());

    for mismatch in 0..9 {
        let mut changed = case.clone();
        match mismatch {
            0 => changed.derivative_order = 0,
            1 => changed.derivative_order = 2,
            2 => changed.family = "sum_dims".into(),
            3 => changed.scenario.push_str("_unknown"),
            4 => changed.attributes.clear(),
            5 => changed.fixture = crate::Fixture::new(Vec::new(), Vec::new()),
            6 => changed.force_path = Some(("forced".into(), "1.0.0".into())),
            7 => changed.expected_error = true,
            _ => changed.expected_error_kind = Some(train_station::ErrorKind::Shape),
        }

        assert!(super::scenario_seed(&changed).is_none(), "{mismatch}");
    }

    let forward = dtype_arg::scenarios("sum_dims_with_dtype")
        .into_iter()
        .find(|scenario| !scenario.gradient && scenario.layout == "tail")
        .unwrap();
    let mut mislabeled = public_case(forward.family(), &forward.name(), 0);
    mislabeled.derivative_order = 1;
    assert!(super::scenario_seed(&mislabeled).is_none());
}

fn backward_samples() -> Vec<(&'static str, String, EncodedTensor)> {
    let dtype = dtype_arg::scenarios("sum_dims_with_dtype")
        .into_iter()
        .find(|scenario| {
            scenario.gradient
                && scenario.input == "f32"
                && scenario.output == "f64"
                && scenario.layout == "tail"
        })
        .unwrap();

    assert_eq!(dtype.name(), "dtype_arg_f32_to_f64_tail_1");
    let wide_seed = dtype.seed();
    assert_eq!(wide_seed.bytes().len(), 24);
    assert_eq!(
        wide_seed.bytes(),
        [-0.5f64, 0.25, 1.0].map(f64::to_le_bytes).concat()
    );

    let narrow = dtype_arg::scenarios("sum_dims_with_dtype")
        .into_iter()
        .find(|scenario| {
            scenario.gradient
                && scenario.input == "f16"
                && scenario.output == "f32"
                && scenario.layout == "tail"
        })
        .unwrap();

    assert_eq!(narrow.name(), "dtype_arg_f16_to_f32_tail_1");
    let narrow_seed = narrow.seed();
    assert_eq!(narrow_seed.bytes().len(), 12);
    assert_eq!(
        narrow_seed.bytes(),
        [-0.5f32, 0.25, 1.0].map(f32::to_le_bytes).concat()
    );

    let condition = where_typed::scenarios()
        .into_iter()
        .find(|scenario| scenario.gradient && !scenario.seed().bytes().is_empty())
        .unwrap();
    let join = join_typed::scenarios("stack_host")
        .into_iter()
        .find(|scenario| !scenario.seed().bytes().is_empty())
        .unwrap();
    let view = tracked_views::scenarios("select")
        .into_iter()
        .find(|scenario| scenario.orders().contains(&1) && !scenario.seed().bytes().is_empty())
        .unwrap();
    let iteration = tracked_views::scenarios("iter_axis")
        .into_iter()
        .find(|scenario| scenario.dtype == "c128" && scenario.name.ends_with("tail"))
        .unwrap();
    let masked = masked_scenarios("masked_select")
        .into_iter()
        .find(|scenario| scenario.gradient() && !scenario.seed().bytes().is_empty())
        .unwrap();
    let selection = selection_typed::scenarios("gather")
        .into_iter()
        .find(|scenario| scenario.gradient && !scenario.seed().bytes().is_empty())
        .unwrap();
    let assignment = set_index_typed::scenarios()
        .into_iter()
        .find(|scenario| !scenario.seed().bytes().is_empty())
        .unwrap();
    let scatter = scatter_typed::typed_scenarios("scatter")
        .into_iter()
        .find(|scenario| scenario.gradient && !scenario.seed().bytes().is_empty())
        .unwrap();
    let copy = copy_public::scenarios()
        .into_iter()
        .find(|scenario| scenario.gradient && !scenario.seed().bytes().is_empty())
        .unwrap();

    vec![
        (dtype.family(), dtype.name(), wide_seed),
        (narrow.family(), narrow.name(), narrow_seed),
        ("where_cond", condition.name(), condition.seed()),
        ("stack_host", join.name.clone(), join.seed()),
        ("select", view.name.clone(), view.seed()),
        ("iter_axis", iteration.name.clone(), iteration.seed()),
        ("masked_select", masked.name(), masked.seed()),
        ("gather", selection.name.clone(), selection.seed()),
        ("set_index", assignment.name.clone(), assignment.seed()),
        ("scatter", scatter.name(), scatter.seed()),
        (copy_public::FAMILY, copy.name.clone(), copy.seed()),
    ]
}

fn public_case(family: &str, scenario: &str, derivative_order: u32) -> SeedCase {
    seed_cases_for(family, false)
        .unwrap()
        .into_iter()
        .find(|case| case.scenario == scenario && case.derivative_order == derivative_order)
        .unwrap()
}

fn temporary_directory() -> PathBuf {
    let stamp = SystemTime::now().duration_since(UNIX_EPOCH).unwrap();
    std::env::temp_dir().join(format!(
        "train-station-synthesized-seed-report-{}-{}",
        std::process::id(),
        stamp.as_nanos()
    ))
}

fn writer(root: &Path) -> ReportWriter {
    ReportWriter {
        run_id: "synthesized-seed-report".into(),
        provenance: ReportProvenance {
            profile_id: "cpu-strict".into(),
            candidate: std::env::current_exe().unwrap(),
            reference: None,
            oracle_complete: true,
        },
        artifacts: ArtifactBinder::new(root.to_owned()).unwrap(),
        sequence: 0,
        file: ReportFile::create(root).unwrap(),
        reconciliation: Default::default(),
    }
}

fn last_record(root: &Path) -> JsonValue {
    let bytes = std::fs::read(root.join("report.incomplete.jsonl")).unwrap();
    let line = bytes
        .split(|&byte| byte == b'\n')
        .rfind(|line| !line.is_empty())
        .unwrap();

    validate_jsonl_record_schema(line).unwrap();
    let record = parse_json(line).unwrap();
    let mut encoded = Vec::new();
    write_json(&record, &mut encoded).unwrap();
    validate_jsonl_record_schema(&encoded).unwrap();
    assert_eq!(parse_json(&encoded).unwrap(), record);

    record
}

fn assert_backward_null_rejected(record: &JsonValue) {
    let payload = record.as_object().unwrap().get("payload").unwrap();

    let fields = payload
        .as_object()
        .unwrap()
        .fields()
        .iter()
        .map(|(name, value)| {
            let value = if name == "seed_fixture" {
                JsonValue::Null
            } else {
                value.clone()
            };
            (name.clone(), value)
        })
        .collect();
    let changed_payload = JsonValue::object(fields).unwrap();

    let fields = record
        .as_object()
        .unwrap()
        .fields()
        .iter()
        .map(|(name, value)| {
            let value = if name == "payload" {
                &changed_payload
            } else {
                value
            };
            (name.clone(), value.clone())
        })
        .collect();

    let mut encoded = Vec::new();
    write_json(&JsonValue::object(fields).unwrap(), &mut encoded).unwrap();
    assert!(validate_jsonl_record_schema(&encoded).is_err());
}
