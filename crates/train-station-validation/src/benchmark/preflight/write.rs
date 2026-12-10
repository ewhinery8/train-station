use std::collections::BTreeSet;
use std::io::{BufWriter, Write};
use std::path::Path;

use train_station::HardwareProfile;

use super::census::{Census, digest};
use super::matrix::Matrix;
use super::{PreflightRequest, io_error};
use crate::ValidationError;
use crate::report::{JsonNumber, JsonValue, write_json};
use crate::worker::file_sha256;

pub(super) fn catalog(
    output: &mut impl Write,
    census: &Census,
    (request, workers, backend): (&PreflightRequest, Option<u32>, Option<&str>),
) -> Result<(), ValidationError> {
    writeln!(
        output,
        "case_id\tscope\trequested_workers\tbackend\toperation\tforce\torigin_aliases\tdisposition"
    )
    .map_err(io_error)?;
    for (key, row) in &census.rows {
        if !Census::selected(row, &request.scopes, &request.cases)
            || workers.is_some_and(|workers| !row.budget_bound || row.workers != workers)
            || backend.is_some_and(|backend| backend != row.backend)
        {
            continue;
        }
        let workers = if row.budget_bound {
            row.workers.to_string()
        } else {
            "unbound".into()
        };
        let aliases = row.aliases.iter().cloned().collect::<Vec<_>>().join(",");
        writeln!(
            output,
            "{}\t{}\t{workers}\t{}\t{}\t{}\t{}\t{}",
            cell(&row.case_id),
            row.scope,
            row.backend,
            cell(&row.operation),
            cell(&row.force),
            cell(&aliases),
            cell(census.catalog_disposition(key, row))
        )
        .map_err(io_error)?;
    }
    Ok(())
}

pub(super) fn publish(
    inputs: (&PreflightRequest, &Matrix),
    census: &Census,
    hardware: &HardwareProfile,
) -> Result<(usize, usize), ValidationError> {
    let (request, matrix) = inputs;
    freeze_matrix(request, matrix)?;
    let completed = census.rows.values().filter(|row| row.completed).count();
    provenance(request, hardware, completed * 3)?;
    let mut output = file(&request.output.join("census.tsv"))?;
    writeln!(output, "case_id\tengine\tscope\tselected\tstatus\tcompleted_samples\tconfigured_workers\thelper_permission\tbackend\toperation\tdescriptor_sha256\tfixture_kind\tfixture_sha256\tfixture_payload_bytes\torigin_aliases\tlifecycle_ticket\tcompleted_request_sha256\tadmitted_roles\tadmission_sha256").map_err(io_error)?;
    let mut selected = 0;
    for row in census.rows.values() {
        let selected_row =
            census.is_subset() || Census::selected(row, &request.scopes, &request.cases);
        selected += usize::from(selected_row);
        let status = if row.completed {
            "completed_protocol_smoke"
        } else if census
            .dispositions
            .get(&row.case_id)
            .is_some_and(|reason| reason.starts_with("hardware-deferred:"))
        {
            "hardware-deferred"
        } else if census.dispositions.contains_key(&row.case_id) {
            "explicit_reference_disposition"
        } else if row.admitted {
            "admitted_without_execution"
        } else if selected_row {
            "missing_role_admission"
        } else {
            "unselected_missing_role_admission"
        };
        let aliases = row.aliases.iter().cloned().collect::<Vec<_>>().join(",");
        let workers = if row.budget_bound {
            row.workers.to_string()
        } else {
            "unbound".into()
        };
        let samples = usize::from(row.completed);
        for engine in ["candidate", "libtorch", "pytorch-python-eager"] {
            writeln!(output, "{}\t{engine}\t{}\t{selected_row}\t{status}\t{samples}\t{workers}\t{}\t{}\t{}\t{}\t{}\t{}\t{}\t{}\t{}\t{}\t{}\t{}", cell(&row.case_id), cell(&row.scope), row.helper_permission, row.backend, cell(&row.operation), row.payload_sha256, row.fixture_kind, row.fixture_sha256, row.fixture_bytes, cell(&aliases), cell(&row.ticket), row.proof_sha256, usize::from(row.admitted), row.admission_sha256).map_err(io_error)?;
        }
    }
    output.flush().map_err(io_error)?;
    definitions(request, matrix, census)?;
    if !census.is_subset() {
        super::experiment::bindings::publish(&request.output, matrix, census)?;
    }
    super::device_bindings::publish(&request.output, census)?;
    let subset_cases = census.is_subset().then(|| {
        census
            .rows
            .values()
            .map(|row| row.case_id.as_str())
            .collect::<BTreeSet<_>>()
    });
    let mut dispositions = file(&request.output.join("dispositions.tsv"))?;
    writeln!(dispositions, "case_or_definition_id\tdisposition").map_err(io_error)?;
    for (id, reason) in &census.dispositions {
        if subset_cases
            .as_ref()
            .is_some_and(|cases| !cases.contains(id.as_str()))
        {
            continue;
        }
        writeln!(dispositions, "{}\t{}", cell(id), cell(reason)).map_err(io_error)?;
    }
    dispositions.flush().map_err(io_error)?;
    summary((request, matrix), census, selected)?;
    if let Some(exact) = census.exact_cell() {
        std::fs::write(
            request.output.join("commands.txt"),
            format!("Single-cell diagnostic. Rerun compare --case-id {} --scope {} --workers {} with the same comparator, role artifacts, matrix and fixture inputs, and a fresh --output directory. --check admits recipes and checks untimed tickets; it does not run the numerical panel, calibrate, or collect timing. This report does not certify release completeness or performance.\n",
                quote(&exact.case_id), exact.scope.as_str(), exact.workers),
        ).map_err(io_error)?;
    } else if census.is_subset() {
        std::fs::write(
            request.output.join("commands.txt"),
            "Diagnostic subset only. Rerun compare --quick with the same role artifacts, matrix and fixture inputs, --cases and --scopes (see summary.json), and a fresh --output directory. --check admits recipes and checks untimed tickets; it does not run the numerical panel, calibrate, or collect timing. Full producer completeness and experiment-pair inventory are not certified by this report.\n",
        )
        .map_err(io_error)?;
    } else {
        commands(request)?;
    }
    Ok((selected, census.rows.len() - selected))
}

fn freeze_matrix(request: &PreflightRequest, matrix: &Matrix) -> Result<(), ValidationError> {
    let mut output = file(&request.output.join("matrices.tsv"))?;
    writeln!(output, "source\tfrozen_copy\tsha256\tbyte_length").map_err(io_error)?;
    for (ordinal, (source, bytes)) in matrix.files.iter().enumerate() {
        let name = format!("matrix-{ordinal}.tsv");
        std::fs::write(request.output.join(&name), bytes).map_err(io_error)?;
        writeln!(
            output,
            "{}\t{name}\t{}\t{}",
            cell(&source.display().to_string()),
            digest(bytes),
            bytes.len()
        )
        .map_err(io_error)?;
    }
    output.flush().map_err(io_error)
}

fn provenance(
    request: &PreflightRequest,
    hardware: &HardwareProfile,
    completed: usize,
) -> Result<(), ValidationError> {
    let mut output = file(&request.output.join("roles.tsv"))?;
    writeln!(output, "role\tpath\tsha256\tscope").map_err(io_error)?;
    for (role, path) in [
        ("candidate", &request.candidate),
        ("libtorch", &request.reference),
        ("python_executable", &request.python),
        ("torch_wheel", &request.wheel),
    ] {
        let hash = file_sha256(path)?;
        writeln!(
            output,
            "{role}\t{}\t{hash}\tartifact-identity-only",
            cell(&path.display().to_string())
        )
        .map_err(io_error)?;
    }
    output.flush().map_err(io_error)?;
    let executable = std::env::current_exe().map_err(io_error)?;
    let text = format!(
        "controller={}\ncontroller_sha256={}\nos={}\narch={}\nrequired_pytorch_version=2.14.0\nactual_python_torch_version=see-admission/python-role.json-or-completed-request-sidecars\nreference_native_dir={}\nld_library_path={}\nhardware={hardware:?}\nclock_collection=false\ncalibration=false\ncompleted_samples={completed}\n",
        executable.display(),
        file_sha256(&executable)?,
        std::env::consts::OS,
        std::env::consts::ARCH,
        std::env::var("TRAIN_STATION_REFERENCE_NATIVE_DIR").unwrap_or_default(),
        std::env::var("LD_LIBRARY_PATH").unwrap_or_default()
    );
    std::fs::write(request.output.join("platform.txt"), text).map_err(io_error)
}

fn definitions(
    request: &PreflightRequest,
    matrix: &Matrix,
    census: &Census,
) -> Result<(), ValidationError> {
    let mut output = file(&request.output.join("definitions.tsv"))?;
    writeln!(output, "definition_id\tselector\tactual_descriptor_count\tstatus\treason\tcase_filter\tlayout_dtype\tresidency\tlifecycle\tdefinition_dependencies\tsource_generator").map_err(io_error)?;
    for definition in &matrix.definitions {
        let rows = census
            .rows
            .values()
            .filter(|row| row.aliases.contains(&definition.id))
            .count();
        let unresolved = census.unresolved.get(&definition.id);
        if census.is_subset() && rows == 0 && unresolved.is_none() {
            continue;
        }
        let admitted = census
            .rows
            .values()
            .filter(|row| row.aliases.contains(&definition.id))
            .all(|row| row.admitted || census.dispositions.contains_key(&row.case_id));
        let (status, reason) = if let Some(reason) = unresolved {
            ("missing_required_implementation", reason.as_str())
        } else if census.is_subset() && admitted {
            (
                "subset_role_admitted_or_explicit_disposition",
                "recorded rows only; definition coverage, numerical eligibility and timing are not certified",
            )
        } else if admitted {
            (
                "role_admitted_or_explicit_disposition",
                "three-role recipe and lifecycle admitted without numerical execution; correctness and timing evidence remain separate",
            )
        } else {
            (
                "missing_role_admission",
                "one or more expanded rows lack a successful role admission",
            )
        };
        writeln!(
            output,
            "{}\t{}\t{rows}\t{status}\t{}\t{}\t{}\t{}\t{}\t{}\t{}",
            cell(&definition.id),
            cell(&definition.selector),
            cell(reason),
            cell(&definition.case_filter),
            cell(&definition.layout_dtype),
            cell(&definition.residency),
            cell(&definition.lifecycle),
            cell(&definition.references.join(",")),
            cell(&definition.source)
        )
        .map_err(io_error)?;
    }
    output.flush().map_err(io_error)
}

fn summary(
    (request, matrix): (&PreflightRequest, &Matrix),
    census: &Census,
    selected: usize,
) -> Result<(), ValidationError> {
    let missing: Vec<_> = census
        .unresolved
        .iter()
        .map(|(id, reason)| {
            JsonValue::object(vec![
                ("id".into(), JsonValue::String(id.clone())),
                ("reason".into(), JsonValue::String(reason.clone())),
            ])
        })
        .collect::<Result<_, _>>()?;
    let mut fields = vec![
        (
            "format".into(),
            JsonValue::String(
                if census.is_subset() {
                    "b3-preflight-diagnostic-subset-v1"
                } else {
                    "b3-preflight-census-v1"
                }
                .into(),
            ),
        ),
        (
            "dispatchable".into(),
            JsonValue::Bool(!census.is_subset() && census.unresolved.is_empty()),
        ),
        ("timing_eligible".into(), JsonValue::Bool(false)),
        (
            "completed_samples".into(),
            number(census.rows.values().filter(|row| row.completed).count() * 3)?,
        ),
        (
            "frozen_definitions".into(),
            number(matrix.definitions.len())?,
        ),
        ("unique_descriptors".into(), number(census.rows.len())?),
        (
            "admitted_descriptors".into(),
            number(census.rows.values().filter(|row| row.admitted).count())?,
        ),
        (
            "admitted_case_engine_scope_cells".into(),
            number(census.rows.values().filter(|row| row.admitted).count() * 3)?,
        ),
        (
            "duplicate_producer_rows".into(),
            number(census.duplicate_rows)?,
        ),
        (
            "additional_origin_aliases".into(),
            number(census.alias_entries)?,
        ),
        ("selected_descriptors".into(), number(selected)?),
    ];
    if let Some(exact) = census.exact_cell() {
        fields.extend([
            ("release_census_complete".into(), JsonValue::Bool(false)),
            ("release_performance_claim".into(), JsonValue::Bool(false)),
            ("case_id".into(), JsonValue::String(exact.case_id.clone())),
            (
                "scope".into(),
                JsonValue::String(exact.scope.as_str().into()),
            ),
            ("requested_workers".into(), number(exact.workers as usize)?),
        ]);
    } else if census.is_subset() {
        fields.extend([
            ("release_census_complete".into(), JsonValue::Bool(false)),
            ("release_performance_claim".into(), JsonValue::Bool(false)),
            (
                "case_prefixes".into(),
                JsonValue::Array(
                    request
                        .cases
                        .iter()
                        .cloned()
                        .map(JsonValue::String)
                        .collect(),
                ),
            ),
            (
                "scopes".into(),
                JsonValue::Array(
                    request
                        .scopes
                        .iter()
                        .map(|scope| JsonValue::String(scope.as_str().into()))
                        .collect(),
                ),
            ),
        ]);
    } else {
        fields.push((
            "unselected_descriptors".into(),
            number(census.rows.len() - selected)?,
        ));
    }
    fields.push((
        "selected_case_engine_scope_cells".into(),
        number(selected * 3)?,
    ));
    if !census.is_subset() {
        fields.push((
            "unselected_case_engine_scope_cells".into(),
            number((census.rows.len() - selected) * 3)?,
        ));
    }
    fields.push((
        "missing_required_prerequisites".into(),
        JsonValue::Array(missing),
    ));
    let summary = JsonValue::object(fields)?;
    let mut output = file(&request.output.join("summary.json"))?;
    write_json(&summary, &mut output)?;
    output.flush().map_err(io_error)
}

fn commands(request: &PreflightRequest) -> Result<(), ValidationError> {
    let executable = std::env::current_exe().map_err(io_error)?;
    let mut command = format!("{} preflight", quote(&executable.display().to_string()));
    for (flag, path) in [
        ("--candidate", &request.candidate),
        ("--reference", &request.reference),
        ("--python", &request.python),
        ("--wheel", &request.wheel),
    ] {
        command.push_str(&format!(" {flag} {}", quote(&path.display().to_string())));
    }
    for path in &request.matrices {
        command.push_str(&format!(" --matrix {}", quote(&path.display().to_string())));
    }
    let scopes = request
        .scopes
        .iter()
        .map(|scope| scope.as_str())
        .collect::<Vec<_>>()
        .join(",");
    command.push_str(&format!(" --scopes {}", quote(&scopes)));
    if !request.cases.is_empty() {
        command.push_str(&format!(" --cases {}", quote(&request.cases.join(","))));
    }
    if request.execute {
        command.push_str(" --execute");
    }
    for (flag, directory) in [("--workload-fixtures", &request.workload_fixtures)] {
        if let Some(path) = directory {
            command.push_str(&format!(" {flag} {}", quote(&path.display().to_string())));
        }
    }
    command.push_str(" --output NEW_SCRATCH_DIRECTORY\n");
    command.push_str("No timing or calibration is collected. Enumeration, successful targeted protocol smokes and unresolved full-run prerequisites have separate counts in summary.json and census.tsv. A nonzero status preserves the full B3 gate. Completed frame directories are under completed/<request_sha256>/.\n");
    command.push_str(&format!("{} preflight-replay --input COMPLETED_FRAME_DIRECTORY --candidate {} --reference {} --python {}\n", quote(&executable.display().to_string()), quote(&request.candidate.display().to_string()), quote(&request.reference.display().to_string()), quote(&request.python.display().to_string())));
    comparison_commands(request, &mut command)?;
    std::fs::write(request.output.join("commands.txt"), command).map_err(io_error)
}

fn comparison_commands(
    request: &PreflightRequest,
    output: &mut String,
) -> Result<(), ValidationError> {
    let controller = std::env::current_exe().map_err(io_error)?;
    output.push_str("\nFull comparison launch contract (owner performance pass after Q5):\n");
    output.push_str("Build candidate independently without libtorch-reference, and controller/native reference with it, in the production release profile. Set FR_CONTROLLER, FR_CANDIDATE, FR_NATIVE_WORKER to those final executables and FR_VALIDATED_RUN to the source-bound final correctness bundle. compare first performs all-role recipe/timing admission before any calibration. The checked current role paths are recorded in roles.tsv; changing artifacts requires this admission again.\n");
    output.push_str(&format!(
        "Recorded controller for untimed replay: {}\n",
        quote(&controller.display().to_string())
    ));
    for name in [
        "TRAIN_STATION_REFERENCE_NATIVE_DIR",
        "TRAIN_STATION_REFERENCE_ARCHIVE",
        "LD_LIBRARY_PATH",
    ] {
        if let Some(value) = std::env::var_os(name) {
            output.push_str(&format!(
                "export {name}={}\n",
                quote(&value.to_string_lossy())
            ));
        }
    }
    for (engine, suffix) in [("native", "native"), ("python", "python-eager")] {
        let destination = request.output.join(format!("owner-{suffix}-comparison"));
        let log = request
            .output
            .join(format!("owner-{suffix}-comparison.log"));
        output.push_str(&format!("\"$FR_CONTROLLER\" compare --comparator {engine} --candidate \"$FR_CANDIDATE\" --reference \"$FR_NATIVE_WORKER\" --python {} --wheel {} --validated-run \"$FR_VALIDATED_RUN\" --profile release-cpu --repeats 5 --blocks 10", quote(&request.python.display().to_string()), quote(&request.wheel.display().to_string())));
        for matrix in &request.matrices {
            output.push_str(&format!(
                " --matrix {}",
                quote(&matrix.display().to_string())
            ));
        }
        for (flag, directory) in [("--workload-fixtures", &request.workload_fixtures)] {
            if let Some(directory) = directory {
                output.push_str(&format!(
                    " {flag} {}",
                    quote(&directory.display().to_string())
                ));
            }
        }
        output.push_str(&format!(
            " --output {} > {} 2>&1\n",
            quote(&destination.display().to_string()),
            quote(&log.display().to_string())
        ));
    }
    output.push_str("Both commands enumerate every frozen scope without inherited filters. They retain independent engine identities, all raw role frames and natural exits, process-cold launch through first result, process cohorts, matched requested gradients, cold/warm lifecycles, and shared paired 95% statistics (reference time / candidate time). Reports remain report-only; failed or missing numerical/identity eligibility is not upgraded by a clock. Memory counters remain a separate memory-command pass and reference pool policies are not claimed equivalent. Append --check to validate the same launch tickets without any timers or numerical panel.\n");
    Ok(())
}

fn number(value: usize) -> Result<JsonValue, ValidationError> {
    Ok(JsonValue::Number(JsonNumber::integer(value as i64)?))
}
fn cell(value: &str) -> String {
    value
        .replace('\\', "\\\\")
        .replace('\t', "\\t")
        .replace('\n', "\\n")
        .replace('\r', "\\r")
}
fn quote(value: &str) -> String {
    format!("'{}'", value.replace('\'', "'\\''"))
}
fn file(path: &Path) -> Result<BufWriter<std::fs::File>, ValidationError> {
    Ok(BufWriter::new(
        std::fs::File::create(path).map_err(io_error)?,
    ))
}
