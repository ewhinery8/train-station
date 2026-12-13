//! V5 memory records use the existing closed JSONL schema and durable publisher.
use std::path::{Path, PathBuf};

use super::json_util::{number, strings, text, utc_now};
use super::memory::MemoryRequest;
use crate::ValidationError;
use crate::report::bundle::{io_error, read_bounded};
use crate::report::{JsonRecord, JsonValue, RecordHeader, RecordKind, ReportFile};
use crate::worker::file_sha256;

pub(super) struct MemoryReport {
    file: ReportFile,
    root: PathBuf,
    sequence: u64,
    run: String,
    cases: usize,
    expected: usize,
    ledger: JsonValue,
    execution: JsonValue,
}

impl MemoryReport {
    pub(super) fn new(request: &MemoryRequest) -> Result<Self, ValidationError> {
        let file = ReportFile::create(&request.output)?;
        let mut ledger = String::from("v5-obligations\n");
        let mut schedule = String::new();

        for case in &request.cases {
            for policy in &request.policies {
                for repeat in 0..request.repeats {
                    ledger.push_str(&format!("{case}-{policy}-r{repeat} lifetime\n"));
                    schedule.push_str(&format!(
                        "{case}-{policy}-r{repeat}: {}\n",
                        super::memory::PHASES.join(",")
                    ));
                }
            }
        }

        let ledger = artifact(&request.output, ("ledger", "ledger.txt"), ledger.as_bytes())?;
        let schedule = artifact(
            &request.output,
            ("schedule", "schedule.txt"),
            schedule.as_bytes(),
        )?;
        let execution = artifact(&request.output, ("execution", "execution.txt"), format!("protocol=54-memory-v1\nworkers={}\nrepeats={}\nbacking_cap=33554432\ncache_cap=8388608\nphase_peak=sampled lower bound, nominal 2ms; actual maximum interval recorded\ntraffic=not instrumented\nlatency=separate existing timing harness; no clocks in memory process\npacked_limits=base:4/1048576 entry-cap:1/1048576 byte-cap:8/32768 zero:0/0\npolicies=vm:explicit OS backing at2MiB with planned frames; upstream:zero ready retention and whole temporaries; whole:pooled whole temporaries; scratch:pooled planned frames; fixed:same scratch and fixed ready retention; pack-zero/entry-cap/byte-cap:same kernels, varied retention only\nscope=inputs/compile/packing/compute/saves/drop/trim/runtime and private-executor destruction\nlimits=each child 60s; graph<=128 nodes; array<=524288 elements; caps exclude process metadata and OS overhead\n", request.workers, request.repeats).as_bytes())?;

        let manifest = manifest(request, (&ledger, &schedule, &execution))?;

        let mut report = Self {
            file,
            root: request.output.clone(),
            sequence: 0,
            run: format!("memory-{}-{}", std::process::id(), utc_now()),
            cases: 0,
            expected: request.cases.len() * request.policies.len() * request.repeats as usize,
            ledger,
            execution,
        };
        report.write(RecordKind::RunManifest, manifest)?;

        Ok(report)
    }

    fn write(&mut self, kind: RecordKind, value: JsonValue) -> Result<(), ValidationError> {
        let record = JsonRecord::new(
            RecordHeader::new(
                &self.run,
                format!("record-{}", self.sequence),
                self.sequence,
            ),
            kind,
            value,
        );
        self.file.append(&record)?;
        self.sequence += 1;
        Ok(())
    }

    pub(super) fn case(
        &mut self,
        item: ((&str, &str, &str), u32),
        result: (&Path, &Path, Result<JsonValue, ValidationError>),
    ) -> Result<(), ValidationError> {
        let ((id, case, policy), repeat) = item;
        let (output, diagnostics, outcome) = result;
        let fixture = super::memory_workload::fixture(case);
        let fixture_art = artifact(
            &self.root,
            (&format!("fixture-{id}"), &format!("fixture-{id}.bin")),
            &fixture.encode()?,
        )?;
        let contract = artifact(&self.root, ("memory-contract", "memory-contract.txt"), b"memory_lifecycle@1; CPU, element dtypes as the case fixture states them (f32 unless the case name carries a wider or cross-half pair; the integer cases use i32/i32 and u8 target with i8 divisor, and publish no gradient). Same frozen workload and numeric kernels for all policies. Lifetime assertion is independently checked before a measurement passes. No cross-library parity or latency claim.\n")?;
        let attributes = artifact(
            &self.root,
            (&format!("attributes-{id}"), &format!("attributes-{id}.txt")),
            format!("case={case}\npolicy={policy}\nrepeat={repeat}\n").as_bytes(),
        )?;
        let recipe = artifact(&self.root, ("memory-recipe", "memory-recipe.txt"), b"54-memory-v1; benchmark --memory --cases CASE --policies POLICY --workers WORKERS --repeats 1 --output NEW_DIRECTORY\n")?;

        self.write(RecordKind::CaseDefinition, JsonValue::pairs(&[("case_id", text(id)), ("operation", text("memory_lifecycle")), ("semantic_version", text("1")), ("profile_id", text("memory-cpu")), ("contract", contract), ("fixture", fixture_art), ("attributes", attributes), ("inputs", JsonValue::Array(fixture.tensors().iter().map(|tensor| {
            let base = fixture.bases().iter().find(|base| base.id() == tensor.base_id()).expect("known base");
            crate::correctness::report_json::tensor_json(tensor, base)
        }).collect::<Result<_, _>>()?)), ("output_count", number(1)?), ("gradient_inputs", strings(&[])), ("seed_fixture", JsonValue::Null), ("derivative_order", number(0)?), ("scenario", text(case)), ("obligation_ids", strings(&[id])), ("required_checks", strings(&["lifetime", "memory"])), ("mappings", JsonValue::Array(vec![JsonValue::pairs(&[("engine_id", text("candidate")), ("operation", text("memory_lifecycle")), ("overload", text("CPU lifecycle")), ("equivalence", text("native_contract_only")), ("recipe", recipe)])?])), ("replay", text(&format!("train-station-validate benchmark --memory --cases {case} --policies {policy} --output NEW_DIRECTORY")))])?)?;

        let stderr = artifact_existing(&self.root, diagnostics)?;
        let (status, reason, observations, evidence) = match outcome {
            Ok(outcome) => {
                let observations = outcome
                    .as_object()
                    .and_then(|object| object.get("observations"))
                    .and_then(JsonValue::as_array)
                    .map(<[JsonValue]>::to_vec)
                    .ok_or_else(|| {
                        super::memory_workload::error(train_station::TensorError::new(
                            train_station::ErrorKind::Execution,
                            "memory observations absent",
                        ))
                    })?;

                (
                    "pass",
                    JsonValue::Null,
                    observations,
                    artifact_existing(&self.root, output)?,
                )
            }
            Err(error) => (
                "harness_error",
                text(error.message()),
                Vec::new(),
                stderr.clone(),
            ),
        };

        let check_id = format!("lifetime-{id}");
        let check_record = format!("record-{}", self.sequence);
        self.write(
            RecordKind::ValidationResult,
            validation(
                id,
                (&check_id, status, reason.clone()),
                (&evidence, &stderr),
            )?,
        )?;

        for (index, observation) in observations.iter().enumerate() {
            let measurements = observation
                .as_object()
                .and_then(|object| object.get("measurements"))
                .cloned()
                .expect("child snapshot");

            self.write(
                RecordKind::BenchmarkSample,
                JsonValue::pairs(&[
                    ("case_id", text(id)),
                    ("engine_id", text("candidate")),
                    ("profile_id", text("memory-cpu")),
                    (
                        "validation_references",
                        JsonValue::Array(vec![JsonValue::pairs(&[
                            ("run_id", text(&self.run)),
                            ("record_id", text(&check_record)),
                        ])?]),
                    ),
                    ("experiment", text("memory")),
                    (
                        "scope",
                        JsonValue::pairs(&[
                            ("scope_id", text("memory_lifecycle")),
                            ("kind", text("memory_lifecycle")),
                            (
                                "included_work",
                                strings(&[
                                    "isolated lifecycle; all phases; diagnostic observer included",
                                ]),
                            ),
                            (
                                "excluded_work",
                                strings(&["completed-call timing; no numeric speed claims"]),
                            ),
                        ])?,
                    ),
                    ("sample_kind", text("memory_snapshot")),
                    ("process_repeat", number(repeat as u64)?),
                    ("sample_index", number(index as u64)?),
                    ("iterations", number(1)?),
                    ("isolation", text("fresh_process_per_repeat")),
                    ("status", text(status)),
                    ("reason", reason.clone()),
                    ("measurements", measurements),
                    ("execution_evidence", evidence.clone()),
                    ("roofline", JsonValue::Null),
                ])?,
            )?;
        }

        self.cases += 1;
        Ok(())
    }

    pub(super) fn finish(mut self, failures: usize) -> Result<(), ValidationError> {
        let complete = failures == 0 && self.cases == self.expected;

        self.write(
            RecordKind::RunSummary,
            JsonValue::pairs(&[
                ("finished_at", text(&utc_now())),
                (
                    "completion",
                    text(if complete { "complete" } else { "incomplete" }),
                ),
                (
                    "status",
                    text(if complete { "pass" } else { "harness_error" }),
                ),
                (
                    "reason",
                    if complete {
                        JsonValue::Null
                    } else {
                        text("child failure or interrupted schedule; original diagnostics retained")
                    },
                ),
                ("parity", text("not_claimed")),
                ("coverage", coverage(self.expected, failures, &self.ledger)?),
                ("statistics", JsonValue::Array(vec![])),
                ("performance_comparisons", JsonValue::Array(vec![])),
                (
                    "artifacts",
                    JsonValue::Array(vec![self.ledger.clone(), self.execution.clone()]),
                ),
            ])?,
        )?;

        if complete { self.file.finish() } else { Ok(()) }
    }
}

fn coverage(
    count: usize,
    failures: usize,
    ledger: &JsonValue,
) -> Result<JsonValue, ValidationError> {
    let mut fields = vec![("ledger", ledger.clone())];

    for (key, value) in [
        ("required", count),
        ("passed", count - failures),
        ("failed", 0),
        ("unsupported", 0),
        ("skipped", 0),
        ("inconclusive", 0),
        ("harness_errors", failures),
        ("pending", 0),
        ("workspace_divergence", 0),
        ("allowed_midpoint", 0),
        ("allowed_nonsmooth", 0),
    ] {
        fields.push((key, number(value as u64)?));
    }

    JsonValue::pairs(&fields)
}

fn validation(
    id: &str,
    outcome: (&str, &str, JsonValue),
    evidence: (&JsonValue, &JsonValue),
) -> Result<JsonValue, ValidationError> {
    JsonValue::pairs(&[
        ("case_id", text(id)),
        ("check_id", text(outcome.0)),
        ("check_kind", text("lifetime")),
        ("targets", strings(&["pool", "runtime", "executor"])),
        ("engine_ids", strings(&["candidate"])),
        ("status", text(outcome.1)),
        ("reason", outcome.2),
        ("comparison", JsonValue::Null),
        ("selected_paths", JsonValue::Array(vec![])),
        (
            "evidence",
            JsonValue::Array(vec![evidence.0.clone(), evidence.1.clone()]),
        ),
        (
            "replay",
            text(
                "train-station-validate benchmark --memory; case/policy/worker identity in attributes and execution evidence",
            ),
        ),
        ("max_ulp", JsonValue::Null),
        ("ulp_histogram", JsonValue::Null),
        ("bound_ratio_max", JsonValue::Null),
        ("invariance", JsonValue::Null),
        ("oracle_disagrees_with_libtorch", JsonValue::Null),
    ])
}

fn manifest(
    request: &MemoryRequest,
    evidence: (&JsonValue, &JsonValue, &JsonValue),
) -> Result<JsonValue, ValidationError> {
    let executable = std::env::current_exe()
        .map_err(io_error)?
        .canonicalize()
        .map_err(io_error)?;
    let binary = binary_artifact(&executable)?;
    let build = build_artifact(request)?;
    let environment = environment_artifact(request)?;
    let artifacts = (&binary, &build, evidence.2);

    JsonValue::pairs(&[
        ("created_at", text(&utc_now())),
        ("design_revision", text("1.0.0")),
        ("protocol_version", text("1")),
        ("fixture_format_version", text("1.0.0")),
        ("controller", binary.clone()),
        ("hardware_id", text("isolated-local-cpu")),
        ("environment", environment_json(request, environment)?),
        (
            "engines",
            JsonValue::Array(vec![
                engine_json(("candidate", "candidate"), request, artifacts)?,
                engine_json(("upstream-control", "reference"), request, artifacts)?,
            ]),
        ),
        ("profiles", profiles_json(request, evidence.2)?),
        ("correctness_ledger", evidence.0.clone()),
        ("benchmark_schedule", evidence.1.clone()),
        ("doctor_evidence", evidence.2.clone()),
        ("artifact_stores", artifact_stores_json(&executable)?),
        ("validation_sources", JsonValue::Array(vec![])),
    ])
}

fn binary_artifact(executable: &Path) -> Result<JsonValue, ValidationError> {
    let executable_name = executable
        .file_name()
        .expect("executable")
        .to_string_lossy();

    JsonValue::pairs(&[
        ("artifact_id", text("memory-worker")),
        ("path", text(&executable_name)),
        ("format", text("executable")),
        (
            "byte_length",
            number(std::fs::metadata(executable).map_err(io_error)?.len())?,
        ),
        ("sha256", text(&file_sha256(executable)?)),
        ("store_id", text("binary-store")),
    ])
}

fn build_artifact(request: &MemoryRequest) -> Result<JsonValue, ValidationError> {
    artifact(
        &request.output,
        ("build", "build.txt"),
        format!(
            "compiler={}\nprofile={}\nopt_level={}\nrustflags={}\n",
            env!("TS_BUILD_RUSTC_VERSION"),
            env!("TS_BUILD_PROFILE"),
            env!("TS_BUILD_OPT_LEVEL"),
            env!("TS_BUILD_RUSTFLAGS")
        )
        .as_bytes(),
    )
}

fn environment_artifact(request: &MemoryRequest) -> Result<JsonValue, ValidationError> {
    artifact(
        &request.output,
        ("environment", "environment.txt"),
        format!(
            "os={}\narch={}\ncpu={:?}\n",
            std::env::consts::OS,
            std::env::consts::ARCH,
            train_station::runtime::HardwareProfile::detect()
        )
        .as_bytes(),
    )
}

fn environment_json(
    request: &MemoryRequest,
    details: JsonValue,
) -> Result<JsonValue, ValidationError> {
    JsonValue::pairs(&[
        ("operating_system", text(std::env::consts::OS)),
        ("architecture", text(std::env::consts::ARCH)),
        ("cpu", text("detected profile in environment artifact")),
        ("devices", strings(&["cpu"])),
        (
            "controls",
            JsonValue::pairs(&[("workers", number(request.workers as u64)?)])?,
        ),
        ("details", details),
    ])
}

fn engine_json(
    identity: (&str, &str),
    request: &MemoryRequest,
    artifacts: (&JsonValue, &JsonValue, &JsonValue),
) -> Result<JsonValue, ValidationError> {
    let (id, role) = identity;
    let (binary, build, capabilities) = artifacts;
    JsonValue::pairs(&[
        ("engine_id", text(id)),
        ("role", text(role)),
        ("name", text("train-station-memory-control")),
        ("version", text("0.4.0")),
        ("mode", text("isolated_cpu")),
        ("release_build", JsonValue::Bool(!cfg!(debug_assertions))),
        (
            "source_revision",
            text("exact executable SHA256 in artifact store; build facts in build.txt"),
        ),
        ("executable", binary.clone()),
        ("build_manifest", build.clone()),
        ("capabilities", capabilities.clone()),
        ("linkage_evidence", build.clone()),
        (
            "settings",
            JsonValue::pairs(&[
                ("workers", number(request.workers as u64)?),
                ("kernel_identity", text("identical across policies")),
            ])?,
        ),
        ("reference_distribution", binary.clone()),
    ])
}

fn profiles_json(
    request: &MemoryRequest,
    evidence: &JsonValue,
) -> Result<JsonValue, ValidationError> {
    Ok(JsonValue::Array(vec![JsonValue::pairs(&[
        ("profile_id", text("memory-cpu")),
        ("math_mode", text("strict")),
        ("precision", text("f32")),
        ("gradient_mode", text("scenario_defined")),
        (
            "threads",
            JsonValue::pairs(&[("workers", number(request.workers as u64)?)])?,
        ),
        ("configuration", evidence.clone()),
        ("comparison_policy", evidence.clone()),
        ("sampling_policy", evidence.clone()),
        ("performance_policy", text("report_only")),
    ])?]))
}

fn artifact_stores_json(executable: &Path) -> Result<JsonValue, ValidationError> {
    Ok(JsonValue::Array(vec![JsonValue::pairs(&[
        ("store_id", text("binary-store")),
        (
            "location",
            text(
                &executable
                    .parent()
                    .expect("binary parent")
                    .to_string_lossy(),
            ),
        ),
        ("read_only", JsonValue::Bool(true)),
    ])?]))
}

pub(super) fn artifact(
    root: &Path,
    identity: (&str, &str),
    bytes: &[u8],
) -> Result<JsonValue, ValidationError> {
    let (id, relative) = identity;
    let path = root.join(relative);

    if path.exists() {
        if read_bounded(&path, 16 * 1024 * 1024)? != bytes {
            return Err(io_error(std::io::Error::other(
                "immutable artifact differs",
            )));
        }
    } else {
        std::fs::write(&path, bytes).map_err(io_error)?;
    }

    artifact_reference(root, &path, id)
}

fn artifact_existing(root: &Path, path: &Path) -> Result<JsonValue, ValidationError> {
    artifact_reference(
        root,
        path,
        path.file_name()
            .expect("artifact")
            .to_str()
            .expect("UTF8 generated path"),
    )
}

fn artifact_reference(root: &Path, path: &Path, id: &str) -> Result<JsonValue, ValidationError> {
    JsonValue::pairs(&[
        ("artifact_id", text(id)),
        (
            "path",
            text(
                &path
                    .strip_prefix(root)
                    .map_err(|error| io_error(std::io::Error::other(error)))?
                    .to_string_lossy(),
            ),
        ),
        ("format", text("bin")),
        (
            "byte_length",
            number(std::fs::metadata(path).map_err(io_error)?.len())?,
        ),
        ("sha256", text(&file_sha256(path)?)),
    ])
}
