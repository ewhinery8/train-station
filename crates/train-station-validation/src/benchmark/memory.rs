//! Isolated lifecycle experiments, separate from all performance clocks.
use std::path::{Path, PathBuf};
use std::process::{Command, Stdio};
use std::time::{Duration, Instant};

use super::memory_os::Sampler;
use super::memory_snapshot::{phase_peak_snapshot, snapshot};
use super::memory_workload::{CASES, Live, POLICIES, create_runtime, ensure, error};
use crate::report::bundle::{io_error, read_bounded};
use crate::report::{JsonValue, parse_json, write_json};
use crate::{ValidationError, ValidationErrorKind};

pub(crate) use super::memory_workload::{apply_policy, configure as configure_runtime};

pub(super) const PHASES: &[&str] = &[
    "startup",
    "post_setup",
    "pre_phase",
    "phase_peak",
    "live_trim",
    "post_drop",
    "sustained_small",
    "post_quiescence",
    "regrowth",
    "post_runtime_destruction",
];

pub(crate) use super::memory_proof::apply as proof;

/// Bounded request for isolated memory lifecycle runs.
pub struct MemoryRequest {
    pub output: PathBuf,
    pub cases: Vec<String>,
    pub policies: Vec<String>,
    pub workers: u32,
    pub repeats: u32,
}

/// Runs each requested case and policy in a child process and writes the observations under the output path.
pub fn run(request: MemoryRequest) -> Result<(), ValidationError> {
    ensure(
        (1..=4).contains(&request.workers) && (1..=5).contains(&request.repeats),
        "memory workers/repeats exceed bounds",
    )?;
    ensure(
        !request.cases.is_empty()
            && request
                .cases
                .iter()
                .all(|case| CASES.contains(&case.as_str())),
        "unknown memory case",
    )?;
    ensure(
        !request.policies.is_empty()
            && request
                .policies
                .iter()
                .all(|policy| POLICIES.contains(&policy.as_str())),
        "unknown memory policy",
    )?;
    ensure(
        request
            .cases
            .iter()
            .collect::<std::collections::HashSet<_>>()
            .len()
            == request.cases.len()
            && request
                .policies
                .iter()
                .collect::<std::collections::HashSet<_>>()
                .len()
                == request.policies.len(),
        "duplicate memory case or policy",
    )?;

    std::fs::create_dir(&request.output).map_err(io_error)?;
    let mut report = super::memory_report::MemoryReport::new(&request)?;
    let executable = std::env::current_exe().map_err(io_error)?;
    let mut failed = 0;

    for case in &request.cases {
        for policy in &request.policies {
            for repeat in 0..request.repeats {
                let id = format!("{case}-{policy}-r{repeat}");
                let artifact = request.output.join(format!("{id}.json"));
                let diagnostics = request.output.join(format!("{id}.stderr.txt"));

                let outcome = collect(
                    &executable,
                    (&id, case, policy),
                    (request.workers, &artifact, &diagnostics),
                );

                failed += usize::from(outcome.is_err());
                report.case(
                    ((&id, case, policy), repeat),
                    (&artifact, &diagnostics, outcome),
                )?;
            }
        }
    }

    report.finish(failed)?;
    ensure(
        failed == 0,
        "memory experiment has failures; incomplete report retains diagnostics",
    )
}

fn collect(
    executable: &Path,
    identity: (&str, &str, &str),
    config: (u32, &Path, &Path),
) -> Result<JsonValue, ValidationError> {
    let (_, case, policy) = identity;
    let (workers, output, diagnostics) = config;
    let stderr = std::fs::File::create(diagnostics).map_err(io_error)?;

    let mut child = Command::new(executable)
        .arg("memory-child")
        .args([case, policy, &workers.to_string()])
        .arg(output)
        .stdout(Stdio::null())
        .stderr(stderr)
        .spawn()
        .map_err(io_error)?;

    let start = Instant::now();
    loop {
        if let Some(status) = child.try_wait().map_err(io_error)? {
            if !status.success() {
                return Err(ValidationError::new(
                    ValidationErrorKind::Process,
                    format!("memory child exited {status}"),
                ));
            }

            return parse_json(&read_bounded(output, 8 * 1024 * 1024)?);
        }

        if start.elapsed() > Duration::from_secs(60) {
            child.kill().map_err(io_error)?;
            child.wait().map_err(io_error)?;
            return Err(ValidationError::new(
                ValidationErrorKind::Process,
                "memory child deadline",
            ));
        }

        std::thread::sleep(Duration::from_millis(10));
    }
}

/// Runs one case and policy lifecycle in this process and writes its observations to `output`.
pub fn child(identity: (&str, &str), workers: u32, output: &Path) -> Result<(), ValidationError> {
    let (case, policy) = identity;
    ensure(
        CASES.contains(&case) && POLICIES.contains(&policy) && (1..=4).contains(&workers),
        "invalid bounded memory child request",
    )?;

    let mut observations = vec![snapshot("startup", None)?];
    let runtime = create_runtime(policy, workers, case == "private")?;
    let weak_pool = std::sync::Arc::downgrade(runtime.pool());
    let weak_executor = std::sync::Arc::downgrade(runtime.cpu_executor());

    let result = runtime.enter(|| run_lifecycle(&runtime, identity, &mut observations));
    drop(runtime);
    result?;

    ensure(
        weak_pool.upgrade().is_none(),
        "pool survived final runtime destruction",
    )?;
    if case == "private" {
        ensure(
            weak_executor.upgrade().is_none(),
            "private executor survived destruction",
        )?;
    }

    observations.push(snapshot("post_runtime_destruction", None)?);

    let result = JsonValue::pairs(&[
        ("observations", JsonValue::Array(observations)),
        ("pool_destroyed", JsonValue::Bool(true)),
        (
            "default_executor_retained",
            JsonValue::Bool(weak_executor.upgrade().is_some()),
        ),
        ("case", JsonValue::String(case.into())),
        ("policy", JsonValue::String(policy.into())),
    ])?;

    let mut bytes = Vec::new();
    write_json(&result, &mut bytes)?;
    std::fs::write(output, bytes).map_err(io_error)
}

/// Runs every phase between `startup` and `post_runtime_destruction`, one observation each.
fn run_lifecycle(
    runtime: &train_station::Runtime,
    experiment: (&str, &str),
    observations: &mut Vec<JsonValue>,
) -> Result<(), ValidationError> {
    let (case, _) = experiment;
    let mut live = Live::setup(case)?;
    observations.push(snapshot("post_setup", Some(runtime))?);
    observations.push(snapshot("pre_phase", Some(runtime))?);

    observations.push(observe_phase_peak(runtime, &mut live, experiment)?);

    runtime.trim_memory();
    ensure_trim_kept_live_state(&live, case)?;
    observations.push(snapshot("live_trim", Some(runtime))?);

    drop(live);
    ensure(
        runtime.memory_stats().requested_live_bytes() <= runtime.packed_cache_stats().cache_bytes,
        "live graph/storage survived workload drop",
    )?;
    observations.push(snapshot("post_drop", Some(runtime))?);

    run_small_workloads(if case == "retention" { 32768 } else { 1024 })?;
    observations.push(snapshot("sustained_small", Some(runtime))?);

    quiesce(runtime)?;
    observations.push(snapshot("post_quiescence", Some(runtime))?);

    let mut regrown = Live::setup(case)?;
    run_phase(runtime, &mut regrown, experiment)?;
    observations.push(snapshot("regrowth", Some(runtime))?);
    drop(regrown);
    runtime.trim_memory();

    Ok(())
}

fn observe_phase_peak(
    runtime: &train_station::Runtime,
    live: &mut Live,
    experiment: (&str, &str),
) -> Result<JsonValue, ValidationError> {
    let sampler = Sampler::start()?;
    let execution = run_phase(runtime, live, experiment);
    let (peak, interval) = sampler.finish();
    execution?;
    phase_peak_snapshot(runtime, peak, interval)
}

/// Trimming must not alter outputs still held by the workload, nor a retained gradient.
pub(super) fn ensure_trim_kept_live_state(live: &Live, case: &str) -> Result<(), ValidationError> {
    for output in &live.outputs {
        let expected = if matches!(case, "packed" | "batched") {
            130.0
        } else {
            1.0
        };

        ensure(
            output
                .host_read::<f32>()
                .map_err(error)?
                .as_ref()
                .iter()
                .all(|value| *value == expected),
            "trim altered a live output",
        )?;
    }

    if case == "saved" {
        live.inputs[0].zero_grad().map_err(error)?;
        live.outputs[0]
            .sum()
            .and_then(|loss| loss.backward())
            .map_err(error)?;
        let gradient = live.inputs[0].grad().expect("saved gradient");

        ensure(
            gradient
                .host_read::<f32>()
                .map_err(error)?
                .as_ref()
                .iter()
                .all(|value| *value == 2.0),
            "trim altered retained saves or gradients",
        )?;
    }

    Ok(())
}

pub(super) fn run_small_workloads(count: usize) -> Result<(), ValidationError> {
    for _ in 0..count {
        let output = small_workload()?;
        drop(output);
    }

    Ok(())
}

pub(super) fn quiesce(runtime: &train_station::Runtime) -> Result<(), ValidationError> {
    runtime.clear_packed_cache();
    runtime.trim_memory();
    ensure(
        runtime.memory_stats().backing_charge() == 0
            && runtime.memory_stats().installed_backing() == 0,
        "quiescent trim retained physical backing",
    )
}

pub(super) fn run_phase(
    runtime: &train_station::Runtime,
    live: &mut Live,
    experiment: (&str, &str),
) -> Result<(), ValidationError> {
    let (case, policy) = experiment;

    if matches!(policy, "whole" | "upstream") {
        runtime.without_planned_scratch(|| live.run(runtime, case))
    } else {
        live.run(runtime, case)
    }
}

fn small_workload() -> Result<train_station::Tensor, ValidationError> {
    let input = train_station::Tensor::ones(&[16]).map_err(error)?;
    let output = input.mul(&input).map_err(error)?;
    output.eval().map_err(error)?;
    Ok(output)
}
