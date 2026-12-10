//! Experiment arms retain the source fixture and own an immutable mechanism selection.

use super::super::census::Census;
use crate::ValidationError;
use crate::worker::{CaseRequest, TimingScope};

pub(in crate::benchmark::preflight) fn resolve(census: &mut Census) -> Result<(), ValidationError> {
    use super::super::frozen::{LIMITS, values_fixture};
    use crate::worker::stages::{Stage, StageSet};
    use crate::worker::{RunKind, TimingPattern, TimingTicket};

    let scope = TimingScope::ForwardWarm;

    for workers in [1, 4] {
        let stages = StageSet::new(
            train_station::CpuThreading::HelpersAllowed,
            [16, 17]
                .into_iter()
                .map(|count| {
                    Stage::new(
                        vec![],
                        values_fixture(&[vec![count], vec![count]], ("f32", 0), false),
                        None,
                    )
                })
                .collect(),
        );
        let ticket = TimingTicket::new(scope, 3, workers)
            .with_tracking(0)
            .with_pattern(TimingPattern::AlternatingShape);
        let request = CaseRequest::new(
            format!("workload-changing-add-{}-w{workers}", scope.as_str()),
            ("add", "1.0.0"),
            (vec![], stages.encode(ticket, LIMITS)?),
        )
        .with_run_kind(RunKind::DispatchProof)
        .with_timing(ticket);

        stages.validate_request(&request)?;
        census.insert(&request, "workload-selection")?;
        arms(
            census,
            &request,
            ("workload-selection", "arm-memo-off", &["arm-memo-on"]),
        )?;
    }

    Ok(())
}

pub(in crate::benchmark::preflight) fn expand(
    census: &mut Census,
    request: &CaseRequest,
    origin: &str,
) -> Result<(), ValidationError> {
    // Snapshotting a backward convolution evaluates its forward to construct the cotangent.
    // Keep the generator bound to its ticket until explicit execution prepares the stages.
    let generated_convolution = origin == "workload-conv-layouts"
        && request.operation_name() == "conv2d"
        && request.fixture().is_empty();

    if request.force_path().is_some()
        || request.seed().is_some()
        || (!generated_convolution
            && !crate::worker::stages::StageSet::is_envelope(request.fixture()))
    {
        return Ok(());
    }

    let Some(ticket) = request.timing() else {
        return Ok(());
    };

    if origin == "trial-linear-dw" {
        arms(
            census,
            request,
            (origin, "arm-linear-control", &["arm-linear-flat"]),
        )?;
    }

    for (source, control, trial) in [
        (
            "trial-destination",
            "arm-destination-control",
            "arm-destination-reuse",
        ),
        (
            "trial-epilogue",
            "arm-epilogue-control",
            "arm-epilogue-fused",
        ),
        (
            "trial-stream-store",
            "arm-stream-control",
            "arm-stream-store",
        ),
    ] {
        if origin == source {
            arms(census, request, (source, control, &[trial]))?;
        }
    }

    let full_mlp = request.operation_name() == "graph_probe"
        && request.attributes().get(..4) == Some(19u32.to_le_bytes().as_slice())
        && request.attributes().get(24..28).is_some_and(|bytes| {
            u32::from_le_bytes(bytes.try_into().unwrap()) & ((1 << 22) | (1 << 23)) == 0
        });

    if full_mlp
        && (origin == "workload-ppo64-step"
            || (origin == "workload-compositions" && request.case_id().contains("mlp_relu")))
    {
        arms(
            census,
            request,
            ("trial-step-cost", "arm-step-control", &["arm-step-stages"]),
        )?;
    }

    if matches!(
        origin,
        "workload-linear-bias" | "workload-deferred-chain" | "workload-ppo64-step"
    ) {
        arms(
            census,
            request,
            ("trial-shell", "arm-shell-off", &["arm-shell-on"]),
        )?;
    }

    if matches!(origin, "workload-deferred-chain" | "workload-ppo64-step")
        && (ticket.tracking() != 0 || origin == "workload-ppo64-step")
    {
        arms(
            census,
            request,
            (
                "trial-backward",
                "arm-backward-control",
                &["arm-backward-indexed"],
            ),
        )?;
    }

    if origin == "workload-ppo64-step" {
        arms(
            census,
            request,
            (
                "trial-tuning",
                "arm-tuning-control",
                &["arm-tuning-existing"],
            ),
        )?;
    }

    if origin == "workload-compositions" && request.case_id().contains("cnn_include_pad") {
        arms(
            census,
            request,
            (
                "trial-tuning",
                "arm-tuning-control",
                &["arm-tuning-existing"],
            ),
        )?;
    }

    if origin == "workload-conv-layouts" {
        arms(
            census,
            request,
            (
                "trial-conv-pack",
                "arm-conv-pack-control",
                &["arm-conv-pack-run"],
            ),
        )?;
    }

    if origin == "workload-add-gate" {
        arms(
            census,
            request,
            (
                "trial-team-gate",
                "arm-team-gate-control",
                &[
                    "arm-team-gate-8192",
                    "arm-team-gate-16384",
                    "arm-team-gate-32768",
                    "arm-team-gate-65536",
                ],
            ),
        )?;
    }

    if matches!(origin, "workload-add-gate" | "workload-two-processes")
        && ticket.tracking() == 0
        && matches!(
            ticket.scope(),
            TimingScope::ForwardCold | TimingScope::ForwardWarm
        )
    {
        arms(
            census,
            request,
            (
                "trial-spin",
                "arm-spin-0",
                &["arm-spin-64", "arm-spin-256", "arm-spin-1024"],
            ),
        )?;
    }

    if matches!(
        origin,
        "workload-linear-bias" | "workload-matmul16plus" | "workload-add-gate"
    ) {
        arms(
            census,
            request,
            ("workload-selection", "arm-memo-off", &["arm-memo-on"]),
        )?;
    }

    if matches!(origin, "workload-matmul16plus" | "workload-add-gate") && ticket.tracking() == 0 {
        arms(
            census,
            request,
            (
                "trial-ceiling",
                "arm-ceiling-control",
                &["arm-ceiling-8", "arm-ceiling-16", "arm-ceiling-32"],
            ),
        )?;
    }

    if matches!(
        origin,
        "workload-ingest-38500000" | "workload-ingest-154000000"
    ) {
        arms(
            census,
            request,
            (
                "trial-cache-cap",
                "arm-cache-control",
                &["arm-cache-64", "arm-cache-256", "arm-cache-512"],
            ),
        )?;
    }

    if matches!(origin, "workload-two-processes" | "workload-matmul16plus")
        && ticket.tracking() == 0
    {
        arms(
            census,
            request,
            (
                "trial-placement",
                "arm-placement-control",
                &["arm-placement-unpinned", "arm-placement-pinned"],
            ),
        )?;
    }

    if matches!(origin, "workload-conv-layouts" | "workload-matmul16plus") && ticket.tracking() == 0
    {
        arms(
            census,
            request,
            (
                "trial-cache-detect",
                "arm-cache-detect-control",
                &["arm-cache-detect-cpuid"],
            ),
        )?;
        arms(
            census,
            request,
            (
                "trial-native-pack",
                "arm-native-pack-control",
                &["arm-native-pack"],
            ),
        )?;
    }

    Ok(())
}

fn arms(
    census: &mut Census,
    source: &CaseRequest,
    (definition, control, trials): (&str, &str, &[&str]),
) -> Result<(), ValidationError> {
    for (arm, force) in
        std::iter::once(("control", control)).chain(trials.iter().map(|force| ("trial", *force)))
    {
        let binding = (definition, arm, force);
        let id = arm_id(source.case_id(), binding);
        if !census.may_derive_from(&id, source.timing().expect("experiment source lifecycle")) {
            continue;
        }
        let request = bind_id(source, id, force);
        if let Some(reason) = disposition(&request) {
            census.dispositions.insert(request.case_id().into(), reason);
        }
        census.insert(&request, definition)?;
    }
    Ok(())
}

pub(in crate::benchmark::preflight) fn disposition(request: &CaseRequest) -> Option<String> {
    use crate::worker::experiment_controls::Control;
    let control = Control::parse(request.force_path()).ok().flatten()?;
    match control {
        Control::Ceiling(Some(workers)) if workers > crate::worker::granted_workers(0) => Some(format!(
            "hardware-deferred: exact ceiling {workers} exceeds this process's admitted CPU allocation {}; runnable force retained; no selected-team or performance claim",
            crate::worker::granted_workers(0)
        )),
        Control::CacheDetect(true) if !cfg!(all(any(target_os = "windows", target_os = "macos"), any(target_arch = "x86", target_arch = "x86_64"))) => Some(
            "hardware-deferred: cache-detection experiment targets native Windows/macOS x86; this Linux/default detector is preserved; run the same selector on its named native host".into()
        ),
        Control::NativePacking(true) if !train_station::CpuFeatures::detect().avx2() => Some("hardware-deferred: native packing requires permitted OS-enabled AVX2; ordinary fallback is not an optimized trial receipt".into()),
        Control::Streaming(true) if !train_station::CpuFeatures::detect().sse2() => Some("hardware-deferred: streaming-store trial requires permitted OS-enabled SSE2; ordinary fallback is not an optimized trial receipt".into()),
        _ => None,
    }
}

pub(in crate::benchmark) fn receipt(
    request: &CaseRequest,
    engine: &str,
    stderr: &[u8],
) -> Result<(), ValidationError> {
    if engine == "candidate"
        && request
            .force_path()
            .is_some_and(|force| force.name() == "arm-tuning-existing")
        && request
            .timing()
            .is_some_and(|ticket| ticket.scope() == TimingScope::ForwardWarm)
        && crate::worker::is_prepared_stateful(request)
    {
        let text = std::str::from_utf8(stderr)
            .map_err(|_| ValidationError::setup("tuning fixture receipt is not UTF-8"))?;

        let hits = text
            .lines()
            .filter_map(|line| {
                line.strip_prefix("B3G_TUNING origin=synthetic-analytical fixture_hits=")
            })
            .try_fold(0u64, |total, value| {
                value.parse::<u64>().map(|hits| total.saturating_add(hits))
            })
            .map_err(|_| ValidationError::setup("tuning fixture receipt is malformed"))?;

        if hits == 0 {
            return Err(ValidationError::setup(
                "tracked tuning trial did not read an existing analytical correctness fixture",
            ));
        }
    }

    if engine != "candidate"
        || request
            .force_path()
            .is_none_or(|force| force.name() != "arm-step-stages")
    {
        return Ok(());
    }

    let text = std::str::from_utf8(stderr)
        .map_err(|_| ValidationError::setup("step diagnostic receipt is not UTF-8"))?;

    let mut total = [0u64; 4];

    for line in text
        .lines()
        .filter_map(|line| line.strip_prefix("B3G_STAGES "))
    {
        let fields: Vec<_> = line.split_whitespace().collect();

        if fields.len() != 4 {
            return Err(ValidationError::setup(
                "step diagnostic stage count differs",
            ));
        }

        for (index, name) in ["forward=", "loss=", "backward=", "update="]
            .into_iter()
            .enumerate()
        {
            let count = fields[index]
                .strip_prefix(name)
                .and_then(|value| value.parse::<u64>().ok())
                .ok_or_else(|| {
                    ValidationError::setup("step diagnostic stage receipt is malformed")
                })?;

            total[index] = total[index].saturating_add(count);
        }
    }

    if total.contains(&0) {
        return Err(ValidationError::setup(
            "step diagnostic omitted a completed forward, loss, backward or update phase",
        ));
    }

    Ok(())
}

#[cfg(test)]
pub(in crate::benchmark::preflight) fn bind(
    source: &CaseRequest,
    (definition, arm, force): (&str, &str, &str),
) -> CaseRequest {
    bind_id(
        source,
        arm_id(source.case_id(), (definition, arm, force)),
        force,
    )
}

fn arm_id(source: &str, (definition, arm, force): (&str, &str, &str)) -> String {
    format!("{definition}-{arm}-{force}-{source}")
}

fn bind_id(source: &CaseRequest, id: String, force: &str) -> CaseRequest {
    CaseRequest::new(
        id,
        (source.operation_name(), source.semantic_version()),
        (source.attributes().to_vec(), source.fixture().to_vec()),
    )
    .with_run_kind(source.run_kind())
    .with_timing(source.timing().expect("experiment source lifecycle"))
    .with_force_path(force, "1.0.0")
}
