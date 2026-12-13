//! Per-phase memory observations: process RSS, owner/pool counters and named unavailable capabilities.
use super::json_util::number;
use super::memory_os::{high_water, metric, resident};
use crate::ValidationError;
use crate::report::JsonValue;

pub(super) fn snapshot(
    phase: &str,
    runtime: Option<&train_station::Runtime>,
) -> Result<JsonValue, ValidationError> {
    let mut metrics = process_metrics(phase)?;
    if let Some(runtime) = runtime {
        push_runtime_metrics(&mut metrics, runtime, phase)?;
    }
    push_unavailable_metrics(&mut metrics, phase)?;
    if runtime.is_none() {
        metrics.push(metric(
            ("backing_charge", "bytes", "no live Runtime"),
            phase,
            Err(
                "Runtime has not been created or has been destroyed; no owned diagnostic snapshot"
                    .into(),
            ),
        )?);
    }

    JsonValue::pairs(&[
        ("phase", JsonValue::String(phase.into())),
        ("measurements", JsonValue::Array(metrics)),
    ])
}

/// The snapshot taken while the sampler's peak is known: the ordinary snapshot plus the
/// sampled `phase_peak_rss` measurement.
pub(super) fn phase_peak_snapshot(
    runtime: &train_station::Runtime,
    peak: Result<u64, String>,
    interval: u64,
) -> Result<JsonValue, ValidationError> {
    let mut phase_peak = snapshot("phase_peak", Some(runtime))?;
    let measured = metric(
        (
            "phase_peak_rss",
            "bytes",
            "smaps_rollup Rss sampled in a separate observer; includes observer footprint",
        ),
        "phase_peak",
        peak,
    )?;
    let measured = sampled(measured, interval)?;
    push_metric(&mut phase_peak, measured);

    Ok(phase_peak)
}

fn process_metrics(phase: &str) -> Result<Vec<JsonValue>, ValidationError> {
    Ok(vec![
        metric(
            (
                "process_rss",
                "bytes",
                "Linux /proc/self/smaps_rollup Rss, kB * 1024",
            ),
            phase,
            resident(),
        )?,
        metric(
            (
                "process_lifetime_high_water_rss",
                "bytes",
                "Linux LP64 glibc getrusage RUSAGE_SELF ru_maxrss KiB * 1024; never a resettable phase peak",
            ),
            phase,
            high_water(),
        )?,
    ])
}

fn push_runtime_metrics(
    metrics: &mut Vec<JsonValue>,
    runtime: &train_station::Runtime,
    phase: &str,
) -> Result<(), ValidationError> {
    let diagnostics = runtime.memory_diagnostics();
    push_header_metrics(metrics, &diagnostics, phase)?;
    push_counter_metrics(metrics, (runtime, &diagnostics), phase)
}

fn push_header_metrics(
    metrics: &mut Vec<JsonValue>,
    diagnostics: &train_station::memory::PoolDiagnostics,
    phase: &str,
) -> Result<(), ValidationError> {
    metrics.push(metric(("completed_pool_payload_deallocations", "count", "Pool::retire drops Block payload before recording header destruction; excludes final pool destruction"), phase, Ok(diagnostics.header_destroys))?);
    metrics.push(metric(
        (
            "header_struct_bytes",
            "bytes",
            "live pool headers * size_of<Block>; excludes allocator overhead",
        ),
        phase,
        Ok(diagnostics
            .header_allocs
            .saturating_sub(diagnostics.header_destroys)
            * std::mem::size_of::<train_station::memory::Block>() as u64),
    )?);

    Ok(())
}

fn push_counter_metrics(
    metrics: &mut Vec<JsonValue>,
    sources: (
        &train_station::Runtime,
        &train_station::memory::PoolDiagnostics,
    ),
    phase: &str,
) -> Result<(), ValidationError> {
    let (runtime, diagnostics) = sources;
    let memory = runtime.memory_stats();
    let packed = runtime.packed_cache_stats();
    let tuning = runtime.tuning_stats();
    let plan = runtime.plan_cache_stats();

    for (name, value, unit) in [
        (
            "requested_live",
            memory.requested_live_bytes() as u64,
            "bytes",
        ),
        (
            "installed_backing",
            memory.installed_backing() as u64,
            "bytes",
        ),
        ("backing_charge", memory.backing_charge() as u64, "bytes"),
        ("ready_cached", memory.cached_charge() as u64, "bytes"),
        (
            "lifetime_high_water_backing",
            diagnostics.peak_installed as u64,
            "bytes",
        ),
        (
            "lifetime_high_water_charge",
            diagnostics.peak_charged as u64,
            "bytes",
        ),
        ("payload_allocations", diagnostics.upstream, "count"),
        ("header_allocations", diagnostics.header_allocs, "count"),
        ("header_deallocations", diagnostics.header_destroys, "count"),
        ("hits", diagnostics.hits, "count"),
        ("misses", diagnostics.misses, "count"),
        ("evictions", diagnostics.evictions, "count"),
        (
            "maintenance_opportunities",
            diagnostics.maintenance_opportunities,
            "count",
        ),
        (
            "maintenance_slots_inspected",
            diagnostics.slots_inspected,
            "count",
        ),
        (
            "packed_resident_attribution",
            packed.cache_bytes as u64,
            "bytes",
        ),
        (
            "packed_borrowed_attribution",
            packed.borrowed_bytes as u64,
            "bytes",
        ),
        ("packed_written", packed.packed_bytes, "bytes"),
        ("packed_entries", packed.entries as u64, "count"),
        ("plan_metadata", plan.retained_bytes as u64, "bytes"),
        ("tuning_records", tuning.records() as u64, "count"),
        ("tuning_metadata", tuning.record_bytes(), "bytes"),
        ("tuning_trial_runs", tuning.trial_runs(), "count"),
        (
            "persistent_workers",
            runtime.cpu_executor().started_worker_count() as u64,
            "count",
        ),
    ] {
        metrics.push(metric(
            (
                name,
                unit,
                "Train Station owner/pool diagnostics; cumulative events or current named bytes",
            ),
            phase,
            Ok(value),
        )?);
    }

    Ok(())
}

fn push_unavailable_metrics(
    metrics: &mut Vec<JsonValue>,
    phase: &str,
) -> Result<(), ValidationError> {
    for (name, reason) in [
        (
            "metadata_total",
            "complete heap/header/task/code metadata byte instrumentation unavailable; plan/tuning counters are subsets",
        ),
        (
            "saved_activation_bytes",
            "independent saved-storage attribution unavailable; live bytes include saved storage",
        ),
        (
            "tuning_trial_scratch_bytes",
            "trial scratch retires inside prepare; current per-trial attribution unavailable, backing high-water includes it",
        ),
        (
            "worker_task_storage_bytes",
            "persistent task-slot byte attribution unavailable; process RSS and metadata_total are distinct scopes",
        ),
        ("observed_copy_bytes", "no copy-traffic instrumentation"),
        ("observed_zero_bytes", "no zeroing-traffic instrumentation"),
        (
            "in_flight_bytes",
            "async submissions are a later stage; CPU completion is synchronous",
        ),
        (
            "packed_locality_replica_bytes",
            "per-locality replica attribution is unavailable on this target",
        ),
        (
            "worker_stack_bytes",
            "reserved/committed worker-stack byte attribution unavailable; process RSS includes resident stacks",
        ),
    ] {
        metrics.push(metric(
            (name, "bytes", "capability unavailable"),
            phase,
            Err(reason.into()),
        )?);
    }

    Ok(())
}

fn sampled(value: JsonValue, interval: u64) -> Result<JsonValue, ValidationError> {
    let object = value.as_object().expect("measurement");
    if object.get("value").expect("measurement").is_null() {
        return Ok(value);
    }

    let mut fields = object.fields().to_vec();
    for (key, value) in &mut fields {
        if key == "quality" {
            *value = JsonValue::String("sampled_lower_bound".into());
        }
    }

    fields.push((
        "sampling_interval_nanoseconds".into(),
        number(interval.max(1))?,
    ));

    JsonValue::object(fields)
}

fn push_metric(observation: &mut JsonValue, metric: JsonValue) {
    let JsonValue::Object(object) = observation else {
        unreachable!()
    };

    let mut fields = object.fields().to_vec();
    let (_, JsonValue::Array(metrics)) = fields
        .iter_mut()
        .find(|(key, _)| key == "measurements")
        .expect("snapshot")
    else {
        unreachable!()
    };

    metrics.push(metric);
    *observation = JsonValue::object(fields).expect("unique fields");
}
