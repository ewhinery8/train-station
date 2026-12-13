//! Compatible sample references and independently recomputed statistics.
use std::collections::{BTreeMap, HashMap, HashSet};

use super::integer;
use crate::ValidationError;
use crate::report::bundle::{payload, string};
use crate::report::fields::{get, object_of, schema_error};
use crate::report::{JsonObject, JsonValue};

pub(super) fn verify(records: &[JsonValue]) -> Result<(), ValidationError> {
    let run = string(object_of(&records[0])?, "run_id")?;

    let index: HashMap<_, _> = records
        .iter()
        .map(|record| Ok((string(object_of(record)?, "record_id")?, record)))
        .collect::<Result<_, ValidationError>>()?;

    let manifest = payload(&records[0])?;
    let sources: HashSet<_> = get(manifest, "validation_sources")?
        .as_array()
        .expect("schema")
        .iter()
        .map(|source| string(object_of(source).expect("schema"), "run_id"))
        .collect::<Result<_, _>>()?;

    let mut memory_phases: HashMap<&str, HashSet<&str>> = HashMap::new();
    for record in records {
        if string(object_of(record)?, "kind")? != "benchmark_sample" {
            continue;
        }

        let sample = payload(record)?;
        if string(sample, "experiment")? == "memory" {
            record_memory_phase(sample, &mut memory_phases)?;
        }

        verify_references(sample, run, (&index, &sources))?;
        if string(sample, "experiment")? == "memory" {
            reject_memory_wall_time(records)?;
        }
    }

    for phases in memory_phases.values() {
        require_lifecycle_phases(phases)?;
    }

    let summary = payload(records.last().expect("summary"))?;
    for statistic in get(summary, "statistics")?.as_array().expect("schema") {
        statistic_check(object_of(statistic)?, &index)?;
    }

    for comparison in get(summary, "performance_comparisons")?
        .as_array()
        .expect("schema")
    {
        let comparison = object_of(comparison)?;
        if string(comparison, "eligibility")? == "eligible" {
            verify_comparison(comparison, summary, &index)?;
        }
    }

    Ok(())
}

/// Records the single lifecycle phase of one memory snapshot, once per case.
fn record_memory_phase<'a>(
    sample: &'a JsonObject,
    memory_phases: &mut HashMap<&'a str, HashSet<&'a str>>,
) -> Result<(), ValidationError> {
    let phases = memory_phases.entry(string(sample, "case_id")?).or_default();
    let metrics = get(sample, "measurements")?.as_array().expect("schema");
    let mut phase = None;
    for metric in metrics {
        let measured = object_of(metric)?;
        let current = string(measured, "phase")?;

        if phase.is_some_and(|phase| phase != current) {
            return Err(schema_error("snapshot mixes lifecycle phases"));
        }

        phase = Some(current);
    }

    if let Some(phase) = phase
        && !phases.insert(phase)
    {
        return Err(schema_error("duplicate memory phase"));
    }

    Ok(())
}

/// Every validation reference is a passing local result of the same case or a declared source.
fn verify_references(
    sample: &JsonObject,
    run: &str,
    known: (&HashMap<&str, &JsonValue>, &HashSet<&str>),
) -> Result<(), ValidationError> {
    let (index, sources) = known;
    for reference in get(sample, "validation_references")?
        .as_array()
        .expect("schema")
    {
        let reference = object_of(reference)?;
        let target_run = string(reference, "run_id")?;

        if target_run == run {
            let target = index
                .get(string(reference, "record_id")?)
                .ok_or_else(|| schema_error("unknown local validation reference"))?;

            if string(object_of(target)?, "kind")? != "validation_result"
                || string(payload(target)?, "status")? != "pass"
                || get(payload(target)?, "case_id")? != get(sample, "case_id")?
            {
                return Err(schema_error(
                    "sample references incompatible validation result",
                ));
            }
        } else if !sources.contains(target_run) {
            return Err(schema_error("undeclared validation source"));
        }
    }
    Ok(())
}

/// A report holds memory or timing statistics, never both.
fn reject_memory_wall_time(records: &[JsonValue]) -> Result<(), ValidationError> {
    if get(payload(records.last().expect("summary"))?, "statistics")?
        .as_array()
        .expect("schema")
        .iter()
        .any(|stat| {
            object_of(stat)
                .ok()
                .and_then(|object| object.get("metric"))
                .and_then(JsonValue::as_str)
                == Some("wall_time")
        })
    {
        return Err(schema_error(
            "memory and timing experiments must be separate",
        ));
    }
    Ok(())
}

fn require_lifecycle_phases(phases: &HashSet<&str>) -> Result<(), ValidationError> {
    for required in [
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
    ] {
        if !phases.contains(required) {
            return Err(schema_error("memory experiment missing lifecycle phase"));
        }
    }
    Ok(())
}

fn number(object: &JsonObject, key: &str) -> Result<f64, ValidationError> {
    get(object, key)?
        .as_number()
        .map(|number| number.as_float())
        .ok_or_else(|| schema_error("expected numeric statistic"))
}

fn statistic_check(
    stat: &JsonObject,
    records: &HashMap<&str, &JsonValue>,
) -> Result<(), ValidationError> {
    let mut repeats: BTreeMap<u64, Vec<f64>> = BTreeMap::new();
    let mut seen = HashSet::new();
    for id in get(stat, "sample_record_ids")?.as_array().expect("schema") {
        let id = id.as_str().expect("schema");
        if !seen.insert(id) {
            return Err(schema_error("duplicate statistic sample"));
        }

        let record = records
            .get(id)
            .ok_or_else(|| schema_error("unknown statistic sample"))?;
        if string(object_of(record)?, "kind")? != "benchmark_sample" {
            return Err(schema_error("statistic reference is not a sample"));
        }

        let sample = payload(record)?;
        if ["case_id", "engine_id", "profile_id"]
            .iter()
            .any(|key| sample.get(key) != stat.get(key))
            || get(object_of(get(sample, "scope")?)?, "scope_id")? != get(stat, "scope_id")?
            || string(sample, "status")? != "pass"
        {
            return Err(schema_error("incompatible statistic sample"));
        }

        let measurement = get(sample, "measurements")?
            .as_array()
            .expect("schema")
            .iter()
            .filter_map(JsonValue::as_object)
            .find(|measurement| measurement.get("name") == stat.get("metric"))
            .ok_or_else(|| schema_error("statistic metric absent from sample"))?;

        if string(measurement, "quantity")? != "absolute"
            || string(measurement, "quality")? == "unavailable"
        {
            return Err(schema_error(
                "statistic uses delta or unavailable measurement",
            ));
        }

        let unit = string(stat, "unit")?;
        let raw_unit = string(measurement, "unit")?;
        let mut value = number(measurement, "value")?;

        if matches!(unit, "nanoseconds_per_invocation" | "nanoseconds_per_cycle")
            && raw_unit == "nanoseconds"
        {
            value /= integer(sample, "iterations")? as f64;
        } else if unit != raw_unit {
            return Err(schema_error("statistic unit mismatch"));
        }

        repeats
            .entry(integer(sample, "process_repeat")?)
            .or_default()
            .push(value);
    }

    if repeats.len() as u64 != integer(stat, "process_repeats")?
        || repeats
            .values()
            .any(|blocks| blocks.len() as u64 != integer(stat, "block_count").unwrap_or(u64::MAX))
    {
        return Err(schema_error("statistic process/block counts mismatch"));
    }

    let medians: Vec<_> = repeats.values_mut().map(|values| median(values)).collect();
    let repeats_count = medians.len();
    let seed = integer(stat, "bootstrap_seed")?;
    let resamples = integer(stat, "resample_count")?;

    if resamples > 10000 || repeats_count as u64 * resamples > 1_000_000 {
        return Err(schema_error(
            "statistics resampling exceeds verification budget",
        ));
    }

    let (q1, expected, q3, lower) =
        crate::benchmark::statistics::bootstrap(&medians, seed, resamples as u32);

    for (key, value) in [
        ("median", expected),
        ("first_quartile", q1),
        ("third_quartile", q3),
    ] {
        equal(number(stat, key)?, value)?;
    }

    if let Some(interval) = get(stat, "confidence_interval")?.as_object() {
        equal(number(interval, "level")?, 0.95)?;
        equal(number(interval, "lower")?, lower)?;
        equal(
            number(interval, "upper")?,
            crate::benchmark::statistics::bootstrap_upper(&medians, seed, resamples as u32)
                .max(lower),
        )?;
    }

    Ok(())
}

fn median(values: &mut [f64]) -> f64 {
    values.sort_by(f64::total_cmp);
    let middle = values.len() / 2;

    if values.len().is_multiple_of(2) {
        (values[middle - 1] + values[middle]) / 2.0
    } else {
        values[middle]
    }
}

fn equal(actual: f64, expected: f64) -> Result<(), ValidationError> {
    if (actual - expected).abs() > 1e-9 * expected.abs().max(1.0) {
        return Err(schema_error("statistic disagrees with raw samples"));
    }
    Ok(())
}

fn verify_comparison(
    comparison: &JsonObject,
    summary: &JsonObject,
    records: &HashMap<&str, &JsonValue>,
) -> Result<(), ValidationError> {
    let stat = get(summary, "statistics")?
        .as_array()
        .expect("schema")
        .iter()
        .filter_map(JsonValue::as_object)
        .find(|stat| {
            stat.get("engine_id") == comparison.get("candidate_engine")
                && ["case_id", "profile_id", "scope_id", "metric"]
                    .iter()
                    .all(|key| stat.get(key) == comparison.get(key))
        })
        .ok_or_else(|| schema_error("comparison lacks compatible source statistics"))?;

    let mut repeats: BTreeMap<u64, (Vec<f64>, Vec<f64>)> = BTreeMap::new();
    for id in get(stat, "sample_record_ids")?.as_array().expect("schema") {
        let record = records
            .get(id.as_str().expect("schema"))
            .ok_or_else(|| schema_error("comparison references absent sample"))?;
        let sample = payload(record)?;

        if string(sample, "experiment")? != "timing"
            || string(sample, "status")? != "pass"
            || string(object_of(get(sample, "roofline")?)?, "oracle_eligibility")? != "eligible"
            || !matches!(
                sample.get("ab_order").and_then(JsonValue::as_str),
                Some("candidate_reference" | "reference_candidate")
            )
        {
            return Err(schema_error("comparison uses ineligible raw sample"));
        }

        let measurements = get(sample, "measurements")?.as_array().expect("schema");
        let metric = |name: &str, unit: &str| -> Result<f64, ValidationError> {
            let found = measurements
                .iter()
                .filter_map(JsonValue::as_object)
                .find(|measurement| {
                    measurement.get("name").and_then(JsonValue::as_str) == Some(name)
                })
                .ok_or_else(|| schema_error("paired comparison measurement missing"))?;

            if string(found, "unit")? != unit || string(found, "quantity")? != "absolute" {
                return Err(schema_error("paired comparison unit/quantity mismatch"));
            }

            number(found, "value")
        };

        let iterations = integer(sample, "iterations")? as f64;
        equal(metric("reference_iterations", "count")?, iterations)?;

        let values = repeats
            .entry(integer(sample, "process_repeat")?)
            .or_default();
        values
            .0
            .push(metric("wall_time", "nanoseconds")? / iterations);
        values
            .1
            .push(metric("reference_wall_time", "nanoseconds")? / iterations);
    }

    if repeats.len() < 2 {
        return Err(schema_error("comparison needs independent process repeats"));
    }

    let mut ratios = Vec::with_capacity(repeats.len());
    for (candidate, reference) in repeats.values_mut() {
        let denominator = median(candidate);
        if denominator <= 0.0 {
            return Err(schema_error("comparison denominator is not positive"));
        }
        ratios.push(median(reference) / denominator);
    }

    equal(number(comparison, "speedup")?, median(&mut ratios.clone()))?;
    let seed = integer(stat, "bootstrap_seed")?;
    let count = integer(stat, "resample_count")? as u32;
    let (_, _, _, lower) = crate::benchmark::statistics::bootstrap(&ratios, seed, count);
    let upper = crate::benchmark::statistics::bootstrap_upper(&ratios, seed, count).max(lower);

    let interval = object_of(get(comparison, "confidence_interval")?)?;
    equal(number(interval, "level")?, 0.95)?;
    equal(number(interval, "lower")?, lower)?;
    equal(number(interval, "upper")?, upper)?;

    if (string(comparison, "claim")? == "faster" && lower <= 1.0)
        || (string(comparison, "claim")? == "slower" && upper >= 1.0)
    {
        return Err(schema_error("comparison claim contradicts interval"));
    }

    Ok(())
}
