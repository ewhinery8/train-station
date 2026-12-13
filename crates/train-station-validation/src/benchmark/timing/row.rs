//! Timed row metadata and semantic eligibility; collection policy lives in timing.

use super::timing_shape::{Observed, assumption, observe, shape_roofline};
use super::{BlockRow, TimingJob, pair_order};
use crate::benchmark::{
    eligibility::{Gate, Verdict, configured_budget_match, judge},
    scopes::WorkItem,
    timing_status::status_of,
};
use crate::worker::{TimedFacts, TimingScope, WorkerOutcome};

pub(super) struct RowInput<'a> {
    pub(super) job: &'a TimingJob<'a>,
    pub(super) item: &'a WorkItem,
    pub(super) outcome: &'a WorkerOutcome,
    pub(super) index: (u32, u32),
    /// Controller wall for `process_cold` (spawn through first result).
    pub(super) controller_ns: Option<u64>,
    pub(super) reference: Option<TimedFacts>,
    pub(super) wall_override: Option<u64>,
}

pub(super) fn row_from(input: RowInput<'_>) -> BlockRow {
    let RowInput {
        job,
        item,
        outcome,
        index: (repeat, block),
        controller_ns,
        reference,
        wall_override,
    } = input;
    let ab_order = pair_order(repeat, block, reference.is_some());
    let mut observed = observe(outcome);
    observed.boolean = item.boolean;
    if item.boolean || matches!(item.operation, "eq" | "ne" | "lt" | "le" | "gt" | "ge") {
        observed.flops = 0;
    }
    if matches!(
        item.operation,
        "fill" | "isfinite_int" | "isnan_int" | "isinf_int"
    ) {
        // Fill reads no input. SelectedPath's generic pointwise estimate counts one.
        observed.flops = 0;
        observed.logical_bytes = observed.output_bytes;
        observed.issued_bytes = observed.output_bytes;
        observed.cache_bytes = observed.output_bytes;
        observed.write_only = true;
    } else if item.operation == "copy" {
        observed.flops = 0;
    }
    let forward = matches!(
        item.scope,
        TimingScope::ForwardWarm | TimingScope::ForwardCold
    );
    let declared = item.flops_per_element.filter(|_| forward);
    if let Some(per_element) = declared {
        let width = if item.boolean {
            1
        } else if item.wide_output() {
            8
        } else {
            4
        };
        observed.flops = observed.output_bytes / width * u64::from(per_element);
    }
    let traffic_note = super::super::timing_traffic::adjust(item, outcome, &mut observed);
    let invocation_ns = wall_override.unwrap_or(observed.kernel_ns);
    let wall_ns = controller_ns.unwrap_or(invocation_ns);
    let overhead_ns = match controller_ns {
        Some(controller) => controller.saturating_sub(invocation_ns) as f64,
        None => job.probe.dispatch_floor_ns,
    };
    let path_ids = match outcome {
        WorkerOutcome::Timed { paths, .. } => paths.iter().map(|path| path.identifier()).collect(),
        _ => Vec::new(),
    };
    let shape_class = item.shape_class();
    let verdict = verdict_of(job, item, (&observed, (&shape_class, &path_ids), reference));
    let shaped = shape_roofline(
        job.probe,
        &observed,
        (invocation_ns, verdict.oracle_eligible),
    );
    let (status, reason) = status_of(&observed, (&shaped, wall_ns), job.budget.min_block_ns());
    let mut assumptions = assumption((&observed, &shaped), declared.is_some(), job.probe);
    if let Some(note) = traffic_note {
        assumptions.push_str(&note);
    }
    BlockRow {
        profile: job.profile.to_string(),
        warmup: job.budget.warmup(),
        calibration: Vec::new(),
        case_id: item.case_id.clone(),
        operation: item.operation.to_string(),
        scope: item.scope.as_str().to_string(),
        class_name: item.class_name.to_string(),
        shape_class,
        inputs: item.operands(),
        boolean: item.boolean,
        tracking: item.tracking,
        pattern: item.pattern,
        attributes: item.exact.as_ref().map_or_else(
            || item.attributes.to_vec(),
            |request| request.attributes().to_vec(),
        ),
        path_ids,
        workers: item.workers,
        team_size: observed.admitted,
        candidate_budget: observed.worker_budget,
        reference_budget: reference.map(|facts| facts.worker_budget()),
        reference_admission: reference
            .and_then(|facts| (facts.admitted_workers() != 0).then_some(facts.admitted_workers())),
        uniform_workers: observed.uniform_workers,
        repeat_index: u64::from(repeat),
        block_index: u64::from(block),
        ab_order,
        iterations: observed.iterations,
        wall_ns: wall_ns as f64,
        kernel_ns: invocation_ns as f64,
        overhead_ns,
        status,
        reason,
        flops: observed.flops,
        logical_bytes: observed.logical_bytes,
        issued_bytes: observed.issued_bytes,
        cache_bytes: observed.cache_bytes,
        dram_bytes: shaped.dram_bytes,
        assumption: assumptions,
        intensity: shaped.intensity,
        attainable: shaped.attainable,
        attainable_unit: shaped.unit.clone(),
        fraction: shaped.fraction,
        memory_level: shaped.level.clone(),
        bandwidth_known: shaped.bandwidth_known,
        peak_known: shaped.peak_known,
        efficient: shaped.efficient && verdict.oracle_eligible,
        scaling: None,
        oracle_eligible: verdict.oracle_eligible,
        oracle_reason: verdict.oracle_reason.to_string(),
        speed_eligible: verdict.speed_eligible,
        speed_reason: verdict.speed_reason.to_string(),
        reference_ns_per_call: reference
            .map(|facts| facts.kernel_ns() as f64 / f64::from(facts.iterations().max(1))),
        reference_wall_ns: reference.map(|facts| facts.kernel_ns()),
        reference_iterations: reference.map(|facts| facts.iterations()),
        record_id: format!(
            "{}-{}-{}-{}",
            item.case_id,
            item.scope.as_str(),
            repeat,
            block
        ),
    }
}

fn verdict_of(
    job: &TimingJob<'_>,
    item: &WorkItem,
    evidence: (&Observed, (&str, &[String]), Option<TimedFacts>),
) -> Verdict {
    let (observed, (shape_class, path_ids), reference) = evidence;
    let hit = job.source.hit(item.operation);
    let budget = observed.worker_budget;
    judge(Gate {
        skipped: observed.skipped,
        reused_ready: observed.reused,
        fence_omitted: !observed.fenced,
        materialized_inside: observed.materialized
            && !item
                .exact
                .as_ref()
                .is_some_and(super::session::includes_cold_preparation),
        recipe_known: crate::worker::RecipeId::from_contract(&hit.name, &hit.version).is_some(),
        required_results: hit.has_result && job.source.has_summary,
        checksum_match: job.source.checksum_match,
        identity_match: job.source.identity_match,
        configuration_match: job
            .source
            .configuration_match((item.operation, shape_class), path_ids),
        debug_as_release: job.profile == "release-cpu" && observed.debug_build,
        oracle_verdict: hit.class_oracle(shape_class),
        smoke: job.budget.smoke() || job.profile != "release-cpu",
        reference_present: reference.is_some(),
        budget_match: configured_budget_match(budget, reference),
    })
}
