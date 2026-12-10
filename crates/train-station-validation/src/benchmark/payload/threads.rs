//! Worker budgets, selected admissions, and unavailable utilization observations.

use super::{BlockRow, JsonValue, ValidationError, number, text};

pub(super) fn measurements(row: &BlockRow) -> Result<Vec<JsonValue>, ValidationError> {
    let facts = [
        (
            "candidate_worker_budget",
            Some(row.candidate_budget),
            "candidate timing ticket",
            None,
        ),
        (
            "reference_worker_budget",
            row.reference_budget,
            "reference timing ticket",
            Some("no paired reference block"),
        ),
        (
            "candidate_selected_workers",
            (row.team_size != 0).then_some(row.team_size),
            "maximum SelectedPath admission",
            Some("no candidate selected path"),
        ),
        (
            "candidate_uniform_selected_workers",
            row.uniform_workers,
            "uniform SelectedPath admission",
            Some("selected path admissions differ or are absent"),
        ),
        (
            "reference_actual_workers",
            row.reference_admission,
            "reference observation",
            Some("native executing team is not observed"),
        ),
        (
            "candidate_active_worker_utilization",
            None,
            "worker observation",
            Some("active worker utilization is not observed"),
        ),
        (
            "reference_active_worker_utilization",
            None,
            "worker observation",
            Some("active worker utilization is not observed"),
        ),
    ];
    facts
        .into_iter()
        .map(|(name, value, source, reason)| {
            JsonValue::pairs(&[
                ("name", text(name)),
                (
                    "value",
                    value.map_or(Ok(JsonValue::Null), |value| number(u64::from(value)))?,
                ),
                ("quantity", text("absolute")),
                ("unit", text("count")),
                ("source", text(source)),
                ("scope", JsonValue::String(row.scope.clone())),
                ("phase", text("block")),
                (
                    "quality",
                    text(if value.is_some() {
                        "exact"
                    } else {
                        "unavailable"
                    }),
                ),
                (
                    "unavailable_reason",
                    if value.is_some() {
                        JsonValue::Null
                    } else {
                        text(reason.unwrap_or("unobserved"))
                    },
                ),
            ])
        })
        .collect()
}

#[cfg(test)]
mod tests;
