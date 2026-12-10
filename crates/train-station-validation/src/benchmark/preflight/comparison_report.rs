//! Frozen comparison artifacts retain every raw pair and the shared statistical verdict.

use std::io::{BufWriter, Write};
use std::path::Path;

use super::comparison::Comparator;
use super::io_error;
use crate::ValidationError;
use crate::benchmark::json_util::{float, number, optional_float, text};
use crate::benchmark::timing::BlockRow;
use crate::benchmark::{Budget, payload};
use crate::report::{JsonValue, write_json};

pub(super) fn write(
    directory: &Path,
    rows: &[BlockRow],
    (comparator, budget, descriptor): (Comparator, &Budget, &str),
) -> Result<(), ValidationError> {
    let mut output =
        BufWriter::new(std::fs::File::create(directory.join("blocks.jsonl")).map_err(io_error)?);

    for row in rows {
        let calibration = row
            .calibration
            .iter()
            .map(|block| {
                JsonValue::pairs(&[
                    ("iterations", number(u64::from(block.cycles))?),
                    ("warmup", number(u64::from(block.warmup))?),
                    ("wall_ns", number(block.wall_ns)?),
                ])
            })
            .collect::<Result<Vec<_>, _>>()?;
        let value = JsonValue::pairs(&[
            ("record_id", text(&row.record_id)),
            ("case_id", text(&row.case_id)),
            ("scope_id", text(&row.scope)),
            ("shape_class", text(&row.shape_class)),
            ("candidate_engine", text("candidate")),
            ("reference_engine", text(comparator.engine_id())),
            ("process_repeat", number(row.repeat_index)?),
            ("block_index", number(row.block_index)?),
            ("ab_order", text(row.ab_order)),
            ("iterations", number(row.iterations)?),
            ("candidate_ns", float(row.wall_ns)?),
            (
                "reference_ns_per_call",
                optional_float(row.reference_ns_per_call)?,
            ),
            ("candidate_budget", number(u64::from(row.candidate_budget))?),
            (
                "reference_budget",
                row.reference_budget
                    .map_or(Ok(JsonValue::Null), |budget| number(u64::from(budget)))?,
            ),
            ("status", text(&row.status)),
            (
                "status_reason",
                row.reason.as_deref().map_or(JsonValue::Null, text),
            ),
            ("oracle_eligible", JsonValue::Bool(row.oracle_eligible)),
            ("oracle_reason", text(&row.oracle_reason)),
            ("speed_eligible", JsonValue::Bool(row.speed_eligible)),
            ("speed_reason", text(&row.speed_reason)),
            ("calibration", JsonValue::Array(calibration)),
            ("descriptor_sha256", text(descriptor)),
            ("raw_frames", text("repeats/")),
        ])?;

        write_json(&value, &mut output)?;
        writeln!(output).map_err(io_error)?;
    }

    output.flush().map_err(io_error)?;
    let statistics = payload::comparison_statistics(
        rows,
        (comparator.engine_id(), descriptor),
        (budget.repeats(), budget.blocks()),
    )?;

    let mut output =
        BufWriter::new(std::fs::File::create(directory.join("statistics.json")).map_err(io_error)?);
    write_json(&statistics, &mut output)?;
    output.flush().map_err(io_error)
}
