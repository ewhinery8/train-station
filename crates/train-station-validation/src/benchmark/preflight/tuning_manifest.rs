//! Exact dispatch descriptors from the tuning manifest, preserving unmatched rows.

use super::census::Census;
use super::io_error;
use crate::ValidationError;
use crate::report::parse_json;
use crate::worker::{CaseRequest, TimingPattern, TimingScope, TimingTicket};

pub(super) fn resolve(census: &mut Census) -> Result<(), ValidationError> {
    let path = std::path::PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("catalog/tuning.tsv");
    let text = std::fs::read_to_string(path).map_err(io_error)?;
    let mut lines = text.lines();

    if lines.next() != Some("manifest\ttuning-v1\twarmup_calls=200")
        || lines.next()
            != Some(
                "columns\tid\tfamily\toperation\tattributes\tleft\tright\tworkers\tpattern\ttracking\towners\tnative\tscope",
            )
    {
        return Err(invalid("tuning manifest header differs"));
    }

    let mut rows = 0;
    for line in lines {
        let fields = line.split('\t').collect::<Vec<_>>();

        if matches!(fields[0], "fixtures" | "heldout" | "reuse") {
            continue;
        }

        if fields.len() != 12 {
            return Err(invalid("tuning manifest descriptor has missing fields"));
        }

        let scope = match fields[11] {
            "ForwardWarm" => TimingScope::ForwardWarm,
            "ForwardCold" => TimingScope::ForwardCold,
            "ForwardBackward" => TimingScope::ForwardBackward,
            _ => return Err(invalid("unknown tuning manifest lifecycle")),
        };

        let pattern = match fields[7] {
            "Repeated" => TimingPattern::Repeated,
            "Transposed" => TimingPattern::Transposed,
            "AlternatingShape" => TimingPattern::AlternatingShape,
            "AlternatingEqualShape" => TimingPattern::AlternatingEqualShape,
            "PowRange" => TimingPattern::PowRange,
            "PowSpecial" => TimingPattern::PowSpecial,
            "PowVaried" => TimingPattern::PowVaried,
            _ => return Err(invalid("unknown tuning manifest value/layout pattern")),
        };

        let ticket = TimingTicket::new(scope, 128, number(fields[6])?)
            .with_warmup(200)
            .with_tracking(number(fields[8])?)
            .with_owners(number(fields[9])?)
            .with_pattern(pattern)
            .with_shape(shape(fields[4])?, shape(fields[5])?);

        let attributes = integers(fields[3])?
            .into_iter()
            .map(|word| {
                u8::try_from(word).map_err(|_| invalid("tuning manifest attribute byte exceeds U8"))
            })
            .collect::<Result<Vec<_>, _>>()?;

        let request = CaseRequest::new(fields[0], (fields[2], "1.0.0"), (attributes, vec![]))
            .with_timing(ticket);
        census.insert(&request, "historical-tuning")?;

        if fields[10] == "0" {
            census.dispositions.insert(format!("historical-tuning/{}", fields[0]), "manifest native=0 unmatched disposition retained; recipe admission must be established by real selected execution, never inferred from that manifest flag".into());
        } else if fields[10] != "1" {
            return Err(invalid("tuning manifest native disposition is malformed"));
        }

        rows += 1;
    }

    if rows != 123 {
        return Err(invalid(
            "tuning manifest 123-row descriptor population changed",
        ));
    }

    Ok(())
}

fn shape(text: &str) -> Result<(u8, [u32; 3]), ValidationError> {
    let text = text
        .strip_prefix('(')
        .and_then(|text| text.strip_suffix(')'))
        .ok_or_else(|| invalid("tuning manifest shape pair is malformed"))?;
    let (rank, dimensions) = text
        .split_once(", ")
        .ok_or_else(|| invalid("tuning manifest shape pair is truncated"))?;

    let rank = number::<u8>(rank)?;
    let dimensions = integers(dimensions)?
        .into_iter()
        .map(|value| {
            u32::try_from(value).map_err(|_| invalid("tuning manifest extent exceeds U32"))
        })
        .collect::<Result<Vec<_>, _>>()?;

    if rank > 3 {
        return Err(invalid("tuning manifest descriptor rank exceeds three"));
    }

    Ok((
        rank,
        dimensions
            .try_into()
            .map_err(|_| invalid("tuning manifest descriptor needs three dimensions"))?,
    ))
}

fn integers(text: &str) -> Result<Vec<u64>, ValidationError> {
    let value = parse_json(text.as_bytes())?;
    value
        .as_array()
        .ok_or_else(|| invalid("tuning manifest integer array expected"))?
        .iter()
        .map(|value| {
            value
                .as_number()
                .and_then(|number| number.as_integer())
                .and_then(|number| u64::try_from(number).ok())
                .ok_or_else(|| invalid("tuning manifest unsigned integer expected"))
        })
        .collect()
}

fn number<T: std::str::FromStr>(text: &str) -> Result<T, ValidationError> {
    text.parse()
        .map_err(|_| invalid("tuning manifest integer is malformed"))
}

fn invalid(message: &str) -> ValidationError {
    ValidationError::setup(message)
}

#[cfg(test)]
mod tests;
