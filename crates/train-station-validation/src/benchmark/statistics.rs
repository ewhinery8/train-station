//! Repeat aggregation of per-call block times and deterministic cluster bootstrap.

use super::probe;
use super::timing::BlockRow;

pub(super) fn fill_scaling(rows: &mut [BlockRow]) {
    let mut index = 0;

    while index < rows.len() {
        let family = family_name(&rows[index].case_id).to_string();
        let scope = rows[index].scope.clone();
        let serial = median_wall(rows, (&family, &scope, true));
        let pooled = median_wall(rows, (&family, &scope, false));

        let selected: Vec<&BlockRow> = rows
            .iter()
            .filter(|row| family_name(&row.case_id) == family && row.scope == scope)
            .collect();

        let team = selected
            .iter()
            .find(|row| row.workers != 1)
            .and_then(|row| row.uniform_workers);
        let matched = team.is_some_and(|team| {
            selected
                .iter()
                .all(|row| row.uniform_workers == Some(if row.workers == 1 { 1 } else { team }))
        });

        let scaling = match (serial, pooled, team) {
            (Some(serial_ns), Some(pooled_ns), Some(team)) if matched && pooled_ns > 0.0 => {
                Some(serial_ns / (pooled_ns * f64::from(team)))
            }
            _ => None,
        };

        for row in rows.iter_mut() {
            if family_name(&row.case_id) == family && row.scope == scope {
                row.scaling = scaling;
            }
        }

        index += 1;
    }
}

fn family_name(case_id: &str) -> &str {
    case_id
        .trim_end_matches("-serial")
        .trim_end_matches("-pooled")
}

fn median_wall(rows: &[BlockRow], key: (&str, &str, bool)) -> Option<f64> {
    let (family, scope, serial) = key;
    let samples: Vec<f64> = rows
        .iter()
        .filter(|row| {
            family_name(&row.case_id) == family
                && row.scope == scope
                && (row.workers == 1) == serial
                && row.status == "pass"
        })
        .map(BlockRow::ns_per_call)
        .collect();

    if samples.is_empty() {
        None
    } else {
        Some(probe::median(&samples))
    }
}

pub(super) fn repeat_medians(rows: &[BlockRow], case_id: &str, scope: &str) -> Vec<f64> {
    let mut repeats = Vec::new();

    for row in rows {
        if row.case_id != case_id || row.scope != scope || row.wall_ns <= 0.0 {
            continue;
        }

        if !repeats.iter().any(|(index, _)| *index == row.repeat_index) {
            let blocks: Vec<f64> = rows
                .iter()
                .filter(|other| {
                    other.case_id == case_id
                        && other.scope == scope
                        && other.repeat_index == row.repeat_index
                        && other.wall_ns > 0.0
                })
                .map(|other| other.ns_per_call())
                .collect();

            repeats.push((row.repeat_index, probe::median(&blocks)));
        }
    }

    repeats.sort_by_key(|(index, _)| *index);
    repeats.into_iter().map(|(_, value)| value).collect()
}

/// Each process contributes one ratio from its matched AB/BA blocks. A
/// missing reference or failed candidate block makes the entire series
/// ineligible; no measured block is deleted to improve a comparison.
pub(super) fn paired_repeat_ratios(rows: &[&BlockRow], expected: (u32, u32)) -> Option<Vec<f64>> {
    let (repeats_expected, blocks_expected) = expected;

    if repeats_expected < 2
        || rows.len() != repeats_expected as usize * blocks_expected as usize
        || rows.iter().any(|row| {
            row.status != "pass"
                || !row.speed_eligible
                || row.wall_ns <= 0.0
                || row.reference_iterations != u32::try_from(row.iterations).ok()
                || row.reference_wall_ns.is_none_or(|wall| wall == 0)
                || !row
                    .reference_ns_per_call
                    .is_some_and(|value| value.is_finite() && value > 0.0)
        })
    {
        return None;
    }

    let mut repeats = Vec::new();
    let mut expected_blocks = None;

    for row in rows {
        if repeats.iter().any(|(index, _)| *index == row.repeat_index) {
            continue;
        }

        let group: Vec<&BlockRow> = rows
            .iter()
            .copied()
            .filter(|other| other.repeat_index == row.repeat_index)
            .collect();
        let blocks = group.len();

        if blocks != blocks_expected as usize
            || expected_blocks.is_some_and(|expected| expected != blocks)
            || (0..blocks).any(|index| {
                group
                    .iter()
                    .filter(|item| item.block_index == index as u64)
                    .count()
                    != 1
            })
        {
            return None;
        }

        expected_blocks = Some(blocks);
        let candidate = probe::median(
            &group
                .iter()
                .map(|item| item.ns_per_call())
                .collect::<Vec<_>>(),
        );
        let reference = probe::median(
            &group
                .iter()
                .filter_map(|item| item.reference_ns_per_call)
                .collect::<Vec<_>>(),
        );

        if candidate <= 0.0 || reference <= 0.0 {
            return None;
        }

        repeats.push((row.repeat_index, reference / candidate));
    }

    repeats.sort_by_key(|(index, _)| *index);

    if repeats.len() != repeats_expected as usize {
        return None;
    }

    Some(repeats.into_iter().map(|(_, ratio)| ratio).collect())
}

pub(crate) fn bootstrap(samples: &[f64], seed: u64, resamples: u32) -> (f64, f64, f64, f64) {
    let median = probe::median(samples);
    let q1 = percentile(samples, 0.25);
    let q3 = percentile(samples, 0.75);

    if samples.is_empty() {
        return (q1, median, q3, median);
    }

    let mut drawn = Vec::with_capacity(resamples as usize);
    let mut state = seed;

    for _ in 0..resamples {
        let mut group = Vec::with_capacity(samples.len());

        for _ in 0..samples.len() {
            state = state
                .wrapping_mul(6_364_136_223_846_793_005)
                .wrapping_add(1);
            let index = draw(state, samples.len());
            group.push(samples[index]);
        }

        drawn.push(probe::median(&group));
    }

    drawn.sort_by(f64::total_cmp);
    (q1, median, q3, percentile_sorted(&drawn, 0.025))
}

pub(crate) fn bootstrap_upper(samples: &[f64], seed: u64, resamples: u32) -> f64 {
    if samples.is_empty() {
        return 0.0;
    }

    let mut drawn = Vec::with_capacity(resamples as usize);
    let mut state = seed;

    for _ in 0..resamples {
        let mut group = Vec::with_capacity(samples.len());

        for _ in 0..samples.len() {
            state = state
                .wrapping_mul(6_364_136_223_846_793_005)
                .wrapping_add(1);
            group.push(samples[draw(state, samples.len())]);
        }

        drawn.push(probe::median(&group));
    }

    drawn.sort_by(f64::total_cmp);
    percentile_sorted(&drawn, 0.975)
}

/// High LCG bits: the low bits of a power-of-two-modulus LCG cycle with a short period.
#[inline]
fn draw(state: u64, len: usize) -> usize {
    ((state >> 33) % len as u64) as usize
}

fn percentile(samples: &[f64], fraction: f64) -> f64 {
    let mut ordered = samples.to_vec();
    ordered.sort_by(f64::total_cmp);
    percentile_sorted(&ordered, fraction)
}

fn percentile_sorted(samples: &[f64], fraction: f64) -> f64 {
    if samples.is_empty() {
        return 0.0;
    }
    if samples.len() == 1 {
        return samples[0];
    }

    let position = fraction * (samples.len() - 1) as f64;
    let lower = position.floor() as usize;
    let upper = position.ceil() as usize;
    let weight = position - lower as f64;
    samples[lower] * (1.0 - weight) + samples[upper] * weight
}

#[cfg(test)]
mod tests;
