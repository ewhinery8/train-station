//! Tolerance budgets and the verdicts of one workload run. Fixed by the design before any
//! candidate observation: `B = C * gamma_d(depth) * S` where `S` is the largest magnitude of the
//! F64 shadow over the (update, group) the value belongs to. Nothing here is loosened after a
//! failure; only the reference-only calibration may raise `C`.
use std::collections::HashMap;

use crate::correctness::oracle::{
    F32_UNIT_ROUNDOFF, OracleStatus, SignedZeroRule, UlpHistogram, bound_ratio, gamma_d,
    ulp_distance,
};
use crate::ml_workload::{Group, Segment};

/// A priori scale constant of every workload kind.
pub const A_PRIORI_C: f64 = 8.0;

/// The three packed vectors of one row: both F32 workers and the reference F64 shadow.
#[derive(Clone, Copy)]
pub struct Packs<'a> {
    pub candidate: &'a [f32],
    pub reference: &'a [f32],
    pub shadow: &'a [f64],
}

/// Verdict of one (update, group) cell: the worst ratio over its elements. A ratio at or below
/// 1 passes.
#[derive(Clone, Copy, Debug)]
pub struct Cell {
    pub step: usize,
    pub group: Group,
    /// Candidate versus reference: `|c - r| / (2 B)`.
    pub parity: f64,
    /// Candidate versus the shadow: `bound_ratio` with budget `B`.
    pub candidate: f64,
    /// Reference versus the shadow, the same ratio.
    pub reference: f64,
}

#[derive(Clone, Debug, Default)]
pub struct Verdict {
    pub cells: Vec<Cell>,
    pub histogram: UlpHistogram,
}

impl Verdict {
    pub fn parity_failures(&self) -> usize {
        self.cells.iter().filter(|cell| cell.parity > 1.0).count()
    }

    pub fn candidate_failures(&self) -> usize {
        self.cells
            .iter()
            .filter(|cell| cell.candidate > 1.0)
            .count()
    }

    pub fn reference_failures(&self) -> usize {
        self.cells
            .iter()
            .filter(|cell| cell.reference > 1.0)
            .count()
    }

    pub fn worst(&self, pick: fn(&Cell) -> f64) -> f64 {
        self.cells.iter().map(pick).fold(0.0, f64::max)
    }
}

/// `S` per (update, group): the largest shadow magnitude.
pub fn scales(layout: &[Segment], shadow: &[f64]) -> HashMap<(usize, Group), f64> {
    let mut scales = HashMap::new();
    let mut offset = 0;
    for segment in layout {
        let slice = &shadow[offset..offset + segment.len];
        offset += segment.len;
        let entry = scales
            .entry((segment.step, segment.group))
            .or_insert(0.0f64);
        *entry = slice
            .iter()
            .fold(*entry, |peak, value| peak.max(value.abs()));
    }

    scales
}

/// The budget `B` of one segment; `None` when the depth leaves the model's range.
pub fn budget(segment: &Segment, scale: f64, factor: f64) -> Option<f64> {
    gamma_d(segment.depth).map(|gamma| factor * gamma * scale)
}

/// Compares the packs segment by segment with the factor `factor`.
pub fn judge(layout: &[Segment], packs: Packs<'_>, factor: f64) -> Verdict {
    let scales = scales(layout, packs.shadow);
    let mut cells: Vec<Cell> = Vec::new();
    let mut histogram = UlpHistogram::empty();
    let mut offset = 0;
    for segment in layout {
        let range = offset..offset + segment.len;
        offset += segment.len;

        let scale = scales[&(segment.step, segment.group)];
        let limit = budget(segment, scale, factor).unwrap_or(f64::NAN);
        let mut worst = (0.0f64, 0.0f64, 0.0f64);

        for index in range {
            let (candidate, reference, shadow) = (
                packs.candidate[index],
                packs.reference[index],
                packs.shadow[index],
            );

            let difference = f64::from(candidate) - f64::from(reference);
            let parity = if difference == 0.0 {
                0.0
            } else {
                difference.abs() / (2.0 * limit)
            };

            let ratio = |value: f32| match bound_ratio(
                f64::from(value),
                shadow,
                0.0,
                factor * scale,
                segment.depth,
            ) {
                (OracleStatus::Pass, Some(ratio)) => ratio,
                _ => f64::INFINITY,
            };

            worst.0 = worst.0.max(if parity.is_nan() {
                f64::INFINITY
            } else {
                parity
            });
            worst.1 = worst.1.max(ratio(candidate));
            worst.2 = worst.2.max(ratio(reference));

            if let Some(ulp) = ulp_distance(candidate, reference, SignedZeroRule::Ignore) {
                histogram.record(ulp);
            } else {
                histogram.record(u32::MAX);
            }
        }

        match cells
            .iter_mut()
            .find(|cell| cell.step == segment.step && cell.group == segment.group)
        {
            Some(cell) => {
                cell.parity = cell.parity.max(worst.0);
                cell.candidate = cell.candidate.max(worst.1);
                cell.reference = cell.reference.max(worst.2);
            }
            None => cells.push(Cell {
                step: segment.step,
                group: segment.group,
                parity: worst.0,
                candidate: worst.1,
                reference: worst.2,
            }),
        }
    }

    Verdict { cells, histogram }
}

/// Calibration factor needed by one reference run: the smallest `C` with
/// `max |ref32 - y64| <= B / 4` in every segment (`C` scales with the error/budget ratio).
/// `None` when an exactly compared group is not exact.
pub fn needed_factor(layout: &[Segment], reference: &[f32], shadow: &[f64]) -> Option<f64> {
    let scales = scales(layout, shadow);
    let mut needed = 0.0f64;
    let mut offset = 0;
    for segment in layout {
        let scale = scales[&(segment.step, segment.group)];
        let unit = gamma_d(segment.depth)? * scale;

        for index in offset..offset + segment.len {
            let error = (f64::from(reference[index]) - shadow[index]).abs();
            if unit == 0.0 {
                if error != 0.0 {
                    return None;
                }
            } else {
                needed = needed.max(4.0 * error / unit);
            }
        }

        offset += segment.len;
    }

    Some(needed)
}

/// The chosen constant: the a priori value, doubled until the calibration need is met.
pub fn chosen_factor(needed: f64) -> f64 {
    let mut factor = A_PRIORI_C;
    while factor < needed {
        factor *= 2.0;
    }
    factor
}

/// Adam conditioning guard on the shadow: for every nonzero gradient of every update,
/// `|g| + epsilon` must be at least `2^10 u S`, so no update direction is decided by rounding
/// noise. `|g| + epsilon` is the denominator Adam's first step actually divides by; a gradient
/// below `epsilon` moves a parameter in proportion to itself, not by its sign, and an error in
/// it is not amplified. The rule is data admissibility fixed before any candidate observation,
/// not a tolerance. Returns the smallest ratio `(|g| + epsilon) / (u S)` it saw, or the
/// offender when one is below the guard.
pub fn conditioning_ratio(layout: &[Segment], shadow: &[f64], epsilon: f64) -> Result<f64, String> {
    let scales = scales(layout, shadow);
    let mut smallest = (f64::INFINITY, String::new());
    let mut offset = 0;
    for segment in layout {
        if segment.group == Group::Gradient {
            let unit = F32_UNIT_ROUNDOFF * scales[&(segment.step, Group::Gradient)];
            for value in &shadow[offset..offset + segment.len] {
                let ratio = (value.abs() + epsilon) / unit;
                if *value != 0.0 && ratio < smallest.0 {
                    smallest = (ratio, format!("update {} {}", segment.step, segment.name));
                }
            }
        }

        offset += segment.len;
    }

    if smallest.0 >= 1024.0 {
        Ok(smallest.0)
    } else {
        Err(format!(
            "{} has (|g| + eps)/(uS) = {:.1}",
            smallest.1, smallest.0
        ))
    }
}

/// Largest `|base - other| / B` per (update, group) over the segments both layouts name alike
/// (same update, group, name and length), with `B` from the base layout and its shadow.
pub fn named_ratios(
    base: (&[Segment], &[f32]),
    other: (&[Segment], &[f32]),
    (shadow, factor): (&[f64], f64),
) -> HashMap<(usize, Group), f64> {
    let (layout, values) = base;
    let scales = scales(layout, shadow);
    let mut found = HashMap::new();
    let mut offset = 0;
    for segment in other.0 {
        found.insert(
            (
                segment.step,
                segment.group,
                segment.name.clone(),
                segment.len,
            ),
            offset,
        );
        offset += segment.len;
    }

    let mut ratios = HashMap::new();
    let mut offset = 0;
    for segment in layout {
        let key = (
            segment.step,
            segment.group,
            segment.name.clone(),
            segment.len,
        );

        if let Some(start) = found.get(&key) {
            let scale = scales[&(segment.step, segment.group)];
            let limit = budget(segment, scale, factor).unwrap_or(f64::NAN);
            let entry = ratios
                .entry((segment.step, segment.group))
                .or_insert(0.0f64);

            for index in 0..segment.len {
                let error =
                    (f64::from(values[offset + index]) - f64::from(other.1[start + index])).abs();
                let ratio = if error == 0.0 { 0.0 } else { error / limit };
                *entry = entry.max(if ratio.is_nan() { f64::INFINITY } else { ratio });
            }
        }

        offset += segment.len;
    }

    ratios
}
