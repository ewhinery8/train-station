//! Scatter-add analytic partials onto each storage leaf, then score that leaf once.

use super::{CheckKind, CheckStatus, f32_values};
use crate::correctness::execute::CheckRow;
use crate::correctness::oracle::{
    AccuracyReport, AccuracyReportBuilder, CanonicalKind, OracleStatus, ScoreKind, evaluate_vjp,
    score_slot_metric,
};
use crate::worker::GradSlot;
use crate::{Fixture, FixtureTensor};

/// True when two inputs name the same storage leaf.
#[inline]
pub(super) fn shares_storage_leaf(fixture: &Fixture) -> bool {
    let mut seen = std::collections::HashSet::new();
    for tensor in fixture.tensors() {
        if let Some(leaf) = tensor.leaf_id()
            && !seen.insert(leaf)
        {
            return true;
        }
    }

    false
}

/// Score published storage-leaf gradients against scatter-added analytic partials.
pub(super) fn shared_leaf_gradient_row(
    family: &str,
    body: (&Fixture, &[Vec<f32>], &[Vec<usize>]),
    score: (&[u8], &[f32], &[GradSlot]),
) -> CheckRow {
    let (fixture, inputs, shapes) = body;
    let (attributes, seed, grads) = score;

    let Some(partials) = evaluate_vjp(family, inputs, shapes, seed, attributes) else {
        return report_row(missing_vjp(family));
    };

    let leaves = match accumulate(fixture, &partials, grads) {
        Ok(leaves) => leaves,
        Err(reason) => return fail_row(reason),
    };

    if leaves.is_empty() {
        return fail_row("shared-leaf fixture produced no storage leaf".to_string());
    }

    let report = score_leaves(
        ScoreContext {
            family,
            shapes,
            seed_len: seed.len(),
            bound: ScoreKind::for_family(family) == ScoreKind::BoundRatio,
        },
        &leaves,
    );

    let report = super::execute::accuracy::veto_wrong_analytic(
        report,
        family,
        (inputs, shapes, attributes, seed),
    );

    report_row(report)
}

fn accumulate(
    fixture: &Fixture,
    partials: &[Vec<f64>],
    grads: &[GradSlot],
) -> Result<Vec<LeafAccum>, String> {
    let mut leaves: Vec<LeafAccum> = Vec::new();
    for (index, tensor) in fixture.tensors().iter().enumerate() {
        let Some(leaf_id) = tensor.leaf_id() else {
            continue;
        };
        let partial = partials
            .get(index)
            .ok_or_else(|| format!("gradient slot {index}: VJP arity mismatch"))?;
        let base = fixture
            .bases()
            .iter()
            .find(|base| base.id() == tensor.base_id())
            .ok_or_else(|| format!("gradient slot {index}: missing storage base"))?;
        let numel = shape_numel(base.shape());
        let slot = match leaves.iter().position(|leaf| leaf.id == leaf_id) {
            Some(found) => found,
            None => {
                leaves.push(LeafAccum {
                    id: leaf_id.to_string(),
                    values: vec![0.0; numel],
                    published: None,
                });
                leaves.len() - 1
            }
        };

        if leaves[slot].values.len() != numel {
            return Err(format!("storage leaf {leaf_id}: base shape changed"));
        }

        scatter_add(&mut leaves[slot].values, partial, tensor)?;
        if let Some(values) = published_values(grads.get(index), base.shape(), index)? {
            record_published(&mut leaves[slot], values)?;
        }
    }

    Ok(leaves)
}

fn published_values(
    slot: Option<&GradSlot>,
    base_shape: &[usize],
    index: usize,
) -> Result<Option<Vec<f32>>, String> {
    let Some(GradSlot::Defined(tensor)) = slot else {
        return Ok(None);
    };

    if !same_shape(tensor.shape(), base_shape) {
        return Err(format!(
            "gradient slot {index}: shape {:?} != leaf {:?}",
            tensor.shape(),
            base_shape
        ));
    }
    let values = f32_values(tensor.bytes());
    let leaf_len = shape_numel(base_shape);

    if values.len() != leaf_len {
        return Err(format!(
            "gradient slot {index}: length {} != leaf {leaf_len}",
            values.len()
        ));
    }

    Ok(Some(values))
}

fn record_published(leaf: &mut LeafAccum, values: Vec<f32>) -> Result<(), String> {
    if let Some(prior) = &leaf.published
        && !same_bits(prior, &values)
    {
        return Err(format!(
            "storage leaf {}: input slots published different gradients",
            leaf.id
        ));
    }

    if leaf.published.is_none() {
        leaf.published = Some(values);
    }

    Ok(())
}

fn scatter_add(leaf: &mut [f64], partial: &[f64], tensor: &FixtureTensor) -> Result<(), String> {
    let shape = tensor.shape();
    let strides = tensor.byte_strides();

    if strides.len() != shape.len() {
        return Err("view stride rank does not match the view shape".to_string());
    }
    let view_len = shape_numel(shape);

    if partial.len() != view_len {
        return Err(format!(
            "partial length {} != view {view_len}",
            partial.len()
        ));
    }

    for (linear, term) in partial.iter().enumerate() {
        let index = storage_index((shape, strides, tensor.byte_offset()), linear)?;
        let slot = leaf
            .get_mut(index)
            .ok_or_else(|| "gradient offset is outside the leaf".to_string())?;
        *slot += *term;
    }

    Ok(())
}

fn score_leaves(context: ScoreContext<'_>, leaves: &[LeafAccum]) -> AccuracyReport {
    let mut tally = LeafTally::new();

    for leaf in leaves {
        score_one_leaf(context, leaf, &mut tally);
    }

    let ulp_scored = !context.bound && tally.bound_max == 0.0;
    AccuracyReportBuilder {
        status: tally.status,
        score_kind: ScoreKind::for_family(context.family),
        canonical_kind: CanonicalKind::Canonical,
        max_ulp: ulp_scored.then_some(tally.max_ulp),
        ulp_histogram: ulp_scored.then_some(tally.histogram),
        bound_ratio_max: (!ulp_scored).then_some(tally.bound_max),
        reason: tally.reason,
        exactness: "math_vjp",
    }
    .finish()
}

fn score_one_leaf(context: ScoreContext<'_>, leaf: &LeafAccum, tally: &mut LeafTally) {
    let Some(published) = &leaf.published else {
        if leaf.values.iter().any(|value| *value != 0.0) {
            tally.note(
                OracleStatus::Fail,
                &format!("storage leaf {}: missing nonzero gradient", leaf.id),
            );
        }
        return;
    };

    if leaf.values.iter().any(|value| !value.is_finite()) {
        tally.note(
            OracleStatus::Inconclusive,
            "F64 VJP is non-finite at these inputs; slot not scored",
        );
        return;
    }

    let metric = score_slot_metric(
        (
            context.family,
            context.shapes,
            context.seed_len,
            context.bound,
        ),
        0,
        (published, &leaf.values),
    );

    if metric.used_bound {
        tally.bound_max = tally.bound_max.max(metric.bound_max);
        tally.note(
            metric.status,
            &format!("storage leaf {}: bound ratio above 1", leaf.id),
        );
        return;
    }

    tally.max_ulp = tally.max_ulp.max(metric.max_ulp);
    tally.histogram.exact += metric.histogram.exact;
    tally.histogram.one += metric.histogram.one;
    tally.histogram.two += metric.histogram.two;
    tally.histogram.up_to_four += metric.histogram.up_to_four;
    tally.histogram.above_four += metric.histogram.above_four;

    tally.note(
        metric.status,
        &format!("storage leaf {}: ULP above 2", leaf.id),
    );
}

#[derive(Clone, Copy)]
struct ScoreContext<'a> {
    family: &'a str,
    shapes: &'a [Vec<usize>],
    seed_len: usize,
    bound: bool,
}

struct LeafAccum {
    id: String,
    values: Vec<f64>,
    published: Option<Vec<f32>>,
}

struct LeafTally {
    status: OracleStatus,
    reason: Option<String>,
    max_ulp: u32,
    histogram: super::oracle::UlpHistogram,
    bound_max: f64,
}

impl LeafTally {
    fn new() -> Self {
        Self {
            status: OracleStatus::Pass,
            reason: None,
            max_ulp: 0,
            histogram: super::oracle::UlpHistogram::empty(),
            bound_max: 0.0,
        }
    }

    fn note(&mut self, status: OracleStatus, why: &str) {
        if status != OracleStatus::Pass && self.reason.is_none() {
            self.reason = Some(why.to_string());
        }

        self.status = self.status.combine(status);
    }
}

fn missing_vjp(family: &str) -> AccuracyReport {
    AccuracyReportBuilder::inconclusive(
        ScoreKind::for_family(family),
        CanonicalKind::Canonical,
        "no VJP oracle (or nonsmooth/not applicable)",
        "n/a",
    )
}

fn report_row(report: AccuracyReport) -> CheckRow {
    CheckRow::new(
        CheckKind::GradientOracle,
        match report.status() {
            OracleStatus::Pass => CheckStatus::Pass,
            OracleStatus::Fail => CheckStatus::Fail,
            OracleStatus::Inconclusive => CheckStatus::Inconclusive,
        },
        b"gradient-oracle\n".to_vec(),
    )
    .with_reason(report.reason().map(str::to_string))
    .with_accuracy(Some(report))
}

fn fail_row(reason: String) -> CheckRow {
    CheckRow::new(
        CheckKind::GradientOracle,
        CheckStatus::Fail,
        b"gradient-oracle\n".to_vec(),
    )
    .with_reason(Some(reason))
}

#[inline]
fn same_bits(left: &[f32], right: &[f32]) -> bool {
    left.len() == right.len()
        && left
            .iter()
            .zip(right)
            .all(|(left, right)| left.to_bits() == right.to_bits())
}

/// Element count of a view or storage shape. Rank 0 is one element.
#[inline]
pub(super) fn shape_numel(shape: &[usize]) -> usize {
    shape.iter().product()
}

/// Encoded rank and extents match a storage shape.
#[inline]
pub(super) fn same_shape(encoded: &[u64], base: &[usize]) -> bool {
    encoded.len() == base.len()
        && encoded
            .iter()
            .zip(base)
            .all(|(dim, base_dim)| u64::try_from(*base_dim).is_ok_and(|base_dim| *dim == base_dim))
}

/// f32 index of one logical element under byte strides and a byte offset.
pub(super) fn storage_index(
    view: (&[usize], &[isize], usize),
    linear: usize,
) -> Result<usize, String> {
    let (shape, strides, offset) = view;
    let mut rest = linear;
    let mut byte = isize::try_from(offset).map_err(|_| "view offset does not fit".to_string())?;

    for axis in (0..shape.len()).rev() {
        let dim = shape[axis];
        let Some(next) = rest.checked_div(dim) else {
            return Err("empty view axis".to_string());
        };
        let coord = isize::try_from(rest - next * dim)
            .map_err(|_| "view coordinate does not fit".to_string())?;
        rest = next;
        byte += coord * strides[axis];
    }

    if byte < 0 || byte % 4 != 0 {
        return Err("gradient offset is not an f32 slot".to_string());
    }
    usize::try_from(byte / 4).map_err(|_| "gradient offset does not fit".to_string())
}

#[cfg(test)]
mod tests;
