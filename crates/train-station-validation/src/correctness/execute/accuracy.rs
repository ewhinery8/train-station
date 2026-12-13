//! Attach accuracy-oracle, gradient-oracle, and invariance rows to a case.

#![allow(clippy::too_many_arguments)]
#![allow(clippy::type_complexity)]

use super::CheckRow;
use crate::correctness::cases::SeedCase;
use crate::correctness::gradient_leaf::shape_numel;
use crate::correctness::oracle::{
    AccuracyReportBuilder, DirectionalProbe, OracleStatus, TypedInputs, evaluate_vjp,
    is_smooth_point, logical_f32, logical_shapes, run_invariance, score_forward_typed,
    score_vjp_typed, smooth_directional_check,
};
use crate::correctness::{CheckKind, CheckStatus, f32_values};
use crate::worker::{CaseRequest, EncodedTensor, GradSlot, IsolatedWorker};
use crate::{Fixture, ValidationError};

/// Score candidate outputs/grads against the mathematical oracle and invariance.
pub(super) fn accuracy_rows(
    candidate: &mut IsolatedWorker,
    case: &SeedCase,
    outputs: &[EncodedTensor],
    reference_outputs: Option<&[EncodedTensor]>,
    grads: Option<&[GradSlot]>,
    forward_request: &CaseRequest,
) -> Result<Vec<CheckRow>, ValidationError> {
    if case.expected_error || case.gap {
        return Ok(Vec::new());
    }

    let fixture = Fixture::decode(&case.fixture.encode()?)?;
    let (inputs, shapes) = if is_bool_family(&case.family) {
        logical_from_fixture_bytes(&fixture)?
    } else {
        match fixture.import() {
            Ok(tensors) => match logical_f32(&tensors) {
                Ok(values) => (values, logical_shapes(&tensors)),
                Err(_) => logical_from_fixture_bytes(&fixture)?,
            },
            Err(_) => logical_from_fixture_bytes(&fixture)?,
        }
    };
    let typed = crate::correctness::execute_typed::typed_inputs(&fixture)?;
    let report = score_candidate(
        case,
        (&inputs, &shapes, &typed),
        (outputs, reference_outputs),
    );

    let mut rows = invariance_rows(candidate, case, report, (outputs, grads, forward_request))?;
    if let (Some(seed), Some(grads)) = (case.seed.as_ref(), grads) {
        if crate::correctness::gradient_leaf::shares_storage_leaf(&fixture)
            || fixture
                .tensors()
                .iter()
                .any(|input| matches!(input.view_recipe(), crate::ViewRecipe::Expand { .. }))
        {
            rows.push(crate::correctness::gradient_leaf::shared_leaf_gradient_row(
                &case.family,
                (&fixture, &inputs, &shapes),
                (&case.attributes, seed, grads),
            ));
        } else {
            rows.push(gradient_oracle_row(
                case,
                (&fixture, &inputs, &shapes, &typed),
                seed,
                grads,
            )?);
        }
    }

    Ok(rows)
}

/// Forward score of the first candidate output against the mathematical oracle, with the
/// LibTorch disagreement flag when a reference ran.
fn score_candidate(
    case: &SeedCase,
    logical: (&[Vec<f32>], &[Vec<usize>], &TypedInputs),
    candidate_outputs: (&[EncodedTensor], Option<&[EncodedTensor]>),
) -> crate::correctness::oracle::AccuracyReport {
    let (inputs, shapes, typed) = logical;
    let (outputs, reference_outputs) = candidate_outputs;

    let candidate_vals = if is_bool_family(&case.family) {
        Vec::new()
    } else {
        outputs
            .first()
            .map(|tensor| f32_values(tensor.bytes()))
            .unwrap_or_default()
    };
    let candidate_bytes = outputs.first().map(EncodedTensor::bytes);

    let narrowed =
        crate::correctness::oracle::narrow_leaky_attributes(&case.family, &case.attributes);
    let attributes = narrowed
        .as_ref()
        .map_or(case.attributes.as_slice(), |bytes| bytes.as_slice());

    let mut report = score_forward_typed(
        (&case.family, inputs, shapes, attributes),
        typed,
        (&candidate_vals, candidate_bytes),
    );

    if let Some(reference) = reference_outputs {
        let disagrees = libtorch_disagrees(&report, reference, outputs, &case.family);
        report = report.with_libtorch_disagreement(Some(disagrees));
    }

    report
}

/// Run the canonical-invariance sweep and return the accuracy-oracle row and the invariance
/// row, both carrying the report with the sweep attached.
fn invariance_rows(
    candidate: &mut IsolatedWorker,
    case: &SeedCase,
    report: crate::correctness::oracle::AccuracyReport,
    forward: (&[EncodedTensor], Option<&[GradSlot]>, &CaseRequest),
) -> Result<Vec<CheckRow>, ValidationError> {
    let (outputs, grads, forward_request) = forward;
    let max_workers = std::thread::available_parallelism()
        .map(|n| n.get() as u32)
        .unwrap_or(1);

    let grad_seed = match (grads, case.seed.as_deref(), outputs.first()) {
        (Some(_), Some(seed), Some(output)) => Some(EncodedTensor::new(
            output.shape().to_vec(),
            crate::correctness::f32_bytes(seed),
        )),
        _ => None,
    };
    let grad_baseline = match (grads, grad_seed.as_ref()) {
        (Some(slots), Some(seed)) => Some(crate::correctness::oracle::GradBaseline { slots, seed }),
        _ => None,
    };

    let invariance = run_invariance(
        candidate,
        outputs,
        forward_request,
        &case.family,
        max_workers,
        grad_baseline,
    )?;

    let inv_status = status_from_oracle(invariance.status());
    let inv_reason = invariance.reason().map(str::to_string);
    let inv_evidence = format!(
        "configs={} mismatches={} hardware_deferred={} ineligible={} fusion={}\n",
        invariance.configs_compared(),
        invariance.bitwise_mismatches(),
        invariance.hardware_deferred(),
        invariance.ineligible(),
        invariance.fusion_note()
    );
    let matched_paths = invariance.matched_paths().to_vec();
    let report = report.with_invariance(invariance);

    Ok(vec![
        CheckRow::new(
            CheckKind::AccuracyOracle,
            status_from_oracle(report.status()),
            format!(
                "exactness={} canonical={}\n",
                report.exactness(),
                report.canonical_kind().as_str()
            )
            .into_bytes(),
        )
        .with_reason(report.reason().map(str::to_string))
        .with_accuracy(Some(report.clone())),
        CheckRow::new(
            CheckKind::CanonicalInvariance,
            inv_status,
            inv_evidence.into_bytes(),
        )
        .with_paths(matched_paths)
        .with_reason(inv_reason)
        .with_accuracy(Some(report)),
    ])
}

fn gradient_oracle_row(
    case: &SeedCase,
    body: (&Fixture, &[Vec<f32>], &[Vec<usize>], &TypedInputs),
    seed: &[f32],
    grads: &[GradSlot],
) -> Result<CheckRow, ValidationError> {
    let (fixture, inputs, shapes, typed) = body;
    let narrowed =
        crate::correctness::oracle::narrow_leaky_attributes(&case.family, &case.attributes);
    let attributes = narrowed
        .as_ref()
        .map_or(case.attributes.as_slice(), |bytes| bytes.as_slice());

    let candidate_grads = match view_grads_from_leaves(fixture, grads) {
        Ok(values) => values,
        Err(message) => {
            return Ok(CheckRow::new(
                CheckKind::GradientOracle,
                CheckStatus::Fail,
                b"gradient-oracle\n".to_vec(),
            )
            .with_reason(Some(message)));
        }
    };

    let mut report = score_vjp_typed(
        (&case.family, inputs, shapes, attributes),
        typed,
        (
            seed,
            &candidate_grads,
            &fixture
                .tensors()
                .iter()
                .map(|tensor| tensor.leaf_id().is_some())
                .collect::<Vec<_>>(),
        ),
    );
    report = veto_wrong_analytic(report, &case.family, (inputs, shapes, attributes, seed));

    Ok(CheckRow::new(
        CheckKind::GradientOracle,
        status_from_oracle(report.status()),
        crate::correctness::oracle::declaration_evidence(
            &case.family,
            inputs,
            shapes,
            attributes,
            seed,
            &candidate_grads,
        ),
    )
    .with_reason(report.reason().map(str::to_string))
    .with_accuracy(Some(report)))
}

fn view_grads_from_leaves(
    fixture: &Fixture,
    grads: &[GradSlot],
) -> Result<Vec<Option<Vec<f32>>>, String> {
    let mut projected = Vec::with_capacity(grads.len());
    for (index, slot) in grads.iter().enumerate() {
        let GradSlot::Defined(tensor) = slot else {
            projected.push(None);
            continue;
        };
        let Some(descriptor) = fixture.tensors().get(index) else {
            projected.push(Some(f32_values(tensor.bytes())));
            continue;
        };

        let base = fixture
            .bases()
            .iter()
            .find(|base| base.id() == descriptor.base_id())
            .ok_or_else(|| format!("gradient slot {index}: missing storage base"))?;

        if !crate::correctness::gradient_leaf::same_shape(tensor.shape(), base.shape()) {
            return Err(format!(
                "gradient slot {index}: shape {:?} != leaf {:?}",
                tensor.shape(),
                base.shape()
            ));
        }

        projected.push(Some(project_view(
            &f32_values(tensor.bytes()),
            base.shape(),
            (
                descriptor.shape(),
                descriptor.byte_strides(),
                descriptor.byte_offset(),
            ),
        )?));
    }

    Ok(projected)
}

fn project_view(
    leaf: &[f32],
    base_shape: &[usize],
    view: (&[usize], &[isize], usize),
) -> Result<Vec<f32>, String> {
    let (shape, strides, offset) = view;

    if leaf.len() != crate::correctness::gradient_leaf::shape_numel(base_shape) {
        return Err(format!(
            "leaf length {} != base {}",
            leaf.len(),
            crate::correctness::gradient_leaf::shape_numel(base_shape)
        ));
    }

    if strides.len() != shape.len() {
        return Err("view stride rank does not match the view shape".to_string());
    }

    let view_len = crate::correctness::gradient_leaf::shape_numel(shape);
    let mut logical = vec![0.0f32; view_len];
    let mut covered = vec![false; leaf.len()];
    for (linear, slot) in logical.iter_mut().enumerate() {
        let index =
            crate::correctness::gradient_leaf::storage_index((shape, strides, offset), linear)?;
        if index >= leaf.len() {
            return Err("gradient offset is outside the leaf".to_string());
        }

        covered[index] = true;
        *slot = leaf[index];
    }

    if leaf
        .iter()
        .zip(&covered)
        .any(|(value, seen)| !seen && *value != 0.0)
    {
        return Err("gradient is nonzero outside the view".to_string());
    }

    Ok(logical)
}

/// F64 finite difference that disagrees with the analytic partial fails the row.
pub(in crate::correctness) fn veto_wrong_analytic(
    report: crate::correctness::oracle::AccuracyReport,
    family: &str,
    probe: (&[Vec<f32>], &[Vec<usize>], &[u8], &[f32]),
) -> crate::correctness::oracle::AccuracyReport {
    let (inputs, shapes, attributes, seed) = probe;
    if is_smooth_point(family, inputs, shapes)
        && smooth_fd_status(family, (inputs, shapes, attributes), seed) == OracleStatus::Fail
    {
        // F64 FD disagreeing with the F64 formula means the reference VJP itself is wrong.
        return AccuracyReportBuilder {
            status: OracleStatus::Fail,
            score_kind: report.score_kind(),
            canonical_kind: report.canonical_kind(),
            max_ulp: report.max_ulp(),
            ulp_histogram: report.ulp_histogram(),
            bound_ratio_max: report.bound_ratio_max(),
            reason: Some("smooth finite-difference disagreed with analytic VJP".into()),
            exactness: "richardson_fd",
        }
        .finish();
    }
    report
}

fn smooth_fd_status(
    family: &str,
    body: (&[Vec<f32>], &[Vec<usize>], &[u8]),
    seed: &[f32],
) -> OracleStatus {
    let (inputs, shapes, attributes) = body;
    let Some(math) = evaluate_vjp(family, inputs, shapes, seed, attributes) else {
        return OracleStatus::Inconclusive;
    };
    let Some(slot) = math.first().filter(|slot| !slot.is_empty()) else {
        return OracleStatus::Inconclusive;
    };

    let mut direction = vec![0.0f64; slot.len()];
    direction[0] = 1.0;

    let probe = DirectionalProbe {
        family,
        inputs,
        shapes,
        attributes,
    };

    let canonical = crate::correctness::oracle::pow_base_model::base_expectations(
        family, inputs, shapes, attributes, seed,
    )
    .and_then(|models| models.first().copied())
    .map_or(slot[0], |model| model.canonical());
    smooth_directional_check(&probe, 0, &direction, seed, canonical)
}

fn libtorch_disagrees(
    accuracy: &crate::correctness::oracle::AccuracyReport,
    reference: &[EncodedTensor],
    candidate: &[EncodedTensor],
    family: &str,
) -> bool {
    if accuracy.status() != OracleStatus::Pass {
        return false;
    }

    let Some(refer) = reference.first() else {
        return false;
    };
    let Some(cand) = candidate.first() else {
        return false;
    };

    if exact_output(family) {
        return refer.bytes() != cand.bytes();
    }

    f32_values(refer.bytes()) != f32_values(cand.bytes())
}

fn is_bool_family(family: &str) -> bool {
    matches!(
        family,
        "eq" | "ne"
            | "lt"
            | "le"
            | "gt"
            | "ge"
            | "logical_and"
            | "logical_or"
            | "logical_not"
            | "isfinite"
            | "isnan"
            | "isinf"
    )
}

fn exact_output(family: &str) -> bool {
    is_bool_family(family)
        || matches!(
            family,
            "argmin"
                | "argmax"
                | "any"
                | "all"
                | "gather"
                | "index_select"
                | "masked_select"
                | "masked_fill"
                | "scatter"
                | "scatter_add"
                | "masked_scatter"
        )
}

/// Read packed values from fixture bases when Tensor import rejects non-F32 storage.
pub(in crate::correctness) fn logical_from_fixture_bytes(
    fixture: &Fixture,
) -> Result<(Vec<Vec<f32>>, Vec<Vec<usize>>), ValidationError> {
    let mut inputs = Vec::new();
    let mut shapes = Vec::new();
    for tensor in fixture.tensors() {
        let base = fixture
            .bases()
            .iter()
            .find(|base| base.id() == tensor.base_id())
            .ok_or_else(|| ValidationError::setup("fixture tensor base missing"))?;
        shapes.push(tensor.shape().to_vec());
        inputs.push(gather_logical(base, tensor)?);
    }
    Ok((inputs, shapes))
}

fn gather_logical(
    base: &crate::StorageBase,
    tensor: &crate::FixtureTensor,
) -> Result<Vec<f32>, ValidationError> {
    let shape = tensor.shape();
    let count = shape_numel(shape);
    if !shape.is_empty() && count == 0 {
        return Ok(Vec::new());
    }

    let offset = tensor.byte_offset();
    let strides = tensor.byte_strides();
    let is_bool = base.dtype() == "bool";
    let is_u8 = base.dtype() == "u8";
    let is_i64 = base.dtype() == "i64";

    let iterations = if shape.is_empty() { 1 } else { count };
    let mut out = Vec::with_capacity(iterations);
    for index in 0..iterations {
        let mut byte_index = offset;

        if !shape.is_empty() {
            let coords = unravel_local(index, shape);
            for (axis, coord) in coords.iter().enumerate() {
                byte_index = byte_index.saturating_add((*coord as isize * strides[axis]) as usize);
            }
        }

        if is_bool {
            let byte = *base.bytes().get(byte_index).unwrap_or(&0);
            out.push(if byte == 0 { 0.0 } else { 1.0 });
        } else if is_u8 {
            let byte = *base.bytes().get(byte_index).unwrap_or(&0);
            out.push(f32::from(byte));
        } else if is_i64 {
            let slice = base
                .bytes()
                .get(byte_index..byte_index + 8)
                .unwrap_or(&[0; 8]);
            let mut bits = [0u8; 8];
            bits.copy_from_slice(slice);
            out.push(i64::from_le_bytes(bits) as f32);
        } else {
            let slice = base
                .bytes()
                .get(byte_index..byte_index + 4)
                .unwrap_or(&[0, 0, 0, 0]);
            out.push(f32::from_le_bytes([slice[0], slice[1], slice[2], slice[3]]));
        }
    }

    Ok(out)
}

fn unravel_local(index: usize, shape: &[usize]) -> Vec<usize> {
    let mut coords = vec![0; shape.len()];
    let mut rem = index;
    for axis in (0..shape.len()).rev() {
        let dim = shape[axis].max(1);
        coords[axis] = rem % dim;
        rem /= dim;
    }

    coords
}

fn status_from_oracle(status: OracleStatus) -> CheckStatus {
    match status {
        OracleStatus::Pass => CheckStatus::Pass,
        OracleStatus::Fail => CheckStatus::Fail,
        OracleStatus::Inconclusive => CheckStatus::Inconclusive,
    }
}
