//! The new normalization aliases' packed-publication precondition, from fixture metadata.
use train_station::tensor::Layout;

use crate::ValidationError;
use crate::fixture::Fixture;

/// Force-only normalization identities require the serial schedule explicitly.
pub(in crate::correctness) fn force_request(
    request: crate::worker::CaseRequest,
    name: &str,
    version: &str,
) -> crate::worker::CaseRequest {
    match force_schedule(name) {
        Some(schedule) => request.with_force_schedule((name, version), (schedule, 1)),
        None => request.with_force_path(name, version),
    }
}

pub(in crate::correctness) fn force_schedule(name: &str) -> Option<&'static str> {
    match name {
        "layer_norm_cpu_typed_sse"
        | "layer_norm_cpu_typed_avx2"
        | "layer_norm_cpu_typed_avx512"
        | "rms_norm_cpu_typed_sse"
        | "rms_norm_cpu_typed_avx2"
        | "rms_norm_cpu_typed_avx512" => Some("typed-vector-serial"),
        "rms_norm_complex_cpu_sse"
        | "rms_norm_complex_cpu_avx2"
        | "rms_norm_complex_cpu_avx512" => Some("rms-complex-serial"),
        _ => None,
    }
}

pub(super) fn packed(fixture: &Fixture) -> Result<bool, ValidationError> {
    // NormalizationKernel::supports permits each packed alias only when every
    // F32 operand is contiguous. Offsets and singleton-axis strides are allowed.
    for tensor in fixture.tensors() {
        let Some(base) = fixture
            .bases()
            .iter()
            .find(|base| base.id() == tensor.base_id())
        else {
            return Err(crate::ValidationError::new(
                crate::ValidationErrorKind::Setup,
                "normalization fixture references unknown base",
            ));
        };

        if base.dtype() != "f32" {
            return Ok(false);
        }

        let packed = Layout::from_shape(tensor.shape(), 4).map_err(|error| {
            crate::ValidationError::new(crate::ValidationErrorKind::Setup, error.to_string())
        })?;

        if !packed.is_empty()
            && tensor
                .shape()
                .iter()
                .zip(tensor.byte_strides())
                .zip(packed.byte_strides())
                .any(|((&extent, &actual), &expected)| extent > 1 && actual != expected)
        {
            return Ok(false);
        }
    }

    Ok(true)
}
