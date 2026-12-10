//! Actual operation owner selected by the public training method before dispatch.
use crate::correctness::cases::{RegisteredPath, registered_kernel_paths};
use crate::{Fixture, ValidationError, ValidationErrorKind};

fn owner<'a>(family: &'a str, fixture: &Fixture) -> &'a str {
    if family == "pow_scalar"
        && fixture
            .bases()
            .first()
            .is_some_and(|base| matches!(base.dtype(), "f16" | "bf16"))
    {
        return "pow_scalar_f64";
    }

    if family == "scaled_dot_product_attention"
        && let [query, _, value, ..] = fixture.tensors()
        && query.shape().len() >= 2
        && value.shape().len() >= 2
        && (value.shape().contains(&0) || query.shape()[query.shape().len() - 2] == 0)
    {
        "scaled_dot_product_attention_empty"
    } else {
        family
    }
}

pub(super) fn paths(
    family: &str,
    fixture: &Fixture,
    attributes: &[u8],
) -> Result<Vec<RegisteredPath>, ValidationError> {
    if let Some(base) = family.strip_suffix("_int")
        && matches!(base, "min_dim" | "max_dim" | "min_all" | "max_all")
    {
        return crate::correctness::cases_catalog::registered_integer_overload_paths(base);
    }

    if matches!(family, "min_dim" | "max_dim" | "min_all" | "max_all")
        && fixture.bases().first().is_some_and(|base| {
            matches!(
                base.dtype(),
                "bool"
                    | "i8"
                    | "u8"
                    | "i16"
                    | "u16"
                    | "i32"
                    | "u32"
                    | "i64"
                    | "u64"
                    | "i128"
                    | "u128"
            )
        })
    {
        return crate::correctness::cases_catalog::registered_integer_overload_paths(family);
    }

    if matches!(
        family,
        "scaled_dot_product_attention" | "scaled_dot_product_attention_f64"
    ) && (fixture
        .bases()
        .first()
        .is_some_and(|base| base.dtype() != "f32")
        || crate::contract::AttentionWords::decode(attributes)
            .is_ok_and(|words| f32::from_bits((words.0[0] >> 32) as u32) > 0.0))
    {
        if let [query, _, value, ..] = fixture.tensors()
            && query.shape().len() >= 2
            && (query.shape()[query.shape().len() - 2] == 0 || value.shape().contains(&0))
        {
            return registered_kernel_paths(if fixture.bases()[0].dtype() == "f64" {
                "sum_f64"
            } else {
                "sum"
            });
        }
        return registered_kernel_paths("attention_safe_softmax");
    }

    if matches!(family, "rms_norm" | "conv1d" | "conv2d")
        && fixture
            .bases()
            .first()
            .is_some_and(|base| matches!(base.dtype(), "c64" | "c128"))
    {
        return crate::correctness::cases_catalog::registered_complex_kernel_paths(family);
    }

    if matches!(family, "layer_norm" | "rms_norm")
        && fixture
            .bases()
            .first()
            .is_some_and(|base| base.dtype() != "f32")
    {
        return registered_kernel_paths(&format!("{family}_f64"));
    }

    if matches!(family, "matmul" | "product" | "mean")
        && fixture
            .bases()
            .first()
            .is_some_and(|base| matches!(base.dtype(), "c64" | "c128"))
    {
        return crate::correctness::cases_catalog::registered_complex_kernel_paths(family);
    }

    let scan = crate::correctness::cases_catalog::scan_base(family).unwrap_or(family);
    if matches!(scan, "cumsum" | "cumprod") {
        let dtype = fixture.bases().first().map(|base| base.dtype());

        if matches!(dtype, Some("c64" | "c128")) {
            return crate::correctness::cases_catalog::registered_complex_kernel_paths(scan);
        }

        let typed_family = if dtype == Some("f64") {
            format!("{scan}_f64")
        } else {
            scan.to_string()
        };
        return registered_kernel_paths(&typed_family);
    }

    let actual_owner = match family {
        "contiguous_host" => "copy_host",
        "masked_select_host" => "masked_select",
        "stack_host" => "stack",
        "concatenate_host" => "concatenate",
        "compact_host" => "compact",
        _ => owner(family, fixture),
    };

    let mut paths = registered_kernel_paths(actual_owner)?;

    if copy_tiles::family(actual_owner) && !copy_tiles::eligible(actual_owner, fixture)? {
        paths.retain(|path| path.feature.is_none());
    }

    if masked::family(actual_owner) && !masked::eligible(actual_owner, fixture)? {
        paths.retain(|path| path.feature.is_none());
    }

    if matches!(actual_owner, "lerp" | "addcmul" | "addcdiv") {
        let tensors = fixture
            .import()
            .map_err(|error| ValidationError::setup(error.to_string()))?;

        let packed = tensors.first().is_some_and(|first| {
            matches!(first.dtype().name(), "f32" | "f64" | "f16" | "bf16")
                && tensors.iter().all(|tensor| {
                    tensor.dtype() == first.dtype()
                        && tensor.shape() == first.shape()
                        && tensor.layout().is_contiguous()
                        && tensor.layout().byte_offset() == 0
                })
        });

        if !packed {
            paths.retain(|path| path.feature.is_none());
        }
    }

    if matches!(family, "layer_norm" | "rms_norm") {
        let typed = fixture
            .bases()
            .first()
            .is_some_and(|base| base.dtype() != "f32");
        paths.retain(|path| path.name.ends_with("_typed") == typed);
    }

    if matches!(family, "layer_norm" | "rms_norm") && !normalization::packed(fixture)? {
        paths.retain(|path| path.feature.is_none());
    }

    Ok(paths)
}

pub(super) fn baseline(
    family: &str,
    fixture: &Fixture,
    attributes: &[u8],
) -> Result<String, ValidationError> {
    paths(family, fixture, attributes)?
        .into_iter()
        .find(|path| path.feature.is_none())
        .map(|path| path.name)
        .ok_or_else(|| {
            ValidationError::new(
                ValidationErrorKind::Setup,
                "training source owner has no scalar path",
            )
        })
}

#[cfg(test)]
mod tests;

mod normalization;
pub(super) use normalization::{force_request, force_schedule};

mod copy_tiles;
mod masked;
