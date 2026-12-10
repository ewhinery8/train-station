//! Resolve a wire cotangent's dtype from its actual native output before timing.

use crate::ValidationError;
use crate::worker::CaseRequest;
use crate::worker::ffi::{
    DTYPE_BF16, DTYPE_C64, DTYPE_C128, DTYPE_F16, DTYPE_F32, DTYPE_F64, ExportQuery, NativeCase,
    PART_METADATA, RunDescriptor,
};
use crate::worker::native::{OwnedInputs, decode_shape, owned_seed};

pub(super) fn explicit(
    case: &NativeCase,
    request: &CaseRequest,
) -> Result<Option<OwnedInputs>, ValidationError> {
    request
        .seed()
        .map(|seed| {
            let result = case.run(&RunDescriptor::forward())?;
            let metadata = result.export(ExportQuery {
                ordinal: 0,
                part: PART_METADATA,
            })?;

            let dtype =
                u32::from_le_bytes(metadata[..4].try_into().expect("native dtype metadata"));
            let width = match dtype {
                DTYPE_F16 | DTYPE_BF16 | DTYPE_F32 => 4,
                DTYPE_F64 | DTYPE_C64 => 8,
                DTYPE_C128 => 16,
                _ => {
                    return Err(ValidationError::setup(
                        "explicit timed seed requires a differentiable output",
                    ));
                }
            };

            let elements = seed.shape().iter().try_fold(1usize, |count, &extent| {
                usize::try_from(extent)
                    .ok()
                    .and_then(|extent| count.checked_mul(extent))
            });

            if decode_shape(&metadata)? != seed.shape()
                || elements.and_then(|count| count.checked_mul(width)) != Some(seed.bytes().len())
            {
                return Err(ValidationError::setup(
                    "explicit timed seed shape or byte width differs from output",
                ));
            }

            let explicit = (seed.bytes().is_empty() || matches!(dtype, DTYPE_C64 | DTYPE_C128))
                .then_some(dtype);
            owned_seed(seed, explicit)
        })
        .transpose()
}
