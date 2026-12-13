//! Typed attribute decoding at the candidate worker boundary.
use crate::contract::{CastWords, GraphWords, IndexWords, SelectWords, UnfoldWords, ViewWords};
use crate::{ValidationError, ValidationErrorKind};
/// Decode attributes bytes at the worker boundary.
pub trait CandidateAttributes: Sized {
    fn decode(bytes: &[u8]) -> Result<Self, ValidationError>;
}

impl CandidateAttributes for train_station::ops::AddcmulScalar {
    fn decode(bytes: &[u8]) -> Result<Self, ValidationError> {
        if bytes.is_empty() {
            return Ok(Self::Int(1));
        }

        let value: [u8; 8] = bytes.try_into().map_err(|_| {
            ValidationError::setup("addcmul value must be eight little-endian bytes")
        })?;

        Ok(Self::Int(i64::from_le_bytes(value)))
    }
}

impl CandidateAttributes for crate::contract::LogSumExpAttributes {
    fn decode(bytes: &[u8]) -> Result<Self, ValidationError> {
        Self::decode(bytes)
    }
}

impl CandidateAttributes for crate::contract::TypedConstant {
    fn decode(bytes: &[u8]) -> Result<Self, ValidationError> {
        Self::decode(bytes)
    }
}

impl CandidateAttributes for crate::contract::ConstructionWords {
    fn decode(bytes: &[u8]) -> Result<Self, ValidationError> {
        Self::decode(bytes)
    }
}

impl CandidateAttributes for crate::contract::TypedArange {
    fn decode(bytes: &[u8]) -> Result<Self, ValidationError> {
        Self::decode(bytes)
    }
}

impl CandidateAttributes for crate::contract::AttentionWords {
    fn decode(bytes: &[u8]) -> Result<Self, ValidationError> {
        Self::decode(bytes)
    }
}

impl CandidateAttributes for crate::contract::NormalizationWords {
    fn decode(bytes: &[u8]) -> Result<Self, ValidationError> {
        Self::decode(bytes)
    }
}

impl CandidateAttributes for crate::contract::CrossEntropyWords {
    fn decode(bytes: &[u8]) -> Result<Self, ValidationError> {
        Self::decode(bytes)
    }
}

impl CandidateAttributes for crate::contract::ConvWords {
    fn decode(bytes: &[u8]) -> Result<Self, ValidationError> {
        Self::decode(bytes)
    }
}

impl CandidateAttributes for () {
    fn decode(bytes: &[u8]) -> Result<Self, ValidationError> {
        if bytes.is_empty() {
            Ok(())
        } else {
            Err(ValidationError::new(
                ValidationErrorKind::Setup,
                "unexpected attribute bytes",
            ))
        }
    }
}

impl CandidateAttributes for crate::contract::MaskOutput {
    fn decode(bytes: &[u8]) -> Result<Self, ValidationError> {
        crate::contract::MaskOutput::decode(bytes)
    }
}

impl CandidateAttributes for CastWords {
    fn decode(bytes: &[u8]) -> Result<Self, ValidationError> {
        CastWords::decode(bytes)
    }
}

impl CandidateAttributes for GraphWords {
    fn decode(bytes: &[u8]) -> Result<Self, ValidationError> {
        GraphWords::decode(bytes)
    }
}

impl CandidateAttributes for ViewWords {
    fn decode(bytes: &[u8]) -> Result<Self, ValidationError> {
        ViewWords::decode(bytes)
    }
}

impl CandidateAttributes for train_station::GeluApproximation {
    fn decode(bytes: &[u8]) -> Result<Self, ValidationError> {
        match bytes {
            [0] => Ok(Self::Erf),
            [1] => Ok(Self::Tanh),
            _ => Err(ValidationError::new(
                ValidationErrorKind::Setup,
                "gelu approximation must be 0 (erf) or 1 (tanh)",
            )),
        }
    }
}

impl CandidateAttributes for train_station::ops::ClampBounds {
    fn decode(bytes: &[u8]) -> Result<Self, ValidationError> {
        // Two little-endian bounds, f32 (8 bytes) or f64 (16 bytes), then an optional side byte:
        // 1 keeps the minimum alone (`clamp_min`), 2 the maximum alone (`clamp_max`); the other
        // bound is then ignored.
        let (bound_bytes, has_side) = match bytes.len() {
            8 | 16 => (bytes.len(), false),
            9 | 17 => (bytes.len() - 1, true),
            _ => {
                return Err(ValidationError::new(
                    ValidationErrorKind::Setup,
                    "clamp bounds must be 8 or 16 little-endian bytes and an optional side byte",
                ));
            }
        };

        let side = if has_side { bytes[bound_bytes] } else { 0 };
        let (min, max) = if bound_bytes == 16 {
            (read_f64(bytes, 0)?, read_f64(bytes, 8)?)
        } else {
            (
                f64::from(f32::from_le_bytes([bytes[0], bytes[1], bytes[2], bytes[3]])),
                f64::from(f32::from_le_bytes([bytes[4], bytes[5], bytes[6], bytes[7]])),
            )
        };

        match side {
            0 => Ok(Self::new(min, max)),
            1 => Ok(Self::at_least(min)),
            2 => Ok(Self::at_most(max)),
            _ => Err(ValidationError::new(
                ValidationErrorKind::Setup,
                "clamp side byte must be 0 (both), 1 (minimum) or 2 (maximum)",
            )),
        }
    }
}

impl CandidateAttributes for SelectWords {
    fn decode(bytes: &[u8]) -> Result<Self, ValidationError> {
        let dim = read_i64(bytes, 0)?;
        let index = read_i64(bytes, 8)?;
        Ok(Self { dim, index })
    }
}

impl CandidateAttributes for IndexWords {
    fn decode(bytes: &[u8]) -> Result<Self, ValidationError> {
        let count = usize::try_from(read_i64(bytes, 0)?).map_err(|_| {
            ValidationError::new(ValidationErrorKind::Setup, "index attribute count")
        })?;

        let mut specs = Vec::with_capacity(count);
        for index in 0..count {
            let base = 8 + index * 32;
            let tag = read_i64(bytes, base)?;
            let first = read_i64(bytes, base + 8)?;
            let second = read_i64(bytes, base + 16)?;
            let step = read_i64(bytes, base + 24)?;

            specs.push(match tag {
                0 => train_station::IndexSpec::Index(first),
                1 => train_station::IndexSpec::Slice {
                    start: omitted(first),
                    end: omitted(second),
                    step,
                },
                2 => train_station::IndexSpec::Ellipsis,
                3 => train_station::IndexSpec::NewAxis,
                _ => {
                    return Err(ValidationError::new(
                        ValidationErrorKind::Setup,
                        "index attribute tag",
                    ));
                }
            });
        }

        if bytes.len() != 8 + count * 32 {
            return Err(ValidationError::new(
                ValidationErrorKind::Setup,
                "index attributes have trailing bytes",
            ));
        }

        Ok(Self { specs })
    }
}

fn omitted(value: i64) -> Option<i64> {
    if value == i64::MIN { None } else { Some(value) }
}

impl CandidateAttributes for UnfoldWords {
    fn decode(bytes: &[u8]) -> Result<Self, ValidationError> {
        Ok(Self {
            dim: read_i64(bytes, 0)?,
            size: read_i64(bytes, 8)?,
            step: read_i64(bytes, 16)?,
        })
    }
}

fn read_i64(bytes: &[u8], at: usize) -> Result<i64, ValidationError> {
    let slice = bytes.get(at..at + 8).ok_or_else(|| {
        ValidationError::new(
            ValidationErrorKind::Setup,
            "compose attributes are truncated",
        )
    })?;

    let bytes: [u8; 8] = slice.try_into().map_err(|_| {
        ValidationError::new(
            ValidationErrorKind::Setup,
            "compose attributes are truncated",
        )
    })?;

    Ok(i64::from_le_bytes(bytes))
}

fn read_f64(bytes: &[u8], at: usize) -> Result<f64, ValidationError> {
    let bits = read_i64(bytes, at)?;

    Ok(f64::from_bits(bits as u64))
}

impl CandidateAttributes for i64 {
    fn decode(bytes: &[u8]) -> Result<Self, ValidationError> {
        let bytes: [u8; 8] = bytes.try_into().map_err(|_| {
            ValidationError::new(
                ValidationErrorKind::Setup,
                "softmax dim must be 8 little-endian bytes",
            )
        })?;
        Ok(i64::from_le_bytes(bytes))
    }
}

impl CandidateAttributes for train_station::ReduceOptions {
    fn decode(bytes: &[u8]) -> Result<Self, ValidationError> {
        train_station::ReduceOptions::decode(bytes)
            .map_err(|error| ValidationError::new(ValidationErrorKind::Setup, error.to_string()))
    }
}

impl CandidateAttributes for train_station::NormOptions {
    fn decode(bytes: &[u8]) -> Result<Self, ValidationError> {
        train_station::NormOptions::decode(bytes)
            .map_err(|error| ValidationError::new(ValidationErrorKind::Setup, error.to_string()))
    }
}

impl CandidateAttributes for train_station::VarOptions {
    fn decode(bytes: &[u8]) -> Result<Self, ValidationError> {
        train_station::VarOptions::decode(bytes)
            .map_err(|error| ValidationError::new(ValidationErrorKind::Setup, error.to_string()))
    }
}

impl CandidateAttributes for train_station::AxisOptions {
    fn decode(bytes: &[u8]) -> Result<Self, ValidationError> {
        train_station::AxisOptions::decode(bytes)
            .map_err(|error| ValidationError::new(ValidationErrorKind::Setup, error.to_string()))
    }
}

impl CandidateAttributes for train_station::ops::AxisKeep {
    fn decode(bytes: &[u8]) -> Result<Self, ValidationError> {
        train_station::ops::AxisKeep::decode(bytes)
            .map_err(|error| ValidationError::new(ValidationErrorKind::Setup, error.to_string()))
    }
}

impl CandidateAttributes for f32 {
    fn decode(bytes: &[u8]) -> Result<Self, ValidationError> {
        let stored: [u8; 4] = bytes.try_into().map_err(|_| {
            ValidationError::new(
                ValidationErrorKind::Setup,
                "f32 attributes must be 4 little-endian bytes",
            )
        })?;
        Ok(f32::from_le_bytes(stored))
    }
}

impl CandidateAttributes for f64 {
    fn decode(bytes: &[u8]) -> Result<Self, ValidationError> {
        match bytes.len() {
            8 => read_f64(bytes, 0),
            4 => f32::decode(bytes).map(f64::from),
            _ => Err(ValidationError::new(
                ValidationErrorKind::Setup,
                "floating scalar attributes must be 4 or 8 little-endian bytes",
            )),
        }
    }
}

#[cfg(test)]
mod tests;
