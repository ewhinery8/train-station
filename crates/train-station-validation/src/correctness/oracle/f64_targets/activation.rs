//! Attribute precision at the activation oracle boundary.

use super::{Target, non_finite};

pub(crate) fn narrow_leaky_attributes(family: &str, attributes: &[u8]) -> Option<[u8; 4]> {
    let bytes: [u8; 8] = attributes.try_into().ok()?;

    (family == "leaky_relu").then(|| (f64::from_le_bytes(bytes) as f32).to_le_bytes())
}

pub(crate) fn wide_slope(attributes: &[u8]) -> Option<f64> {
    attributes.try_into().ok().map(f64::from_le_bytes)
}

pub(crate) fn exact_target(value: f64) -> Target {
    non_finite(value).map_or_else(|| Target::Bits(value.to_bits()), Target::Class)
}
