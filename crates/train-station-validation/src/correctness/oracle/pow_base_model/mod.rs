//! Independent pow BASE declaration, separate from its canonical real derivative.

use crate::correctness::oracle::eval::pow_f64;

mod real;
pub(crate) use real::{real_log, real_pow_enclosure};

pub(crate) const DECLARATION: &str = "pow-base-f32-factor-class-before-seed-v1";

#[derive(Clone, Copy, Debug, Eq, PartialEq, Hash)]
pub(crate) enum BasePolicy {
    ZeroExponent,
    FloatFactorClass,
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub(crate) struct PowBaseExpectation {
    canonical: f64,
    declared: f64,
    canonical_bits: u32,
    declared_bits: u32,
    policy: Option<BasePolicy>,
}

impl PowBaseExpectation {
    #[inline]
    pub(crate) const fn canonical(self) -> f64 {
        self.canonical
    }

    #[inline]
    pub(crate) const fn declared(self) -> f64 {
        self.declared
    }

    #[inline]
    pub(crate) const fn policy(self) -> Option<BasePolicy> {
        self.policy
    }

    #[inline]
    pub(crate) const fn canonical_bits(self) -> u32 {
        self.canonical_bits
    }

    #[inline]
    pub(crate) const fn declared_bits(self) -> u32 {
        self.declared_bits
    }
}

/// Parity belongs to the original Float exponent, never rounded (e - 1).
/// All integral Floats at or above 2^24 are even, including those beyond 2^53.
pub(crate) fn original_exponent_is_odd(exponent: f32) -> bool {
    if !exponent.is_finite() || exponent.trunc() != exponent {
        return false;
    }

    let bits = exponent.to_bits() & 0x7fff_ffff;
    let power = ((bits >> 23) & 255) as i32 - 127;

    if !(0..=23).contains(&power) {
        return false;
    }

    let significand = (bits & 0x007f_ffff) | 0x0080_0000;
    ((significand >> (23 - power)) & 1) != 0
}

/// Independent F64 magnitude with an exact sign from original integer parity.
/// This also preserves negative zero and negative infinity for integral e.
fn base_factor(base: f32, exponent: f32) -> f64 {
    let magnitude =
        if base.is_sign_negative() && exponent.is_finite() && exponent.trunc() == exponent {
            let power = pow_f64(f64::from(base).abs(), f64::from(exponent) - 1.0);
            if original_exponent_is_odd(exponent) {
                power
            } else {
                -power
            }
        } else {
            pow_f64(f64::from(base), f64::from(exponent) - 1.0)
        };

    f64::from(exponent) * magnitude
}

pub(crate) fn pow_base_expectation(base: f32, exponent: f32, seed: f32) -> PowBaseExpectation {
    if exponent == 0.0 {
        return PowBaseExpectation {
            canonical: 0.0,
            declared: 0.0,
            canonical_bits: 0,
            declared_bits: 0,
            policy: Some(BasePolicy::ZeroExponent),
        };
    }

    // The e == 1 identity is declared even for NaN/Inf/zero bases.
    let factor = if exponent == 1.0 {
        1.0
    } else {
        base_factor(base, exponent)
    };

    let canonical = factor * f64::from(seed);
    let rounded_factor = factor as f32;
    let policy =
        (rounded_factor.is_infinite() || !seed.is_finite()).then_some(BasePolicy::FloatFactorClass);

    let declared = if policy.is_some() {
        f64::from(rounded_factor * seed)
    } else {
        canonical
    };

    PowBaseExpectation {
        canonical,
        declared,
        canonical_bits: (canonical as f32).to_bits(),
        declared_bits: (declared as f32).to_bits(),
        policy,
    }
}

/// A lane declaration is valid only before any shared-leaf or broadcast sum.
pub(crate) fn base_expectations(
    family: &str,
    inputs: &[Vec<f32>],
    shapes: &[Vec<usize>],
    attributes: &[u8],
    seed: &[f32],
) -> Option<Vec<PowBaseExpectation>> {
    let bases = inputs.first()?;
    if bases.len() != seed.len() {
        return None;
    }

    let scalar = match family {
        "pow" if inputs.len() == 2 && shapes.len() == 2 && shapes[0] == shapes[1] => None,
        "pow_scalar" if inputs.len() == 1 => Some(f32::from_le_bytes(attributes.try_into().ok()?)),
        _ => return None,
    };

    if scalar.is_none() && inputs[1].len() != seed.len() {
        return None;
    }

    Some(
        bases
            .iter()
            .zip(seed)
            .enumerate()
            .map(|(index, (base, seed))| {
                let exponent = scalar.unwrap_or_else(|| inputs[1][index]);
                pow_base_expectation(*base, exponent, *seed)
            })
            .collect(),
    )
}

pub(crate) fn declaration_evidence(
    family: &str,
    inputs: &[Vec<f32>],
    shapes: &[Vec<usize>],
    attributes: &[u8],
    seed: &[f32],
    candidate: &[Option<Vec<f32>>],
) -> Vec<u8> {
    use std::fmt::Write;
    let mut text = String::from("gradient-oracle\n");

    if let Some(models) =
        super::pow_exponent_seed_class::expectations((family, inputs, shapes), attributes, seed)
    {
        super::pow_exponent_seed_class::append_evidence(&mut text, &models, candidate);
    }

    let Some(models) = base_expectations(family, inputs, shapes, attributes, seed) else {
        return text.into_bytes();
    };

    if models.iter().all(|model| model.policy().is_none()) {
        return text.into_bytes();
    }

    writeln!(
        text,
        "declaration={DECLARATION}; canonical_ideal_separate=true; policy_not_native_error=true"
    )
    .expect("String write");

    for (index, model) in models.iter().enumerate() {
        if let Some(policy) = model.policy() {
            let candidate = candidate
                .first()
                .and_then(Option::as_ref)
                .and_then(|values| values.get(index))
                .map(|value| format!("{:08x}", value.to_bits()))
                .unwrap_or_else(|| "unused".to_string());
            writeln!(text, "slot=0 lane={index} policy={policy:?} canonical_f64={:016x} canonical_rn={:08x} declared_rn={:08x} candidate={candidate}", model.canonical().to_bits(), model.canonical_bits(), model.declared_bits()).expect("String write");
        }
    }

    text.into_bytes()
}

#[cfg(test)]
mod tests;
