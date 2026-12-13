//! Independent E class witness for the exact observed seed-class panel.
//! No general acceptance of nonfinite E or candidate/native agreement.

pub(super) const DECLARATION: &str = "pow-exponent-x2-minus149-seed-class-v1";

#[derive(Clone, Copy, Debug, Eq, PartialEq, Hash)]
pub(super) enum SeedClass {
    SignedZero,
    SignedInfinity,
    Nan,
}

#[derive(Clone, Copy, Debug, Eq, PartialEq, Hash)]
pub(super) struct ExponentSeedClass {
    seed_class: SeedClass,
    declared_bits: u32,
}

impl ExponentSeedClass {
    #[inline]
    pub(super) const fn seed_class(self) -> SeedClass {
        self.seed_class
    }

    #[inline]
    pub(super) const fn declared_bits(self) -> u32 {
        self.declared_bits
    }

    #[inline]
    pub(super) const fn declaration(self) -> &'static str {
        DECLARATION
    }

    /// Canonical finite factor is separate from declared seed-class scoring.
    /// 2^-149 is exact and 0 < ln(2) < 1, so the factor is positive/nonzero/finite.
    #[inline]
    pub(super) const fn factor_claim(self) -> &'static str {
        "factor = 2^-149 * ln(2); 0 < ln(2) < 1; positive finite nonzero real factor"
    }
}

/// Exact original tuple domain, before any broadcast/shared-leaf sum.
/// Signed zeros retain seed sign, Inf seeds retain sign, and NaN matches class.
/// No Float power/factor value is inferred from candidate or native gradients.
pub(super) fn expectation(tuple: [u32; 3]) -> Option<ExponentSeedClass> {
    let [base, exponent, seed] = tuple;
    if base != 0x4000_0000 || exponent != 0xc315_0000 {
        return None;
    }

    let value = f32::from_bits(seed);
    let (seed_class, declared_bits) = if value == 0.0 {
        (SeedClass::SignedZero, seed & 0x8000_0000)
    } else if value.is_infinite() {
        (SeedClass::SignedInfinity, seed)
    } else if value.is_nan() {
        (SeedClass::Nan, 0x7fc0_0000)
    } else {
        // Ordinary finite nonzero seeds retain the unchanged 2 ULP scorer.
        return None;
    };

    Some(ExponentSeedClass {
        seed_class,
        declared_bits,
    })
}

/// Class declarations apply to unaggregated equal-shape tensor Pow only.
pub(super) fn expectations(
    context: (&str, &[Vec<f32>], &[Vec<usize>]),
    attributes: &[u8],
    seed: &[f32],
) -> Option<Vec<Option<ExponentSeedClass>>> {
    let (family, inputs, shapes) = context;

    if family != "pow"
        || !attributes.is_empty()
        || inputs.len() != 2
        || shapes.len() != 2
        || shapes[0] != shapes[1]
        || inputs[0].len() != seed.len()
        || inputs[1].len() != seed.len()
    {
        return None;
    }

    Some(
        inputs[0]
            .iter()
            .zip(&inputs[1])
            .zip(seed)
            .map(|((&base, &exponent), &seed)| {
                expectation([base.to_bits(), exponent.to_bits(), seed.to_bits()])
            })
            .collect(),
    )
}

pub(super) fn append_evidence(
    text: &mut String,
    models: &[Option<ExponentSeedClass>],
    candidate: &[Option<Vec<f32>>],
) {
    use std::fmt::Write;
    for (lane, model) in models.iter().enumerate() {
        if let Some(model) = model {
            let candidate = candidate
                .get(1)
                .and_then(Option::as_ref)
                .and_then(|values| values.get(lane))
                .map(|value| format!("{:08x}", value.to_bits()))
                .unwrap_or_else(|| "unused".to_string());
            writeln!(text, "slot=1 lane={lane} declaration={} seed_class={:?} factor_witness={} declared_rn={:08x} candidate={candidate}; finite_ideal_value_not_claimed=true; policy_not_native_error=true", model.declaration(), model.seed_class(), model.factor_claim(), model.declared_bits()).expect("String write");
        }
    }
}

#[cfg(test)]
mod tests;
