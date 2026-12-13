//! Slot verdicts preserve the finite 2 ULP metric and explicit policy classes.

use super::{OracleStatus, SignedZeroRule, SlotMetric, score_slot_metric};

/// Running verdict over analytic VJP slots; the first non-pass slot names the reason.
pub(super) struct VjpSlots<'a> {
    pub(super) family: &'a str,
    pub(super) shapes: &'a [Vec<usize>],
    pub(super) seed_len: usize,
    pub(super) bound_ratio: bool,
    pub(super) status: OracleStatus,
    pub(super) reason: Option<String>,
    pub(super) max_ulp: u32,
    pub(super) hist: crate::correctness::oracle::ulp::UlpHistogram,
    pub(super) bound_max: f64,
}

/// Families whose VJP defines IEEE results at nonfinite inputs, norms or seeds
/// (norm: `[1, Inf]` at `p = 2` is `[0, NaN]`; `div` at a zero divisor is `seed / 0`
/// and `-seed * numerator / 0`, a signed infinity or NaN; `mul` with an infinite
/// seed or factor likewise). Their NaN and infinite oracle lanes are scored as
/// exact classes instead of leaving the slot unscored.
fn scores_nonfinite_classes(family: &str) -> bool {
    matches!(
        family,
        "norm"
            | "min"
            | "max"
            | "add"
            | "sub"
            | "mul"
            | "div"
            | "gather"
            | "index_select"
            | "masked_select"
            | "masked_fill"
            | "scatter"
            | "scatter_add"
            | "masked_scatter"
    )
}

impl VjpSlots<'_> {
    /// Candidate and oracle with each nonfinite oracle lane checked as a class
    /// (NaN, or the same infinity) and zeroed in both. `None` when all are finite.
    fn mask_nonfinite_classes(
        &mut self,
        index: usize,
        candidate: &[f32],
        oracle: &[f64],
    ) -> Option<(Vec<f32>, Vec<f64>)> {
        if oracle.iter().all(|value| value.is_finite()) {
            return None;
        }

        let mut masked_candidate = candidate.to_vec();
        let mut masked_oracle = oracle.to_vec();

        for (lane, truth) in oracle.iter().enumerate() {
            if truth.is_finite() {
                continue;
            }
            let same = if truth.is_nan() {
                candidate[lane].is_nan()
            } else {
                candidate[lane] == *truth as f32
            };

            if !same {
                self.note(OracleStatus::Fail, index, "nonfinite class mismatch");
            }

            masked_candidate[lane] = 0.0;
            masked_oracle[lane] = 0.0;
        }

        Some((masked_candidate, masked_oracle))
    }

    pub(super) fn note(&mut self, status: OracleStatus, index: usize, why: &str) {
        if status != OracleStatus::Pass && self.reason.is_none() {
            self.reason = Some(format!("gradient slot {index}: {why}"));
        }

        self.status = self.status.combine(status);
    }

    /// Candidate and oracle with each lane of a declared class (a pow base factor or exponent
    /// seed) checked at 0 ULP and zeroed in both, and the count of lanes that missed their
    /// class. `None` when no lane is declared.
    fn mask_declared_classes(
        &mut self,
        index: usize,
        (candidate, oracle): (&[f32], &[f64]),
        declared: (
            Option<&[crate::correctness::oracle::pow_base_model::PowBaseExpectation]>,
            Option<
                &[Option<crate::correctness::oracle::pow_exponent_seed_class::ExponentSeedClass>],
            >,
        ),
    ) -> Option<(Vec<f32>, Vec<f64>, u64)> {
        let (base_models, exponent_models) = declared;
        let base_models = base_models.filter(|models| models.len() == oracle.len());
        let exponent_models = exponent_models.filter(|models| models.len() == oracle.len());

        let class_bits = |lane: usize| {
            base_models
                .and_then(|models| models[lane].policy().map(|_| models[lane].declared_bits()))
                .or_else(|| {
                    exponent_models
                        .and_then(|models| models[lane].map(|model| model.declared_bits()))
                })
        };

        (0..oracle.len())
            .any(|lane| class_bits(lane).is_some())
            .then(|| {
                let mut finite_candidate = candidate.to_vec();
                let mut finite_oracle = oracle.to_vec();
                let mut bad_classes = 0u64;

                for lane in 0..oracle.len() {
                    if let Some(bits) = class_bits(lane) {
                        let distance = crate::correctness::oracle::ulp::ulp_distance(
                            candidate[lane],
                            f32::from_bits(bits),
                            SignedZeroRule::Exact,
                        );

                        if distance != Some(0) {
                            bad_classes += 1;
                            self.note(
                                OracleStatus::Fail,
                                index,
                                if index == 0 {
                                    "declared BASE factor class/sign mismatch"
                                } else {
                                    "declared exponent seed class/sign mismatch"
                                },
                            );
                        }

                        finite_candidate[lane] = 0.0;
                        finite_oracle[lane] = 0.0;
                    }
                }

                (finite_candidate, finite_oracle, bad_classes)
            })
    }

    /// Fold one slot metric into the running maximum and histogram, or into the bound.
    fn record_metric(&mut self, index: usize, mut metric: SlotMetric, bad_classes: u64) {
        if metric.used_bound {
            self.bound_max = self.bound_max.max(metric.bound_max);
            return self.note(metric.status, index, "bound ratio above 1");
        }

        if bad_classes > 0 {
            metric.max_ulp = u32::MAX;
            metric.histogram.exact -= bad_classes;
            metric.histogram.above_four += bad_classes;
        }

        self.max_ulp = self.max_ulp.max(metric.max_ulp);
        self.hist.exact += metric.histogram.exact;
        self.hist.one += metric.histogram.one;
        self.hist.two += metric.histogram.two;
        self.hist.up_to_four += metric.histogram.up_to_four;
        self.hist.above_four += metric.histogram.above_four;

        self.note(metric.status, index, "ULP above 2");
    }

    pub(super) fn score(
        &mut self,
        index: usize,
        candidate: Option<&[f32]>,
        oracle: &[f64],
        declared: (
            Option<&[crate::correctness::oracle::pow_base_model::PowBaseExpectation]>,
            Option<
                &[Option<crate::correctness::oracle::pow_exponent_seed_class::ExponentSeedClass>],
            >,
        ),
    ) {
        let Some(candidate) = candidate else {
            // Unused candidate slot is OK when the mathematical VJP is identically zero.
            if oracle.iter().any(|value| *value != 0.0) {
                self.note(OracleStatus::Fail, index, "missing nonzero gradient");
            }
            return;
        };

        if candidate.len() != oracle.len() {
            let why = format!(
                "candidate length {} != oracle length {}",
                candidate.len(),
                oracle.len()
            );
            return self.note(OracleStatus::Fail, index, &why);
        }

        let masked = self.mask_declared_classes(index, (candidate, oracle), declared);
        let bad_classes = masked.as_ref().map_or(0, |(_, _, bad)| *bad);
        let (candidate, oracle) = masked
            .as_ref()
            .map_or((candidate, oracle), |(candidate, oracle, _)| {
                (candidate.as_slice(), oracle.as_slice())
            });

        let classed = scores_nonfinite_classes(self.family)
            .then(|| self.mask_nonfinite_classes(index, candidate, oracle))
            .flatten();

        let (candidate, oracle) = classed
            .as_ref()
            .map_or((candidate, oracle), |(candidate, oracle)| {
                (candidate.as_slice(), oracle.as_slice())
            });

        if oracle.iter().any(|value| !value.is_finite()) {
            let why = "F64 VJP is non-finite at these inputs; slot not scored";
            return self.note(OracleStatus::Inconclusive, index, why);
        }

        let metric = score_slot_metric(
            (self.family, self.shapes, self.seed_len, self.bound_ratio),
            index,
            (candidate, oracle),
        );
        self.record_metric(index, metric, bad_classes);
    }
}
