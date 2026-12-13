//! The scalar f64 class-loss reference shared by the class-index loss test targets.

/// Reference configuration; labels are per sample, the logits layout is `[n][c][s]`.
pub struct Reference<'a> {
    pub shape: (usize, usize, usize),
    pub classes: &'a [i64],
    pub weights: Option<&'a [f64]>,
    pub ignore: Option<i64>,
    pub smoothing: f64,
}

/// Per-sample losses, per-sample normalizer weights and the weighted mean, all from the
/// definition: `-w[y] logp[y]` mixed with `-sum_c w[c] logp[c] / C`, ignored samples dropped.
pub fn reference(logits: &[f64], setting: &Reference<'_>) -> (Vec<f64>, Vec<f64>, f64) {
    let (batch, classes, positions) = setting.shape;
    let (mut losses, mut weights) = (Vec::new(), Vec::new());

    for sample in 0..batch * positions {
        let (row, position) = (sample / positions, sample % positions);
        let at = |class: usize| logits[(row * classes + class) * positions + position];
        let maximum = (0..classes).map(at).fold(f64::NEG_INFINITY, f64::max);
        let log_sum = (0..classes)
            .map(|class| (at(class) - maximum).exp())
            .sum::<f64>()
            .ln()
            + maximum;
        let log_prob = |class: usize| at(class) - log_sum;
        let weight_of = |class: usize| setting.weights.map_or(1.0, |table| table[class]);
        let label = setting.classes[sample];

        if setting.ignore == Some(label) {
            losses.push(0.0);
            weights.push(0.0);
            continue;
        }

        let label = usize::try_from(label).expect("a counted label is a class");
        let own = -weight_of(label) * log_prob(label);
        let spread = (0..classes)
            .map(|class| -weight_of(class) * log_prob(class))
            .sum::<f64>();
        losses.push((1.0 - setting.smoothing) * own + setting.smoothing / classes as f64 * spread);
        weights.push(weight_of(label));
    }

    let total: f64 = weights.iter().sum();
    let mean = if total == 0.0 {
        0.0
    } else {
        losses.iter().sum::<f64>() / total
    };

    (losses, weights, mean)
}

impl Clone for Reference<'_> {
    fn clone(&self) -> Self {
        *self
    }
}

impl Copy for Reference<'_> {}
