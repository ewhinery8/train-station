//! Independent f64 cosine references for the loss tests: the value with the epsilon-clamped norms
//! and PyTorch's derivative for one pair of rows.

pub fn cosine_reference(left: &[f64], right: &[f64], epsilon: f64) -> f64 {
    let norm = |vector: &[f64]| {
        vector
            .iter()
            .map(|value| value * value)
            .sum::<f64>()
            .sqrt()
            .max(epsilon)
    };
    let dot: f64 = left
        .iter()
        .zip(right)
        .map(|(first, second)| first * second)
        .sum();
    dot / (norm(left) * norm(right))
}

/// PyTorch's cosine derivative for one pair of rows, written from the definition: each vector
/// `x` is divided by `c = max(|x|, eps)`, and `c` differentiates as the norm does (`x / |x|`,
/// `0` at the zero vector), so `d cos / dx = u_y / c_x - (x . u_y) / c_x^2 * x / |x|`.
pub fn cosine_pytorch_slopes(left: &[f64], right: &[f64], epsilon: f64) -> (Vec<f64>, Vec<f64>) {
    let norm = |vector: &[f64]| vector.iter().map(|value| value * value).sum::<f64>().sqrt();
    let slope = |vector: &[f64], other: &[f64]| -> Vec<f64> {
        let (own, partner) = (norm(vector).max(epsilon), norm(other).max(epsilon));
        let unit_partner: Vec<f64> = other.iter().map(|value| value / partner).collect();

        let along: f64 = vector
            .iter()
            .zip(&unit_partner)
            .map(|(component, toward)| component * toward)
            .sum();
        let direction = norm(vector);

        vector
            .iter()
            .zip(&unit_partner)
            .map(|(&component, &toward)| {
                let norm_slope = if direction == 0.0 {
                    0.0
                } else {
                    component / direction
                };
                toward / own - along / (own * own) * norm_slope
            })
            .collect()
    };

    (slope(left, right), slope(right, left))
}
