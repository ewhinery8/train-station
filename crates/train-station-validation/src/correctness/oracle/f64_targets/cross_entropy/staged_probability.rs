//! Independent half-composite enclosures for the retained uniform four-class fixtures.

use super::{CrossEntropyWords, Evaluation, Interval, WideOperand, negative};
use crate::correctness::dtype_half::{decode, encode};
use crate::correctness::oracle::training_statistics::sum_f32;

fn stored(value: Interval, brain: bool) -> Interval {
    Interval {
        lo: decode(encode(value.lo, brain), brain),
        hi: decode(encode(value.hi, brain), brain),
    }
}

pub(crate) fn evaluate(
    inputs: &[WideOperand],
    (attributes, seed): (&[u8], &[f64]),
    brain: bool,
) -> Option<Evaluation> {
    let [source, target, weight] = inputs else {
        return None;
    };

    let class_axis = usize::from(source.shape.len() > 1);
    if source.shape.get(class_axis) != Some(&4)
        || source.values.iter().any(|&value| value != 0.0)
        || target.shape != source.shape
        || weight.shape != [4]
        || target.values.len() != source.values.len()
    {
        return None;
    }

    let words = CrossEntropyWords::decode(attributes).ok()?.0;
    let rows = source.values.len() / 4;

    if words[0] > 2 || seed.len() != if words[0] == 0 { rows } else { 1 } {
        return None;
    }

    let spatial: usize = source.shape.get(2..).unwrap_or(&[]).iter().product();
    let smoothing = f64::from_bits(words[2]);
    let alpha = Interval::point(1.0 - smoothing).f32();
    let beta = Interval::point(smoothing / 4.0).f32();
    let logarithm = stored(negative(Interval::point(4.0).log()), brain);

    let mut products = vec![Interval::point(0.0); source.values.len()];
    let mut losses = Vec::new();
    let mut gradients = vec![vec![Interval::point(0.0); source.values.len()]; 2];
    let mut weight_parts = vec![Vec::new(); 4];

    for row in 0..rows {
        let incoming = Interval::point(seed[if words[0] == 0 { row } else { 0 }]);
        let scale = negative(if words[0] == 1 {
            stored(incoming.div(Interval::point(rows as f64)).f32(), brain)
        } else {
            incoming
        });
        let mut cotangents = Vec::new();
        let mut row_products = Vec::new();

        for (class, parts) in weight_parts.iter_mut().enumerate() {
            let index = (row / spatial * 4 + class) * spatial + row % spatial;
            let probability = Interval::point(target.values[index]);
            let probability = if smoothing > 0.0 {
                stored(
                    stored(probability.mul(alpha).f32(), brain).add(beta).f32(),
                    brain,
                )
            } else {
                probability
            };

            let class_weight = Interval::point(weight.values[class]);
            let product = stored(logarithm.mul(probability).f32(), brain);
            products[index] = stored(product.mul(class_weight).f32(), brain);
            row_products.push(products[index]);

            let factor = stored(scale.mul(class_weight).f32(), brain);
            cotangents.push(stored(factor.mul(probability).f32(), brain));
            let derivative = stored(factor.mul(logarithm).f32(), brain);
            gradients[1][index] = if smoothing > 0.0 {
                stored(derivative.mul(alpha).f32(), brain)
            } else {
                derivative
            };
            parts.push(stored(scale.mul(product).f32(), brain));
        }

        losses.push(negative(stored(sum_f32(&row_products), brain)));
        let total = sum_f32(&cotangents);

        for (class, cotangent) in cotangents.into_iter().enumerate() {
            let index = (row / spatial * 4 + class) * spatial + row % spatial;
            gradients[0][index] = cotangent.sub(logarithm.exp().mul(total).f32()).f32();
        }
    }

    gradients.push(weight_parts.iter().map(|parts| sum_f32(parts)).collect());

    let output = if words[0] == 0 {
        losses
    } else {
        let total = negative(stored(sum_f32(&products), brain));

        vec![if words[0] == 1 {
            stored(total.div(Interval::point(rows as f64)).f32(), brain)
        } else {
            total
        }]
    };

    Some(Evaluation { output, gradients })
}
