//! Independent output-edge convolution oracle. No core convolution or packer calls.
use super::{
    ddouble::DoubleDouble,
    eval::OracleValues,
    types::{
        AccuracyReport, AccuracyReportBuilder, CanonicalKind, OracleStatus, ScoreKind,
        SignedZeroRule,
    },
};
use crate::contract::ConvWords;

struct Geometry {
    input: [usize; 4],
    weight: [usize; 4],
    output: [usize; 4],
    stride: [usize; 2],
    padding: [usize; 2],
    dilation: [usize; 2],
    groups: usize,
}

impl Geometry {
    fn new(family: &str, shapes: &[Vec<usize>], attributes: &[u8]) -> Option<Self> {
        let spatial_dims = if family == "conv1d" { 1 } else { 2 };
        let words = ConvWords::decode(attributes).ok()?.0;
        let input = shapes.first()?;
        let weight = shapes.get(1)?;

        if ![spatial_dims + 1, spatial_dims + 2].contains(&input.len())
            || weight.len() != spatial_dims + 2
        {
            return None;
        }

        let mut geo = Self {
            input: [
                if input.len() == spatial_dims + 2 {
                    input[0]
                } else {
                    1
                },
                input[input.len() - spatial_dims - 1],
                1,
                1,
            ],
            weight: [weight[0], weight[1], 1, 1],
            output: [
                if input.len() == spatial_dims + 2 {
                    input[0]
                } else {
                    1
                },
                weight[0],
                1,
                1,
            ],
            stride: [1; 2],
            padding: [0; 2],
            dilation: [1; 2],
            groups: usize::try_from(words[6]).ok()?,
        };

        if geo.groups == 0
            || !geo.weight[0].is_multiple_of(geo.groups)
            || geo.weight[1] * geo.groups != geo.input[1]
        {
            return None;
        }

        for axis in 0..spatial_dims {
            let index = axis + 2 - spatial_dims;
            geo.input[index + 2] = input[input.len() - spatial_dims + axis];
            geo.weight[index + 2] = weight[axis + 2];
            geo.stride[index] = usize::try_from(words[axis]).ok()?;
            geo.dilation[index] = usize::try_from(words[axis + 4]).ok()?;

            if geo.stride[index] == 0 || geo.dilation[index] == 0 || geo.weight[index + 2] == 0 {
                return None;
            }

            let effective = (geo.weight[index + 2] - 1) * geo.dilation[index] + 1;
            let (left, right) = match words[7] {
                0 => (words[axis + 2] as usize, words[axis + 2] as usize),
                1 => ((effective - 1) / 2, effective / 2),
                2 => (0, 0),
                _ => return None,
            };
            geo.padding[index] = left;
            let padded = geo.input[index + 2] + left + right;

            if padded < effective {
                return None;
            }
            geo.output[index + 2] = (padded - effective) / geo.stride[index] + 1;
        }

        if geo.input[1] == 0 {
            geo.output[1] = 0;
        }

        Some(geo)
    }

    fn edges(&self, mut visit: impl FnMut(usize, Option<usize>, usize)) {
        let [batch, _, height, width] = self.input;
        let [outputs, channels, kh, kw] = self.weight;
        let [_, _, oh, ow] = self.output;

        for n in 0..batch {
            for co in 0..outputs {
                for y in 0..oh {
                    for x in 0..ow {
                        let output = ((n * outputs + co) * oh + y) * ow + x;
                        for ci in 0..channels {
                            for ky in 0..kh {
                                for kx in 0..kw {
                                    let iy = (y * self.stride[0] + ky * self.dilation[0]) as i128
                                        - self.padding[0] as i128;
                                    let ix = (x * self.stride[1] + kx * self.dilation[1]) as i128
                                        - self.padding[1] as i128;
                                    let input = if (0..height as i128).contains(&iy)
                                        && (0..width as i128).contains(&ix)
                                    {
                                        let channel = co / (outputs / self.groups) * channels + ci;
                                        Some(
                                            ((n * self.input[1] + channel) * height + iy as usize)
                                                * width
                                                + ix as usize,
                                        )
                                    } else {
                                        None
                                    };
                                    let weight = ((co * channels + ci) * kh + ky) * kw + kx;
                                    visit(output, input, weight);
                                }
                            }
                        }
                    }
                }
            }
        }
    }
}

struct Sums {
    values: Vec<DoubleDouble>,
    absolute: Vec<DoubleDouble>,
    terms: Vec<u64>,
}

impl Sums {
    fn new(len: usize) -> Self {
        Self {
            values: vec![DoubleDouble::zero(); len],
            absolute: vec![DoubleDouble::zero(); len],
            terms: vec![0; len],
        }
    }

    fn add(&mut self, index: usize, left: f64, right: f64) {
        let product = if left.is_finite() && right.is_finite() {
            DoubleDouble::two_prod(left, right)
        } else {
            DoubleDouble::from_f64(left * right)
        };

        let combine = |old: DoubleDouble, term: DoubleDouble| {
            if old.hi().is_finite() && term.hi().is_finite() {
                old.add(term)
            } else {
                DoubleDouble::from_f64(old.hi() + term.hi())
            }
        };

        self.values[index] = combine(self.values[index], product);
        self.absolute[index] = combine(
            self.absolute[index],
            DoubleDouble::from_f64((left * right).abs()),
        );
        self.terms[index] += 1;
    }

    fn finish(self) -> OracleValues {
        let values: Vec<_> = self
            .values
            .iter()
            .map(|accumulator| accumulator.value())
            .collect();
        let abs_sums: Vec<_> = self
            .absolute
            .iter()
            .map(|accumulator| accumulator.value())
            .collect();
        let uncertainty = self
            .values
            .iter()
            .zip(&abs_sums)
            .zip(&self.terms)
            .map(|((value, &absolute), &terms)| {
                value.lo().abs() + terms as f64 * f64::EPSILON * absolute
            })
            .collect();

        OracleValues {
            values,
            abs_sums,
            depths: self.terms,
            uncertainty,
            exactness: "independent_convolution_double_double_edges",
            signed_zeros: SignedZeroRule::Ignore,
            bool_bytes: None,
        }
    }
}

pub(super) fn forward(
    family: &str,
    inputs: &[Vec<f64>],
    shapes: &[Vec<usize>],
    attributes: &[u8],
) -> Option<OracleValues> {
    let geo = Geometry::new(family, shapes, attributes)?;
    let mut sums = Sums::new(geo.output.iter().product());

    geo.edges(|out, input, weight| {
        sums.add(out, input.map_or(0., |i| inputs[0][i]), inputs[1][weight])
    });

    if let Some(bias) = inputs.get(2) {
        for out in 0..sums.values.len() {
            sums.add(
                out,
                bias[out / (geo.output[2] * geo.output[3]) % geo.output[1]],
                1.,
            );
        }
    }

    Some(sums.finish())
}

pub(in crate::correctness) fn gradients(
    family: &str,
    inputs: &[Vec<f64>],
    shapes: &[Vec<usize>],
    attributes: &[u8],
    seed: &[f64],
) -> Option<Vec<OracleValues>> {
    let geo = Geometry::new(family, shapes, attributes)?;

    if seed.len() != geo.output.iter().product::<usize>() {
        return None;
    }

    let mut dx = Sums::new(inputs[0].len());
    let mut dw = Sums::new(inputs[1].len());

    geo.edges(|out, input, weight| {
        if let Some(input) = input {
            dx.add(input, seed[out], inputs[1][weight]);
        }
        dw.add(weight, seed[out], input.map_or(0., |i| inputs[0][i]));
    });

    let mut result = vec![dx.finish(), dw.finish()];
    if inputs.len() == 3 {
        let mut bias = Sums::new(geo.weight[0]);

        for (out, &value) in seed.iter().enumerate() {
            bias.add(
                out / (geo.output[2] * geo.output[3]) % geo.output[1],
                value,
                1.,
            );
        }

        // Canonical reduction has a shallower bound than an ascending chain.
        let mut bias = bias.finish();
        let depth =
            train_station::canonical_sum_depth(geo.input[0] * geo.output[2] * geo.output[3]);
        bias.depths.fill(depth);
        result.push(bias);
    }

    Some(result)
}

pub(super) fn score_gradients(
    case: super::score::ScoredCase<'_>,
    observed: super::score::ObservedGradients<'_>,
) -> AccuracyReport {
    let (family, inputs, shapes, attributes) = case;
    let (seed, got, tracked) = observed;

    let inputs: Vec<Vec<f64>> = inputs
        .iter()
        .map(|values| values.iter().map(|&element| f64::from(element)).collect())
        .collect();
    let seed: Vec<f64> = seed.iter().map(|&element| f64::from(element)).collect();

    let expected = gradients(family, &inputs, shapes, attributes, &seed);

    let mut status = OracleStatus::Pass;
    let mut ratio = 0.0f64;

    if let Some(expected) = expected {
        if got.len() != expected.len() {
            status = OracleStatus::Fail;
        }

        for (index, oracle) in expected.iter().enumerate() {
            let actual = got.get(index).and_then(Option::as_deref);
            if !tracked.get(index).copied().unwrap_or(false) {
                if actual.is_some() {
                    status = OracleStatus::Fail;
                }
            } else if let Some(actual) = actual {
                if actual.len() != oracle.values.len() {
                    status = OracleStatus::Fail;
                    continue;
                }

                let (verdict, maximum) = super::bound::score_bound_ratios(
                    actual,
                    &oracle.values,
                    &oracle.uncertainty,
                    &oracle.abs_sums,
                    &oracle.depths,
                );
                ratio = ratio.max(maximum);
                if verdict == OracleStatus::Fail || status == OracleStatus::Pass {
                    status = verdict;
                }
            } else {
                status = OracleStatus::Fail;
            }
        }
    } else {
        status = OracleStatus::Inconclusive;
    }

    AccuracyReportBuilder {
        status,
        score_kind: ScoreKind::BoundRatio,
        canonical_kind: CanonicalKind::Canonical,
        max_ulp: None,
        ulp_histogram: None,
        bound_ratio_max: Some(ratio),
        reason: (status != OracleStatus::Pass)
            .then(|| "convolution adjoint bound or slot mismatch".into()),
        exactness: "independent_convolution_double_double_edges",
    }
    .finish()
}

#[cfg(test)]
mod tests;
