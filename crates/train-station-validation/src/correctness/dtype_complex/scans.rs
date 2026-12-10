//! Independent complex prefix scans. Carries stay in `f64` complex and round once on store.
//! Products use the C128 fused multiply. The product VJP conjugates, then follows
//! `cumprod_backward`: a reverse quotient before the first zero, and a suffix total at that zero.

use super::{Pair, Scenario, encode, input};
use crate::Fixture;

fn fused_product(left: Pair, right: Pair) -> Pair {
    (
        left.0.mul_add(right.0, -(left.1 * right.1)),
        left.0.mul_add(right.1, left.1 * right.0),
    )
}

fn quotient(dividend: Pair, divisor: Pair) -> Pair {
    let (left_re, left_im) = dividend;
    let (right_re, right_im) = divisor;

    if right_re.abs() >= right_im.abs() {
        if right_re.abs() == 0.0 && right_im.abs() == 0.0 {
            return (left_re / right_re.abs(), left_im / right_im.abs());
        }

        let ratio = right_im / right_re;
        let scale = 1.0 / (right_re + right_im * ratio);
        return (
            (left_re + left_im * ratio) * scale,
            (left_im - left_re * ratio) * scale,
        );
    }

    let ratio = right_re / right_im;
    let scale = 1.0 / (right_im + right_re * ratio);
    (
        (left_re * ratio + left_im) * scale,
        (left_im * ratio - left_re) * scale,
    )
}

fn add(left: Pair, right: Pair) -> Pair {
    (left.0 + right.0, left.1 + right.1)
}

fn conj(value: Pair) -> Pair {
    (value.0, -value.1)
}

fn is_zero(value: Pair) -> bool {
    value.0 == 0.0 && value.1 == 0.0
}

fn store(value: Pair, narrow: bool) -> Pair {
    if narrow {
        (value.0 as f32 as f64, value.1 as f32 as f64)
    } else {
        value
    }
}

fn strides(shape: &[usize]) -> Vec<usize> {
    let mut out = vec![1usize; shape.len()];

    for axis in (0..shape.len().saturating_sub(1)).rev() {
        out[axis] = out[axis + 1] * shape[axis + 1];
    }

    out
}

fn ravel(coords: &[usize], shape: &[usize]) -> usize {
    coords
        .iter()
        .zip(strides(shape))
        .map(|(coord, stride)| coord * stride)
        .sum()
}

fn axis_of(dim: i64, rank: usize) -> usize {
    let extent = rank.max(1) as i64;
    let wrapped = if dim < 0 { dim + extent } else { dim };
    wrapped as usize
}

fn rows(shape: &[usize], axis: usize) -> Vec<Vec<usize>> {
    if shape.is_empty() {
        return vec![vec![]];
    }
    if shape.contains(&0) {
        return Vec::new();
    }

    let mut coords = vec![0usize; shape.len()];
    let mut found = Vec::new();

    loop {
        let mut row = Vec::new();
        for index in 0..shape[axis] {
            coords[axis] = index;
            row.push(ravel(&coords, shape));
        }

        found.push(row);

        let mut cursor = shape.len();
        let mut advanced = false;
        while cursor > 0 {
            cursor -= 1;
            if cursor == axis {
                continue;
            }

            coords[cursor] += 1;
            if coords[cursor] < shape[cursor] {
                advanced = true;
                break;
            }

            coords[cursor] = 0;
        }

        if !advanced {
            break;
        }
    }

    found
}

fn forward_row(values: &[Pair], product: bool, narrow: bool) -> Vec<Pair> {
    let mut carry = if product { (1.0, 0.0) } else { (0.0, 0.0) };
    values
        .iter()
        .map(|value| {
            carry = if product {
                fused_product(carry, *value)
            } else {
                add(carry, *value)
            };
            store(carry, narrow)
        })
        .collect()
}

fn product_gradient(
    (inputs, outputs, seeds): (&[Pair], &[Pair], &[Pair]),
    narrow: bool,
) -> Vec<Pair> {
    let inputs: Vec<Pair> = inputs.iter().copied().map(conj).collect();
    let outputs: Vec<Pair> = outputs.iter().copied().map(conj).collect();
    let extent = inputs.len();

    let mut first = extent;
    let mut second = extent;
    for (index, value) in inputs.iter().enumerate() {
        if is_zero(*value) {
            if first == extent {
                first = index;
            } else {
                second = index;
                break;
            }
        }
    }

    let mut gradient = vec![(0.0, 0.0); extent];
    let mut carry = (0.0, 0.0);
    for index in (0..first).rev() {
        carry = add(carry, fused_product(seeds[index], outputs[index]));
        gradient[index] = store(quotient(carry, inputs[index]), narrow);
    }

    if first == extent {
        return gradient;
    }

    let mut suffix = (1.0, 0.0);
    let mut total = (0.0, 0.0);
    for index in 0..extent {
        if index > first && index < second {
            suffix = fused_product(suffix, inputs[index]);
        }

        let seed = if index >= first && index < second {
            seeds[index]
        } else {
            (0.0, 0.0)
        };
        total = add(total, fused_product(suffix, seed));
    }

    let prefix = if first == 0 {
        (1.0, 0.0)
    } else {
        outputs[first - 1]
    };
    gradient[first] = store(fused_product(total, prefix), narrow);

    gradient
}

struct ComplexScan<'a> {
    values: &'a [Pair],
    shape: &'a [usize],
    seeds: &'a [Pair],
    dim: i64,
    product: bool,
    narrow: bool,
}

fn scan_pairs(scan: ComplexScan<'_>) -> (Vec<Pair>, Vec<Pair>) {
    let ComplexScan {
        values,
        shape,
        seeds,
        dim,
        product,
        narrow,
    } = scan;

    let axis = axis_of(dim, shape.len());
    let numel = if shape.is_empty() { 1 } else { values.len() };

    if numel <= 1 {
        let output = if values.is_empty() {
            Vec::new()
        } else {
            forward_row(values, product, narrow)
        };
        return (output, seeds.to_vec());
    }

    if shape.get(axis).copied() == Some(1) {
        let output = forward_row_groups((values, shape, axis), product, narrow);
        return (output, seeds.to_vec());
    }

    let mut output = vec![(0.0, 0.0); values.len()];
    let mut gradient = vec![(0.0, 0.0); values.len()];
    for row in rows(shape, axis) {
        let row_values: Vec<Pair> = row.iter().map(|index| values[*index]).collect();
        let row_seeds: Vec<Pair> = row.iter().map(|index| seeds[*index]).collect();
        let row_output = forward_row(&row_values, product, narrow);
        let row_gradient = if product {
            product_gradient((&row_values, &row_output, &row_seeds), narrow)
        } else {
            reverse_row(&row_seeds, narrow)
        };

        for (slot, value) in row.iter().zip(row_output) {
            output[*slot] = value;
        }
        for (slot, value) in row.iter().zip(row_gradient) {
            gradient[*slot] = value;
        }
    }

    (output, gradient)
}

fn forward_row_groups(
    (values, shape, axis): (&[Pair], &[usize], usize),
    product: bool,
    narrow: bool,
) -> Vec<Pair> {
    let mut output = vec![(0.0, 0.0); values.len()];
    for row in rows(shape, axis) {
        let row_values: Vec<Pair> = row.iter().map(|index| values[*index]).collect();
        for (slot, value) in row.iter().zip(forward_row(&row_values, product, narrow)) {
            output[*slot] = value;
        }
    }

    output
}

fn reverse_row(seeds: &[Pair], narrow: bool) -> Vec<Pair> {
    let mut carry = (0.0, 0.0);
    let mut gradient = vec![(0.0, 0.0); seeds.len()];
    for index in (0..seeds.len()).rev() {
        carry = add(carry, seeds[index]);
        gradient[index] = store(carry, narrow);
    }

    gradient
}

struct Row {
    name: &'static str,
    shape: &'static [usize],
    dim: i64,
    values: Vec<Pair>,
    seeds: Vec<Pair>,
    offset: bool,
}

fn ones(count: usize) -> Vec<Pair> {
    let mut values = vec![(1.0, 0.0); count];
    if let Some(last) = values.last_mut() {
        *last = (2.0, -1.0);
    }
    values
}

fn seeds_of(count: usize) -> Vec<Pair> {
    (0..count)
        .map(|index| (1.0 + (index % 3) as f64, -((index % 2) as f64)))
        .collect()
}

fn fixtures(product: bool) -> Vec<Row> {
    let mut rows = Vec::new();
    for count in [0, 1, 3, 8, 17, 32, 65] {
        let values = if product {
            ones(count)
        } else {
            (0..count)
                .map(|index| ((index % 5) as f64 - 2.0, (index % 3) as f64 - 1.0))
                .collect()
        };

        rows.push(Row {
            name: match count {
                0 => "empty",
                1 => "scalar_extent",
                _ => "tail",
            },
            shape: &[],
            dim: 0,
            values,
            seeds: seeds_of(count),
            offset: false,
        });
    }

    rows.extend([
        Row {
            name: "signed_zero",
            shape: &[],
            dim: 0,
            values: vec![(-0.0, 0.0), (1.0, -0.0)],
            seeds: vec![(1.0, 0.0), (0.0, 1.0)],
            offset: false,
        },
        Row {
            name: "one_zero",
            shape: &[],
            dim: 0,
            values: vec![(1.0, 0.0), (0.0, 0.0), (2.0, -1.0)],
            seeds: seeds_of(3),
            offset: false,
        },
        Row {
            name: "two_zeros",
            shape: &[],
            dim: 0,
            values: vec![(1.0, 0.0), (0.0, 0.0), (2.0, 0.0), (0.0, 0.0)],
            seeds: seeds_of(4),
            offset: false,
        },
    ]);

    rows
}

fn shaped(name: &'static str, (shape, dim): (&'static [usize], i64), product: bool) -> Row {
    let count = shape.iter().product::<usize>();
    Row {
        name,
        shape,
        dim,
        values: if product {
            ones(count)
        } else {
            (0..count)
                .map(|index| ((index % 4) as f64 - 1.0, (index % 2) as f64))
                .collect()
        },
        seeds: seeds_of(count),
        offset: false,
    }
}

fn scenario(family: &str, narrow: bool, row: Row) -> Scenario {
    let product = family == "cumprod";
    let shape: Vec<usize> = if row.shape.is_empty() {
        if row.values.is_empty() {
            vec![0]
        } else if row.name == "scalar_extent" && row.values.len() == 1 {
            vec![]
        } else {
            vec![row.values.len()]
        }
    } else {
        row.shape.to_vec()
    };

    let (output, gradient) = scan_pairs(ComplexScan {
        values: &row.values,
        shape: &shape,
        seeds: &row.seeds,
        dim: row.dim,
        product,
        narrow,
    });

    let (fixture, gradients) = if row.offset {
        let (base, tensor) = input("input", &row.values, &shape, narrow, true);
        let mut stored = vec![(0.0, 0.0)];
        stored.extend(gradient);

        (
            Fixture::new(vec![base], vec![tensor]),
            encode(&stored, &[stored.len()], narrow),
        )
    } else {
        let (base, tensor) = input("input", &row.values, &shape, narrow, false);
        (
            Fixture::new(vec![base], vec![tensor]),
            encode(&gradient, &shape, narrow),
        )
    };

    let label = if row.shape.is_empty() {
        format!("{}_{}", row.name, row.values.len())
    } else {
        row.name.to_string()
    };

    Scenario {
        name: format!("complex_{}_{label}", if narrow { "c64" } else { "c128" }),
        fixture,
        output: encode(&output, &shape, narrow),
        gradients: vec![gradients],
        seed: encode(&row.seeds, &shape, narrow),
        attributes: row.dim.to_le_bytes().to_vec(),
        narrow,
    }
}

pub(super) fn scenarios(family: &str) -> Vec<Scenario> {
    let product = family == "cumprod";
    let mut rows = Vec::new();
    for narrow in [true, false] {
        for row in fixtures(product) {
            rows.push(scenario(family, narrow, row));
        }

        for row in [
            shaped("strided_axis", (&[3, 5], 0), product),
            shaped("negative_axis", (&[4, 8], -1), product),
            shaped("teams", (&[4, 17], -1), product),
            shaped("empty_rows", (&[2, 0], 1), product),
        ] {
            rows.push(scenario(family, narrow, row));
        }

        rows.push(scenario(
            family,
            narrow,
            Row {
                name: "offset",
                shape: &[6],
                dim: 0,
                values: if product {
                    ones(6)
                } else {
                    (0..6)
                        .map(|index| (index as f64 - 2.0, 1.0 - index as f64))
                        .collect()
                },
                seeds: seeds_of(6),
                offset: true,
            },
        ));
    }

    rows
}

#[cfg(test)]
mod tests;
