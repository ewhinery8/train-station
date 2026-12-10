//! Definition-driven reduction fixtures. Dyadic finite products avoid rounding-order uncertainty;
//! component sums and excluded-factor real Jacobians are independent of the production trees.

use train_station::ReduceOptions;

use super::builders::{adjoint, product};
use super::{Pair, Scenario, encode, input};
use crate::{Fixture, FixtureTensor, TensorIdentity, TensorLayout, ViewRecipe};

#[derive(Clone, Copy, Debug, Eq, Hash, PartialEq)]
enum View {
    Packed,
    Offset,
    Transposed,
    Expanded,
}

struct Row {
    name: String,
    shape: Vec<usize>,
    options: ReduceOptions,
    values: Vec<Pair>,
    view: View,
}

fn values(family: &str, count: usize) -> Vec<Pair> {
    if family == "product" {
        let mut values = vec![(1.0, 0.0); count];
        if let Some(last) = values.last_mut() {
            *last = (2.0, -1.0);
        }
        values
    } else {
        (0..count)
            .map(|index| {
                (
                    0.5 + (index % 8) as f64 / 8.0,
                    -0.75 + (index % 5) as f64 / 4.0,
                )
            })
            .collect()
    }
}

pub(super) fn scenarios(family: &str) -> Vec<Scenario> {
    let mut scenarios = Vec::new();
    for narrow in [true, false] {
        for count in [0, 1, 3, 31, 32, 33, 63, 64, 65, 511, 512, 513, 1025] {
            scenarios.push(scenario(
                family,
                narrow,
                Row {
                    name: format!("tail_{count}"),
                    shape: vec![count],
                    options: ReduceOptions::all(),
                    values: values(family, count),
                    view: View::Packed,
                },
            ));
        }

        for (name, shape, axes, keepdim, view) in [
            ("scalar", vec![], vec![], false, View::Packed),
            ("rows", vec![3, 3], vec![-1], false, View::Packed),
            ("keepdim", vec![3, 3], vec![1], true, View::Packed),
            ("empty_domain", vec![3, 0], vec![1], false, View::Packed),
            ("empty_output", vec![0, 3], vec![1], false, View::Packed),
            ("multi_axis", vec![2, 3, 2], vec![0, 2], true, View::Packed),
            ("transposed", vec![3, 65], vec![1], false, View::Transposed),
            ("offset", vec![33], vec![0], false, View::Offset),
            ("expanded", vec![4, 3], vec![1], true, View::Expanded),
            ("teams", vec![8, 4097], vec![1], false, View::Packed),
            (
                "n10_heap_rank",
                vec![2, 1, 2, 1, 2, 1, 2, 1, 2],
                vec![0, 4, -1],
                false,
                View::Packed,
            ),
            (
                "n10_heap_rank_keepdim",
                vec![2, 1, 2, 1, 2, 1, 2, 1, 2],
                vec![-1, 0, 4],
                true,
                View::Packed,
            ),
            (
                "n10_large_empty",
                vec![1 << 30, 1 << 30, 0],
                vec![0, 1],
                false,
                View::Packed,
            ),
        ] {
            let count = shape.iter().product();
            let data = if view == View::Expanded {
                vec![(1.0, 0.5); count]
            } else {
                values(family, count)
            };

            scenarios.push(scenario(
                family,
                narrow,
                Row {
                    name: name.into(),
                    shape,
                    options: ReduceOptions::new(axes, keepdim),
                    values: data,
                    view,
                },
            ));
        }

        for (name, data, shape, options) in [
            (
                "zero_rows",
                vec![
                    (2.0, 1.0),
                    (0.0, 0.0),
                    (3.0, -1.0),
                    (1.0, 1.0),
                    (2.0, 0.0),
                    (0.0, -1.0),
                    (0.0, 0.0),
                    (0.0, 0.0),
                    (2.0, 0.0),
                ],
                vec![3, 3],
                ReduceOptions::new([1], false),
            ),
            (
                "full_two_zeros",
                vec![(0.0, 0.0), (2.0, 1.0), (0.0, 0.0)],
                vec![3],
                ReduceOptions::all(),
            ),
            (
                "signed_zero",
                vec![(-0.0, 0.0)],
                vec![1],
                ReduceOptions::all(),
            ),
            (
                "nan",
                vec![(f64::NAN, f64::NAN); 2],
                vec![2],
                ReduceOptions::all(),
            ),
            (
                "infinity",
                vec![(f64::INFINITY, f64::NAN)],
                vec![1],
                ReduceOptions::all(),
            ),
        ] {
            scenarios.push(scenario(
                family,
                narrow,
                Row {
                    name: name.into(),
                    shape,
                    options,
                    values: data,
                    view: View::Packed,
                },
            ));
        }

        let tiny = if narrow {
            f64::from(f32::from_bits(1))
        } else {
            f64::from_bits(1)
        };
        scenarios.push(scenario(
            family,
            narrow,
            Row {
                name: "subnormal".into(),
                shape: vec![1],
                options: ReduceOptions::all(),
                values: vec![(tiny, -tiny)],
                view: View::Packed,
            },
        ));

        let maximum = if narrow {
            f64::from(f32::MAX)
        } else {
            f64::MAX
        };
        let mut overflow = scenario(
            family,
            narrow,
            Row {
                name: "overflow".into(),
                shape: vec![2],
                options: ReduceOptions::all(),
                values: if family == "product" {
                    vec![(maximum, maximum), (2.0, 2.0)]
                } else {
                    vec![(maximum, maximum); 2]
                },
                view: View::Packed,
            },
        );

        if family == "product" {
            // The separately rounded products overflow before the component sums:
            // the real component subtracts the infinities and the imaginary component adds them.
            overflow.output = encode(&[(f64::NAN, f64::INFINITY)], &[], narrow);
            overflow.gradients = vec![encode(&[(f64::NAN, f64::NAN); 2], &[2], narrow)];
        } else {
            // Both storage-width sums overflow. Dividing by the complex count includes
            // a zero cross term times infinity in each component.
            overflow.output = encode(&[(f64::NAN, f64::NAN)], &[], narrow);
        }

        scenarios.push(overflow);
    }

    scenarios
}

fn scenario(family: &str, narrow: bool, row: Row) -> Scenario {
    let rank = row.shape.len();

    let axes: Vec<_> = if row.options.dims().is_empty() {
        (0..rank).collect()
    } else {
        row.options
            .dims()
            .iter()
            .map(|&axis| axis.rem_euclid(rank as isize) as usize)
            .collect()
    };

    let output_shape: Vec<_> = row
        .shape
        .iter()
        .enumerate()
        .filter_map(|(axis, &size)| {
            if axes.contains(&axis) {
                row.options.keepdim().then_some(1)
            } else {
                Some(size)
            }
        })
        .collect();

    let extent: usize = axes.iter().map(|&axis| row.shape[axis]).product();
    let mut groups = vec![Vec::new(); output_shape.iter().product()];

    for index in 0..row.values.len() {
        let mut remaining = index;
        let mut coordinates = vec![0; rank];
        for axis in (0..rank).rev() {
            coordinates[axis] = remaining % row.shape[axis];
            remaining /= row.shape[axis];
        }

        let mut output_index = 0;
        for (axis, &size) in row.shape.iter().enumerate() {
            if !axes.contains(&axis) {
                output_index = output_index * size + coordinates[axis];
            }
        }

        groups[output_index].push(index);
    }

    let seeds: Vec<_> = (0..groups.len())
        .map(|index| {
            (
                0.5 + (index % 3) as f64 / 4.0,
                -0.75 + (index % 5) as f64 / 8.0,
            )
        })
        .collect();

    let mut output = Vec::new();
    let mut gradients = vec![(0.0, 0.0); row.values.len()];

    for (output_index, group) in groups.iter().enumerate() {
        let seed = seeds[output_index];
        if family == "mean" {
            let total = group.iter().fold((0.0, 0.0), |total, &index| {
                (total.0 + row.values[index].0, total.1 + row.values[index].1)
            });
            let divisor = extent as f64;

            if total.0.is_finite() && total.1.is_finite() {
                output.push((total.0 / divisor, total.1 / divisor));
            } else {
                let ratio = 0.0 / divisor;
                output.push((
                    (total.0 + total.1 * ratio) / divisor,
                    (total.1 - total.0 * ratio) / divisor,
                ));
            }

            for &index in group {
                gradients[index] = (seed.0 / extent as f64, seed.1 / extent as f64);
            }
        } else {
            output.push(if group.len() == 1 {
                let value = row.values[group[0]];
                if value.0.is_finite() && value.1.is_finite() {
                    value
                } else {
                    product((1.0, 0.0), value)
                }
            } else {
                group.iter().fold((1.0, 0.0), |total, &index| {
                    product(total, row.values[index])
                })
            });

            // The polynomial derivative is the product with one factor excluded. Prefixes
            // and suffixes evaluate all such polynomials in linear space and time.
            let mut prefixes = Vec::with_capacity(group.len());
            let mut prefix = (1.0, 0.0);
            for &index in group {
                prefixes.push(prefix);
                prefix = product(prefix, row.values[index]);
            }

            let mut suffix = (1.0, 0.0);
            for (position, &index) in group.iter().enumerate().rev() {
                let slope = product(prefixes[position], suffix);
                gradients[index] = if group.len() == 1 {
                    seed
                } else {
                    adjoint(seed, slope)
                };
                suffix = product(row.values[index], suffix);
            }

            if row.options.dims().is_empty()
                && group
                    .iter()
                    .filter(|&&index| row.values[index] == (0.0, 0.0))
                    .count()
                    > 1
            {
                gradients.fill((0.0, 0.0));
            }
        }
    }

    if family == "product" && row.name == "infinity" {
        // prod of a rank-one nonzero singleton still differentiates result/input; Inf/Inf
        // is NaN. Only a rank-zero input or the safe-zero singleton bypasses that quotient.
        gradients.fill((f64::NAN, f64::NAN));
    }

    if family == "product" && row.name == "subnormal" {
        // The expected gradient is the selected nonzero singleton result/input VJP, not the ideal
        // excluded-factor polynomial. The native-width reciprocal scale overflows here.
        gradients[0] = singleton_quotient_gradient(row.values[0], seeds[0], narrow);
    }

    let (fixture, gradients) = view(&row, gradients, narrow);
    Scenario {
        name: format!(
            "complex_{}_reduce_{}",
            if narrow { "c64" } else { "c128" },
            row.name
        ),
        fixture,
        output: encode(&output, &output_shape, narrow),
        gradients: vec![gradients],
        seed: encode(&seeds, &output_shape, narrow),
        attributes: row.options.encode(),
        narrow,
    }
}

fn singleton_quotient_gradient(value: Pair, seed: Pair, narrow: bool) -> Pair {
    let slope = if narrow {
        let (real, imaginary) = (value.0 as f32, value.1 as f32);
        let ratio = imaginary / real;
        let scale = 1.0 / (real + imaginary * ratio);
        (
            f64::from((real + imaginary * ratio) * scale),
            f64::from((imaginary - real * ratio) * scale),
        )
    } else {
        let ratio = value.1 / value.0;
        let scale = 1.0 / (value.0 + value.1 * ratio);
        (
            (value.0 + value.1 * ratio) * scale,
            (value.1 - value.0 * ratio) * scale,
        )
    };

    adjoint(seed, slope)
}

fn view(
    row: &Row,
    mut gradients: Vec<Pair>,
    narrow: bool,
) -> (Fixture, crate::worker::EncodedTensor) {
    let width = if narrow { 8 } else { 16 };

    if row.view == View::Transposed {
        let (rows, columns) = (row.shape[0], row.shape[1]);
        let transpose = |values: &[Pair]| {
            (0..columns)
                .flat_map(|column| (0..rows).map(move |index| values[index * columns + column]))
                .collect::<Vec<_>>()
        };
        let shape = [columns, rows];
        let (base, _) = input("input", &transpose(&row.values), &shape, narrow, false);

        let tensor = FixtureTensor::new(
            "input",
            TensorLayout {
                shape: row.shape.clone(),
                byte_strides: vec![width, rows as isize * width],
                byte_offset: 0,
            },
            TensorIdentity {
                base_id: "input".into(),
                leaf_id: Some("leaf-input".into()),
                view_recipe: ViewRecipe::Transpose { dim0: 0, dim1: 1 },
            },
        );

        return (
            Fixture::new(vec![base], vec![tensor]),
            encode(&transpose(&gradients), &shape, narrow),
        );
    }

    if row.view == View::Expanded {
        let columns = row.shape[1];
        let shape = [1, columns];
        let (base, _) = input("input", &row.values[..columns], &shape, narrow, false);

        let tensor = FixtureTensor::new(
            "input",
            TensorLayout {
                shape: row.shape.clone(),
                byte_strides: vec![0, width],
                byte_offset: 0,
            },
            TensorIdentity {
                base_id: "input".into(),
                leaf_id: Some("leaf-input".into()),
                view_recipe: ViewRecipe::Expand {
                    shape: row.shape.clone(),
                },
            },
        );

        let mut summed = vec![(0.0, 0.0); columns];
        for (index, value) in gradients.iter().enumerate() {
            summed[index % columns].0 += value.0;
            summed[index % columns].1 += value.1;
        }

        return (
            Fixture::new(vec![base], vec![tensor]),
            encode(&summed, &shape, narrow),
        );
    }

    let offset = row.view == View::Offset;
    let (base, tensor) = input("input", &row.values, &row.shape, narrow, offset);
    let shape = if offset {
        gradients.insert(0, (0.0, 0.0));
        vec![gradients.len()]
    } else {
        row.shape.clone()
    };

    (
        Fixture::new(vec![base], vec![tensor]),
        encode(&gradients, &shape, narrow),
    )
}
