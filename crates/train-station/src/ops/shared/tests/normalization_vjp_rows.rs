//! Packed forward statistics and packed adjoint rows against the one-value-at-a-time
//! definition, on every ISA, seed layout and team size.

use crate::ops::{
    layer_norm::vector::{reduce_mapped, reduce_pair},
    shared::canonical::{BLOCK_F64, reduce_blocks, strided_block_f64},
    shared::online_statistics::moments,
    shared::tests::test_support::bits,
};
use crate::runtime::{CpuExecutionOptions, CpuFeatures};
use crate::{BackwardOptions, BuiltinCpuProvider, Runtime, Tensor};

const EPSILON: f64 = 1e-5;

#[derive(Clone, Copy)]
struct Case {
    rows: usize,
    extent: usize,
    weight: bool,
    bias: bool,
    rms: bool,
}

/// How the cotangent reaches the adjoint.
#[derive(Clone, Copy, PartialEq)]
enum SeedLayout {
    Packed,
    Uniform,
    Transposed,
}

fn sample(index: usize, salt: usize) -> f32 {
    (((index * 7919 + salt * 104_729) % 65_521) as f32 - 32_760.0) / 4096.0
}

fn quiet(value: f32) -> u32 {
    if value.is_nan() { f32::NAN } else { value }.to_bits()
}

/// Output, input gradient, weight gradient and bias gradient bits of the scalar definition.
fn definition(case: Case, operands: [&[f32]; 4]) -> [Vec<u32>; 4] {
    let [input, weight, bias, seed] = operands;
    let Case { rows, extent, .. } = case;
    let features = CpuFeatures::NONE;
    let at = |row: usize, index: usize| row * extent + index;

    let statistics: Vec<(f64, f64)> = (0..rows)
        .map(|row| {
            let (mean, variance) = if case.rms {
                let squares = reduce_blocks((0, extent.div_ceil(BLOCK_F64)), |block| {
                    strided_block_f64(extent, block, |index| {
                        let value = f64::from(input[at(row, index)]);
                        value * value
                    })
                });
                (0.0, squares / extent as f64)
            } else {
                let moments = moments(extent, |index| input[at(row, index)]);
                (moments.mean(), moments.variance())
            };
            (mean, 1.0 / (variance + EPSILON).sqrt())
        })
        .collect();
    let unit = |row: usize, index: usize| {
        let (mean, rstd) = statistics[row];
        (f64::from(input[at(row, index)]) - mean) * rstd
    };
    let weighted = |row: usize, index: usize| {
        f64::from(seed[at(row, index)])
            * if case.weight {
                f64::from(weight[index])
            } else {
                1.0
            }
    };

    let mut output = Vec::new();
    let mut input_gradient = Vec::new();
    for (row, &(_, rstd)) in statistics.iter().enumerate() {
        let (total, product) = reduce_pair(features, extent, |index| {
            (
                weighted(row, index),
                weighted(row, index) * unit(row, index),
            )
        });
        let average = if case.rms { 0.0 } else { total / extent as f64 };
        let average_product = product / extent as f64;

        for index in 0..extent {
            let mut value = unit(row, index) as f32;
            if case.weight {
                value *= weight[index];
            }
            if case.bias {
                value += bias[index];
            }
            output.push(quiet(value));

            let gradient =
                (weighted(row, index) - average - unit(row, index) * average_product) * rstd;
            input_gradient.push(quiet(gradient as f32));
        }
    }

    let column = |weighted: bool| -> Vec<u32> {
        (0..extent)
            .map(|index| {
                let total = reduce_mapped(features, rows, |row| {
                    let seed = f64::from(seed[at(row, index)]);
                    if weighted {
                        seed * f64::from(unit(row, index) as f32)
                    } else {
                        seed
                    }
                });
                quiet(total as f32)
            })
            .collect()
    };

    [output, input_gradient, column(true), column(false)]
}

/// `strided` feeds the input as a transposed view, so the forward rows are gathered.
fn run(
    case: Case,
    (layout, strided): (SeedLayout, bool),
    (features, workers): (CpuFeatures, usize),
) {
    let Case { rows, extent, .. } = case;
    let count = rows * extent;
    let input: Vec<f32> = (0..count).map(|index| sample(index, 1)).collect();
    let weight: Vec<f32> = (0..extent).map(|index| sample(index, 2)).collect();
    let bias: Vec<f32> = (0..extent).map(|index| sample(index, 3)).collect();
    let seed: Vec<f32> = if layout == SeedLayout::Uniform {
        vec![-0.375; count]
    } else {
        (0..count).map(|index| sample(index, 4)).collect()
    };
    let expected = definition(case, [&input, &weight, &bias, &seed]);

    let runtime = Runtime::builder()
        .cpu_features(features)
        .cpu_execution(CpuExecutionOptions::new().with_max_workers(workers as u32))
        .install(BuiltinCpuProvider)
        .unwrap()
        .build()
        .unwrap();

    runtime.enter(|| {
        let leaf = |values: &[f32], shape: &[usize]| {
            Tensor::from_iter(values.iter().copied(), shape)
                .unwrap()
                .requires_grad(true)
                .unwrap()
        };
        let transposed = |values: &[f32]| -> Vec<f32> {
            (0..count)
                .map(|index| values[index % rows * extent + index / rows])
                .collect()
        };
        let stored = if strided {
            leaf(&transposed(&input), &[extent, rows])
        } else {
            leaf(&input, &[rows, extent])
        };
        let x = if strided {
            stored.transpose(0, 1).unwrap()
        } else {
            stored.clone()
        };
        let scale = case.weight.then(|| leaf(&weight, &[extent]));
        let shift = case.bias.then(|| leaf(&bias, &[extent]));
        let output = if case.rms {
            x.rms_norm_eps(&[extent], scale.as_ref(), EPSILON).unwrap()
        } else {
            x.layer_norm(&[extent], scale.as_ref(), shift.as_ref())
                .unwrap()
        };
        assert_eq!(bits(&output), expected[0], "forward");

        let cotangent = match layout {
            SeedLayout::Packed => Tensor::from_iter(seed.iter().copied(), &[rows, extent]).unwrap(),
            SeedLayout::Uniform => Tensor::from_slice(&[-0.375f32])
                .unwrap()
                .expand(&[rows, extent])
                .unwrap(),
            SeedLayout::Transposed => Tensor::from_iter(transposed(&seed), &[extent, rows])
                .unwrap()
                .transpose(0, 1)
                .unwrap(),
        };
        output
            .backward_with(BackwardOptions {
                seed: Some(cotangent),
                retain: false,
            })
            .unwrap();

        let gradient = stored.grad().unwrap();
        let gradient = if strided {
            gradient.transpose(0, 1).unwrap()
        } else {
            gradient
        };
        assert_eq!(bits(&gradient), expected[1], "input gradient");
        if let Some(scale) = &scale {
            assert_eq!(bits(&scale.grad().unwrap()), expected[2], "weight gradient");
        }
        if let Some(shift) = &shift {
            assert_eq!(bits(&shift.grad().unwrap()), expected[3], "bias gradient");
        }
    });
}

#[test]
fn packed_rows_match_the_scalar_definition_on_every_isa_seed_layout_and_team() {
    // Row counts and extents on both sides of a lane row (32), a block (512) and a tile (64).
    let shapes = [
        (1, 1),
        (3, 7),
        (33, 31),
        (31, 33),
        (5, 65),
        (2, 513),
        (3, 1056),
        (513, 3),
        (1030, 9),
        (70, 130),
    ];
    let schedules = [
        (CpuFeatures::NONE, 1),
        (CpuFeatures::NONE.with_sse2(true), 1),
        (CpuFeatures::ALL, 1),
        (CpuFeatures::ALL, 4),
    ];

    for (ordinal, (rows, extent)) in shapes.into_iter().enumerate() {
        for layout in [
            SeedLayout::Packed,
            SeedLayout::Uniform,
            SeedLayout::Transposed,
        ] {
            let case = Case {
                rows,
                extent,
                weight: ordinal % 2 == 0,
                bias: ordinal % 3 != 0,
                rms: false,
            };
            let strided = (ordinal % 2 == 1) != (layout == SeedLayout::Transposed);
            for schedule in schedules {
                run(case, (layout, strided), schedule);
                run(
                    Case {
                        bias: false,
                        rms: true,
                        ..case
                    },
                    (layout, strided),
                    schedule,
                );
            }
        }
    }
}
