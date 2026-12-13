//! Forced cross-row lanes retain the ordered carry across live views and scalar tails.

use train_station::kernel::DispatchMode;
use train_station::runtime::{CpuExecutionOptions, CpuFeatures};
use train_station::{BuiltinCpuProvider, IndexSpec, Runtime, SliceRange, Tensor};

use super::scan::{SCAN_INPUTS, expected_scan};
use super::{assert_probe, backward, float_tensor, leaf};

fn forced_runtimes(family: &str) -> Vec<(String, Runtime)> {
    let host = CpuFeatures::detect();
    let mut runtimes = Vec::new();

    for (tier, available) in [
        ("scalar", true),
        ("sse", host.sse2()),
        ("avx2", host.avx2() && host.fma()),
        ("avx512", host.avx512f()),
    ] {
        if !available {
            continue;
        }

        for workers in [1, 2, 4] {
            let kernel = format!("{family}_cpu_{tier}");
            let runtime = Runtime::builder()
                .fusion(false)
                .cpu_features(host)
                .cpu_execution(CpuExecutionOptions::new().with_max_workers(workers))
                .dispatch_mode(DispatchMode::force(&kernel, "1.0.0"))
                .dispatch_trace_limit(8)
                .install(BuiltinCpuProvider)
                .unwrap()
                .build()
                .unwrap();
            runtimes.push((kernel, runtime));
        }
    }

    runtimes
}

fn apply(input: &Tensor, axis: usize, product: bool) -> Tensor {
    if product {
        input.cumprod(axis as isize).unwrap()
    } else {
        input.cumsum(axis as isize).unwrap()
    }
}

fn bits(values: &[f32]) -> Vec<u32> {
    values.iter().map(|value| value.to_bits()).collect()
}

fn assert_classes_and_bits(actual: &[f32], expected: &[f32]) {
    assert_eq!(actual.len(), expected.len());

    for (index, (&actual, &expected)) in actual.iter().zip(expected).enumerate() {
        assert_eq!(actual.classify(), expected.classify(), "element {index}");
        if !expected.is_nan() {
            assert_eq!(actual.to_bits(), expected.to_bits(), "element {index}");
        }
    }
}

fn pattern(shape: &[usize]) -> Tensor {
    let count: usize = shape.iter().product();
    let values: Vec<_> = (0..count)
        .map(|index| [1.0, -2.0, 0.5, 0.25, -1.0, 2.0, 0.0][index % 7])
        .collect();
    float_tensor(&values, shape)
}

fn views(rows: usize, extent: usize) -> Vec<Tensor> {
    let packed = pattern(&[rows, extent]);
    let offset = pattern(&[rows + 2, extent])
        .slice(0, SliceRange::new(1, rows + 1))
        .unwrap();
    let sliced = pattern(&[rows + 2, extent + 2])
        .slice(0, SliceRange::new(1, rows + 1))
        .unwrap()
        .slice(1, SliceRange::new(1, extent + 1))
        .unwrap();
    let stepped = pattern(&[rows * 2 + 1, extent * 2 + 1])
        .index(&[
            IndexSpec::Slice {
                start: Some(1),
                end: Some((rows * 2 + 1) as i64),
                step: 2,
            },
            IndexSpec::Slice {
                start: Some(1),
                end: Some((extent * 2 + 1) as i64),
                step: 2,
            },
        ])
        .unwrap();
    let reversed_axis = IndexSpec::Slice {
        start: None,
        end: None,
        step: -1,
    };
    let reversed = packed.index(&[reversed_axis, reversed_axis]).unwrap();
    let repeated_rows = pattern(&[1, extent]).expand(&[rows, extent]).unwrap();
    let repeated_axis = pattern(&[rows, 1]).expand(&[rows, extent]).unwrap();

    let mut views = vec![
        packed,
        offset,
        sliced,
        stepped,
        reversed,
        repeated_rows,
        repeated_axis,
    ];

    let transposed: Vec<_> = views
        .iter()
        .map(|view| view.transpose(0, 1).unwrap())
        .collect();
    views.extend(transposed);

    views
}

#[test]
fn forced_row_boundaries_and_views_keep_every_carry_bit() {
    for (family, product) in [("cumsum", false), ("cumprod", true)] {
        for (kernel, runtime) in forced_runtimes(family) {
            runtime.enter(|| {
                for rows in (0..=9).chain([15, 16, 17]) {
                    for extent in [0, 1, 3, 17] {
                        for input in views(rows, extent) {
                            let values = input.to_vec::<f32>().unwrap();

                            for axis in 0..2 {
                                runtime.clear_selected_paths();
                                let output = apply(&input, axis, product);
                                let actual = output.to_vec::<f32>().unwrap();
                                let expected =
                                    expected_scan((&values, input.shape()), axis, product);

                                assert_eq!(output.shape(), input.shape());
                                assert_eq!(
                                    bits(&actual),
                                    bits(&expected),
                                    "{kernel} {rows}/{extent} axis {axis}"
                                );

                                if !values.is_empty() {
                                    assert!(
                                        runtime
                                            .selected_paths()
                                            .iter()
                                            .any(|path| path.name == kernel)
                                    );
                                }
                            }
                        }
                    }
                }
            });
        }
    }
}

#[test]
fn multirow_ieee_fixtures_preserve_classes_signs_and_nan_payloads() {
    for (family, product) in [("cumsum", false), ("cumprod", true)] {
        let runtimes = forced_runtimes(family);

        for (name, lane) in SCAN_INPUTS {
            let mut baseline = None;

            for (kernel, runtime) in &runtimes {
                let result = runtime.enter(|| {
                    let tiled = float_tensor(&lane.repeat(17), &[17, lane.len()]);
                    let mut result = Vec::new();

                    for (input, axis) in [(tiled.clone(), 1), (tiled.transpose(0, 1).unwrap(), 0)] {
                        let output = apply(&input, axis, product);
                        let packed = if axis == 0 {
                            output.transpose(0, 1).unwrap()
                        } else {
                            output
                        };
                        let actual = packed.to_vec::<f32>().unwrap();

                        for row in actual.chunks_exact(lane.len()) {
                            assert_probe(&format!("{family} {name}"), row);
                            let expected = expected_scan((lane, &[lane.len()]), 0, product);
                            assert_classes_and_bits(row, &expected);

                            if name == "negzero" {
                                assert_eq!(
                                    row[0].to_bits(),
                                    if product { (-0.0f32).to_bits() } else { 0 }
                                );
                            }

                            if product && name == "mulback" {
                                assert!(row[1].is_infinite());
                                assert!(row[2].is_finite() && row[3].is_finite());
                            }

                            if product && name == "underflow" {
                                assert_eq!(row[1], 0.0);
                                assert!(row[2] > 0.0);
                            }
                        }

                        result.extend(bits(&actual));
                    }

                    result
                });

                if let Some(expected) = &baseline {
                    assert_eq!(&result, expected, "{kernel} {name}");
                } else {
                    baseline = Some(result);
                }
            }
        }
        let mut baseline = None;

        for (kernel, runtime) in &runtimes {
            let result = runtime.enter(|| {
                let values: Vec<_> = (0..17)
                    .flat_map(|row| [1.0, f32::from_bits(0x7fc1_0000 + row), 2.0, 4.0])
                    .collect();
                let input = float_tensor(&values, &[17, 4]);
                let actual = apply(&input, 1, product).to_vec::<f32>().unwrap();
                assert_classes_and_bits(&actual, &expected_scan((&values, &[17, 4]), 1, product));

                bits(&actual)
            });

            if let Some(expected) = &baseline {
                assert_eq!(&result, expected, "{kernel} payloads");
            } else {
                baseline = Some(result);
            }
        }
    }
}

#[test]
fn invalid_prefix_and_competing_nan_payloads_keep_the_first_nan() {
    let positive = f32::from_bits(0x7fc0_1234);
    let negative = f32::from_bits(0xffc0_5678);

    for (family, product, lane, expected) in [
        (
            "cumsum",
            false,
            [1.0, f32::INFINITY, f32::NEG_INFINITY, positive],
            [0x3f80_0000, 0x7f80_0000, 0xffc0_0000, 0xffc0_0000],
        ),
        (
            "cumprod",
            true,
            [1.0, 0.0, f32::INFINITY, positive],
            [0x3f80_0000, 0x0000_0000, 0xffc0_0000, 0xffc0_0000],
        ),
        (
            "cumsum",
            false,
            [1.0, negative, positive, 2.0],
            [0x3f80_0000, 0xffc0_5678, 0xffc0_5678, 0xffc0_5678],
        ),
        (
            "cumprod",
            true,
            [1.0, negative, positive, 2.0],
            [0x3f80_0000, 0xffc0_5678, 0xffc0_5678, 0xffc0_5678],
        ),
    ] {
        for (kernel, runtime) in forced_runtimes(family) {
            runtime.enter(|| {
                let input = float_tensor(&lane.repeat(17), &[17, 4]);

                for (source, axis) in [(input.clone(), 1), (input.transpose(0, 1).unwrap(), 0)] {
                    let output = apply(&source, axis, product);
                    let output = if axis == 0 {
                        output.transpose(0, 1).unwrap()
                    } else {
                        output
                    };

                    let actual = output.to_vec::<f32>().unwrap();
                    assert_eq!(actual.len(), 68, "{kernel} axis{axis}");

                    for (row, values) in actual.as_chunks::<4>().0.iter().enumerate() {
                        assert_eq!(
                            values.map(f32::to_bits),
                            expected,
                            "{kernel} row{row} axis{axis}"
                        );
                    }
                }
            });
        }
    }
}

#[test]
fn multirow_signed_seeds_match_independent_prefix_derivatives() {
    let values: Vec<f32> = (0..17)
        .flat_map(|row| match row % 4 {
            0 => [1.5, -2.0, 0.5, 4.0],
            1 => [2.0, 0.0, 3.0, 4.0],
            2 => [0.0, 2.0, 3.0, 0.0],
            _ => [2.0, 3.0, 4.0, 0.0],
        })
        .collect();
    let seeds: Vec<f32> = (0..17 * 4)
        .map(|index| (index % 7) as f32 * 0.25 - 0.75)
        .collect();

    for (family, product) in [("cumsum", false), ("cumprod", true)] {
        let expected: Vec<f32> = (0..values.len())
            .map(|index| {
                let row_start = index / 4 * 4;
                let derivative: f64 = (index..row_start + 4)
                    .map(|end| {
                        let factor = if product {
                            (row_start..=end)
                                .filter(|&factor| factor != index)
                                .map(|factor| f64::from(values[factor]))
                                .product::<f64>()
                        } else {
                            1.0
                        };

                        f64::from(seeds[end]) * factor
                    })
                    .sum();

                derivative as f32
            })
            .collect();

        for (kernel, runtime) in forced_runtimes(family) {
            runtime.enter(|| {
                for transposed in [false, true] {
                    let input = leaf(&values, &[17, 4]);
                    let operand = if transposed {
                        input.transpose(0, 1).unwrap()
                    } else {
                        input.clone()
                    };
                    let seed = if transposed {
                        float_tensor(&seeds, &[17, 4])
                            .transpose(0, 1)
                            .unwrap()
                            .to_vec::<f32>()
                            .unwrap()
                    } else {
                        seeds.clone()
                    };

                    backward(&apply(&operand, usize::from(!transposed), product), &seed);
                    let actual = input.grad().unwrap().to_vec::<f32>().unwrap();
                    assert_eq!(actual, expected, "{kernel} transposed={transposed}");
                }
            });
        }
    }
}
