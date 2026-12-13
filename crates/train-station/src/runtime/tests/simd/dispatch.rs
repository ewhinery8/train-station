use super::support::*;
use crate::Tensor;
use crate::runtime::{BuiltinCpuProvider, Runtime};

#[test]
fn forced_unary_and_mul_specialists_match_scalar() {
    use crate::kernel::DispatchMode;
    use crate::runtime::CpuFeatures;
    let host = CpuFeatures::detect();
    let mut names = Vec::new();
    if host.avx2() {
        names.extend(["mul_cpu_avx2", "square_cpu_avx2", "sum_cpu_avx2"]);
    }
    if host.avx512f() {
        names.extend(["mul_cpu_avx512", "square_cpu_avx512", "sum_cpu_avx512"]);
    }
    if host.sse2() {
        names.extend(["mul_cpu_sse", "square_cpu_sse", "sum_cpu_sse"]);
    }

    for name in names {
        let runtime = Runtime::builder()
            .cpu_features(crate::runtime::CpuFeatures::ALL)
            .dispatch_trace_limit(32)
            .install(BuiltinCpuProvider)
            .expect("builtin")
            .dispatch_mode(DispatchMode::force(name, "1.0.0"))
            .build()
            .expect("build");

        runtime.enter(|| {
            for length in [0, 1, 3, 4, 5, 7, 8, 9, 15, 16, 17, 31, 32, 33] {
                let values: Vec<f32> = (0..length)
                    .map(|index| (index as f32 - 7.0) * 0.25)
                    .collect();
                let input = Tensor::from_slice(&values).expect("input");
                if name.starts_with("mul") {
                    let out = input.mul(&input).expect("mul").to_vec::<f32>().expect("v");
                    let expected: Vec<f32> = values.iter().map(|value| value * value).collect();
                    assert_eq!(out, expected);
                } else if name.starts_with("square") {
                    let out = input.square().expect("square").to_vec::<f32>().expect("v");
                    let expected: Vec<f32> = values.iter().map(|value| value * value).collect();
                    assert_eq!(out, expected);
                } else {
                    let out = input.sum().expect("sum").to_vec::<f32>().expect("v");
                    let scalar = scalar_sum_bits(&values);
                    assert_eq!(out[0].to_bits(), scalar);
                }

                assert_eq!(
                    runtime.selected_paths().last().map(|id| id.name),
                    Some(name)
                );
            }
        });
    }
}

#[test]
fn strict_sum_continues_accumulator_through_simd_tail() {
    use crate::kernel::DispatchMode;
    use crate::runtime::CpuFeatures;
    let host = CpuFeatures::detect();

    for (enabled, name, width) in [
        (host.sse2(), "sum_cpu_sse", 4),
        (host.avx2(), "sum_cpu_avx2", 8),
        (host.avx512f(), "sum_cpu_avx512", 16),
    ] {
        if !enabled {
            continue;
        }

        let runtime = Runtime::builder()
            .cpu_features(crate::runtime::CpuFeatures::ALL)
            .install(BuiltinCpuProvider)
            .unwrap()
            .dispatch_mode(DispatchMode::force(name, "1.0.0"))
            .build()
            .unwrap();

        runtime.enter(|| {
            for chunks in [1, 2, 9] {
                for tail in 0..width {
                    let mut values = vec![0.0f32; chunks * width + tail];
                    values[0] = 1e20;
                    let end = values.len();
                    values[end - 2] = -1e20;
                    values[end - 1] = 3.0;

                    let actual = Tensor::from_slice(&values)
                        .unwrap()
                        .sum()
                        .unwrap()
                        .to_vec::<f32>()
                        .unwrap()[0];

                    assert_eq!(
                        actual.to_bits(),
                        scalar_sum_bits(&values),
                        "{name}, chunks={chunks}, tail={tail}"
                    );
                }
            }
        });
    }
}

#[test]
fn matmul_simd_preserves_k_order_across_tiles_and_signed_batch_layouts() {
    use crate::SliceRange;
    use crate::kernel::DispatchMode;
    use crate::runtime::CpuFeatures;
    let host = CpuFeatures::detect();
    for (enabled, name) in [
        (host.sse2(), "matmul_cpu_sse"),
        (host.avx2(), "matmul_cpu_avx2"),
        (host.avx512f(), "matmul_cpu_avx512"),
    ] {
        if !enabled {
            continue;
        }

        let runtime = Runtime::builder()
            .cpu_features(crate::runtime::CpuFeatures::ALL)
            .install(BuiltinCpuProvider)
            .unwrap()
            .dispatch_trace_limit(32)
            .dispatch_mode(DispatchMode::force(name, "1.0.0"))
            .build()
            .unwrap();

        runtime.enter(|| {
            for (rows, inner, cols) in [
                (1, 1, 16),
                (2, 127, 17),
                (3, 128, 32),
                (4, 129, 33),
                (33, 257, 35),
            ] {
                let lhs: Vec<f32> = (0..2 * rows * inner)
                    .map(|index| ((index % 23) as f32 - 11.0) * 0.13)
                    .collect();
                let rhs: Vec<f32> = (0..inner * cols)
                    .map(|index| ((index % 19) as f32 - 9.0) * 0.17)
                    .collect();

                let left = Tensor::from_iter(lhs.iter().copied(), &[2, 1, rows, inner]).unwrap();
                // Offset B by one F32 to exercise unaligned vector loads.
                let right = Tensor::from_iter(
                    std::iter::once(0.0).chain(rhs.iter().copied()),
                    &[rhs.len() + 1],
                )
                .unwrap()
                .slice(0, SliceRange::new(1, rhs.len() + 1))
                .unwrap()
                .reshape(&[inner, cols])
                .unwrap();

                for reversed in 0..3 {
                    let left_view = if reversed == 1 {
                        reverse_axis(&left, 3)
                    } else {
                        left.clone()
                    };

                    let right_view = if reversed == 2 {
                        reverse_axis(&right, 0)
                    } else {
                        right.clone()
                    };

                    let actual = left_view
                        .matmul(&right_view)
                        .unwrap()
                        .to_vec::<f32>()
                        .unwrap();

                    for batch in 0..2 {
                        for row in 0..rows {
                            for col in 0..cols {
                                let expected = (0..inner).fold(0.0f32, |acc, index| {
                                    let left_k = if reversed == 1 {
                                        inner - 1 - index
                                    } else {
                                        index
                                    };
                                    let right_k = if reversed == 2 {
                                        inner - 1 - index
                                    } else {
                                        index
                                    };
                                    lhs[(batch * rows + row) * inner + left_k]
                                        .mul_add(rhs[right_k * cols + col], acc)
                                });
                                assert_eq!(
                                    actual[(batch * rows + row) * cols + col].to_bits(),
                                    expected.to_bits(),
                                    "{name}: [{rows},{inner},{cols}], reverse={reversed}"
                                );
                            }
                        }
                    }

                    assert_eq!(runtime.selected_paths().last().unwrap().name, name);
                }
            }
        });
    }
}

#[test]
fn forced_sub_matches_scalar_on_widths_offset_and_tails() {
    use crate::kernel::DispatchMode;
    use crate::runtime::CpuFeatures;
    let host = CpuFeatures::detect();
    let widths = [0usize, 1, 3, 4, 5, 7, 8, 9, 15, 16, 17];
    let mut names = vec!["sub_cpu_scalar"];
    if host.sse2() {
        names.push("sub_cpu_sse");
    }
    if host.avx2() {
        names.push("sub_cpu_avx2");
    }
    if host.avx512f() {
        names.push("sub_cpu_avx512");
    }

    for name in names {
        let runtime = Runtime::builder()
            .cpu_features(crate::runtime::CpuFeatures::ALL)
            .dispatch_trace_limit(64)
            .install(BuiltinCpuProvider)
            .expect("builtin")
            .dispatch_mode(DispatchMode::force(name, "1.0.0"))
            .build()
            .expect("build");

        runtime.enter(|| {
            for width in widths {
                let values: Vec<f32> = (0..width).map(|index| index as f32 * 0.25).collect();
                let left = Tensor::from_slice(&values).expect("left");
                let right = Tensor::from_slice(&values).expect("right");
                let out = left.sub(&right).expect("sub").to_vec::<f32>().expect("v");
                let expected: Vec<f32> = values.iter().map(|_| 0.0).collect();
                assert_eq!(out, expected, "{name} width {width}");
            }

            let storage: Vec<f32> = (0..17).map(|index| index as f32).collect();
            let base = Tensor::from_slice(&storage).expect("base");
            let sliced = base.slice(0, crate::SliceRange::new(1, 17)).expect("slice");
            let out = sliced
                .sub(&sliced)
                .expect("offset sub")
                .to_vec::<f32>()
                .expect("values");
            assert_eq!(out, vec![0.0; 16], "{name} offset");

            assert_eq!(
                runtime.selected_paths().last().map(|id| id.name),
                Some(name)
            );
        });
    }
}
