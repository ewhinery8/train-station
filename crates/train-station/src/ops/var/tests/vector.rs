//! Canonical leaf preservation and registered forward dispatches.

use crate::dtype::{F16, F16_DTYPE};
use crate::gradtrack::BackwardOptions;
use crate::kernel::DispatchMode;
use crate::layout::Layout;
use crate::ops::norm::NormOptions;
use crate::ops::shared::canonical::{IdentityLeaf, LeafMap};
#[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
use crate::ops::shared::lanes::Lanes;
use crate::ops::shared::reduction::{ReduceOptions, Reduction};
use crate::ops::shared::row_walk::{RowLeaf, RowSource, canonical_sum};
use crate::ops::shared::simd::{CpuFeatures, Isa};
use crate::ops::var::VarOptions;
use crate::runtime::{BuiltinCpuProvider, CpuExecutionOptions, Runtime};
use crate::tensor::Tensor;

const EXTENTS: &[usize] = &[
    0, 1, 3, 4, 5, 7, 8, 9, 15, 16, 17, 63, 64, 65, 1023, 1024, 1025, 3073,
];

#[derive(Clone, Copy, Debug, Eq, PartialEq, Hash)]
struct CenteredSquare;

impl LeafMap for CenteredSquare {
    #[inline(always)]
    fn scalar(self, value: f32) -> f32 {
        let centered = value - 0.75;
        centered * centered
    }

    #[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
    #[inline(always)]
    fn pack<L: Lanes>(self, value: L) -> L {
        let centered = value.sub(L::splat(0.75));
        centered.mul(centered)
    }
}

fn assert_same(actual: f32, expected: f32) {
    if expected.is_nan() {
        assert!(actual.is_nan());
    } else {
        assert_eq!(actual.to_bits(), expected.to_bits());
    }
}

#[test]
fn mapped_leaves_preserve_original_scalar_tree_and_strided_addresses() {
    for &extent in EXTENTS {
        let mut values: Vec<f32> = (0..extent * 6 + 1)
            .map(|index| 1.0 + ((index * 13 % 31) as f32 - 15.0) / 2048.0)
            .collect();
        for exceptional in [false, true] {
            if exceptional {
                for (index, special) in [
                    -0.0,
                    f32::from_bits(1),
                    f32::MAX,
                    f32::INFINITY,
                    f32::NEG_INFINITY,
                    f32::NAN,
                ]
                .into_iter()
                .enumerate()
                {
                    if let Some(value) = values.get_mut(index * 64 + 1) {
                        *value = special;
                    }
                }
            }

            let layouts = [
                Layout::with_offset_strides(&[3, extent], 4, &[(extent * 4) as isize, 4], 4)
                    .unwrap(),
                Layout::with_offset_strides(&[3, extent], 4, &[4, 12], 4).unwrap(),
                Layout::with_offset_strides(&[3, extent], extent * 4, &[0, -4], 4).unwrap(),
                Layout::with_offset_strides(&[3, extent], 4, &[4, 0], 4).unwrap(),
            ];

            for layout in &layouts {
                check_original_tree(&values, layout);
            }
        }
    }
}

fn check_original_tree(values: &[f32], layout: &Layout) {
    let plan = Reduction::prepare(layout.shape(), &ReduceOptions::new(vec![1], false)).unwrap();
    let source = RowSource {
        ptr: values.as_ptr().cast(),
        layout,
        plan: &plan,
    };

    for row in 0..plan.output_count() {
        let total = canonical_sum(&source, row, |value| value);
        let squares = canonical_sum(&source, row, |value| CenteredSquare.scalar(value));

        for isa in [None, Some(Isa::Sse), Some(Isa::Avx2), Some(Isa::Avx512)] {
            if isa.is_some_and(|isa| !isa.host_available()) {
                continue;
            }

            let leaf = RowLeaf::new(source, row, isa);
            assert_same(leaf.sum(IdentityLeaf), total);
            assert_same(leaf.sum(CenteredSquare), squares);
        }
    }
}

fn runtime(kernel: &str, workers: u32) -> Runtime {
    Runtime::builder()
        .cpu_features(crate::runtime::CpuFeatures::ALL)
        .fusion(false)
        .dispatch_mode(DispatchMode::force(kernel, "1.0.0"))
        .cpu_execution(CpuExecutionOptions::new().with_max_workers(workers))
        .install(BuiltinCpuProvider)
        .unwrap()
        .build()
        .unwrap()
}

fn check_dispatches(names: [&str; 4], extents: &[usize], evaluate: impl Fn(&Tensor) -> Tensor) {
    let scalar = runtime(names[0], 1);
    let host = CpuFeatures::detect();
    let available = [true, host.sse2(), host.avx2() && host.fma(), host.avx512f()];

    for (kernel, available) in names.into_iter().zip(available) {
        if !available {
            continue;
        }
        for workers in [1, 2, 4] {
            let candidate = runtime(kernel, workers);
            for &extent in extents {
                for gathered in [false, true] {
                    let expected = scalar
                        .enter(|| evaluate(&input(extent, gathered)).to_vec::<f32>().unwrap());
                    let actual = candidate
                        .enter(|| evaluate(&input(extent, gathered)).to_vec::<f32>().unwrap());

                    assert_eq!(actual.len(), expected.len());
                    for (actual, expected) in actual.into_iter().zip(expected) {
                        assert_same(actual, expected);
                    }
                }
            }
        }
    }
}

fn input(extent: usize, gathered: bool) -> Tensor {
    let shape = if gathered { [extent, 3] } else { [3, extent] };
    let values = (0..extent * 3).map(|index| 1.0 + ((index * 13 % 31) as f32 - 15.0) / 2048.0);
    let tensor = Tensor::from_iter(values, &shape).unwrap();

    if gathered {
        tensor.transpose(0, 1).unwrap()
    } else {
        tensor
    }
}

#[test]
fn variance_vector_dispatches_preserve_two_pass_scalar_bits() {
    check_dispatches(
        [
            "var_cpu_scalar",
            "var_cpu_sse",
            "var_cpu_avx2",
            "var_cpu_avx512",
        ],
        EXTENTS,
        |input| input.var_dims(&VarOptions::new(vec![1], false, 1)).unwrap(),
    );
}

#[test]
fn standard_deviation_vector_dispatches_preserve_scalar_bits() {
    check_dispatches(
        [
            "std_cpu_scalar",
            "std_cpu_sse",
            "std_cpu_avx2",
            "std_cpu_avx512",
        ],
        EXTENTS,
        |input| input.std_dims(&VarOptions::new(vec![1], false, 1)).unwrap(),
    );
}

#[test]
fn norm_vector_dispatches_preserve_scalar_square_and_powf_bits() {
    for order in [1.0, 2.0, 3.5, -2.5] {
        check_dispatches(
            [
                "norm_cpu_scalar",
                "norm_cpu_sse",
                "norm_cpu_avx2",
                "norm_cpu_avx512",
            ],
            if order < 0.0 { &EXTENTS[1..] } else { EXTENTS },
            |input| {
                input
                    .norm_dims(&NormOptions::new(
                        order,
                        Some(vec![1].into_boxed_slice()),
                        false,
                    ))
                    .unwrap()
            },
        );
    }
}

#[test]
fn product_vector_dispatches_preserve_scalar_bits() {
    check_dispatches(
        [
            "product_cpu_scalar",
            "product_cpu_sse",
            "product_cpu_avx2",
            "product_cpu_avx512",
        ],
        EXTENTS,
        |input| {
            input
                .product_dims(&ReduceOptions::new(vec![1], false))
                .unwrap()
        },
    );
}

const VJP_EXTENTS: &[usize] = &[1, 3, 4, 7, 8, 9, 15, 16, 17, 31, 32, 33];

fn feature_runtimes() -> Vec<Runtime> {
    let host = CpuFeatures::detect();
    let mut requested = vec![CpuFeatures::none()];

    if host.sse2() {
        requested.push(CpuFeatures::none().with_sse2(true));
    }

    if host.avx2() && host.fma() {
        requested.push(
            CpuFeatures::none()
                .with_sse2(true)
                .with_avx2(true)
                .with_fma(true),
        );
    }

    if host.avx512f() {
        requested.push(CpuFeatures::none().with_sse2(true).with_avx512f(true));
    }

    requested
        .into_iter()
        .map(|features| {
            Runtime::builder()
                .install(BuiltinCpuProvider)
                .expect("builtin")
                .cpu_features(features)
                .build()
                .expect("runtime")
        })
        .collect()
}

fn lane_values(count: usize, special: bool) -> Vec<f32> {
    (0..count)
        .map(|index| {
            if !special {
                return (index as f32 + 1.0) * if index % 2 == 0 { 1.0 } else { -1.25 };
            }

            match index % 7 {
                0 => 0.0,
                1 => -0.0,
                2 => f32::from_bits(1),
                3 => f32::NAN,
                4 => f32::INFINITY,
                5 => f32::NEG_INFINITY,
                _ => 1.5,
            }
        })
        .collect()
}

#[derive(Clone, Copy)]
struct MomentCase<'a> {
    values: &'a [f32],
    shape: &'a [usize],
    dims: &'a [isize],
    correction: usize,
    take_sqrt: bool,
    seed: &'a [f32],
}

fn moment_bits(runtime: &Runtime, case: MomentCase<'_>) -> Vec<u32> {
    runtime.enter(|| {
        let input = Tensor::from_iter(case.values.iter().copied(), case.shape)
            .unwrap()
            .requires_grad(true)
            .unwrap();
        let options = VarOptions::new(case.dims.to_vec(), false, case.correction);
        let output = if case.take_sqrt {
            input.std_dims(&options).unwrap()
        } else {
            input.var_dims(&options).unwrap()
        };

        output
            .backward_with(BackwardOptions {
                seed: Some(Tensor::from_iter(case.seed.iter().copied(), output.shape()).unwrap()),
                retain: false,
            })
            .unwrap();

        input
            .grad()
            .unwrap()
            .to_vec::<f32>()
            .unwrap()
            .into_iter()
            .map(f32::to_bits)
            .collect()
    })
}

/// Every feature set publishes the first runtime's bits, except where the sum contract leaves
/// them open: a NaN reduction (mean, variance) over a row with more than one NaN source fixes
/// only the NaN class, and the gradient inherits it through the standard deviation (`std`) or
/// through `value - mean` at a number `value`.
fn assert_moment_sets(runtimes: &[Runtime], case: MomentCase<'_>) {
    let expected = moment_bits(&runtimes[0], case);
    let open = open_lanes(case);
    for runtime in runtimes.iter().skip(1) {
        let actual = moment_bits(runtime, case);
        assert_eq!(actual.len(), expected.len());
        for (index, (&actual, &expected)) in actual.iter().zip(&expected).enumerate() {
            let nan = |bits: u32| f32::from_bits(bits).is_nan();
            if open[index] && nan(actual) && nan(expected) {
                continue;
            }
            assert_eq!(actual, expected, "lane {index}");
        }
    }
}

/// Lanes whose gradient bits the sum contract leaves open. A row's NaN sources are its distinct
/// quieted NaN payloads, plus the default NaN of `inf + -inf` when it holds both infinities.
fn open_lanes(case: MomentCase<'_>) -> Vec<bool> {
    let row_of = |mut index: usize| {
        let mut row = 0;
        for (axis, &extent) in case.shape.iter().enumerate().rev() {
            let coordinate = index % extent;
            index /= extent;
            let reduced = case.dims.is_empty()
                || case
                    .dims
                    .iter()
                    .any(|&dim| dim.rem_euclid(case.shape.len() as isize) as usize == axis);
            if !reduced {
                row = row * extent + coordinate;
            }
        }
        row
    };

    let mut sources = std::collections::HashMap::<usize, Vec<u32>>::new();
    let mut infinities = std::collections::HashMap::<usize, (bool, bool)>::new();
    for (index, value) in case.values.iter().enumerate() {
        let row = row_of(index);
        if value.is_nan() {
            let payload = value.to_bits() | 0x0040_0000;
            let row_sources = sources.entry(row).or_default();
            if !row_sources.contains(&payload) {
                row_sources.push(payload);
            }
        }
        let signs = infinities.entry(row).or_default();
        signs.0 |= *value == f32::INFINITY;
        signs.1 |= *value == f32::NEG_INFINITY;
    }

    case.values
        .iter()
        .enumerate()
        .map(|(index, value)| {
            let row = row_of(index);
            let pair = infinities.get(&row).is_some_and(|signs| signs.0 && signs.1);
            let count = sources.get(&row).map_or(0, Vec::len) + usize::from(pair);
            count > 1 && (case.take_sqrt || !value.is_nan())
        })
        .collect()
}

#[test]
fn moment_vjps_match_across_feature_sets() {
    let runtimes = feature_runtimes();
    for &extent in VJP_EXTENTS {
        for special in [false, true] {
            let values = lane_values(extent, special);
            for take_sqrt in [false, true] {
                assert_moment_sets(
                    &runtimes,
                    MomentCase {
                        values: &values,
                        shape: &[extent],
                        dims: &[],
                        correction: 0,
                        take_sqrt,
                        seed: &[0.5],
                    },
                );
            }
        }

        let rows = lane_values(extent * 2, false);
        assert_moment_sets(
            &runtimes,
            MomentCase {
                values: &rows,
                shape: &[2, extent],
                dims: &[1],
                correction: 1,
                take_sqrt: false,
                seed: &[0.5, -1.5],
            },
        );

        let strided = lane_values(extent * 3, true);
        assert_moment_sets(
            &runtimes,
            MomentCase {
                values: &strided,
                shape: &[extent, 3],
                dims: &[0],
                correction: 0,
                take_sqrt: true,
                seed: &[1.0, -2.0, 0.25],
            },
        );
    }
}

#[test]
fn moment_limit_and_constant_std_match_across_feature_sets() {
    let runtimes = feature_runtimes();

    let finite = [1.0f32, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0, 9.0];
    let factor = (2.0f64 / 9.0) as f32;
    let expected: Vec<u32> = finite
        .iter()
        .map(|value| (factor * 0.5 * (value - 5.0)).to_bits())
        .collect();

    assert_eq!(
        moment_bits(
            &runtimes[0],
            MomentCase {
                values: &finite,
                shape: &[9],
                dims: &[],
                correction: 0,
                take_sqrt: false,
                seed: &[0.5],
            },
        ),
        expected
    );

    let constant = vec![2.0f32; 17];
    let zeros = moment_bits(
        &runtimes[0],
        MomentCase {
            values: &constant,
            shape: &[17],
            dims: &[],
            correction: 0,
            take_sqrt: true,
            seed: &[3.0],
        },
    );

    assert!(zeros.iter().all(|bits| *bits == 0));

    assert_moment_sets(
        &runtimes,
        MomentCase {
            values: &constant,
            shape: &[17],
            dims: &[],
            correction: 0,
            take_sqrt: true,
            seed: &[3.0],
        },
    );

    let limit = lane_values(8, false);
    assert_moment_sets(
        &runtimes,
        MomentCase {
            values: &limit,
            shape: &[8],
            dims: &[],
            correction: 8,
            take_sqrt: false,
            seed: &[1.0],
        },
    );
}

#[test]
fn moment_vjps_match_for_wide_and_half_storage() {
    let runtimes = feature_runtimes();
    let wide: Vec<f64> = (0..9).map(|index| (index as f64 + 1.0) * -0.5).collect();
    let reference = runtimes[0].enter(|| wide_var_bits(&wide));
    for runtime in runtimes.iter().skip(1) {
        assert_eq!(runtime.enter(|| wide_var_bits(&wide)), reference);
    }

    let half = lane_values(17, false);
    let half_reference = runtimes[0].enter(|| half_bits(&half));
    for runtime in runtimes.iter().skip(1) {
        assert_eq!(runtime.enter(|| half_bits(&half)), half_reference);
    }
}

fn wide_var_bits(values: &[f64]) -> Vec<u64> {
    let input = Tensor::from_iter(values.iter().copied(), &[values.len()])
        .unwrap()
        .requires_grad(true)
        .unwrap();

    input
        .var_dims(&VarOptions::new(Vec::<isize>::new(), false, 0))
        .unwrap()
        .backward_with(BackwardOptions {
            seed: Some(Tensor::scalar(-0.25f64).unwrap()),
            retain: false,
        })
        .unwrap();

    input
        .grad()
        .unwrap()
        .to_vec::<f64>()
        .unwrap()
        .into_iter()
        .map(f64::to_bits)
        .collect()
}

fn half_bits(values: &[f32]) -> Vec<u16> {
    let input = Tensor::from_slice(values)
        .unwrap()
        .cast(&F16_DTYPE)
        .unwrap()
        .requires_grad(true)
        .unwrap();

    input
        .std_dims(&VarOptions::new(Vec::<isize>::new(), false, 0))
        .unwrap()
        .backward_with(BackwardOptions {
            seed: Some(Tensor::scalar(0.5f32).unwrap().cast(&F16_DTYPE).unwrap()),
            retain: false,
        })
        .unwrap();

    input
        .grad()
        .unwrap()
        .to_vec::<F16>()
        .unwrap()
        .into_iter()
        .map(F16::to_bits)
        .collect()
}
