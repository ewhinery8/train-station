//! Scalar `clamp` forward contract (ATen 2.14 `clamp.default` with both bounds) on the public API:
//! ordered, reversed, equal, NaN, infinite and signed-zero bounds; gradients are in `gradient`.
use std::collections::BTreeSet;

mod gradient;

use train_station::kernel::DispatchMode;
use train_station::runtime::{CpuExecutionOptions, CpuFeatures};
use train_station::{BuiltinCpuProvider, ErrorKind, Runtime, SliceRange, Tensor};

const QUIET_NAN_BITS: u32 = 0x7fc0_0000;

/// Input classes: NaN payloads of both signs, both infinities, both zeros, a subnormal, values
/// inside, on and beyond the common bounds, and the largest finite value.
const INPUTS: [u32; 15] = [
    0x7fc1_2345,
    0xff81_2345,
    0x7f80_0000,
    0xff80_0000,
    0,
    0x8000_0000,
    1,
    0x3f80_0000,
    0xbf80_0000,
    0x3f00_0000,
    0x4000_0000,
    0xc000_0000,
    0x7f7f_ffff,
    0xbf00_0000,
    0xc049_0fdb,
];

/// Bound pairs: ordered, reversed, equal, NaN in either or both, infinite and signed-zero pairs.
pub(crate) const BOUNDS: [(f32, f32); 15] = [
    (-1.0, 1.0),
    (1.0, -1.0),
    (0.5, 0.5),
    (f32::NAN, 1.0),
    (-1.0, f32::NAN),
    (f32::NAN, f32::NAN),
    (f32::NEG_INFINITY, f32::INFINITY),
    (f32::INFINITY, f32::NEG_INFINITY),
    (f32::INFINITY, f32::INFINITY),
    (f32::NEG_INFINITY, f32::NEG_INFINITY),
    (-0.0, 0.0),
    (0.0, -0.0),
    (0.0, 0.0),
    (-0.0, -0.0),
    (-2.5, 0.25),
];

/// Kernel names with the host feature each needs, scalar first.
fn forced_kernels(host: CpuFeatures) -> Vec<&'static str> {
    let mut kernels = vec!["clamp_cpu_scalar"];

    for (name, available) in [
        ("clamp_cpu_sse", host.sse2()),
        ("clamp_cpu_avx2", host.avx2()),
        ("clamp_cpu_avx512", host.avx512f()),
    ] {
        if available {
            kernels.push(name);
        }
    }

    kernels
}

/// One runtime per forced kernel and worker count, plus the automatic choice.
pub(crate) fn runtimes() -> Vec<Runtime> {
    let host = CpuFeatures::detect();
    let mut dispatches = vec![DispatchMode::automatic()];
    dispatches.extend(
        forced_kernels(host)
            .into_iter()
            .map(|name| DispatchMode::force(name, "1.0.0")),
    );

    let mut runtimes = Vec::new();
    for dispatch in dispatches {
        for workers in [1, 4] {
            runtimes.push(
                Runtime::builder()
                    .fusion(false)
                    .cpu_features(host)
                    .dispatch_mode(dispatch.clone())
                    .cpu_execution(CpuExecutionOptions::new().with_max_workers(workers))
                    .dispatch_trace_limit(64)
                    .install(BuiltinCpuProvider)
                    .unwrap()
                    .build()
                    .unwrap(),
            );
        }
    }

    runtimes
}

pub(crate) fn pattern(count: usize, offset: usize) -> Vec<f32> {
    (0..count)
        .map(|index| f32::from_bits(INPUTS[(index * 4 + offset) % INPUTS.len()]))
        .collect()
}

pub(crate) fn float_tensor(values: &[f32], shape: &[usize]) -> Tensor {
    Tensor::from_iter(values.iter().copied(), shape).unwrap()
}

pub(crate) fn bits(tensor: &Tensor) -> Vec<u32> {
    tensor
        .to_vec::<f32>()
        .unwrap()
        .iter()
        .map(|value| value.to_bits())
        .collect()
}

/// One clamp written from the definition. A NaN bound gives the canonical quiet NaN, and a NaN
/// input keeps its own bits (ATen promises only NaN there; this implementation selects, so the
/// payload survives). Strictly reversed bounds give `max`. Otherwise a value below `min` becomes `min`, one
/// above `max` becomes `max`, and any other value, including a zero equal to a bound, keeps its
/// bits (so `[-0, 0]` leaves `+0` and `-0` as they are).
pub(crate) fn clamp_bits(value: f32, min: f32, max: f32) -> u32 {
    if min.is_nan() || max.is_nan() {
        QUIET_NAN_BITS
    } else if value.is_nan() {
        value.to_bits()
    } else if min > max {
        max.to_bits()
    } else if value < min {
        min.to_bits()
    } else if value > max {
        max.to_bits()
    } else {
        value.to_bits()
    }
}

fn expected_bits(values: &[f32], (min, max): (f32, f32)) -> Vec<u32> {
    values
        .iter()
        .map(|&value| clamp_bits(value, min, max))
        .collect()
}

#[test]
fn every_value_class_and_bound_class_matches_the_definition() {
    let ordered: Vec<f32> = INPUTS.iter().map(|&value| f32::from_bits(value)).collect();

    for runtime in runtimes() {
        runtime.enter(|| {
            for bounds in BOUNDS {
                let input = float_tensor(&ordered, &[INPUTS.len()]);
                let output = input.clamp(bounds.0, bounds.1).unwrap();
                assert_eq!(output.shape(), &[INPUTS.len()]);
                assert_eq!(
                    bits(&output),
                    expected_bits(&ordered, bounds),
                    "bounds {bounds:?}"
                );

                // The input is untouched by the functional form.
                assert_eq!(bits(&input), INPUTS);
            }
        });
    }
}

#[test]
fn reversed_bounds_give_the_maximum_and_nan_bounds_give_nan_for_every_input() {
    let ordered: Vec<f32> = INPUTS.iter().map(|&value| f32::from_bits(value)).collect();
    let finite: Vec<f32> = ordered
        .iter()
        .copied()
        .filter(|value| !value.is_nan())
        .collect();

    for runtime in runtimes() {
        runtime.enter(|| {
            let reversed = float_tensor(&finite, &[finite.len()])
                .clamp(1.0, -1.0)
                .unwrap();
            assert!(
                bits(&reversed)
                    .iter()
                    .all(|&word| word == (-1.0f32).to_bits())
            );

            for bounds in [(f32::NAN, 1.0), (-1.0, f32::NAN), (f32::NAN, f32::NAN)] {
                let output = float_tensor(&ordered, &[ordered.len()])
                    .clamp(bounds.0, bounds.1)
                    .unwrap();
                assert!(bits(&output).iter().all(|&word| word == QUIET_NAN_BITS));
            }
        });
    }
}

#[test]
fn clamp_matches_the_definition_for_every_shape_class() {
    let packed_lengths = [1usize, 3, 4, 5, 7, 8, 9, 15, 16, 17, 33, 4099];
    let mut shapes: Vec<Vec<usize>> = packed_lengths.iter().map(|&length| vec![length]).collect();

    shapes.extend(
        [
            &[][..],
            &[0],
            &[3, 0],
            &[2, 0, 4],
            &[4, 1, 3],
            &[3, 5],
            &[2, 1, 2, 1, 2, 1, 2, 1, 2],
        ]
        .map(<[usize]>::to_vec),
    );

    let mut reached = BTreeSet::new();
    for runtime in runtimes() {
        runtime.clear_selected_paths();
        runtime.enter(|| {
            for shape in &shapes {
                let count = shape.iter().product::<usize>();
                let values = pattern(count, 1);
                for bounds in BOUNDS {
                    let output = float_tensor(&values, shape)
                        .clamp(bounds.0, bounds.1)
                        .unwrap();
                    assert_eq!(output.shape(), shape.as_slice());
                    assert_eq!(bits(&output), expected_bits(&values, bounds));
                }
            }
        });

        reached.extend(runtime.selected_paths().iter().map(|path| path.name));
    }

    // Every host-available kernel actually ran, not only the automatic choice.
    for name in forced_kernels(CpuFeatures::detect()) {
        assert!(reached.contains(name), "{name} was not selected");
    }
}

#[test]
fn strided_offset_and_expanded_inputs_clamp_in_logical_order() {
    let base = pattern(12, 2);
    // A [3, 4] base transposed to [4, 3].
    let transposed: Vec<f32> = (0..12)
        .map(|flat| base[(flat % 3) * 4 + flat / 3])
        .collect();
    // Row 1 of the base, a byte-offset [1, 4] view.
    let offset = base[4..8].to_vec();
    // The first three values expanded to [4, 3] with stride zero on the rows.
    let expanded: Vec<f32> = (0..12).map(|flat| base[flat % 3]).collect();

    for runtime in runtimes() {
        runtime.enter(|| {
            for bounds in BOUNDS {
                let (min, max) = bounds;
                let view = float_tensor(&base, &[3, 4]).transpose(0, 1).unwrap();
                assert_eq!(
                    bits(&view.clamp(min, max).unwrap()),
                    expected_bits(&transposed, bounds)
                );

                let slice = float_tensor(&base, &[3, 4])
                    .slice(0, SliceRange::new(1, 2))
                    .unwrap();
                assert_eq!(
                    bits(&slice.clamp(min, max).unwrap()),
                    expected_bits(&offset, bounds)
                );

                let wide = float_tensor(&base[..3], &[3])
                    .unsqueeze(0)
                    .unwrap()
                    .expand(&[4, 3])
                    .unwrap();
                let output = wide.clamp(min, max).unwrap();
                assert_eq!(output.shape(), &[4, 3]);
                assert_eq!(bits(&output), expected_bits(&expanded, bounds));
            }
        });
    }
}

#[test]
fn the_in_place_form_replaces_the_handle_with_the_same_values() {
    for runtime in runtimes() {
        runtime.enter(|| {
            let values = pattern(INPUTS.len(), 0);
            for bounds in BOUNDS {
                let mut target = float_tensor(&values, &[INPUTS.len()]);
                let alias = target.clone();
                target.clamp_(bounds.0, bounds.1).unwrap();
                assert_eq!(bits(&target), expected_bits(&values, bounds));

                // The snapshot form leaves the alias on its old contents.
                assert_eq!(
                    bits(&alias),
                    values
                        .iter()
                        .map(|value| value.to_bits())
                        .collect::<Vec<_>>()
                );
            }
        });
    }
}

#[test]
fn misuse_is_refused_by_kind_and_bounds_are_never_refused() {
    let wide = Tensor::from_slice(&[1u64, 2]).unwrap();
    assert_eq!(
        wide.clamp(0.0, 1.0).unwrap().to_vec::<f32>().unwrap(),
        [1.0, 1.0]
    );

    let doubles = Tensor::from_slice(&[1.0f64, 2.0]).unwrap();
    assert_eq!(
        doubles.clamp(0.0, 1.5).unwrap().to_vec::<f64>().unwrap(),
        vec![1.0, 1.5]
    );

    let mut wide = wide;
    assert_eq!(wide.clamp_(0.0, 1.0).unwrap_err().kind(), ErrorKind::Dtype);
    assert_eq!(wide.to_vec::<u64>().unwrap(), vec![1, 2]);

    // Reversed and NaN bounds are values, not errors.
    let values = Tensor::from_slice(&[1.0f32, 2.0]).unwrap();
    assert!(values.clamp(2.0, 1.0).is_ok());
    assert!(values.clamp(f32::NAN, f32::NAN).is_ok());
}

#[test]
fn an_invalid_producer_fails_and_a_retry_succeeds() {
    for runtime in runtimes() {
        runtime.enter(|| {
            let source = Tensor::from_slice(&[1.0f32, 2.0]).unwrap();
            let bad_index = Tensor::from_slice(&[0i64, 7]).unwrap();

            let outcome = source
                .gather(0, &bad_index)
                .unwrap()
                .clamp(0.0, 1.5)
                .and_then(|clamped| clamped.to_vec::<f32>());
            assert_eq!(outcome.unwrap_err().kind(), ErrorKind::Index);

            let good_index = Tensor::from_slice(&[1i64, 0]).unwrap();
            let clamped = source
                .gather(0, &good_index)
                .unwrap()
                .clamp(0.0, 1.5)
                .unwrap();
            assert_eq!(clamped.to_vec::<f32>().unwrap(), vec![1.5, 1.0]);
            assert_eq!(source.to_vec::<f32>().unwrap(), vec![1.0, 2.0]);
        });
    }
}
