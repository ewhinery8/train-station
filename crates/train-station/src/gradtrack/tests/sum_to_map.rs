//! Mapped broadcast reductions: per-destination spans and lane-tree bits.

use crate::kernel::DispatchMode;
#[cfg(feature = "parallel")]
use crate::ops::shared::tests::test_support::team_limit;
use crate::runtime::{BuiltinCpuProvider, CpuExecutionOptions, Runtime};
use crate::tensor::Tensor;

use super::super::{sum_to, sum_to_div, sum_to_div_right, sum_to_mul, sum_to_neg};

#[test]
#[cfg(feature = "parallel")]
fn two_and_three_destinations_span_more_than_once() {
    if crate::runtime::tests::support::isolate_quiet_process(
        "TS_MAP_SPANS",
        "gradtrack::tests::sum_to_map::two_and_three_destinations_span_more_than_once",
    ) {
        return;
    }
    // The spans under test belong to a four-worker team, which a host with fewer cores
    // does not grant.
    if team_limit() < 4 {
        return;
    }
    let per_destination = 65_536usize;
    let blocks = per_destination / 1024;

    for destinations in [2usize, 3] {
        let values = vec![0.25f32; per_destination * destinations];
        let shape = [per_destination, destinations];
        let target = [destinations];

        let (tile, team) = traced_identity(("team4-reduction-tree", 4), &values, (&shape, &target));
        let (_, serial) = traced_identity(("serial-reduction-tree", 1), &values, (&shape, &target));

        assert_eq!(team, serial);
        let chunk_exp = u32::from(tile);

        let (_, spans) = crate::ops::shared::canonical::block_spans(blocks, 4, chunk_exp);
        assert!(crate::ops::shared::canonical::spans_cover(
            blocks, 4, chunk_exp
        ));
        assert!(spans > 1, "destinations {destinations} tile {tile}");

        let old_blocks = blocks * destinations;
        let old_exp = (old_blocks - 1).ilog2() - 1;
        let (_, old_spans) = crate::ops::shared::canonical::block_spans(blocks, 4, old_exp);
        let per_exp = (blocks - 1).ilog2() - 1;
        assert_eq!(chunk_exp, per_exp);

        if destinations == 3 {
            assert_eq!(old_spans, 1);
        }
    }
}

#[test]
#[cfg(feature = "parallel")]
fn mapped_broadcast_matches_identity_sum() {
    if crate::runtime::tests::support::isolate_quiet_process(
        "TS_MAP_BROADCAST",
        "gradtrack::tests::sum_to_map::mapped_broadcast_matches_identity_sum",
    ) {
        return;
    }
    // 136 destinations fill whole register groups; 1100 rows end in a partial block.
    for (rows, destinations) in [(4_096usize, 44usize), (1_100, 136)] {
        mapped_shape_matches_identity_sum(rows, destinations);
    }

    slow_transpose_mul();
}

#[cfg(feature = "parallel")]
fn mapped_shape_matches_identity_sum(rows: usize, destinations: usize) {
    let count = rows * destinations;
    let seed = sequence(count, true);
    let factor = sequence(count, false);
    let narrow: Vec<f32> = (0..destinations)
        .map(|index| 0.5 + (index % 5) as f32)
        .collect();
    let positive = (0..count)
        .map(|index| 0.5 + (index % 7) as f32)
        .collect::<Vec<_>>();

    let schedules = [
        ("serial-reduction-tree", 1),
        ("team2-reduction-tree", 2),
        ("team4-reduction-tree", 4),
    ];

    let row_shape = [rows, destinations];
    let row_target = [destinations];
    let packed_shape = [destinations, rows];
    let packed_target = [destinations, 1];
    let mut row_mul = None;

    let limit = team_limit();
    for schedule in schedules
        .into_iter()
        .filter(|&(_, workers)| workers <= limit)
    {
        let bits = reduce_map(
            Some(schedule),
            MapCase {
                kind: MapKind::Mul,
                seed: &seed,
                other: &factor,
                shape: &row_shape,
                target: &row_target,
                leading: true,
            },
        );

        match row_mul {
            None => row_mul = Some(bits),
            Some(ref baseline) => assert_eq!(baseline, &bits),
        }

        reduce_map(
            Some(schedule),
            MapCase {
                kind: MapKind::Mul,
                seed: &seed,
                other: &narrow,
                shape: &row_shape,
                target: &row_target,
                leading: true,
            },
        );

        reduce_map(
            Some(schedule),
            MapCase {
                kind: MapKind::Negate,
                seed: &seed,
                other: &[],
                shape: &row_shape,
                target: &row_target,
                leading: true,
            },
        );

        reduce_map(
            Some(schedule),
            MapCase {
                kind: MapKind::Div,
                seed: &seed,
                other: &narrow,
                shape: &row_shape,
                target: &row_target,
                leading: true,
            },
        );

        reduce_map(
            Some(schedule),
            MapCase {
                kind: MapKind::DivRight,
                seed: &seed,
                other: &narrow,
                shape: &row_shape,
                target: &row_target,
                leading: true,
            },
        );

        reduce_map(
            Some(schedule),
            MapCase {
                kind: MapKind::Mul,
                seed: &seed,
                other: &factor,
                shape: &packed_shape,
                target: &packed_target,
                leading: false,
            },
        );

        reduce_map(
            Some(schedule),
            MapCase {
                kind: MapKind::DivRight,
                seed: &positive,
                other: &positive,
                shape: &packed_shape,
                target: &packed_target,
                leading: false,
            },
        );
    }
}

#[derive(Clone, Copy, Debug, Eq, PartialEq, Hash)]
#[cfg(feature = "parallel")]
enum MapKind {
    Mul,
    Negate,
    Div,
    DivRight,
}

#[cfg(feature = "parallel")]
fn sequence(count: usize, signed_zero: bool) -> Vec<f32> {
    (0..count)
        .map(|index| {
            if signed_zero && index % 64 == 0 {
                -0.0
            } else {
                ((index % 19) as f32 - 8.0) * 0.125
            }
        })
        .collect()
}

#[cfg(feature = "parallel")]
struct MapCase<'a> {
    kind: MapKind,
    seed: &'a [f32],
    other: &'a [f32],
    shape: &'a [usize],
    target: &'a [usize],
    leading: bool,
}

#[cfg(feature = "parallel")]
fn reduce_map(schedule: Option<(&str, u32)>, map_case: MapCase<'_>) -> Vec<u32> {
    runtime_with(schedule, |_| {
        let source = Tensor::from_iter(map_case.seed.iter().copied(), map_case.shape)?;
        let products = mapped(&map_case);
        let expected = sum_to(
            &Tensor::from_iter(products, map_case.shape)?,
            map_case.target,
        )?;

        let actual = apply_map(&source, &map_case)?;
        let expected_bits = bits_of(&expected)?;
        let actual_bits = bits_of(&actual)?;

        assert_eq!(actual_bits, expected_bits);
        Ok(actual_bits)
    })
    .expect("mapped reduction")
}

#[cfg(feature = "parallel")]
fn mapped(map_case: &MapCase<'_>) -> Vec<f32> {
    map_case
        .seed
        .iter()
        .enumerate()
        .map(|(index, value)| {
            let slot = factor_at(map_case, index);
            match map_case.kind {
                MapKind::Mul => value * slot,
                MapKind::Negate => -value,
                MapKind::Div => value / slot,
                MapKind::DivRight => (-value) * ((value / slot) / slot),
            }
        })
        .collect()
}

#[cfg(feature = "parallel")]
fn factor_at(map_case: &MapCase<'_>, index: usize) -> f32 {
    let other = map_case.other;
    if other.is_empty() {
        return 0.0;
    }
    if other.len() == 1 {
        return other[0];
    }
    if other.len() == map_case.seed.len() {
        return other[index];
    }
    let inner = map_case.shape[map_case.shape.len() - 1];
    if map_case.leading {
        other[index % inner]
    } else {
        other[index / inner]
    }
}

#[cfg(feature = "parallel")]
fn apply_map(source: &Tensor, map_case: &MapCase<'_>) -> Result<Tensor, crate::error::TensorError> {
    if matches!(map_case.kind, MapKind::Negate) {
        return sum_to_neg(source, map_case.target);
    }

    let factor_shape: Vec<usize> = if map_case.other.len() == source.numel() {
        map_case.shape.to_vec()
    } else {
        vec![map_case.other.len()]
    };
    let factor = Tensor::from_iter(map_case.other.iter().copied(), &factor_shape)?;

    match map_case.kind {
        MapKind::Mul => sum_to_mul(source, &factor, map_case.target),
        MapKind::Negate => sum_to_neg(source, map_case.target),
        MapKind::Div => sum_to_div(source, &factor, map_case.target),
        MapKind::DivRight => sum_to_div_right(source, source, &factor, map_case.target),
    }
}

#[cfg(feature = "parallel")]
fn slow_transpose_mul() {
    let rows = 16usize;
    let cols = 8usize;
    let seed = sequence(rows * cols, true);

    runtime_with(None, |_| {
        let base = Tensor::from_iter(seed.iter().copied(), &[cols, rows])?;
        let source = base.transpose(0, 1)?;
        let logical = source.to_vec::<f32>()?;
        let factor = sequence(logical.len(), false);

        let products: Vec<f32> = logical
            .iter()
            .zip(&factor)
            .map(|(left, right)| left * right)
            .collect();
        let expected = sum_to(&Tensor::from_iter(products, &[rows, cols])?, &[cols])?;
        let factor_tensor = Tensor::from_iter(factor, &[rows, cols])?;
        let actual = sum_to_mul(&source, &factor_tensor, &[cols])?;

        assert_eq!(bits_of(&actual)?, bits_of(&expected)?);
        Ok(())
    })
    .expect("transposed factor");
}

#[test]
fn uniform_seed_matches_dense_repeat() {
    let rows = 1024usize;
    let destinations = 8usize;
    let shape = [rows, destinations];
    let target = [destinations];
    let factor: Vec<f32> = (0..rows * destinations)
        .map(|index| 0.5 + (index % 7) as f32)
        .collect();

    runtime_with(None, |_| {
        let dense = Tensor::ones(&shape)?;
        let view = Tensor::scalar(1.0f32)?.expand(&shape)?;
        assert_eq!(
            bits_of(&sum_to(&dense, &target)?)?,
            bits_of(&sum_to(&view, &target)?)?
        );
        assert_eq!(
            bits_of(&sum_to_neg(&dense, &target)?)?,
            bits_of(&sum_to_neg(&view, &target)?)?
        );

        let factor = Tensor::from_iter(factor.iter().copied(), &shape)?;
        let narrow = Tensor::from_iter(
            (0..destinations).map(|index| 1.5 + (index % 3) as f32),
            &target,
        )?;
        assert_eq!(
            bits_of(&sum_to_mul(&dense, &factor, &target)?)?,
            bits_of(&sum_to_mul(&view, &factor, &target)?)?
        );
        assert_eq!(
            bits_of(&sum_to_div(&dense, &narrow, &target)?)?,
            bits_of(&sum_to_div(&view, &narrow, &target)?)?
        );
        assert_eq!(
            bits_of(&sum_to_div_right(&dense, &factor, &narrow, &target)?)?,
            bits_of(&sum_to_div_right(&view, &factor, &narrow, &target)?)?
        );

        let negative = Tensor::scalar(-0.0f32)?.expand(&shape)?;
        let dense_neg =
            Tensor::from_iter(std::iter::repeat_n(-0.0f32, rows * destinations), &shape)?;
        assert_eq!(
            bits_of(&sum_to_neg(&dense_neg, &target)?)?,
            bits_of(&sum_to_neg(&negative, &target)?)?
        );

        Ok(())
    })
    .expect("uniform seed");
}

/// A map whose target has the source's shape sums nothing and keeps each contribution as
/// computed, including the sign of zero. A leading unit axis is summed, so a zero is `+0`.
#[derive(Clone, Copy, Debug, Eq, PartialEq, Hash)]
enum Map {
    Identity,
    Negate,
    Mul,
    Div,
    DivRight,
}

const MAPS: [Map; 5] = [
    Map::Identity,
    Map::Negate,
    Map::Mul,
    Map::Div,
    Map::DivRight,
];

/// Source shape, target shape and factor shape of a reduction that sums nothing.
const SINGLE_CONTRIBUTION: [(&[usize], &[usize], &[usize]); 7] = [
    (&[5], &[5], &[1]),
    (&[1, 5], &[5], &[5]),
    (&[1, 5], &[5], &[1]),
    (&[2, 3], &[2, 3], &[3]),
    (&[1, 70], &[70], &[70]),
    (&[70], &[70], &[1]),
    (&[3, 70], &[3, 70], &[70]),
];

fn elements(count: usize, nonzero: bool) -> Vec<f32> {
    (0..count)
        .map(|index| match (index % 5, nonzero) {
            (0, false) => -0.0,
            (1, false) => 0.0,
            (0 | 1, true) => 0.75 + index as f32,
            (2, _) => 1.5 + index as f32,
            (3, _) => -(2.5 + index as f32),
            _ => -0.375 * (1 + index % 7) as f32,
        })
        .collect()
}

fn factor_index(shape: &[usize], factor_shape: &[usize], index: usize) -> usize {
    let mut remaining = index;
    let mut factor = 0;
    let mut stride = 1;
    let lead = shape.len() - factor_shape.len();

    for axis in (0..shape.len()).rev() {
        let coordinate = remaining % shape[axis];
        remaining /= shape[axis];

        if axis >= lead {
            let extent = factor_shape[axis - lead];
            factor += if extent == 1 { 0 } else { coordinate } * stride;
            stride *= extent;
        }
    }

    factor
}

macro_rules! single_contribution_float {
    ($name:ident, $float:ty) => {
        fn $name() {
            for (shape, target, factor_shape) in SINGLE_CONTRIBUTION {
                let count: usize = shape.iter().product();
                let factor_count: usize = factor_shape.iter().product();
                let seed: Vec<$float> =
                    elements(count, false).into_iter().map(Into::into).collect();
                let other: Vec<$float> = elements(factor_count, true)
                    .into_iter()
                    .map(Into::into)
                    .collect();
                let right: Vec<$float> = other.iter().rev().copied().collect();

                runtime_with(None, |_| {
                    let source = Tensor::from_slice(&seed)?.reshape(shape)?;
                    let factor = Tensor::from_slice(&other)?.reshape(factor_shape)?;
                    let divisor = Tensor::from_slice(&right)?.reshape(factor_shape)?;

                    for map in MAPS {
                        let actual = match map {
                            Map::Identity => sum_to(&source, target)?,
                            Map::Negate => sum_to_neg(&source, target)?,
                            Map::Mul => sum_to_mul(&source, &factor, target)?,
                            Map::Div => sum_to_div(&source, &factor, target)?,
                            Map::DivRight => sum_to_div_right(&source, &factor, &divisor, target)?,
                        };

                        let actual: Vec<u64> = actual
                            .to_vec::<$float>()?
                            .into_iter()
                            .map(|value| u64::from((value as f64).to_bits()))
                            .collect();

                        let expected: Vec<u64> = (0..count)
                            .map(|index| {
                                let value = seed[index];
                                let place = factor_index(shape, factor_shape, index);
                                let slot = other[place];

                                let mapped: $float = match map {
                                    Map::Identity => value,
                                    Map::Negate => -value,
                                    Map::Mul => value * slot,
                                    Map::Div => value / slot,
                                    Map::DivRight => {
                                        (-value) * ((slot / right[place]) / right[place])
                                    }
                                };

                                let summed = if shape.len() == target.len() {
                                    mapped
                                } else {
                                    mapped + 0.0
                                };

                                (summed as f64).to_bits()
                            })
                            .collect();

                        assert_eq!(
                            actual,
                            expected,
                            "{} {:?} -> {:?} factor {:?}",
                            stringify!($float),
                            shape,
                            target,
                            factor_shape
                        );
                    }

                    Ok(())
                })
                .expect("single contribution");
            }
        }
    };
}

single_contribution_float!(single_contribution_f32, f32);
single_contribution_float!(single_contribution_f64, f64);

fn single_contribution_half<H: crate::dtype::Half>() {
    for (shape, target, factor_shape) in SINGLE_CONTRIBUTION {
        let count: usize = shape.iter().product();
        let factor_count: usize = factor_shape.iter().product();
        let seed: Vec<H> = elements(count, false).into_iter().map(H::narrow).collect();
        let other: Vec<H> = elements(factor_count, true)
            .into_iter()
            .map(H::narrow)
            .collect();
        let right: Vec<H> = other.iter().rev().copied().collect();

        runtime_with(None, |_| {
            let source = Tensor::from_slice(&seed)?.reshape(shape)?;
            let factor = Tensor::from_slice(&other)?.reshape(factor_shape)?;
            let divisor = Tensor::from_slice(&right)?.reshape(factor_shape)?;

            for map in MAPS {
                let actual = match map {
                    Map::Identity => sum_to(&source, target)?,
                    Map::Negate => sum_to_neg(&source, target)?,
                    Map::Mul => sum_to_mul(&source, &factor, target)?,
                    Map::Div => sum_to_div(&source, &factor, target)?,
                    Map::DivRight => sum_to_div_right(&source, &factor, &divisor, target)?,
                };

                let actual: Vec<u32> = actual
                    .to_vec::<H>()?
                    .into_iter()
                    .map(|value| value.widen().to_bits())
                    .collect();

                let expected: Vec<u32> = (0..count)
                    .map(|index| {
                        let value = seed[index].widen();
                        let place = factor_index(shape, factor_shape, index);
                        let slot = other[place].widen();

                        let mapped = match map {
                            Map::Identity => value,
                            Map::Negate => -value,
                            Map::Mul => value * slot,
                            Map::Div => value / slot,
                            Map::DivRight => {
                                let divisor = right[place].widen();
                                let ratio = H::narrow(slot / divisor).widen();
                                let slope = H::narrow(ratio / divisor).widen();
                                -value * slope
                            }
                        };

                        let summed = if shape.len() == target.len() {
                            mapped
                        } else {
                            mapped + 0.0
                        };

                        H::narrow(summed).widen().to_bits()
                    })
                    .collect();

                assert_eq!(actual, expected, "{shape:?} -> {target:?} {factor_shape:?}");
            }

            Ok(())
        })
        .expect("single contribution");
    }
}

#[test]
fn a_map_with_no_reduction_keeps_the_sign_of_zero() {
    single_contribution_f32();
    single_contribution_f64();
    single_contribution_half::<crate::dtype::F16>();
    single_contribution_half::<crate::dtype::Bf16>();
}

#[test]
fn the_div_divisor_gradient_of_a_broadcast_dividend_keeps_the_sign_of_zero() {
    runtime_with(None, |_| {
        let seed = Tensor::from_slice(&[1.0f32, -1.0, 0.0, -0.0])?;
        let dividend = Tensor::from_slice(&[7.0f32])?;
        let divisor = Tensor::from_slice(&[3.0f32, 0.7, 3.0, 0.7])?;
        let gradient = sum_to_div_right(&seed, &dividend, &divisor, &[4])?;
        let bits: Vec<u32> = gradient
            .to_vec::<f32>()?
            .into_iter()
            .map(f32::to_bits)
            .collect();

        let expected: Vec<u32> = [1.0f32, -1.0, 0.0, -0.0]
            .iter()
            .zip([3.0f32, 0.7, 3.0, 0.7])
            .map(|(seed, divisor)| ((-seed) * ((7.0f32 / divisor) / divisor)).to_bits())
            .collect();

        assert_eq!(bits, expected);
        assert_eq!(bits[2], (-0.0f32).to_bits());
        assert_eq!(bits[3], 0.0f32.to_bits());
        Ok(())
    })
    .expect("signed zero");
}

/// The same-shape adjoint and the broadcast-operand adjoint agree to the bit, NaN included.
#[test]
fn a_broadcast_operand_adjoint_matches_the_same_shape_adjoint_bit_for_bit() {
    runtime_with(None, |_| {
        let seed = Tensor::from_slice(&[1.0f32, -1.0, 0.0, -0.0, f32::NAN, f32::INFINITY])?;
        let divisor = Tensor::from_slice(&[3.0f32, 0.7, 3.0, 0.7, 2.0, -0.0])?;
        let dividend = Tensor::from_slice(&[7.0f32])?;
        let expanded = dividend.expand(&[6])?.contiguous()?;

        let broadcast = sum_to_div_right(&seed, &dividend, &divisor, &[6])?;
        let same_shape = sum_to_div_right(&seed, &expanded, &divisor, &[6])?;

        assert_eq!(bits_of(&broadcast)?, bits_of(&same_shape)?);
        Ok(())
    })
    .expect("bits");
}

#[cfg(feature = "parallel")]
fn traced_identity(
    schedule: (&str, u32),
    values: &[f32],
    layout: (&[usize], &[usize]),
) -> (u16, Vec<u32>) {
    let (shape, target) = layout;

    let runtime = Runtime::builder()
        .install(BuiltinCpuProvider)
        .expect("provider")
        .cpu_execution(CpuExecutionOptions::new().with_max_workers(4))
        .dispatch_trace_limit(4)
        .dispatch_mode(DispatchMode::force_schedule(
            ("sum_to_cpu", "1.0.0"),
            schedule,
        ))
        .build()
        .expect("runtime");

    runtime
        .enter(|| -> Result<_, crate::error::TensorError> {
            let source = Tensor::from_iter(values.iter().copied(), shape)?;
            let reduced = sum_to(&source, target)?;

            let selected = runtime.selected_paths();
            let path = selected.last().expect("path");

            assert_eq!(path.configuration().name(), schedule.0);
            assert_eq!(path.workers(), schedule.1);

            let tile = path.tile_k();
            Ok((tile, bits_of(&reduced)?))
        })
        .expect("trace")
}

fn bits_of(tensor: &Tensor) -> Result<Vec<u32>, crate::error::TensorError> {
    Ok(tensor
        .to_vec::<f32>()?
        .into_iter()
        .map(f32::to_bits)
        .collect())
}

fn runtime_with<T>(
    schedule: Option<(&str, u32)>,
    body: impl Fn(&Runtime) -> Result<T, crate::error::TensorError>,
) -> Result<T, crate::error::TensorError> {
    let mut builder = Runtime::builder()
        .install(BuiltinCpuProvider)?
        .cpu_execution(CpuExecutionOptions::new().with_max_workers(4));

    if let Some((name, workers)) = schedule {
        builder = builder
            .dispatch_trace_limit(64)
            .dispatch_mode(DispatchMode::force_schedule(
                ("sum_to_cpu", "1.0.0"),
                (name, workers),
            ));
    }

    let runtime = builder.build()?;
    let result = runtime.enter(|| body(&runtime))?;

    if let Some((name, workers)) = schedule {
        assert!(runtime.selected_paths().iter().any(|path| {
            path.name == "sum_to_cpu"
                && path.configuration().name() == name
                && path.workers() == workers
        }));
    }

    Ok(result)
}
