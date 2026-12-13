use crate::common::*;

use train_station::kernel::DispatchMode;
use train_station::runtime::{CpuExecutionOptions, CpuFeatures};
use train_station::{BackwardOptions, BuiltinCpuProvider, Runtime, SliceRange};

fn feature_runtimes() -> Vec<Runtime> {
    let host = CpuFeatures::detect();
    let mut masks = vec![CpuFeatures::none()];
    if host.sse2() {
        masks.push(CpuFeatures::none().with_sse2(true));
    }
    if host.avx2() {
        masks.push(CpuFeatures::none().with_sse2(true).with_avx2(true));
    }
    if host.avx2() && host.fma() {
        masks.push(
            CpuFeatures::none()
                .with_sse2(true)
                .with_avx2(true)
                .with_fma(true),
        );
    }

    masks
        .into_iter()
        .flat_map(|features| {
            [1, 2, 4].map(|workers| {
                Runtime::builder()
                    .fusion(false)
                    .cpu_features(features)
                    .cpu_execution(CpuExecutionOptions::new().with_max_workers(workers))
                    .install(BuiltinCpuProvider)
                    .unwrap()
                    .build()
                    .unwrap()
            })
        })
        .collect()
}

#[test]
fn masked_scatter_backward_matches_bits_under_runtime_masks_with_offsets_and_block_tails() {
    let runtimes = feature_runtimes();
    for length in [0, 1, 3, 4, 7, 8, 9, 15, 16, 17, 32_769, 131_109] {
        for density in [0, 3, 8] {
            let mut expected = None;
            for runtime in &runtimes {
                let actual = runtime.enter(|| masked_scatter_bits(length, density));
                if let Some(expected) = &expected {
                    assert_eq!(&actual, expected, "length={length}, density={density}");
                } else {
                    expected = Some(actual);
                }
            }
        }
    }
}

#[test]
fn masked_scatter_backward_executes_masked_teams_and_preserves_bits() {
    let mut expected = None;
    for (index, masked) in feature_runtimes().into_iter().enumerate() {
        let workers = [1, 2, 4][index % 3];
        if workers > 1 && !cfg!(feature = "parallel") {
            continue;
        }
        // A three-core host (a macOS ARM64 runner) grants no team of four.
        if workers as usize
            > masked
                .cpu_executor()
                .client_worker_limit(masked.cpu_client())
        {
            continue;
        }

        let schedule = match workers {
            1 => "serial-scalar-cleanup",
            2 => "team2-scalar-cleanup",
            _ => "team4-scalar-cleanup",
        };

        let runtime = Runtime::builder()
            .fusion(false)
            .cpu_features(masked.cpu_features())
            .cpu_execution(CpuExecutionOptions::new().with_max_workers(workers))
            .dispatch_mode(DispatchMode::force_schedule(
                ("masked_scatter_cpu", "1.0.0"),
                (schedule, workers),
            ))
            .dispatch_trace_limit(32)
            .install(BuiltinCpuProvider)
            .unwrap()
            .build()
            .unwrap();

        let actual = runtime.enter(|| masked_scatter_bits(131_109, 3));
        assert!(runtime.selected_paths().iter().any(|path| {
            path.name == "masked_scatter_adjoint_cpu" && path.workers() == workers
        }));

        if let Some(expected) = &expected {
            assert_eq!(&actual, expected, "workers={workers}");
        } else {
            expected = Some(actual);
        }
    }
}

fn masked_scatter_bits(length: usize, density: usize) -> Vec<u32> {
    let flags = pattern(length + 2, density);
    let selected = flags[1..length + 1]
        .iter()
        .filter(|&&flag| flag != 0)
        .count();
    let condition = mask(&flags, &[length + 2])
        .slice(0, SliceRange::new(1, length + 1))
        .unwrap();

    let base = Tensor::zeros(&[length])
        .unwrap()
        .requires_grad(true)
        .unwrap();
    let mut target = base.add(&Tensor::zeros(&[length]).unwrap()).unwrap();
    let source = Tensor::from_iter((0..selected + 5).map(|index| index as f32), &[selected + 5])
        .unwrap()
        .slice(0, SliceRange::new(1, selected + 4))
        .unwrap()
        .requires_grad(true)
        .unwrap();

    target.masked_scatter_(&condition, &source).unwrap();

    let seeds: Vec<f32> = (0..length + 2)
        .map(|index| match index % 7 {
            0 => -0.0,
            1 => f32::from_bits(1),
            2 => f32::from_bits(0x7fc0_1234),
            _ => (index % 13) as f32 * 0.25 - 1.5,
        })
        .collect();
    let seed = Tensor::from_slice(&seeds)
        .unwrap()
        .slice(0, SliceRange::new(1, length + 1))
        .unwrap();

    target
        .backward_with(BackwardOptions::new().with_seed(seed).with_retain(false))
        .unwrap();

    let target_gradient = base.grad().unwrap().to_vec::<f32>().unwrap();
    let source_gradient = source.grad().unwrap().to_vec::<f32>().unwrap();

    let mut expected_source = Vec::with_capacity(selected + 3);
    for index in 0..length {
        let expected_target = if flags[index + 1] == 0 {
            seeds[index + 1].to_bits()
        } else {
            expected_source.push(seeds[index + 1].to_bits());
            0
        };

        assert_eq!(
            target_gradient[index].to_bits(),
            expected_target,
            "target index={index}"
        );
    }

    expected_source.resize(selected + 3, 0);
    let source_bits: Vec<u32> = source_gradient.into_iter().map(f32::to_bits).collect();
    assert_eq!(source_bits, expected_source);

    target_gradient
        .into_iter()
        .map(f32::to_bits)
        .chain(source_bits)
        .collect()
}

const TEN: [usize; 10] = [2; 10];
const TEN_ODD: [usize; 10] = [1, 2, 1, 2, 1, 2, 1, 2, 1, 2];
const TEN_EVEN: [usize; 10] = [2, 1, 2, 1, 2, 1, 2, 1, 2, 1];

fn weights(total: usize) -> Vec<f32> {
    (1..=total).map(|at| at as f32).collect()
}

#[test]
fn masked_select_routes_distinct_weights_to_selected_sources_and_sums_broadcast_replicas() {
    let cases: [(&[usize], &[usize]); 3] =
        [(&[2, 3], &[3]), (&[3], &[2, 3]), (&TEN_ODD, &TEN_EVEN)];
    for (value_shape, mask_shape) in cases {
        let (_, maps) = broadcast(&[value_shape, mask_shape]);
        let bytes = pattern(count(mask_shape), 3);
        let value = leaf(&weights(count(value_shape)), value_shape);
        let selected = value.masked_select(&mask(&bytes, mask_shape)).unwrap();

        let positions: Vec<usize> = (0..maps[0].len())
            .filter(|&at| bytes[maps[1][at]] != 0)
            .collect();
        let weight = weights(positions.len());

        selected
            .mul(&floats(&weight, &[positions.len()]))
            .unwrap()
            .sum()
            .unwrap()
            .backward()
            .unwrap();

        let mut want = vec![0.0f32; count(value_shape)];
        for (rank, &at) in positions.iter().enumerate() {
            want[maps[0][at]] += weight[rank];
        }

        assert_eq!(value.grad().unwrap().to_vec::<f32>().unwrap(), want);
    }
}

#[test]
fn masked_scatter_gives_the_target_the_unwritten_positions_and_the_source_its_consumed_prefix() {
    let cases: [(&[usize], &[usize]); 3] = [(&[2, 3], &[3]), (&[2, 3], &[2, 1]), (&TEN, &TEN_ODD)];
    for (target_shape, mask_shape) in cases {
        let (_, maps) = broadcast(&[target_shape, mask_shape]);
        let bytes = pattern(count(mask_shape), 3);

        let written: Vec<bool> = (0..maps[0].len())
            .map(|at| bytes[maps[1][at]] != 0)
            .collect();
        let taken = written.iter().filter(|&&flag| flag).count();

        let leaf_target = leaf(&weights(count(target_shape)), target_shape);
        let mut target = leaf_target
            .mul(&floats(&vec![1.0; count(target_shape)], target_shape))
            .unwrap();
        let source = leaf(&weights(taken + 3), &[taken + 3]);

        target
            .masked_scatter_(&mask(&bytes, mask_shape), &source)
            .unwrap();

        let weight = weights(count(target_shape));
        target
            .mul(&floats(&weight, target_shape))
            .unwrap()
            .sum()
            .unwrap()
            .backward()
            .unwrap();

        let want_target: Vec<f32> = (0..weight.len())
            .map(|at| if written[at] { 0.0 } else { weight[at] })
            .collect();
        let mut want_source = vec![0.0f32; taken + 3];
        for (next, at) in (0..weight.len()).filter(|&at| written[at]).enumerate() {
            want_source[next] = weight[at];
        }

        assert_eq!(
            leaf_target.grad().unwrap().to_vec::<f32>().unwrap(),
            want_target
        );
        assert_eq!(source.grad().unwrap().to_vec::<f32>().unwrap(), want_source);
    }
}

#[test]
fn where_cond_routes_each_weight_to_its_branch_and_sums_heap_rank_broadcasts() {
    let (out, maps) = broadcast(&[&TEN_ODD, &TEN_EVEN, &TEN]);
    let bytes = pattern(count(&TEN_EVEN), 3);
    let taken = leaf(&weights(count(&TEN_ODD)), &TEN_ODD);
    let other = leaf(&weights(count(&TEN)), &TEN);
    let selected = taken.where_cond(&mask(&bytes, &TEN_EVEN), &other).unwrap();

    assert_eq!(out, TEN);

    let weight = weights(count(&out));
    selected
        .mul(&floats(&weight, &out))
        .unwrap()
        .sum()
        .unwrap()
        .backward()
        .unwrap();

    let mut want_taken = vec![0.0f32; count(&TEN_ODD)];
    let mut want_other = vec![0.0f32; count(&TEN)];
    for at in 0..weight.len() {
        if bytes[maps[1][at]] != 0 {
            want_taken[maps[0][at]] += weight[at];
        } else {
            want_other[maps[2][at]] += weight[at];
        }
    }

    assert_eq!(taken.grad().unwrap().to_vec::<f32>().unwrap(), want_taken);
    assert_eq!(other.grad().unwrap().to_vec::<f32>().unwrap(), want_other);
}

#[test]
fn nan_in_the_unselected_branch_does_not_reach_either_gradient() {
    let taken = leaf(&[1.0, f32::NAN, 3.0], &[3]);
    let other = leaf(&[f32::NAN, 5.0, f32::INFINITY], &[3]);
    let condition = mask(&[1, 0, 1], &[3]);

    taken
        .where_cond(&condition, &other)
        .unwrap()
        .sum()
        .unwrap()
        .backward()
        .unwrap();

    assert_eq!(
        taken.grad().unwrap().to_vec::<f32>().unwrap(),
        [1.0, 0.0, 1.0]
    );
    assert_eq!(
        other.grad().unwrap().to_vec::<f32>().unwrap(),
        [0.0, 1.0, 0.0]
    );
}
