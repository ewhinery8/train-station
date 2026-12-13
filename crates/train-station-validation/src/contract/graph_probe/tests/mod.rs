use train_station::Tensor;

use super::GraphWords;
use super::iteration::apply;

const SCALAR: u32 = u32::MAX;

fn attributes(mode: u32, geometry: u32, axis: u32) -> GraphWords {
    let bytes: Vec<_> = [25u32, 1, mode, geometry, axis]
        .into_iter()
        .flat_map(u32::to_le_bytes)
        .collect();
    GraphWords::decode(&bytes).unwrap()
}

fn bases(geometry: u32, wide: bool) -> (Vec<Tensor>, Vec<usize>) {
    let shape = match geometry {
        0 => vec![0, 3],
        1 => vec![3, 5],
        3 => vec![33, 17],
        4 => vec![18],
        5 => vec![17],
        6 => vec![1, 33],
        7 => {
            let mut shape = vec![1; 17];
            shape[15] = 3;
            shape[16] = 5;
            shape
        }
        _ => panic!("not a focused test geometry"),
    };

    let count = shape.iter().product::<usize>();
    let values: Vec<f64> = (0..count)
        .map(|index| ((index % 17) as f64 - 8.0) / 8.0)
        .collect();

    let base = if wide {
        Tensor::from_iter(values, &shape).unwrap()
    } else {
        Tensor::from_iter(values.into_iter().map(|value| value as f32), &shape).unwrap()
    };

    let view_shape = match geometry {
        3 | 6 => vec![17, 33],
        4 | 5 => vec![17],
        _ => shape,
    };

    let seeds: Vec<f64> = (0..view_shape.iter().product::<usize>())
        .map(|index| ((index % 7) as f64 - 3.0) / 8.0)
        .collect();

    let seed = if wide {
        Tensor::from_iter(seeds, &view_shape).unwrap()
    } else {
        Tensor::from_iter(seeds.into_iter().map(|value| value as f32), &view_shape).unwrap()
    };

    (vec![base, seed], view_shape)
}

fn packet((mode, geometry, axis): (u32, u32, u32), wide: bool) -> Vec<i64> {
    let (inputs, _) = bases(geometry, wide);
    let inputs = if mode == 4 {
        inputs.as_slice()
    } else {
        &inputs[..1]
    };

    apply(inputs, &attributes(mode, geometry, axis))
        .unwrap()
        .to_vec::<i64>()
        .unwrap()
}

fn bits(value: f64, wide: bool) -> i64 {
    if wide {
        value.to_bits() as i64
    } else {
        i64::from((value as f32).to_bits())
    }
}

fn tensor_packet(shape: &[usize], values: &[f64], wide: bool) -> Vec<i64> {
    let mut words = vec![shape.len() as i64];
    words.extend(shape.iter().map(|&extent| extent as i64));
    words.push(values.len() as i64);
    words.extend(values.iter().map(|&value| bits(value, wide)));
    words
}

#[test]
fn five_iteration_lifecycles_preserve_nonleading_axis_counts_and_exact_words() {
    for wide in [false, true] {
        let width = if wide { 8 } else { 4 };
        let values: Vec<f64> = (0..15).map(|index| (index as f64 - 8.0) / 8.0).collect();
        let columns: Vec<Vec<f64>> = (0..5)
            .map(|column| (0..3).map(|row| values[row * 5 + column]).collect())
            .collect();

        let mut short = vec![1, 0, 1, 1, width, 1, 3, 1];
        short.extend(tensor_packet(&[3], &columns[0], wide));
        assert_eq!(packet((0, 1, 1), wide), short);

        let mut collected = vec![1, 1, 1, 1, width, 5, 15, 5];
        for column in &columns {
            collected.extend(tensor_packet(&[3], column, wide));
        }
        assert_eq!(packet((1, 1, 1), wide), collected);

        let checksum = values.iter().fold(0u64, |sum, &value| {
            sum.wrapping_add(bits(value, wide) as u64)
        });
        assert_eq!(
            packet((2, 1, SCALAR), wide),
            [1, 2, 1, -1, width, 0, 15, checksum as i64]
        );

        let mut bulk = vec![1, 3, 1, 1, width, 5, 15, 1];
        bulk.extend(tensor_packet(
            &[3, 5],
            &values.iter().map(|value| value * value).collect::<Vec<_>>(),
            wide,
        ));
        assert_eq!(packet((3, 1, 1), wide), bulk);

        let seeds: Vec<f64> = (0..15)
            .map(|index| ((index % 7) as f64 - 3.0) / 8.0)
            .collect();
        let gradient: Vec<f64> = (0..15)
            .map(|index| {
                if matches!(index % 5, 0 | 4) {
                    seeds[index]
                } else {
                    0.0
                }
            })
            .collect();

        let mut sparse = vec![1, 4, 1, 1, width, 2, 27, 5];
        sparse.extend(tensor_packet(&[3, 5], &gradient, wide));
        for column in [0, 4] {
            sparse.extend(tensor_packet(&[3], &columns[column], wide));
            sparse.extend(tensor_packet(
                &[3],
                &(0..3)
                    .map(|row| seeds[row * 5 + column])
                    .collect::<Vec<_>>(),
                wide,
            ));
        }
        assert_eq!(packet((4, 1, 1), wide), sparse);
        assert_eq!(
            packet((4, 1, 1), wide),
            sparse,
            "fresh invocation resets gradients"
        );
    }
}

#[test]
fn iteration_geometry_preserves_offset_transpose_broadcast_heap_rank_and_reverse_words() {
    for wide in [false, true] {
        for (geometry, axis, count) in [
            (3, 1, 33),
            (4, SCALAR, 17),
            (6, 0, 17),
            (7, 16, 5),
            (5, SCALAR, 17),
        ] {
            let actual = packet((1, geometry, axis), wide);
            assert_eq!(actual[5], count);
            assert_eq!(
                actual[6],
                match geometry {
                    3 | 6 => 561,
                    7 => 15,
                    _ => 17,
                }
            );

            let scanned = packet((2, geometry, SCALAR), wide);
            let indices: Vec<usize> = match geometry {
                3 => (0..17)
                    .flat_map(|row| (0..33).map(move |column| column * 17 + row))
                    .collect(),
                4 => (1..18).collect(),
                5 => (0..17).rev().collect(),
                6 => (0..17).flat_map(|_| 0..33).collect(),
                7 => (0..15).collect(),
                _ => unreachable!(),
            };
            let checksum = indices.iter().fold(0u64, |sum, &index| {
                sum.wrapping_add(bits(((index % 17) as f64 - 8.0) / 8.0, wide) as u64)
            });
            assert_eq!(scanned[7], checksum as i64);
        }

        for mode in [0, 1, 4] {
            let actual = packet((mode, 0, 0), wide);
            assert_eq!(actual[5..], [0, 0, 0]);
        }

        assert_eq!(packet((2, 0, SCALAR), wide)[5..], [0, 0, 0]);
        let width = if wide { 8 } else { 4 };
        let mut axis_items = vec![1, 1, 7, 16, width, 5, 15, 5];
        let mut item_shape = vec![1; 16];
        item_shape[15] = 3;

        for column in 0..5 {
            let values: Vec<_> = (0..3)
                .map(|row| ((row * 5 + column) as f64 - 8.0) / 8.0)
                .collect();
            axis_items.extend(tensor_packet(&item_shape, &values, wide));
        }

        assert_eq!(packet((1, 7, 16), wide), axis_items);
        let mut scalar_items = vec![1, 1, 7, -1, width, 15, 15, 15];
        for index in 0..15 {
            scalar_items.extend(tensor_packet(&[], &[(index as f64 - 8.0) / 8.0], wide));
        }
        assert_eq!(packet((1, 7, SCALAR), wide), scalar_items);
    }
}

#[test]
fn iteration_rejects_changed_lifecycle_axis_revision_geometry_and_seed() {
    let (inputs, _) = bases(1, false);
    for (mode, geometry, axis) in [(5, 1, 0), (2, 1, 1), (0, 1, 2), (0, 4, 0)] {
        assert!(apply(&inputs[..1], &attributes(mode, geometry, axis)).is_err());
    }

    let bytes: Vec<_> = [25u32, 2, 0, 1, 0]
        .into_iter()
        .flat_map(u32::to_le_bytes)
        .collect();
    assert!(apply(&inputs[..1], &GraphWords::decode(&bytes).unwrap()).is_err());
    assert!(apply(&inputs[..1], &attributes(4, 1, 0)).is_err());
    assert!(apply(&inputs[..1], &attributes(0, 3, 0)).is_err());

    let (empty, _) = bases(0, false);
    assert!(apply(&empty[..1], &attributes(3, 0, 0)).is_err());
    let wrong = vec![inputs[0].clone(), Tensor::scalar(0.25f32).unwrap()];
    assert!(apply(&wrong, &attributes(4, 1, 0)).is_err());
}

#[test]
fn functional_item_requests_retain_prebuilt_views_and_preserve_every_implicit_slot() {
    use super::functional_item::PreparedFunctional;

    let parent = Tensor::zeros(&[512, 512]).unwrap();
    for slabs in [false, true] {
        for count in [1u32, 8, 64] {
            let bytes: Vec<_> = [36, 1, u32::from(slabs), count]
                .into_iter()
                .flat_map(u32::to_le_bytes)
                .collect();
            let words = GraphWords::decode(&bytes).unwrap();
            let mut owner = PreparedFunctional::new(std::slice::from_ref(&parent), &words).unwrap();

            let mut expected = vec![0i64; 512 * 512];
            for index in 0..count as usize {
                let bits = i64::from((index as f32 + 2.0).to_bits());
                if slabs {
                    for row in 0..512 {
                        expected[row * 512 + index * 7] = bits;
                    }
                } else {
                    expected[index * 4093] = bits;
                }
            }

            for _ in 0..3 {
                owner.reset();
                owner.invoke(true).unwrap();

                let publications = owner.publications();
                assert_eq!(publications.len(), 1);
                assert_eq!(publications[0].shape(), [512, 512]);
                assert!(!publications[0].tracks_grad());
                drop(publications);

                assert!(
                    owner.publications().is_empty(),
                    "completed result ownership retires"
                );

                let packet = owner.observe().unwrap().to_vec::<i64>().unwrap();
                assert_eq!(
                    packet[..7],
                    [1, i64::from(slabs), i64::from(count), 512, 512, 0, 0]
                );
                assert_eq!(packet[7..], expected);
                assert!(parent.grad().is_none());
            }
        }
    }
}

#[test]
fn functional_item_recipe_rejects_implicit_backward_revision_geometry_and_nonzero_parent() {
    use super::functional_item::PreparedFunctional;

    let parent = Tensor::zeros(&[512, 512]).unwrap();

    for recipe in [[25, 1, 4, 1], [36, 2, 0, 1], [36, 1, 2, 1], [36, 1, 0, 2]] {
        let bytes: Vec<_> = recipe.into_iter().flat_map(u32::to_le_bytes).collect();
        assert!(
            PreparedFunctional::new(
                std::slice::from_ref(&parent),
                &GraphWords::decode(&bytes).unwrap()
            )
            .is_err()
        );
    }

    let bytes: Vec<_> = [36u32, 1, 0, 1]
        .into_iter()
        .flat_map(u32::to_le_bytes)
        .collect();
    let words = GraphWords::decode(&bytes).unwrap();

    assert!(PreparedFunctional::new(&[Tensor::ones(&[512, 512]).unwrap()], &words).is_err());
    assert!(PreparedFunctional::new(&[Tensor::zeros(&[512]).unwrap()], &words).is_err());
}

#[cfg(feature = "libtorch-reference")]
#[test]
fn native_iteration_packets_match_five_real_lifecycles_and_live_layouts() {
    use crate::worker::{ProtocolLimits, WorkerOutcome};

    for wide in [false, true] {
        for (mode, geometry, axis) in [
            (0, 1, 1),
            (1, 1, 1),
            (2, 1, SCALAR),
            (3, 1, 1),
            (4, 1, 1),
            (1, 3, 1),
            (4, 6, 0),
            (2, 4, SCALAR),
            (1, 7, 16),
            (1, 7, SCALAR),
            (4, 7, 16),
            (0, 0, 0),
            (4, 0, 0),
        ] {
            let request = native_request((mode, geometry, axis), wide);
            let result =
                crate::worker::probe_native_case(&request, ProtocolLimits::DEFAULT).unwrap();
            let WorkerOutcome::Outputs(outputs) = result else {
                panic!("missing native iteration output: {result:?}");
            };

            let expected = packet((mode, geometry, axis), wide);
            assert_eq!(outputs.len(), 1);
            assert_eq!(outputs[0].shape(), [expected.len() as u64]);
            let bytes: Vec<_> = expected.into_iter().flat_map(i64::to_le_bytes).collect();
            assert_eq!(
                outputs[0].bytes(),
                bytes,
                "mode={mode} geometry={geometry} axis={axis} wide={wide}"
            );
        }

        let request = native_request((2, 5, SCALAR), wide);
        assert!(
            crate::worker::probe_native_case(&request, ProtocolLimits::DEFAULT).is_err(),
            "native reverse equal-layout remains explicit"
        );
    }
}

#[cfg(feature = "libtorch-reference")]
fn native_request(
    (mode, geometry, axis): (u32, u32, u32),
    wide: bool,
) -> crate::worker::CaseRequest {
    use crate::{
        CaseRequest, Fixture, FixtureTensor, StorageBase, TensorIdentity, TensorLayout, ViewRecipe,
    };

    let (inputs, _) = bases(geometry, wide);

    let mut bases = Vec::new();
    let mut tensors = Vec::new();

    for (ordinal, input) in inputs
        .iter()
        .take(if mode == 4 { 2 } else { 1 })
        .enumerate()
    {
        let bytes = if wide {
            input
                .to_vec::<f64>()
                .unwrap()
                .into_iter()
                .flat_map(f64::to_le_bytes)
                .collect()
        } else {
            input
                .to_vec::<f32>()
                .unwrap()
                .into_iter()
                .flat_map(f32::to_le_bytes)
                .collect()
        };

        let id = format!("input-{ordinal}");
        bases.push(StorageBase::typed(
            &id,
            if wide { "f64" } else { "f32" },
            (input.shape().to_vec(), bytes),
        ));
        tensors.push(FixtureTensor::new(
            id.clone(),
            TensorLayout {
                shape: input.shape().to_vec(),
                byte_strides: input.layout().byte_strides().to_vec(),
                byte_offset: 0,
            },
            TensorIdentity {
                base_id: id,
                leaf_id: None,
                view_recipe: ViewRecipe::Identity,
            },
        ));
    }

    let bytes = [25u32, 1, mode, geometry, axis]
        .into_iter()
        .flat_map(u32::to_le_bytes)
        .collect();
    CaseRequest::new(
        "iteration-v1-native",
        ("graph_probe", "1.0.0"),
        (bytes, Fixture::new(bases, tensors).encode().unwrap()),
    )
}
