use crate::common::*;

use train_station::runtime::{CpuExecutionOptions, CpuFeatures};
use train_station::{BackwardOptions, BuiltinCpuProvider, Runtime, SliceRange};

fn feature_runtimes() -> Vec<Runtime> {
    let host = CpuFeatures::detect();
    let mut masks = vec![CpuFeatures::none()];
    if host.sse2() {
        masks.push(CpuFeatures::none().with_sse2(true));
    }
    if host.avx2() {
        // Region copies use integer loads/stores and do not require FMA.
        masks.push(CpuFeatures::none().with_sse2(true).with_avx2(true));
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
fn set_index_and_its_vjp_match_bits_under_runtime_masks_with_offsets_and_tails() {
    let runtimes = feature_runtimes();
    for extent in [1, 3, 4, 5, 7, 8, 9, 15, 16, 17, 33] {
        let mut expected = None;
        for runtime in &runtimes {
            let actual = runtime.enter(|| {
                let base = Tensor::zeros(&[extent, 3])
                    .unwrap()
                    .requires_grad(true)
                    .unwrap();
                let mut target = base.add(&Tensor::zeros(&[extent, 3]).unwrap()).unwrap();

                let stored: Vec<f32> = (0..extent + 2)
                    .map(|index| (index % 7) as f32 * -0.5)
                    .collect();
                let source = Tensor::from_slice(&stored)
                    .unwrap()
                    .slice(0, SliceRange::new(1, extent + 1))
                    .unwrap()
                    .requires_grad(true)
                    .unwrap();

                target
                    .set_index_(
                        &[
                            IndexSpec::Slice {
                                start: None,
                                end: None,
                                step: 1,
                            },
                            IndexSpec::Index(1),
                        ],
                        &source,
                    )
                    .unwrap();

                let forward = target.to_vec::<f32>().unwrap();
                let seeds: Vec<f32> = (0..extent * 3)
                    .map(|index| (index % 11) as f32 * 0.25 - 1.0)
                    .collect();

                target
                    .backward_with(
                        BackwardOptions::new()
                            .with_seed(
                                Tensor::from_slice(&seeds)
                                    .unwrap()
                                    .reshape(&[extent, 3])
                                    .unwrap(),
                            )
                            .with_retain(false),
                    )
                    .unwrap();

                let base_gradient = base.grad().unwrap().to_vec::<f32>().unwrap();
                let source_gradient = source.grad().unwrap().to_vec::<f32>().unwrap();

                for row in 0..extent {
                    for column in 0..3 {
                        let index = row * 3 + column;
                        assert_eq!(
                            forward[index].to_bits(),
                            if column == 1 {
                                stored[row + 1].to_bits()
                            } else {
                                0
                            }
                        );
                        assert_eq!(
                            base_gradient[index].to_bits(),
                            if column == 1 {
                                0
                            } else {
                                seeds[index].to_bits()
                            }
                        );
                    }
                    assert_eq!(source_gradient[row].to_bits(), seeds[row * 3 + 1].to_bits());
                }

                [forward, base_gradient, source_gradient]
                    .into_iter()
                    .flatten()
                    .map(f32::to_bits)
                    .collect::<Vec<_>>()
            });

            if let Some(expected) = &expected {
                assert_eq!(&actual, expected, "extent={extent}");
            } else {
                expected = Some(actual);
            }
        }
    }
}

fn slice(start: Option<i64>, end: Option<i64>, step: i64) -> IndexSpec {
    IndexSpec::Slice { start, end, step }
}

/// Python slice semantics of one axis: the source coordinates a slice selects.
fn slice_axis(extent: usize, (start, end, step): (Option<i64>, Option<i64>, i64)) -> Vec<usize> {
    let len = extent as i64;
    let wrap = |value: i64| if value < 0 { value + len } else { value };
    let mut picked = Vec::new();

    if step > 0 {
        let first = start.map_or(0, |value| wrap(value).clamp(0, len));
        let last = end.map_or(len, |value| wrap(value).clamp(0, len));
        let mut at = first;
        while at < last {
            picked.push(at as usize);
            at += step;
        }
    } else {
        let first = start.map_or(len - 1, |value| wrap(value).clamp(-1, len - 1));
        let last = end.map_or(-1, |value| wrap(value).clamp(-1, len - 1));
        let mut at = first;
        while at > last {
            picked.push(at as usize);
            at += step;
        }
    }

    picked
}

/// Output shape and source linear positions of `specs` on `shape`, in row-major order.
fn reference(shape: &[usize], specs: &[IndexSpec]) -> (Vec<usize>, Vec<usize>) {
    let consumed = specs
        .iter()
        .filter(|spec| matches!(spec, IndexSpec::Index(_) | IndexSpec::Slice { .. }))
        .count();

    let mut lists: Vec<Vec<usize>> = Vec::new();
    let mut output_shape = Vec::new();

    for spec in specs {
        match *spec {
            IndexSpec::Index(at) => {
                let extent = shape[lists.len()] as i64;
                lists.push(vec![(if at < 0 { at + extent } else { at }) as usize]);
            }
            IndexSpec::Slice { start, end, step } => {
                let picked = slice_axis(shape[lists.len()], (start, end, step));
                output_shape.push(picked.len());
                lists.push(picked);
            }
            IndexSpec::NewAxis => output_shape.push(1),
            IndexSpec::Ellipsis => {
                for _ in 0..shape.len() - consumed {
                    let axis = lists.len();
                    lists.push((0..shape[axis]).collect());
                    output_shape.push(shape[axis]);
                }
            }
        }
    }

    while lists.len() < shape.len() {
        let axis = lists.len();
        lists.push((0..shape[axis]).collect());
        output_shape.push(shape[axis]);
    }

    let mut positions = vec![0usize];
    for (axis, list) in lists.iter().enumerate() {
        let stride: usize = shape[axis + 1..].iter().product();
        positions = positions
            .iter()
            .flat_map(|&base| list.iter().map(move |&at| base + at * stride))
            .collect();
    }

    (output_shape, positions)
}

fn spec_grid() -> Vec<Vec<IndexSpec>> {
    use IndexSpec::{Ellipsis, Index, NewAxis};
    vec![
        vec![Index(1)],
        vec![Index(-1), Index(-3)],
        vec![Index(0), Index(2), Index(3)],
        vec![slice(None, None, 1)],
        vec![slice(Some(1), None, 1), slice(None, Some(-1), 1)],
        vec![slice(None, None, -1)],
        vec![
            slice(None, None, -1),
            slice(None, None, -2),
            slice(Some(-1), Some(0), -1),
        ],
        vec![slice(Some(5), Some(-9), -2)],
        vec![slice(Some(-9), Some(9), 3)],
        vec![slice(Some(2), Some(1), 1), Index(0)],
        vec![slice(None, None, 100), slice(None, None, -100)],
        vec![Ellipsis, Index(-1)],
        vec![Index(0), Ellipsis],
        vec![NewAxis, Ellipsis, NewAxis],
        vec![NewAxis, Index(1), NewAxis, slice(None, None, -1), Ellipsis],
        vec![Ellipsis],
        vec![],
    ]
}

#[test]
fn views_and_gradients_match_the_slice_reference_for_every_spec() {
    let shape = [2usize, 3, 4];
    let count = 24;

    for specs in spec_grid() {
        let (output_shape, positions) = reference(&shape, &specs);
        let base = leaf(&distinct(count), &shape);
        let view = base.index(&specs).unwrap();
        assert_eq!(view.shape(), output_shape, "{specs:?}");
        let values = distinct(count);
        let want: Vec<f32> = positions.iter().map(|&at| values[at]).collect();
        assert_eq!(view.to_vec::<f32>().unwrap(), want, "{specs:?}");

        if !positions.is_empty() {
            let weights =
                Tensor::from_iter((1..=positions.len()).map(|at| at as f32), &output_shape)
                    .unwrap();
            view.mul(&weights)
                .unwrap()
                .sum()
                .unwrap()
                .backward()
                .unwrap();

            let mut gradient = vec![0.0f32; count];
            for (order, &at) in positions.iter().enumerate() {
                gradient[at] += (order + 1) as f32;
            }
            assert_eq!(
                base.grad().unwrap().to_vec::<f32>().unwrap(),
                gradient,
                "{specs:?}"
            );
        }
    }
}

#[test]
fn set_index_matches_the_reference_for_every_dtype_and_broadcast_value() {
    let shape = [2usize, 3, 4];
    for dtype in ALL {
        for specs in spec_grid() {
            let (output_shape, positions) = reference(&shape, &specs);
            if positions.is_empty() || output_shape.is_empty() {
                continue;
            }

            let boolean = dtype.identity() == BOOL_DTYPE.identity();
            let mut target = typed(&shape, dtype);
            let before = as_f32(&target);
            let region: Vec<f32> = small(positions.len(), boolean).into_iter().rev().collect();
            let value = Tensor::from_iter(region.clone(), &output_shape)
                .unwrap()
                .cast(dtype)
                .unwrap();

            target.set_index_(&specs, &value).unwrap();

            let mut want = before.clone();
            for (&at, &new) in positions.iter().zip(&region) {
                want[at] = new;
            }

            assert_eq!(as_f32(&target), want, "{:?} {specs:?}", dtype.identity());
            assert_eq!(target.shape(), shape);

            // A leading size-one value axis broadcasts onto the region.
            let mut single = typed(&shape, dtype);
            let one = Tensor::from_iter([region[0]], &[1])
                .unwrap()
                .cast(dtype)
                .unwrap();
            single.set_index_(&specs, &one).unwrap();
            let mut want = before;
            for &at in &positions {
                want[at] = region[0];
            }

            assert_eq!(
                as_f32(&single),
                want,
                "broadcast {:?} {specs:?}",
                dtype.identity()
            );
        }
    }
}

#[test]
fn refusals_are_early_and_a_failed_set_index_leaves_the_handle_unchanged() {
    let base = leaf(&distinct(24), &[2, 3, 4]);
    use IndexSpec::{Ellipsis, Index, NewAxis};

    for specs in [
        vec![Index(2)],
        vec![Index(-3)],
        vec![Index(0), Index(3)],
        vec![Index(0), Index(0), Index(0), Index(0)],
        vec![Ellipsis, Ellipsis],
        vec![slice(None, None, 0)],
        vec![Index(i64::MAX)],
        vec![Index(i64::MIN)],
    ] {
        assert_eq!(kind(base.index(&specs)), ErrorKind::Index, "{specs:?}");
    }

    // A new axis consumes no parent axis, so it cannot rescue too many indices.
    assert_eq!(
        kind(base.index(&[Index(0), NewAxis, Index(0), Index(0), Index(0)])),
        ErrorKind::Index
    );

    let mut target = typed(&[2, 3], &F32_DTYPE);
    let before = as_f32(&target);
    let value = typed(&[2], &F32_DTYPE);
    let row = [IndexSpec::Index(0)];
    // Region [3] cannot take a [2] value; the failed call changes nothing.
    assert_eq!(kind(target.set_index_(&row, &value)), ErrorKind::Shape);
    assert_eq!(
        kind(target.set_index_(&[IndexSpec::Index(5)], &value)),
        ErrorKind::Index
    );
    let wrong_dtype = typed(&[3], &I64_DTYPE);
    assert_eq!(
        kind(target.set_index_(&row, &wrong_dtype)),
        ErrorKind::Dtype
    );
    assert_eq!(as_f32(&target), before);

    let mut tracked = leaf(&distinct(6), &[2, 3]);
    assert_eq!(
        kind(tracked.set_index_(&row, &typed(&[3], &F32_DTYPE))),
        ErrorKind::Gradient
    );
}
