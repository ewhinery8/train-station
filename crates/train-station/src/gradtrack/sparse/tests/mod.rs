//! I6 candidate: remove only idempotent zero additions, preserving seeded add order.
//!
//! The candidate visits the previous item rather than the parent complement. Membership
//! division/branches can lose on tiny or dense items; production keeps the immediate
//! incumbent until B1–B5 compare completed backward, including those controls. Counters
//! measure normalization visits, not elapsed time or DRAM traffic. Both paths retain one
//! parent-sized checkout; no extra item buffers or persistent metadata ship.
//!
//! Arithmetic: on a switch from P to Q in an M-cell parent, the candidate makes |P|
//! membership checks and normalizes |P minus Q| cells, versus M - |Q| incumbent cells.
//! Each normalization reads and writes one encoded value (2 * dtype width logical bytes).
//! The loop stays portable and owner-local. Hardware throughput and crossover are unmeasured;
//! accept a default only after matched timing of alternating, same-family and tiny dense
//! backward establishes a win without a repeatable incumbent loss.

pub(super) mod iteration;

mod typed;

use std::cell::Cell;
use std::rc::Rc;

use crate::BackwardOptions;
use crate::dtype::{Bf16, F16, F32Storage};
use crate::gradtrack::sparse::{ItemPosition, ItemSave, Scatter, eval_sum};
use crate::ops::IndexSpec;
use crate::tensor::Tensor;

#[derive(Clone, Copy, Debug, Default, Eq, PartialEq, Hash)]
struct Counters {
    visited: usize,
    buffers: usize,
    payload_bytes: usize,
}

thread_local! {
    static PROBE: Cell<(bool, Counters)> = const {
        Cell::new((false, Counters { visited: 0, buffers: 0, payload_bytes: 0 }))
    };
}

#[derive(Debug)]
struct Restore((bool, Counters));

impl Drop for Restore {
    fn drop(&mut self) {
        PROBE.set(self.0);
    }
}

fn observe<T>(narrow: bool, work: impl FnOnce() -> T) -> (T, Counters) {
    let restore = Restore(PROBE.replace((narrow, Counters::default())));
    let result = work();
    let counters = PROBE.get().1;
    drop(restore);
    (result, counters)
}

#[inline]
pub(super) fn narrow_selected() -> bool {
    PROBE.get().0
}

pub(super) fn record_visits(count: usize) {
    let (narrow, mut counters) = PROBE.get();
    counters.visited += count;
    PROBE.set((narrow, counters));
}

pub(super) fn record_buffer(bytes: usize) {
    let (narrow, mut counters) = PROBE.get();
    counters.buffers += 1;
    counters.payload_bytes += bytes;
    PROBE.set((narrow, counters));
}

fn save(parent: &Tensor, position: ItemPosition) -> ItemSave {
    ItemSave {
        parent: Rc::new(parent.layout().clone()),
        position,
    }
}

fn seed<E: crate::dtype::Element>(shape: &[usize], position: ItemPosition, values: &[E]) -> Tensor {
    let mut item_shape = shape.to_vec();
    match position {
        ItemPosition::Element { .. } => item_shape.clear(),
        ItemPosition::Slab { dim, .. } => {
            item_shape.remove(dim);
        }
    }

    let count = item_shape.iter().product();
    Tensor::from_iter(values.iter().copied().cycle().take(count), &item_shape).unwrap()
}

fn composed_view(parent: &Tensor, position: ItemPosition) -> Tensor {
    match position {
        ItemPosition::Slab { dim, index } => parent.select(dim as isize, index as i64).unwrap(),
        ItemPosition::Element { mut index } => {
            let mut axes = Vec::with_capacity(parent.rank());
            for &extent in parent.shape().iter().rev() {
                axes.push(IndexSpec::Index((index % extent) as i64));
                index /= extent;
            }

            axes.reverse();
            parent.index(&axes).unwrap()
        }
    }
}

fn dense_part<E: F32Storage>(shape: &[usize], position: ItemPosition, seed: &Tensor) -> Tensor {
    let parent = Tensor::from_iter(
        std::iter::repeat_n(E::compress(1.0), shape.iter().product()),
        shape,
    )
    .unwrap()
    .requires_grad(true)
    .unwrap();

    composed_view(&parent, position)
        .backward_with(BackwardOptions {
            seed: Some(seed.clone()),
            retain: false,
        })
        .unwrap();

    parent.grad().unwrap()
}

fn assert_values<E: F32Storage>(found: &[E], expected: &[E], exact_nan: bool) {
    assert_eq!(found.len(), expected.len());
    for (index, (&found, &expected)) in found.iter().zip(expected).enumerate() {
        let (found, expected) = (found.expand(), expected.expand());
        assert!(
            (!exact_nan && found.is_nan() && expected.is_nan())
                || found.to_bits() == expected.to_bits(),
            "cell {index}: {:08x} against {:08x}",
            found.to_bits(),
            expected.to_bits()
        );
    }
}

fn check_orders<E: F32Storage>(shape: &[usize], values: &[E]) {
    let parent = Tensor::from_iter(
        std::iter::repeat_n(E::compress(1.0), shape.iter().product()),
        shape,
    )
    .unwrap();

    let row = ItemPosition::Slab { dim: 0, index: 0 };
    let column = ItemPosition::Slab {
        dim: shape.len() - 1,
        index: 0,
    };
    let element = ItemPosition::Element { index: 0 };

    let mut positions = [
        row,
        column,
        row,
        row,
        element,
        element,
        column,
        ItemPosition::Element {
            index: parent.numel() - 1,
        },
        ItemPosition::Slab {
            dim: 0,
            index: shape[0] - 1,
        },
    ];

    for _ in 0..2 {
        let first = positions[0];
        let gradient = seed(shape, first, values);
        let item = save(&parent, first);
        let mut candidate = observe(true, || Scatter::first(&item, &gradient).unwrap()).0;
        let mut incumbent = observe(false, || Scatter::first(&item, &gradient).unwrap()).0;
        let mut dense = dense_part::<E>(shape, first, &gradient);

        assert_values(candidate.cells::<E>(), incumbent.cells::<E>(), true);
        assert_values(candidate.cells::<E>(), &dense.to_vec::<E>().unwrap(), false);

        for (arrival, position) in positions.iter().skip(1).copied().enumerate() {
            let rotated: Vec<_> = values
                .iter()
                .copied()
                .cycle()
                .skip(arrival + 1)
                .take(values.len())
                .collect();

            let gradient = seed(shape, position, &rotated);
            let item = save(&parent, position);

            candidate.add(&item, &gradient).unwrap();
            incumbent.add(&item, &gradient).unwrap();
            dense = eval_sum(&dense, &dense_part::<E>(shape, position, &gradient)).unwrap();

            assert_values(candidate.cells::<E>(), incumbent.cells::<E>(), true);
            assert_values(candidate.cells::<E>(), &dense.to_vec::<E>().unwrap(), false);
        }

        positions.reverse();
    }
}

#[test]
fn family_switch_matches_the_incumbent() {
    // Include raw signaling/quiet NaNs, signs, subnormals and rounding boundaries.
    let single = [
        -0.0,
        0.0,
        f32::from_bits(0x7f80_0001),
        f32::from_bits(0xffc0_1234),
        f32::from_bits(1),
        1.000_488_3,
        -1.0,
        f32::INFINITY,
        f32::NEG_INFINITY,
    ];
    let half = [0x8000, 0, 0x7c01, 0xfe23, 1, 0x3c01, 0xbc00, 0x7c00, 0xfc00].map(F16::from_bits);
    let brain = [0x8000, 0, 0x7f81, 0xffe3, 1, 0x3f81, 0xbf80, 0x7f80, 0xff80].map(Bf16::from_bits);

    for shape in [&[1, 1][..], &[1, 4], &[4, 1], &[3, 4], &[2, 3, 4]] {
        check_orders(shape, &single);
        check_orders(shape, &half);
        check_orders(shape, &brain);
        check_orders(shape, &[-0.0f32]);
        check_orders(shape, &[F16::from_bits(0x8000)]);
        check_orders(shape, &[Bf16::from_bits(0x8000)]);
    }
}

#[test]
fn family_switch_zero_normalization_is_idempotent_for_half_encodings() {
    for bits in 0..=u16::MAX {
        let half = F16::from_bits(bits);
        let once = F16::compress(half.expand() + 0.0);
        let twice = F16::compress(once.expand() + 0.0);
        assert_eq!(once.to_bits(), twice.to_bits(), "f16 {bits:04x}");

        let brain = Bf16::from_bits(bits);
        let once = Bf16::compress(brain.expand() + 0.0);
        let twice = Bf16::compress(once.expand() + 0.0);
        assert_eq!(once.to_bits(), twice.to_bits(), "bf16 {bits:04x}");
    }
}

#[test]
fn f64_item_arrivals_match_dense_native_width_order_and_zero_signs() {
    let parent = Tensor::from_iter([1.0f64; 8], &[2, 4]).unwrap();
    let positions = [
        ItemPosition::Slab { dim: 0, index: 0 },
        ItemPosition::Slab { dim: 1, index: 0 },
        ItemPosition::Element { index: 0 },
        ItemPosition::Slab { dim: 0, index: 1 },
        ItemPosition::Slab { dim: 1, index: 3 },
    ];
    let numbers = [
        -0.0f64,
        1.0 + 2.0f64.powi(-40),
        f64::from_bits(1),
        f64::from_bits(0x7ff0_0000_0000_0001),
        f64::from_bits(0xfff8_0000_0000_1234),
        -2.5,
    ];

    for reverse in [false, true] {
        let mut ordered = positions;
        if reverse {
            ordered.reverse();
        }

        for narrow in [false, true] {
            observe(narrow, || {
                let mut scatter = None;
                let mut expected = Tensor::from_iter([0.0f64; 8], parent.shape()).unwrap();
                for (arrival, position) in ordered.into_iter().enumerate() {
                    let shifted: Vec<_> = numbers
                        .iter()
                        .copied()
                        .cycle()
                        .skip(arrival)
                        .take(numbers.len())
                        .collect();

                    let gradient = seed(parent.shape(), position, &shifted);
                    let item = save(&parent, position);
                    let region = super::Region::of(parent.layout(), position).unwrap();

                    let mut dense = vec![0.0f64; parent.numel()];
                    let values = gradient.to_vec::<f64>().unwrap();
                    for outer in 0..region.outer {
                        let start = region.block(outer);
                        dense[start..start + region.inner].copy_from_slice(
                            &values[outer * region.inner..(outer + 1) * region.inner],
                        );
                    }
                    let dense = Tensor::from_iter(dense, parent.shape()).unwrap();

                    if let Some(scatter) = &mut scatter {
                        Scatter::add(scatter, &item, &gradient).unwrap();
                        expected = eval_sum(&expected, &dense).unwrap();
                    } else {
                        scatter = Some(Scatter::first(&item, &gradient).unwrap());
                        expected = dense;
                    }

                    let actual = scatter.as_mut().unwrap().cells::<f64>();
                    for (index, (&actual, expected)) in actual
                        .iter()
                        .zip(expected.to_vec::<f64>().unwrap())
                        .enumerate()
                    {
                        assert_eq!(
                            actual.to_bits(),
                            expected.to_bits(),
                            "arrival {arrival}, cell {index}, narrow {narrow}"
                        );
                    }
                }
            });
        }
    }

    let initial = Tensor::from_iter([-0.0f64; 8], parent.shape()).unwrap();
    let item = save(&parent, positions[0]);
    let gradient = seed(parent.shape(), positions[0], &numbers);
    let mut scatter = Scatter::from_dense(&initial, &item, &gradient).unwrap();

    let mut dense = [0.0f64; 8];
    dense[..4].copy_from_slice(&numbers[..4]);
    let contribution = Tensor::from_iter(dense, parent.shape()).unwrap();
    let expected = super::eval_sum(&initial, &contribution)
        .unwrap()
        .to_vec::<f64>()
        .unwrap();

    for (actual, expected) in scatter.cells::<f64>().iter().zip(expected) {
        assert_eq!(actual.to_bits(), expected.to_bits());
    }
}

fn alternating(side: usize, count: usize, narrow: bool) -> (Vec<f32>, Counters) {
    let parent =
        Tensor::from_iter(std::iter::repeat_n(1.0f32, side * side), &[side, side]).unwrap();

    observe(narrow, || {
        let first = save(&parent, ItemPosition::Slab { dim: 0, index: 0 });
        let gradient = seed(parent.shape(), first.position, &[-0.0f32]);
        let mut scatter = Scatter::first(&first, &gradient).unwrap();

        for at in 1..count {
            let item = save(
                &parent,
                ItemPosition::Slab {
                    dim: at % 2,
                    index: 0,
                },
            );
            scatter.add(&item, &gradient).unwrap();
        }

        scatter.finish().to_vec::<f32>().unwrap()
    })
}

#[test]
fn family_switch_visited_cells_scale_with_items() {
    for (side, count) in [(4, 9), (16, 9), (64, 9), (16, 3), (16, 33)] {
        let (candidate, narrow) = alternating(side, count, true);
        let (incumbent, dense) = alternating(side, count, false);

        assert_values(&candidate, &incumbent, true);
        assert_eq!(narrow.visited, (count - 1) * side);
        assert_eq!(dense.visited, (count - 1) * (side * side - side));
        assert_eq!(narrow.buffers, 1);
        assert_eq!(dense.buffers, 1);
        assert_eq!(narrow.payload_bytes, side * side * size_of::<f32>());
        assert_eq!(narrow.payload_bytes, dense.payload_bytes);
    }
}

#[test]
fn family_switch_preserves_same_family_and_tiny_dense() {
    for narrow in [false, true] {
        let parent = Tensor::from_iter([1.0f32; 6], &[2, 3]).unwrap();
        let first = save(&parent, ItemPosition::Slab { dim: 0, index: 0 });
        let repeated = seed(parent.shape(), first.position, &[-0.0f32]);

        let (_, counters) = observe(narrow, || {
            let mut scatter = Scatter::first(&first, &repeated).unwrap();
            scatter.add(&first, &repeated).unwrap();
            let next = save(&parent, ItemPosition::Slab { dim: 0, index: 1 });
            scatter.add(&next, &repeated).unwrap();
            scatter.add(&next, &repeated).unwrap();
            assert_values(&scatter.finish().to_vec::<f32>().unwrap(), &[0.0; 6], true);
        });

        assert_eq!(counters.visited, 3);

        let dense = Tensor::from_iter([-0.0f32; 6], parent.shape()).unwrap();
        let (mut scatter, counters) = observe(narrow, || {
            Scatter::from_dense(&dense, &first, &repeated).unwrap()
        });
        assert_eq!(counters.visited, 3);

        let next = save(&parent, ItemPosition::Slab { dim: 1, index: 0 });
        let incoming = seed(parent.shape(), next.position, &[-0.0f32]);
        scatter.add(&next, &incoming).unwrap();

        let expected = eval_sum(
            &eval_sum(
                &dense,
                &dense_part::<f32>(parent.shape(), first.position, &repeated),
            )
            .unwrap(),
            &dense_part::<f32>(parent.shape(), next.position, &incoming),
        )
        .unwrap();

        assert_values(
            scatter.cells::<f32>(),
            &expected.to_vec::<f32>().unwrap(),
            true,
        );
    }
}

fn completed_backward(composed: bool, reverse: bool) -> (Vec<f32>, usize) {
    let parent = Tensor::from_iter([1.0f32; 64], &[8, 8])
        .unwrap()
        .requires_grad(true)
        .unwrap();

    let row = ItemPosition::Slab { dim: 0, index: 0 };
    let column = ItemPosition::Slab { dim: 1, index: 0 };
    let element = ItemPosition::Element { index: 0 };
    let mut positions = [row, column, row, element, element, column, row];

    if reverse {
        positions.reverse();
    }

    let branches: Vec<_> = positions
        .into_iter()
        .map(|position| {
            let view = if composed {
                composed_view(&parent, position)
            } else {
                match position {
                    ItemPosition::Element { index } => parent.iter().nth(index).unwrap(),
                    ItemPosition::Slab { dim, index } => {
                        parent.iter_axis(dim as isize).unwrap().nth(index).unwrap()
                    }
                }
            };
            view.sum().unwrap()
        })
        .collect();

    let refs: Vec<_> = branches.iter().collect();
    let output = Tensor::stack(&refs, 0).unwrap();
    output.eval().unwrap();

    output
        .backward_with(BackwardOptions {
            seed: Some(Tensor::from_slice(&[-0.0f32, 0.0, 0.25, -2.0, 1.5, 0.0, -0.0]).unwrap()),
            retain: false,
        })
        .unwrap();

    let gradient = parent.grad().unwrap().to_vec::<f32>().unwrap();
    let active = parent
        .value()
        .runtime()
        .memory_stats()
        .requested_live_bytes();

    (gradient, active)
}

#[test]
#[allow(clippy::print_stderr)] // deterministic completed-work and memory diagnostics
fn family_switch_completed_backward_and_active_bytes() {
    for reverse in [false, true] {
        let ((candidate, candidate_active), narrow) =
            observe(true, || completed_backward(false, reverse));
        let ((incumbent, incumbent_active), dense) =
            observe(false, || completed_backward(false, reverse));
        let ((composed, _), _) = observe(false, || completed_backward(true, reverse));

        assert_values(&candidate, &incumbent, true);
        assert_values(&candidate, &composed, false);
        assert!(narrow.visited > 0 && narrow.visited < dense.visited);
        assert_eq!(narrow.buffers, 1);
        assert_eq!(dense.buffers, 1);
        assert_eq!(narrow.payload_bytes, 64 * size_of::<f32>());
        assert_eq!(narrow.payload_bytes, dense.payload_bytes);

        eprintln!(
            "reverse={reverse}: completed backward; candidate={narrow:?} active={candidate_active}; \
             incumbent={dense:?} active={incumbent_active} (logical checkout bytes)"
        );
    }
}
