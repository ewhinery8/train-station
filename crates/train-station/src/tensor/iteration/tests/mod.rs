//! I5 experiment: elide unobservable items of a concrete, untouched iterator.
//!
//! This candidate is test-only. B1/B3 must compare completed construct/collect/observe/drop
//! work against the blanket collector at 16/4096 items, including rejected cases, before
//! selecting a default. Fewer headers is arithmetic evidence, not a measured latency win.

use std::cell::Cell;

use crate::error::{ErrorKind, TensorError};
use crate::execution::Value;
use crate::gradtrack::{TrackRef, is_highball, no_grad};
use crate::layout::wrap_dim;
use crate::tensor::Tensor;
use crate::tensor::iteration::{TensorAxisIterator, TensorIterator, TensorIteratorExt};
use crate::tensor::tests::iteration_gradient::{grad, values, weighted_sum};
use crate::tests::Arm;

impl TensorAxisIterator {
    fn collect_direct(self, axis: isize) -> Result<Tensor, TensorError> {
        let complete = self.front == 0
            && self.back != 0
            && self.back == self.owner.shape()[self.dim]
            && self.group.is_none();

        if complete
            && is_highball()
            && self.owner.track().is_some()
            && matches!(wrap_dim(axis, self.owner.rank()), Ok(dim) if dim == self.dim)
        {
            return Ok(source_alias(&self.owner));
        }

        self.collect_tensor(axis)
    }
}

impl TensorIterator {
    fn collect_direct(self, axis: isize) -> Result<Tensor, TensorError> {
        let complete = self.remaining != 0
            && self.remaining == self.owner.numel()
            && self.front.index() == 0
            && self.group.is_none();
        let flat = [self.owner.numel()];

        if complete
            && is_highball()
            && self.owner.track().is_some()
            && matches!(wrap_dim(axis, 1), Ok(0))
            && (self.owner.shape() == flat || self.owner.layout().is_contiguous())
        {
            let source = source_alias(&self.owner);
            return if self.owner.shape() == flat {
                Ok(source)
            } else {
                source.reshape(&flat)
            };
        }

        self.collect_tensor(axis)
    }
}

fn source_alias(owner: &Tensor) -> Tensor {
    let mut source = Tensor::from_value(Value::alias_layout(owner.value(), owner.layout().clone()));
    source.set_track(owner.track().cloned());
    source
}

/// Item Value constructions and recorded item nodes, including shell reuse. Peaks count the
/// items retained by the collector, rather than allocator misses or pooled payload bytes.
#[derive(Clone, Copy, Debug, Default, Eq, PartialEq, Hash)]
struct Counts {
    headers: usize,
    nodes: usize,
    peak_headers: usize,
    peak_nodes: usize,
    item_capacity: usize,
    reference_capacity: usize,
}

thread_local! {
    static COUNTS: Cell<Option<Counts>> = const { Cell::new(None) };
}

#[derive(Debug)]
struct Probe;

impl Probe {
    fn new() -> Self {
        COUNTS.with(|counts| counts.set(Some(Counts::default())));
        Self
    }

    #[inline]
    fn counts(&self) -> Counts {
        COUNTS.with(|counts| counts.get().expect("probe is armed"))
    }
}

impl Drop for Probe {
    fn drop(&mut self) {
        COUNTS.with(|counts| counts.set(None));
    }
}

pub(super) fn constructed(item: &Tensor) {
    COUNTS.with(|counts| {
        if let Some(mut found) = counts.get() {
            found.headers += 1;
            found.nodes += usize::from(matches!(item.track(), Some(TrackRef::Node { .. })));
            counts.set(Some(found));
        }
    });
}

pub(super) fn retained(item: &Tensor, (headers, capacity): (usize, usize), nodes: &mut usize) {
    COUNTS.with(|counts| {
        if let Some(mut found) = counts.get() {
            *nodes += usize::from(matches!(item.track(), Some(TrackRef::Node { .. })));
            found.peak_headers = found.peak_headers.max(headers);
            found.peak_nodes = found.peak_nodes.max(*nodes);
            found.item_capacity = found.item_capacity.max(capacity);
            counts.set(Some(found));
        }
    });
}

pub(super) fn references(capacity: usize) {
    COUNTS.with(|counts| {
        if let Some(mut found) = counts.get() {
            found.reference_capacity = found.reference_capacity.max(capacity);
            counts.set(Some(found));
        }
    });
}

fn owner(count: usize, item_rank: usize, tracked: bool) -> Tensor {
    let mut shape = vec![1; item_rank + 1];
    shape[0] = count;
    Tensor::from_iter((0..count).map(|index| index as f32 + 1.0), &shape)
        .unwrap()
        .requires_grad(tracked)
        .unwrap()
}

fn collect(owner: &Tensor, candidate: bool, axis: isize) -> Result<Tensor, TensorError> {
    let iterator = owner.iter_axis(0)?;
    if candidate {
        iterator.collect_direct(axis)
    } else {
        iterator.collect_tensor(axis)
    }
}

fn measured_collect(owner: &Tensor, candidate: bool) -> (Tensor, Counts, usize) {
    let probe = Probe::new();
    let allocations = Arm::new();
    let result = collect(owner, candidate, 0).unwrap();
    (result, probe.counts(), allocations.hits())
}

#[test]
fn direct_collection_bounds_live_item_headers() {
    let runtime = crate::default_runtime().unwrap();
    // Measure deferred collection independently of the shipped history bound.
    let _policy = runtime.deferral_scope(crate::DeferralPolicy::unbounded());

    for item_rank in [8, 9] {
        for deferred in [false, true] {
            for tracked in [false, true] {
                let mut candidate_allocations = [0; 2];
                for (ordinal, count) in [16, 4096].into_iter().enumerate() {
                    for candidate in [false, true] {
                        let leaf = owner(count, item_rank, tracked);
                        let source = if deferred {
                            leaf.square().unwrap()
                        } else {
                            leaf
                        };
                        let (result, counts, allocations) = measured_collect(&source, candidate);

                        let elided = candidate && tracked;
                        let headers = if elided { 0 } else { count };
                        let nodes = if tracked { headers } else { 0 };

                        assert_eq!(
                            counts,
                            Counts {
                                headers,
                                nodes,
                                peak_headers: headers,
                                peak_nodes: nodes,
                                item_capacity: headers,
                                reference_capacity: if tracked { 0 } else { count },
                            }
                        );
                        assert_eq!(result.shape(), source.shape());
                        assert_eq!(source.value().is_ready(), !deferred);

                        if tracked && candidate {
                            candidate_allocations[ordinal] = allocations;
                        }

                        // One result Value is additional to these item headers. A tracked
                        // round trip has no new gradient node; an untracked Stack has no tape.
                        let before = source.value().is_ready();
                        let result_storage = Value::realize(result.value()).unwrap();
                        let realized = usize::from(!before && source.value().is_ready());
                        assert_eq!(realized, usize::from(deferred));
                        let source_storage = Value::realize(source.value()).unwrap();
                        let payload_copies =
                            usize::from(result_storage.as_ptr() != source_storage.as_ptr());
                        assert_eq!(payload_copies, usize::from(!tracked));

                        // The fallback writes one fresh payload: 4*N bytes, with one source
                        // read per element. The shortcut shares that payload, including saves.
                        assert_eq!(
                            payload_copies * result.numel() * 4,
                            if tracked { 0 } else { count * 4 }
                        );

                        result.eval().unwrap();
                        assert!(source.value().is_ready());

                        let expected: Vec<f32> = (1..=count)
                            .map(|value| {
                                let value = value as f32;
                                if deferred { value * value } else { value }
                            })
                            .collect();
                        assert_eq!(values(&result), expected);
                    }
                }

                if tracked {
                    // All boxed layout/alias work is bounded by rank, not item count.
                    assert!(candidate_allocations[1] <= candidate_allocations[0] + 2);
                }
            }
        }
    }
}

#[test]
fn direct_collection_fallback_preserves_range_axis_and_grad_mode() {
    let runtime = crate::default_runtime().unwrap();
    // Measure deferred collection independently of the shipped history bound.
    let _policy = runtime.deferral_scope(crate::DeferralPolicy::unbounded());

    for count in [16, 4096] {
        for deferred in [false, true] {
            for tracked in [false, true] {
                for mode in 0..4 {
                    for candidate in [false, true] {
                        let leaf = owner(count, 9, tracked);
                        let source = if deferred {
                            leaf.square().unwrap()
                        } else {
                            leaf
                        };

                        let mut items = source.iter_axis(0).unwrap();
                        let escaped = match mode {
                            0 => items.next(),
                            1 => items.next_back(),
                            _ => None,
                        };

                        let _guard = (mode == 3).then(no_grad);
                        let probe = Probe::new();
                        let axis = if mode == 2 { -1 } else { 0 };
                        let result = if candidate {
                            items.collect_direct(axis)
                        } else {
                            items.collect_tensor(axis)
                        }
                        .unwrap();

                        let headers = count - usize::from(escaped.is_some());
                        let nodes = if tracked && mode != 3 { headers } else { 0 };

                        assert_eq!(
                            probe.counts(),
                            Counts {
                                headers,
                                nodes,
                                peak_headers: headers,
                                peak_nodes: nodes,
                                item_capacity: headers,
                                reference_capacity: headers,
                            }
                        );
                        drop(probe);
                        assert_eq!(source.value().is_ready(), !deferred);

                        let before = source.value().is_ready();
                        let result_storage = Value::realize(result.value()).unwrap();
                        assert_eq!(
                            usize::from(!before && source.value().is_ready()),
                            usize::from(deferred)
                        );
                        assert_ne!(
                            result_storage.as_ptr(),
                            Value::realize(source.value()).unwrap().as_ptr()
                        );

                        if mode == 2 {
                            assert_eq!(result.shape()[source.rank() - 1], count);
                        } else {
                            assert_eq!(result.shape()[0], headers);
                        }
                        if mode == 3 {
                            assert!(result.track().is_none());
                        }

                        let expected: Vec<f32> = (usize::from(mode == 0) + 1
                            ..=count - usize::from(mode == 1))
                            .map(|value| {
                                let value = value as f32;
                                if deferred { value * value } else { value }
                            })
                            .collect();
                        assert_eq!(values(&result), expected);
                        if let Some(escaped) = escaped {
                            assert_eq!(escaped.numel(), 1);
                        }
                    }
                }
            }
        }
    }
}

#[test]
fn direct_collection_keeps_recording_transitions_and_first_errors() {
    let source = owner(16, 1, true);
    let paused = no_grad();
    let resumed = source.iter_axis(0).unwrap();
    drop(paused);
    let result = resumed.collect_direct(0).unwrap();
    assert!(result.track().is_some());

    let stopped = source.iter_axis(0).unwrap();
    let paused = no_grad();
    let result = stopped.collect_direct(0).unwrap();
    assert!(result.track().is_none());
    drop(paused);

    for axis in [2, -3] {
        let expected = collect(&source, false, axis).err().unwrap();
        let found = collect(&source, true, axis).err().unwrap();
        assert_eq!(
            (found.kind(), found.message()),
            (expected.kind(), expected.message())
        );
    }

    let empty = Tensor::zeros(&[0, 2]).unwrap().requires_grad(true).unwrap();
    assert_eq!(
        empty
            .iter_axis(0)
            .unwrap()
            .collect_direct(99)
            .err()
            .unwrap()
            .kind(),
        ErrorKind::Shape
    );

    let error = source
        .iter()
        .map(|_| Err::<Tensor, _>(TensorError::new(ErrorKind::Execution, "item first")))
        .collect_tensor(99)
        .err()
        .unwrap();
    assert_eq!(
        (error.kind(), error.message()),
        (ErrorKind::Execution, "item first")
    );
}

#[test]
fn direct_collection_preserves_seeded_edges_and_independent_escaped_items() {
    for candidate in [false, true] {
        for deferred in [false, true] {
            for elements in [false, true] {
                let leaf = Tensor::from_iter([1.0f32, 2.0, 3.0, 4.0, 5.0, 6.0], &[2, 3])
                    .unwrap()
                    .requires_grad(true)
                    .unwrap();
                let source = if deferred {
                    leaf.square().unwrap()
                } else {
                    leaf.clone()
                };

                let mut items = source.iter_axis(0).unwrap();
                let escaped = items.clone().next().unwrap();
                escaped.retain_grad().unwrap();

                let result = if elements {
                    if candidate {
                        source.iter().collect_direct(0)
                    } else {
                        source.iter().collect_tensor(0)
                    }
                } else if candidate {
                    items.collect_direct(0)
                } else {
                    items.by_ref().collect_tensor(0)
                }
                .unwrap();

                assert_eq!(values(&result), values(&source));

                let weights = [2.0, 3.0, 5.0, 7.0, 11.0, 13.0];
                weighted_sum(&result, &weights)
                    .add(&escaped.sum().unwrap())
                    .unwrap()
                    .backward()
                    .unwrap();
                assert_eq!(grad(&escaped), [1.0, 1.0, 1.0]);

                let expected: Vec<f32> = weights
                    .iter()
                    .enumerate()
                    .map(|(index, weight)| {
                        let seed = weight + if index < 3 { 1.0 } else { 0.0 };
                        if deferred {
                            seed * 2.0 * (index + 1) as f32
                        } else {
                            seed
                        }
                    })
                    .collect();
                assert_eq!(grad(&leaf), expected);
            }
        }
    }
}

#[test]
fn direct_collection_element_geometry_matches_the_incumbent() {
    for candidate in [false, true] {
        for layout in 0..4 {
            let leaf = Tensor::from_iter([1.0f32, 2.0, 3.0, 4.0, 5.0, 6.0], &[2, 3])
                .unwrap()
                .requires_grad(true)
                .unwrap();
            let source = match layout {
                0 => leaf.clone(),
                1 => leaf.transpose(0, 1).unwrap(),
                2 => leaf.select(0, 1).unwrap(),
                _ => leaf.select(0, 1).unwrap().select(0, 0).unwrap(),
            };

            let probe = Probe::new();
            let result = if candidate {
                source.iter().collect_direct(-1)
            } else {
                source.iter().collect_tensor(-1)
            }
            .unwrap();

            let elided = candidate && layout != 1;
            assert_eq!(
                probe.counts().headers,
                if elided { 0 } else { source.numel() }
            );
            drop(probe);

            assert_eq!(result.shape(), &[source.numel()]);
            assert_eq!(values(&result), values(&source));
            let aliases = Value::realize(result.value()).unwrap().as_ptr()
                == Value::realize(source.value()).unwrap().as_ptr();
            assert_eq!(aliases, layout != 1);

            let mut items = source.iter();
            items.next();
            let remainder = if candidate {
                items.collect_direct(0)
            } else {
                items.collect_tensor(0)
            };

            if source.numel() == 1 {
                assert_eq!(remainder.err().unwrap().kind(), ErrorKind::Shape);
            } else {
                assert_eq!(values(&remainder.unwrap()), values(&source)[1..]);
            }
        }
    }
}

#[test]
fn direct_collection_preserves_consumed_and_stale_parent_failures() {
    for consumed in [false, true] {
        let mut failures = Vec::new();

        for candidate in [false, true] {
            let mut leaf = owner(16, 1, true);
            let source = if consumed {
                leaf.square().unwrap()
            } else {
                leaf.clone()
            };
            let items = source.iter_axis(0).unwrap();

            if consumed {
                source.sum().unwrap().backward().unwrap();
            } else {
                let _guard = no_grad();
                leaf.copy_(&Tensor::zeros(leaf.shape()).unwrap()).unwrap();
            }

            let result = if candidate {
                items.collect_direct(0)
            } else {
                items.collect_tensor(0)
            }
            .unwrap();
            let failure = result.sum().unwrap().backward().err().unwrap();
            assert_eq!(failure.kind(), ErrorKind::Gradient);
            failures.push((failure.kind(), failure.message().to_owned()));
        }

        assert_eq!(failures[0], failures[1]);
    }
}
