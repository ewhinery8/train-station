pub(super) mod training_tests;
pub(super) mod typed;

use super::{measure_repeated, run_timed};
use crate::worker::{CaseRequest, TimingPattern, TimingScope, TimingTicket, WorkerOutcome};

#[test]
fn complete_mlp_native_timing_runs_fresh_sessions_and_refuses_outer_backward() {
    let (request, spec) = super::super::timed::literal_mlp_request();
    for _ in 0..2 {
        let WorkerOutcome::Timed { facts, .. } = run_timed(&request).unwrap() else {
            panic!("native MLP timing")
        };
        assert_eq!(facts.output_bytes(), spec.pack_len() as u64 * 4);
        assert!(facts.kernel_ns() > 0 && facts.fence_observed());
    }

    let bad = request
        .clone()
        .with_timing(TimingTicket::new(TimingScope::ForwardBackward, 1, 1).with_tracking(0));
    assert!(run_timed(&bad).is_err());
}

#[test]
fn completed_call_wrapper_retires_the_final_output_before_returning_the_clock() {
    for recipe in [
        crate::worker::RecipeId::Eq,
        crate::worker::RecipeId::Ne,
        crate::worker::RecipeId::Lt,
        crate::worker::RecipeId::Le,
        crate::worker::RecipeId::Gt,
        crate::worker::RecipeId::Ge,
        crate::worker::RecipeId::DivTrunc,
    ] {
        assert!(super::completed::handles_recipe(recipe));
    }

    assert!(!super::completed::handles_recipe(
        crate::worker::RecipeId::Add
    ));
    use std::cell::Cell;
    struct Output<'a>(&'a Cell<usize>);
    impl Drop for Output<'_> {
        fn drop(&mut self) {
            self.0.set(self.0.get() + 1);
        }
    }

    let retired = Cell::new(0);
    let calls = Cell::new(0);

    // Exercise the production completed owner; returning its last result would fail this gate.
    let _elapsed = super::completed::measure(
        || {
            assert_eq!(retired.get(), calls.get());
            calls.set(calls.get() + 1);
            Ok(Output(&retired))
        },
        (2, 3),
    )
    .unwrap();
    assert_eq!((retired.get(), calls.get()), (5, 5));

    // A planted old-style final result demonstrably escapes that boundary.
    let (_, last) = measure_repeated::<false, _>(|| Ok(Output(&retired)), (0, 1)).unwrap();
    assert_eq!(retired.get(), 5);
    drop(last);
    assert_eq!(retired.get(), 6);
}

#[test]
fn native_value_descriptors_preserve_literal_bits_and_empty_extents() {
    use super::super::native::{ShapePair, owned_ones};
    let pair = ShapePair {
        left: (1, [129, 1, 1]),
        right: (1, [129, 1, 1]),
    };

    for (pattern, index, expected) in [
        (TimingPattern::PowVaried, 0, [0x3e00_0000, 0xc010_0000]),
        (TimingPattern::PowRange, 8, [0x3f80_0001, 0x4b00_0000]),
        (TimingPattern::PowSpecial, 3, [0x3f80_0000, 0xffc0_5678]),
        (TimingPattern::FmodVaried, 3, [0x8000_0000, 0xc0a0_0000]),
        (TimingPattern::FmodMixed128, 127, [0xff7f_ffff, 0x8000_0001]),
        (TimingPattern::FmodSubnormal, 7, [0x8000_003f, 0x8000_000b]),
    ] {
        let mut owned = owned_ones(&pair, (false, 0, false)).unwrap();
        let addresses: Vec<_> = owned.descriptors.iter().map(|item| item.storage).collect();
        owned.set_value_pattern(pattern);

        for (operand, descriptor) in owned.descriptors.iter().enumerate() {
            assert_eq!(descriptor.storage, addresses[operand]);
            assert_eq!(descriptor.storage_bytes, 129 * 4);
            assert_eq!(descriptor.byte_offset, 0);

            // SAFETY: owned keeps shape, stride and 129 initialized F32 bytes alive.
            unsafe {
                assert_eq!(*descriptor.shape, 129);
                assert_eq!(*descriptor.byte_strides, 4);
                assert_eq!(
                    descriptor
                        .storage
                        .add(index * 4)
                        .cast::<u32>()
                        .read_unaligned(),
                    expected[operand]
                );
            }
        }
    }

    let empty = owned_ones(
        &ShapePair {
            left: (1, [0, 1, 1]),
            right: (1, [0, 1, 1]),
        },
        (false, 0, false),
    )
    .unwrap();
    assert!(empty.descriptors.iter().all(|item| item.storage_bytes == 0));

    for item in &empty.descriptors {
        // SAFETY: owned keeps its initialized one-axis shape metadata alive.
        assert_eq!(unsafe { *item.shape }, 0);
    }

    let ticket = TimingTicket::new(TimingScope::ForwardWarm, 1, 1)
        .with_shape((1, [0, 1, 1]), (1, [0, 1, 1]));
    let request =
        CaseRequest::new("empty", ("pow", "1.0.0"), (Vec::new(), Vec::new())).with_timing(ticket);
    let WorkerOutcome::Timed { facts, .. } = run_timed(&request).unwrap() else {
        panic!("empty native timing")
    };
    assert_eq!(facts.output_bytes(), 0);
}

#[test]
fn numeric_patterns_import_nonunit_native_leaves_before_timing() {
    for tag in 4..=13 {
        let pattern = TimingPattern::from_u8(tag).unwrap();
        let operation = if tag < 8 { "pow" } else { "fmod" };

        let ticket = TimingTicket::new(TimingScope::ForwardWarm, 2, 1)
            .with_shape((1, [129, 1, 1]), (1, [129, 1, 1]))
            .with_pattern(pattern);
        let request = CaseRequest::new(
            "numeric-pattern",
            (operation, "1.0.0"),
            (Vec::new(), Vec::new()),
        )
        .with_timing(ticket);
        let WorkerOutcome::Timed { facts, .. } = run_timed(&request).unwrap() else {
            panic!("numeric native timing")
        };

        assert_eq!(facts.output_bytes(), 129 * 4);
        assert!(facts.fence_observed() && !facts.materialized_inside());
    }

    let ticket =
        TimingTicket::new(TimingScope::ForwardWarm, 1, 1).with_pattern(TimingPattern::FmodVaried);
    let request = CaseRequest::new("wrong-family", ("add", "1.0.0"), (Vec::new(), Vec::new()))
        .with_timing(ticket);
    assert!(run_timed(&request).is_err());
}

#[test]
fn snapshot_copy_keeps_old_destination_until_replacement_completes() {
    use std::cell::Cell;
    struct Destination<'a>(&'a Cell<usize>);
    impl Drop for Destination<'_> {
        fn drop(&mut self) {
            self.0.set(self.0.get() - 1);
        }
    }

    for snapshot in [false, true] {
        let live = Cell::new(0);
        let calls = Cell::new(0);

        let make = || {
            assert_eq!(live.get(), usize::from(snapshot && calls.get() > 0));
            calls.set(calls.get() + 1);
            live.set(live.get() + 1);
            Ok(Destination(&live))
        };

        let (_, last) = if snapshot {
            measure_repeated::<true, _>(make, (2, 3))
        } else {
            measure_repeated::<false, _>(make, (2, 3))
        }
        .unwrap();

        assert_eq!(calls.get(), 5);
        assert_eq!(live.get(), 1);

        drop(last);
        assert_eq!(live.get(), 0);
    }
}

#[test]
fn backward_scopes_return_a_timed_reference_block() {
    for scope in [
        TimingScope::ForwardWarm,
        TimingScope::ForwardBackward,
        TimingScope::BackwardOnly,
        TimingScope::RetainedBackward,
    ] {
        let ticket = TimingTicket::new(scope, 2, 1).with_shape((1, [4, 1, 1]), (1, [4, 1, 1]));
        let request = CaseRequest::new("add-timed", ("add", "1.0.0"), (Vec::new(), Vec::new()))
            .with_timing(ticket);
        let outcome = run_timed(&request).unwrap_or_else(|error| panic!("{scope:?} {error}"));
        let WorkerOutcome::Timed { facts, .. } = outcome else {
            panic!("{scope:?}");
        };

        assert!(facts.kernel_ns() > 0, "{}", scope.as_str());
        assert!(facts.fence_observed(), "{}", scope.as_str());
    }
}

#[test]
fn special_patterns_prepare_and_complete_native_blocks() {
    for (pattern, shape) in [
        (TimingPattern::Transposed, [4, 4, 1]),
        (TimingPattern::AlternatingShape, [8, 2, 1]),
        (TimingPattern::AlternatingEqualShape, [8, 2, 1]),
    ] {
        let ticket = TimingTicket::new(TimingScope::ForwardWarm, 3, 1)
            .with_shape((2, shape), (2, shape))
            .with_pattern(pattern);
        let request = CaseRequest::new("pattern", ("add", "1.0.0"), (Vec::new(), Vec::new()))
            .with_timing(ticket);
        let WorkerOutcome::Timed { facts, .. } = run_timed(&request).unwrap() else {
            panic!("native pattern");
        };

        assert!(facts.kernel_ns() > 0 && facts.fence_observed());
    }
}

#[test]
fn convolution_channels_last_timing_preserves_live_layout_and_all_backward_scopes() {
    let pair = super::super::native::ShapePair {
        left: (3, [2, 5, 7]),
        right: (3, [3, 2, 3]),
    };

    let owned = super::super::native::owned_convolution_inputs(&pair, (3, true)).unwrap();
    let descriptor = owned.descriptors[0];

    // SAFETY: owned retains all three shape/stride words.
    unsafe {
        assert_eq!(std::slice::from_raw_parts(descriptor.shape, 3), [2, 5, 7]);
        assert_eq!(
            std::slice::from_raw_parts(descriptor.byte_strides, 3),
            [4, 56, 8]
        );
    }

    assert_eq!(descriptor.leaf_key, 0);

    for scope in [
        TimingScope::ForwardWarm,
        TimingScope::ForwardBackward,
        TimingScope::BackwardOnly,
        TimingScope::RetainedBackward,
    ] {
        let ticket = TimingTicket::new(scope, 1, 1)
            .with_tracking(3)
            .with_shape(pair.left, pair.right)
            .with_pattern(TimingPattern::ConvChannelsLast);
        let request = CaseRequest::new(
            "convolution-channels-last",
            ("conv2d", "1.0.0"),
            (
                crate::contract::ConvWords([1, 1, 1, 1, 1, 1, 1, 0]).encode(),
                Vec::new(),
            ),
        )
        .with_timing(ticket);
        let WorkerOutcome::Timed { facts, .. } = run_timed(&request).unwrap() else {
            panic!("native convolution did not run");
        };

        assert_eq!(facts.output_bytes(), 3 * 5 * 7 * 4);
    }
}

#[test]
fn structured_training_timings_bind_requested_logical_leaves_and_transposes() {
    use super::super::native::owned_structured;
    for mask in [1, 3] {
        let owned = owned_structured(&[vec![33, 47], vec![33, 47]], (mask, true)).unwrap();

        for (ordinal, descriptor) in owned.descriptors.iter().enumerate() {
            assert_eq!(
                descriptor.requires_grad,
                u32::from(mask & (1 << ordinal) != 0)
            );
            assert_eq!((descriptor.leaf_key, descriptor.storage_key), (0, 0));

            // SAFETY: owned retains the initialized two-axis shape and stride arrays.
            unsafe {
                assert_eq!(std::slice::from_raw_parts(descriptor.shape, 2), [33, 47]);
                assert_eq!(
                    std::slice::from_raw_parts(descriptor.byte_strides, 2),
                    [4, 132]
                );
            }
        }

        for (pattern, dimensions, layout) in [
            (0, (1, [17, 1, 1]), TimingPattern::Repeated),
            (2, (2, [33, 47, 1]), TimingPattern::Transposed),
        ] {
            let ticket = TimingTicket::new(TimingScope::ForwardBackward, 2, 1)
                .with_tracking(mask)
                .with_shape(dimensions, dimensions)
                .with_pattern(layout);

            let attributes: Vec<u8> = [10u32, pattern, 0, 0, 1]
                .into_iter()
                .flat_map(u32::to_le_bytes)
                .collect();

            let owned = owned_structured(
                &crate::developer::structured::leaves(pattern, dimensions.1, dimensions.1),
                (mask, layout == TimingPattern::Transposed),
            )
            .unwrap();
            use super::super::ffi::{
                ABI_VERSION, CaseDescriptor, ConfigurationDescriptor, ExportQuery, NativeContext,
                PART_METADATA, RunDescriptor,
            };

            let context = NativeContext::create(&ConfigurationDescriptor::cpu_threads(1)).unwrap();
            let descriptor = CaseDescriptor {
                abi_version: ABI_VERSION,
                struct_size: std::mem::size_of::<CaseDescriptor>() as u32,
                recipe_id: 36,
                input_count: owned.descriptors.len() as u32,
                inputs: owned.descriptors.as_ptr(),
                attributes: attributes.as_ptr(),
                attributes_bytes: attributes.len() as u64,
            };

            let case = context.prepare(&descriptor).unwrap();
            drop(case.run(&RunDescriptor::prepare_tracked()).unwrap());

            for _ in 0..3 {
                let result = case.run(&RunDescriptor::forward_backward_timed()).unwrap();

                for ordinal in 1..=mask.count_ones() {
                    let metadata = result
                        .export(ExportQuery {
                            ordinal,
                            part: PART_METADATA,
                        })
                        .unwrap();
                    assert_eq!(
                        super::super::native::decode_shape(&metadata).unwrap(),
                        if pattern == 0 { vec![17] } else { vec![33, 47] }
                    );
                }

                assert!(
                    result
                        .export(ExportQuery {
                            ordinal: mask.count_ones() + 1,
                            part: PART_METADATA
                        })
                        .is_err()
                );
            }

            let request = CaseRequest::new(
                "structured-training",
                ("graph_probe", "1.0.0"),
                (attributes, Vec::new()),
            )
            .with_timing(ticket);
            let WorkerOutcome::Timed { facts, .. } = run_timed(&request).unwrap() else {
                panic!("native training timing");
            };

            assert_eq!(
                facts.output_bytes(),
                match (pattern, mask) {
                    (0, 1) => 72,
                    (0, 3) => 140,
                    (2, 1) => 12408,
                    (2, 3) => 18612,
                    _ => unreachable!(),
                }
            );
            assert!(facts.fence_observed());
        }
    }
}
