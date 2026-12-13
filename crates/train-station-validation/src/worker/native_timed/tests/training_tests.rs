//! Load-bearing leaf publication and projected tuple ownership in new native clocks.
use super::super::{CaseRequest, WorkerOutcome, run_timed};
use crate::worker::ffi::{
    ABI_VERSION, CaseDescriptor, ConfigurationDescriptor, ExportQuery, NativeContext,
    PART_METADATA, PART_VALUES, RunDescriptor,
};
use crate::worker::{TimingScope, TimingTicket};

#[test]
#[allow(clippy::print_stdout)]
fn new_row_scopes_publish_actual_projected_tuple_and_demanded_leaf_bytes() {
    let mut completed = 0;
    for shape in [[1usize, 7], [4, 65]] {
        for transposed in [false, true] {
            for path in 0..=2 {
                for pattern in 3u32..=6 {
                    for projected in [false, true] {
                        let attributes: Vec<_> = [10, pattern, path, u32::from(projected), 1]
                            .into_iter()
                            .flat_map(u32::to_le_bytes)
                            .collect();
                        let fixture = crate::developer::structured::row_timing_fixture(
                            &[shape.to_vec(), vec![1, shape[1]]],
                            transposed,
                        );
                        let owned =
                            super::super::super::native::owned_literal_inputs(&fixture, 0).unwrap();
                        let context =
                            NativeContext::create(&ConfigurationDescriptor::cpu_threads(1))
                                .unwrap();
                        let descriptor = CaseDescriptor {
                            abi_version: ABI_VERSION,
                            struct_size: std::mem::size_of::<CaseDescriptor>() as u32,
                            recipe_id: 36,
                            input_count: 2,
                            inputs: owned.descriptors.as_ptr(),
                            attributes: attributes.as_ptr(),
                            attributes_bytes: attributes.len() as u64,
                        };
                        let case = context.prepare(&descriptor).unwrap();
                        let result = case.run(&RunDescriptor::forward_timed()).unwrap();
                        let count = if projected { 2 } else { 1 };
                        for ordinal in 0..count {
                            let metadata = result
                                .export(ExportQuery {
                                    ordinal,
                                    part: PART_METADATA,
                                })
                                .unwrap();
                            assert_eq!(
                                super::super::super::native::decode_shape(&metadata).unwrap(),
                                shape.map(|extent| extent as u64).to_vec()
                            );
                        }
                        assert!(
                            result
                                .export(ExportQuery {
                                    ordinal: count,
                                    part: PART_METADATA
                                })
                                .is_err()
                        );
                        // Timed results retain device tensors without importing host bytes.
                        assert!(
                            result
                                .export(ExportQuery {
                                    ordinal: 0,
                                    part: PART_VALUES
                                })
                                .is_err()
                        );
                        for scope in [
                            TimingScope::ForwardWarm,
                            TimingScope::ForwardBackward,
                            TimingScope::BackwardOnly,
                            TimingScope::RetainedBackward,
                        ] {
                            let ticket = TimingTicket::new(scope, 2, 1)
                                .with_warmup(1)
                                .with_shape(
                                    (2, [shape[0] as u32, shape[1] as u32, 1]),
                                    (2, [1, shape[1] as u32, 1]),
                                )
                                .with_pattern(if transposed {
                                    crate::worker::TimingPattern::Transposed
                                } else {
                                    crate::worker::TimingPattern::Repeated
                                })
                                .with_tracking(3);
                            let request = CaseRequest::new(
                                "new-row-public-scope",
                                ("graph_probe", "1.0.0"),
                                (attributes.clone(), fixture.encode().unwrap()),
                            )
                            .with_timing(ticket);
                            let WorkerOutcome::Timed { facts, .. } = run_timed(&request).unwrap()
                            else {
                                panic!("native timed result")
                            };
                            let forward = (shape.iter().product::<usize>() * 4) as u64
                                * (1 + u64::from(projected));
                            let gradients =
                                ((shape.iter().product::<usize>() + shape[1]) * 4) as u64;
                            let expected = match scope {
                                TimingScope::ForwardWarm => forward,
                                TimingScope::ForwardBackward => forward + gradients,
                                _ => gradients,
                            };
                            assert_eq!(facts.output_bytes(), expected);
                            assert!(facts.fence_observed());
                            assert!(facts.kernel_ns() > 0);
                            completed += 1;
                        }
                    }
                }
            }
        }
    }
    assert_eq!(completed, 384);
    println!(
        "native-row-scopes completed={completed} projection_publication=pass leaf_publication_bytes=pass private_prepared_lifetime=source_proof fail=0"
    );
}
