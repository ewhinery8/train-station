//! Exact integer/mixed forward literal intake and native values, independent of core support.

use super::super::{CandidateRegistry, literal_binary_fixture};
#[cfg(feature = "libtorch-reference")]
use crate::Fixture;
use crate::ViewRecipe;
use crate::correctness::floor_division_int::{Outcome, literal_expected};
use crate::worker::{TimingScope, TimingTicket};

#[test]
fn div_floor_integer_rows_preserve_import_bytes_and_candidate_values() {
    let registry = CandidateRegistry::seed().unwrap();
    let mut offset = 0;
    let mut transpose = 0;
    for request in crate::benchmark::div_floor_integer_literal_requests(1, 0) {
        let ticket = request.timing().unwrap();
        let fixture = literal_binary_fixture(&request, ticket).unwrap().unwrap();
        assert_eq!(fixture.encode().unwrap(), request.fixture());

        let imported = fixture
            .import_with(crate::worker::LITERAL_BINARY_TIMING_LIMITS)
            .unwrap();
        for (tensor, description) in imported.iter().zip(fixture.tensors()) {
            assert_eq!(tensor.shape(), description.shape());
            assert_eq!(tensor.layout().byte_strides(), description.byte_strides());
            let base = fixture
                .bases()
                .iter()
                .find(|base| base.id() == description.base_id())
                .unwrap();

            let width = crate::fixture::FixtureDtype::named(base.dtype())
                .unwrap()
                .width;

            let mut logical = Vec::new();
            for mut index in 0..description.shape().iter().product() {
                let mut address = description.byte_offset() as isize;
                for axis in (0..description.shape().len()).rev() {
                    address += (index % description.shape()[axis]) as isize
                        * description.byte_strides()[axis];
                    index /= description.shape()[axis];
                }
                let address = usize::try_from(address).unwrap();
                logical.extend_from_slice(&base.bytes()[address..address + width]);
            }

            assert_eq!(
                crate::worker::process::encode_tensor_bytes(tensor).unwrap(),
                logical
            );

            if request.case_id().contains("offset33") {
                assert!(description.byte_offset() > 0);
                assert!(matches!(
                    description.view_recipe(),
                    ViewRecipe::Slice {
                        start: 1,
                        end: 34,
                        ..
                    }
                ));
                offset += 1;
            }

            if request.case_id().contains("transpose3x11") {
                assert_eq!(description.shape(), [3, 11]);
                assert!(matches!(
                    description.view_recipe(),
                    ViewRecipe::Transpose { .. }
                ));
                transpose += 1;
            }
        }

        let Outcome::Value { bytes, .. } = literal_expected(&fixture) else {
            panic!("expected an independent value for {}", request.case_id());
        };

        let outcome = super::super::execute(&registry, &request).unwrap();
        let crate::worker::WorkerOutcome::Timed { facts, .. } = outcome else {
            panic!("candidate must complete {}", request.case_id())
        };

        assert_eq!(facts.output_bytes(), bytes.len() as u64);
        assert!(facts.fence_observed());
    }

    assert_eq!((offset, transpose), (24, 24));
}

#[test]
fn div_floor_integer_forward_refuses_tracking_and_unsupported_scopes() {
    let registry = CandidateRegistry::seed().unwrap();
    for request in crate::benchmark::div_floor_integer_literal_requests(1, 0)
        .into_iter()
        .take(1)
    {
        let original = request.timing().unwrap();
        for pattern in [
            crate::worker::TimingPattern::AlternatingShape,
            crate::worker::TimingPattern::AlternatingEqualShape,
        ] {
            let ticket = original.with_pattern(pattern);
            let bad = request.clone().with_timing(ticket);

            assert!(literal_binary_fixture(&bad, ticket).is_err());
            assert!(super::super::execute(&registry, &bad).is_err());
            #[cfg(feature = "libtorch-reference")]
            assert!(crate::worker::probe_native_timed(&bad).is_err());
        }

        for scope in [
            TimingScope::ForwardWarm,
            TimingScope::BackwardOnly,
            TimingScope::RetainedBackward,
            TimingScope::ForwardCold,
            TimingScope::ProcessCold,
        ] {
            for tracking in [0, 1, 2, 3] {
                if scope == TimingScope::ForwardWarm && tracking == 0 {
                    continue;
                }
                let ticket = TimingTicket::new(scope, 1, 1)
                    .with_tracking(tracking)
                    .with_shape(
                        (original.rank_a(), original.dims_a()),
                        (original.rank_b(), original.dims_b()),
                    );

                let bad = request.clone().with_timing(ticket);

                assert!(literal_binary_fixture(&bad, ticket).is_err());
                assert!(super::super::execute(&registry, &bad).is_err());
                #[cfg(feature = "libtorch-reference")]
                assert!(crate::worker::probe_native_timed(&bad).is_err());
            }
        }
    }
}

#[cfg(feature = "libtorch-reference")]
#[test]
fn div_floor_integer_native_values_and_completed_bytes_match_independent_promoted_results() {
    use std::{mem::size_of, ptr};

    use crate::fixture::FixtureDtype;
    use crate::worker::ffi::{
        ABI_VERSION, CaseDescriptor, ConfigurationDescriptor, ExportQuery, NativeContext,
        PART_METADATA, PART_VALUES, RunDescriptor,
    };
    use crate::worker::native::{decode_shape, owned_literal_inputs};
    use crate::worker::{RecipeId, WorkerOutcome};

    let mut checked = 0;
    for request in crate::benchmark::div_floor_integer_literal_requests(1, 0) {
        let fixture = Fixture::decode_with(
            request.fixture(),
            crate::worker::LITERAL_BINARY_TIMING_LIMITS,
        )
        .unwrap();

        let expected = literal_expected(&fixture);
        let Outcome::Value {
            dtype,
            shape,
            bytes,
            ..
        } = &expected
        else {
            panic!("{}", request.case_id())
        };

        let ticket = request.timing().unwrap();
        let context =
            NativeContext::create(&ConfigurationDescriptor::cpu_threads(ticket.workers())).unwrap();

        let owned = owned_literal_inputs(&fixture, 0).unwrap();
        let before = owned._bytes.clone();
        let descriptor = CaseDescriptor {
            abi_version: ABI_VERSION,
            struct_size: size_of::<CaseDescriptor>() as u32,
            recipe_id: RecipeId::DivFloor.as_u32(),
            input_count: 2,
            inputs: owned.descriptors.as_ptr(),
            attributes: ptr::null(),
            attributes_bytes: 0,
        };

        let case = context.prepare(&descriptor).unwrap();
        let result = case.run(&RunDescriptor::forward()).unwrap();
        let metadata = result
            .export(ExportQuery {
                ordinal: 0,
                part: PART_METADATA,
            })
            .unwrap();
        let actual_dtype =
            FixtureDtype::coded(u32::from_le_bytes(metadata[..4].try_into().unwrap()))
                .unwrap()
                .name;
        let actual_shape = decode_shape(&metadata).unwrap();
        let actual = result
            .export(ExportQuery {
                ordinal: 0,
                part: PART_VALUES,
            })
            .unwrap();

        assert!(
            crate::correctness::floor_division_int::matches(
                &expected,
                actual_dtype,
                &actual_shape,
                &actual
            ),
            "{}: {dtype} {shape:?}",
            request.case_id()
        );
        assert_eq!(&actual, bytes, "{} exact bytes", request.case_id());
        assert_eq!(owned._bytes, before);

        let WorkerOutcome::Timed { facts, .. } =
            crate::worker::probe_native_timed(&request).unwrap()
        else {
            panic!("{} native clock", request.case_id());
        };
        assert_eq!(
            facts.output_bytes(),
            bytes.len() as u64,
            "{}",
            request.case_id()
        );
        assert!(facts.fence_observed());

        checked += 1;
    }

    assert_eq!(checked, 352);
}

/// Zero and MIN/-1 retain correctness coverage outside the frozen timed manifest.
/// Width gaps and the i16 promotion divergence stay explicit independent-only/native-disagreement controls.
#[test]
fn div_floor_integer_invalid_and_noncomparable_fixtures_never_become_timed_rows() {
    use crate::worker::timed::tests::test_support::comparison_request;

    let registry = CandidateRegistry::seed().unwrap();
    let zero = small_integer_fixture(["i64", "i64"], [7, 0]);
    assert!(matches!(literal_expected(&zero), Outcome::Error { .. }));
    let zero = comparison_request("div_floor", &zero);
    assert!(super::super::execute(&registry, &zero).is_err());
    #[cfg(feature = "libtorch-reference")]
    assert!(crate::worker::probe_native_timed(&zero).is_err());

    let minimum = small_integer_fixture(["i64", "i64"], [i128::from(i64::MIN), -1]);
    assert!(matches!(literal_expected(&minimum), Outcome::Value { .. }));
    assert!(super::super::execute(&registry, &comparison_request("div_floor", &minimum)).is_ok());

    for dtype in ["bool", "u16", "u32", "u64", "i128", "u128"] {
        let fixture = small_integer_fixture([dtype, dtype], [7, 2]);
        let expected = literal_expected(&fixture);

        if dtype == "bool" {
            assert!(matches!(
                expected,
                Outcome::Error {
                    kind: train_station::ErrorKind::Dtype,
                    ..
                }
            ));
        } else {
            assert!(matches!(expected, Outcome::Value { .. }));
        }

        let request = comparison_request("div_floor", &fixture);
        if dtype == "bool" {
            assert_eq!(
                super::super::execute(&registry, &request)
                    .unwrap_err()
                    .operation_kind(),
                Some(train_station::ErrorKind::Dtype)
            );
        } else {
            assert!(super::super::execute(&registry, &request).is_ok());
        }

        #[cfg(feature = "libtorch-reference")]
        assert!(
            crate::worker::probe_native_timed(&request).is_err(),
            "{dtype}"
        );
    }

    let invalid = small_integer_fixture(["i128", "u128"], [7, 2]);
    assert!(matches!(
        literal_expected(&invalid),
        Outcome::Error {
            kind: train_station::ErrorKind::Dtype,
            ..
        }
    ));

    let invalid = comparison_request("div_floor", &invalid);
    assert!(super::super::execute(&registry, &invalid).is_err());
    #[cfg(feature = "libtorch-reference")]
    assert!(crate::worker::probe_native_timed(&invalid).is_err());

    // Native promotes to i8, the workspace to i16. The exact native value is the
    // unchanged native observation, not a comparable clock added to this manifest.
    let i16_promotion = small_integer_fixture(["bool", "i8"], [1, 2]);
    assert!(matches!(
        literal_expected(&i16_promotion),
        Outcome::Value { dtype: "i16", .. }
    ));
}

fn small_integer_fixture(dtypes: [&str; 2], values: [i128; 2]) -> crate::Fixture {
    use crate::worker::timed::tests::test_support::contiguous;
    use crate::{Fixture, StorageBase};

    let widths = dtypes.map(|dtype| crate::fixture::FixtureDtype::named(dtype).unwrap().width);

    Fixture::new(
        (0..2)
            .map(|slot| {
                StorageBase::typed(
                    format!("b{slot}"),
                    dtypes[slot],
                    (
                        vec![1],
                        if dtypes[slot] == "bool" {
                            vec![u8::from(values[slot] != 0)]
                        } else {
                            values[slot].to_le_bytes()[..widths[slot]].to_vec()
                        },
                    ),
                )
            })
            .collect(),
        (0..2)
            .map(|slot| {
                contiguous(
                    format!("t{slot}"),
                    format!("b{slot}"),
                    (&[1], widths[slot] as isize),
                )
            })
            .collect(),
    )
}
