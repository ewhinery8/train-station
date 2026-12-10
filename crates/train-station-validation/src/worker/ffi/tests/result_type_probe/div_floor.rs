//! Direct native observations of F32/F64 `div_floor` (`at::div(..., "floor")`, recipe 121):
//! forward values and the gradient state of every requires-grad combination. Typed native
//! seeds also cover empty F64 results that the process wire cannot seed.

use std::{mem::size_of, ptr};

use crate::correctness::floor_remainder::div_floor::{
    Scenario, matches, matches_cotangent, scenarios,
};
use crate::correctness::half_fmod::Vjp;
use crate::fixture::FixtureDtype;
use crate::worker::ffi::{
    ABI_VERSION, CaseDescriptor, ConfigurationDescriptor, ExportQuery, NativeCase, NativeContext,
    NativeResult, PART_METADATA, PART_VALUES, RunDescriptor,
};
use crate::worker::native::{decode_shape, owned_literal_inputs};
use crate::worker::{EncodedTensor, RecipeId};

/// What one pass over the rows observed.
#[derive(Debug, PartialEq, Eq)]
struct Counts {
    /// Forward results equal to the independent expectation, the wide-quotient rows included.
    forward: usize,
    /// Requested gradients that native defines and equal the present zero of the input.
    gradients: usize,
    /// Gradient slots that were not requested and so must be undefined.
    undefined: usize,
    /// Of those, rows whose finite quotient overflows the dtype (ATen's `fmod` vector lane gives
    /// NaN there for `remainder`; the floor quotient lane does not).
    forward_wide_quotient: usize,
}

/// Prepares `row` with the operand slots in `tracked` requiring gradients, runs `body` on the case
/// and checks that the caller's operand bytes survive.
fn with_case<T>(
    context: &NativeContext,
    (row, tracked): (&Scenario, u8),
    body: impl FnOnce(&NativeCase) -> T,
) -> T {
    let owned = owned_literal_inputs(&row.fixture, tracked).unwrap();
    let before = owned._bytes.clone();
    let case = context
        .prepare(&CaseDescriptor {
            abi_version: ABI_VERSION,
            struct_size: size_of::<CaseDescriptor>() as u32,
            recipe_id: RecipeId::DivFloor.as_u32(),
            input_count: owned.descriptors.len() as u32,
            inputs: owned.descriptors.as_ptr(),
            attributes: ptr::null(),
            attributes_bytes: 0,
        })
        .unwrap_or_else(|error| panic!("{} prepare: {error}", row.name));

    let output = body(&case);
    assert_eq!(owned._bytes, before, "{} source state", row.name);

    output
}

/// The dtype and values of exported tensor `ordinal`; `None` when the slot is undefined.
pub(super) fn export(result: &NativeResult, ordinal: u32) -> Option<(&'static str, EncodedTensor)> {
    let metadata = result
        .export(ExportQuery {
            ordinal,
            part: PART_METADATA,
        })
        .unwrap();
    if metadata == [0; 8] {
        return None;
    }

    let code = u32::from_le_bytes(metadata[..4].try_into().unwrap());
    let dtype = FixtureDtype::coded(code).unwrap().name;
    let shape = decode_shape(&metadata).unwrap();
    let bytes = result
        .export(ExportQuery {
            ordinal,
            part: PART_VALUES,
        })
        .unwrap();

    Some((dtype, EncodedTensor::new(shape, bytes)))
}

#[test]
#[allow(clippy::print_stdout)]
fn div_floor_native_forward_and_gradient_state_observations() {
    let rows = scenarios();
    let counts: Vec<_> = [1, 4].map(|workers| observe(&rows, workers)).into();
    println!("div_floor native: rows={} counts={counts:?}", rows.len());

    assert_eq!(counts[0], counts[1]);
    assert_eq!(counts[0], EXPECTED);
}

/// 100 forward results equal to the independent quotient (16 of them overflowing pairs), 704
/// requested gradients that are the present zero of their input, and 352 unrequested slots left
/// undefined. No gradient is absent and no native result differs.
const EXPECTED: Counts = Counts {
    forward: 100,
    gradients: 704,
    undefined: 352,
    forward_wide_quotient: 16,
};

#[allow(clippy::print_stdout)]
fn observe(rows: &[Scenario], workers: u32) -> Counts {
    let context = NativeContext::create(&ConfigurationDescriptor::cpu_threads(workers)).unwrap();
    let mut counts = Counts {
        forward: 0,
        gradients: 0,
        undefined: 0,
        forward_wide_quotient: 0,
    };

    for row in rows {
        with_case(&context, (row, 0), |case| {
            let result = case
                .run(&RunDescriptor::forward())
                .unwrap_or_else(|error| panic!("{} run: {error}", row.name));
            check_forward(row, &row.expected, &result);
            counts.forward += 1;
            counts.forward_wide_quotient += usize::from(row.wide_quotient);
        });

        for vjp in &row.vjps {
            observe_vjp(&context, (row, vjp), &mut counts);
        }
    }
    println!("div_floor native workers={workers}: {counts:?}");

    counts
}

/// Runs every requested-gradient subset: a requested floating input must receive its present
/// zero (its dtype and shape), an unrequested one must stay undefined, whatever the seed.
fn observe_vjp(context: &NativeContext, (row, vjp): (&Scenario, &Vjp), counts: &mut Counts) {
    let slots = row.gradient_slots();
    let seed = owned_literal_inputs(&vjp.seed_fixture(row.dtype), 0).unwrap();

    for tracked in (1..=slots).filter(|mask| mask & !slots == 0) {
        with_case(context, (row, tracked), |case| {
            let result = case
                .run(&RunDescriptor::vjp(seed.descriptors.as_ptr(), 1))
                .unwrap_or_else(|error| panic!("{} {} vjp: {error}", row.name, vjp.seed_name));
            check_forward(row, &row.expected, &result);

            for (slot, cotangent) in [&vjp.dividend, &vjp.divisor].into_iter().enumerate() {
                let observed = export(&result, slot as u32 + 1);
                if tracked & (1 << slot) == 0 {
                    assert!(observed.is_none(), "{} slot {slot} is untracked", row.name);
                    counts.undefined += 1;
                    continue;
                }

                let cotangent = cotangent.as_ref().expect("a tracked slot is floating");
                let (dtype, actual) = observed.unwrap_or_else(|| {
                    panic!(
                        "{} {} slot {slot}: absent gradient",
                        row.name, vjp.seed_name
                    )
                });

                assert!(
                    matches_cotangent(cotangent, dtype, &actual),
                    "{} {} slot {slot}: native {dtype} {:?} expected {:?} seed {:?}",
                    row.name,
                    vjp.seed_name,
                    actual.bytes(),
                    cotangent.expected.bytes(),
                    vjp.seed.bytes()
                );

                counts.gradients += 1;
            }
        });
    }
}

fn check_forward(row: &Scenario, expected: &EncodedTensor, result: &NativeResult) {
    let (dtype, actual) = export(result, 0).expect("the result is defined");

    assert!(
        matches(expected, (row.dtype, dtype), &actual),
        "{}: native {dtype} {:?} expected {:?}",
        row.name,
        actual.bytes(),
        expected.bytes(),
    );
}

/// The native comparison is sensitive: against the truncating control (the `div_trunc` result of
/// the same operands) it rejects exactly the rows where floor and trunc differ.
#[test]
fn div_floor_native_comparison_rejects_the_truncating_control() {
    let context = NativeContext::create(&ConfigurationDescriptor::cpu_threads(1)).unwrap();
    let (mut differing, mut rejected) = (0, 0);

    for row in scenarios() {
        let (dtype, actual) = with_case(&context, (&row, 0), |case| {
            export(&case.run(&RunDescriptor::forward()).unwrap(), 0).unwrap()
        });

        differing += usize::from(!matches(
            &row.expected,
            (row.dtype, row.dtype),
            &row.truncating,
        ));
        rejected += usize::from(!matches(&row.truncating, (row.dtype, dtype), &actual));
    }

    assert_eq!(rejected, differing);
    assert_eq!(differing, EXPECTED_TRUNCATING_DIFFERENCES);
}

/// Rows where the floor and the truncating quotient differ (a negative non-integer quotient, a negative zero or a NaN-free overflow).
const EXPECTED_TRUNCATING_DIFFERENCES: usize = 66;

/// The timed native call publishes requested leaf gradients just like the candidate's backward.
/// Metadata exports are available on timed results, including the input's own broadcast shape.
#[test]
#[allow(clippy::print_stdout)]
fn div_floor_native_timed_backward_publishes_each_requested_leaf_gradient() {
    let mut gradients = 0;

    for workers in [1, 4] {
        let context =
            NativeContext::create(&ConfigurationDescriptor::cpu_threads(workers)).unwrap();
        for row in scenarios().iter().filter(|row| !row.vjps.is_empty()) {
            let expected = &row.vjps[0];
            for tracked in 1..=3 {
                with_case(&context, (row, tracked), |case| {
                    drop(case.run(&RunDescriptor::prepare_tracked()).unwrap());

                    for _ in 0..2 {
                        let result = case.run(&RunDescriptor::forward_backward_timed()).unwrap();
                        let mut ordinal = 1;

                        for (slot, expected) in [&expected.dividend, &expected.divisor]
                            .into_iter()
                            .enumerate()
                        {
                            if tracked & (1 << slot) == 0 {
                                continue;
                            }
                            let metadata = result.export(ExportQuery { ordinal, part: PART_METADATA })
                                .unwrap_or_else(|error| panic!("{} tracked={tracked} missing published gradient {ordinal}: {error}", row.name));
                            let expected = expected.as_ref().unwrap();
                            assert_ne!(metadata, [0; 8], "{} defined", row.name);
                            let code = u32::from_le_bytes(metadata[..4].try_into().unwrap());
                            assert_eq!(FixtureDtype::coded(code).unwrap().name, expected.dtype);
                            assert_eq!(decode_shape(&metadata).unwrap(), expected.expected.shape());
                            ordinal += 1;
                            gradients += 1;
                        }
                    }
                });
            }
        }
    }

    assert_eq!(gradients, 1408);
    println!("div_floor_native_timed_publication\tgradients={gradients}\tworkers=1,4\trepeats=2");
}
