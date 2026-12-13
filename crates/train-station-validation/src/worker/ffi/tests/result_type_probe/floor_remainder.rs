//! Direct native observations of F32/F64 floor `remainder` (`at::remainder`), forward and seeded
//! VJP, distinct from any candidate support: the workspace has no floor operation yet.

use std::{mem::size_of, ptr};

use crate::correctness::floor_remainder::{Scenario, matches, matches_cotangent, scenarios};
use crate::correctness::half_fmod::{Cotangent, Vjp};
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
    /// Forward results compared with the native expectation.
    forward: usize,
    /// Gradients compared with the native expectation, then those left to the independent one.
    gradients: usize,
    gradients_independent_only: usize,
    /// Gradient slots that were not requested and so must be undefined.
    undefined: usize,
    /// Rows with no native expectation at all (wide quotients).
    forward_independent_only: usize,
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
            recipe_id: RecipeId::Remainder.as_u32(),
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
fn export(result: &NativeResult, ordinal: u32) -> Option<(&'static str, EncodedTensor)> {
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
fn floor_remainder_native_forward_and_seeded_vjp_observations() {
    let rows = scenarios();
    let counts: Vec<_> = [1, 4].map(|workers| observe(&rows, workers)).into();
    println!(
        "floor remainder native: rows={} counts={counts:?}",
        rows.len()
    );

    assert_eq!(counts[0], counts[1]);
    assert_eq!(counts[0], EXPECTED);
}

/// 84 forward results compared with the native expectation, 640 gradients compared, 352
/// unrequested slots undefined, and 16 rows (the `extreme` and extent-overflow rows) whose forward
/// vector lane is judged by the independent expectation. The 64 divisor gradients of those rows are
/// independent-only; every other native result equals its expectation.
const EXPECTED: Counts = Counts {
    forward: 84,
    gradients: 640,
    gradients_independent_only: 64,
    undefined: 352,
    forward_independent_only: 16,
};

#[allow(clippy::print_stdout)]
fn observe(rows: &[Scenario], workers: u32) -> Counts {
    let context = NativeContext::create(&ConfigurationDescriptor::cpu_threads(workers)).unwrap();
    let mut counts = Counts {
        forward: 0,
        gradients: 0,
        gradients_independent_only: 0,
        undefined: 0,
        forward_independent_only: 0,
    };

    for row in rows {
        with_case(&context, (row, 0), |case| {
            let result = case
                .run(&RunDescriptor::forward())
                .unwrap_or_else(|error| panic!("{} run: {error}", row.name));
            match row.native() {
                Some(native) => {
                    check_forward(row, native, &result);
                    counts.forward += 1;
                }
                None => counts.forward_independent_only += 1,
            }
        });

        for vjp in &row.vjps {
            observe_vjp(&context, (row, vjp), &mut counts);
        }
    }
    println!("floor remainder native workers={workers}: {counts:?}");

    counts
}

fn observe_vjp(context: &NativeContext, (row, vjp): (&Scenario, &Vjp), counts: &mut Counts) {
    let slots = row.gradient_slots();
    let seed = owned_literal_inputs(&vjp.seed_fixture(row.dtype), 0).unwrap();

    for tracked in (1..=slots).filter(|mask| mask & !slots == 0) {
        with_case(context, (row, tracked), |case| {
            let result = case
                .run(&RunDescriptor::vjp(seed.descriptors.as_ptr(), 1))
                .unwrap_or_else(|error| panic!("{} {} vjp: {error}", row.name, vjp.seed_name));

            if let Some(native) = row.native() {
                check_forward(row, native, &result);
            }

            for (slot, cotangent) in [&vjp.dividend, &vjp.divisor].into_iter().enumerate() {
                let observed = export(&result, slot as u32 + 1);
                if tracked & (1 << slot) == 0 {
                    assert!(observed.is_none(), "{} slot {slot} is untracked", row.name);
                    counts.undefined += 1;
                    continue;
                }

                let cotangent = cotangent.as_ref().expect("a tracked slot is floating");
                let (dtype, actual) =
                    observed.unwrap_or_else(|| panic!("{} slot {slot} gradient", row.name));

                if check_gradient((row, vjp, slot), cotangent, (dtype, &actual)) {
                    counts.gradients += 1;
                } else {
                    counts.gradients_independent_only += 1;
                }
            }
        });
    }
}

fn check_forward(row: &Scenario, native: &EncodedTensor, result: &NativeResult) {
    let (dtype, actual) = export(result, 0).expect("the result is defined");

    assert!(
        matches(native, (row.dtype, dtype), &actual),
        "{}: native {dtype} {:?} expected {:?}",
        row.name,
        actual.bytes(),
        native.bytes(),
    );
}

/// Compares one gradient with the native expectation; `false` when only the independent
/// expectation exists.
fn check_gradient(
    (row, vjp, slot): (&Scenario, &Vjp, usize),
    cotangent: &Cotangent,
    (dtype, actual): (&str, &EncodedTensor),
) -> bool {
    let Some(native) = &cotangent.native else {
        return false;
    };

    let expectation = Cotangent {
        dtype: cotangent.dtype,
        expected: native.clone(),
        native: None,
    };

    assert!(
        matches_cotangent(&expectation, dtype, actual),
        "{} {} slot {slot}: native {dtype} {:?} expected {:?} seed {:?}",
        row.name,
        vjp.seed_name,
        actual.bytes(),
        native.bytes(),
        vjp.seed.bytes()
    );

    true
}

/// ATen answers NaN in its vector `fmod` lane where the quotient of a finite pair overflows, and
/// `std::fmod` in the scalar tail. Every element is either the independent result or, at an
/// overflowing pair, NaN; the host's vector width fixes where the NaN lanes start.
#[test]
#[allow(clippy::print_stdout)]
fn floor_remainder_native_vector_lane_is_nan_where_the_quotient_overflows() {
    let context = NativeContext::create(&ConfigurationDescriptor::cpu_threads(1)).unwrap();
    let mut nan_lanes = Vec::new();

    for dtype in ["f32", "f64"] {
        for row in scenarios().iter().filter(|row| {
            row.name
                .starts_with(&format!("floor_remainder_{dtype}_extreme"))
        }) {
            let (observed_dtype, actual) = with_case(&context, (row, 0), |case| {
                export(&case.run(&RunDescriptor::forward()).unwrap(), 0).unwrap()
            });
            assert_eq!(observed_dtype, dtype);

            let width = row.expected.bytes().len() / row.expected.shape()[0] as usize;
            let mut nan = 0;
            for (index, (want, got)) in row
                .expected
                .bytes()
                .chunks_exact(width)
                .zip(actual.bytes().chunks_exact(width))
                .enumerate()
            {
                if is_nan(dtype, got) {
                    // Only the first two divisor columns (tiny and 1e-30) overflow.
                    assert!(index % 3 != 2, "{} element {index}", row.name);
                    nan += 1;
                } else {
                    assert_eq!(want, got, "{} element {index}", row.name);
                }
            }

            nan_lanes.push((dtype, nan));
        }
    }
    println!("floor remainder wide-quotient NaN lanes per count: {nan_lanes:?}");

    assert_eq!(nan_lanes, EXPECTED_NAN_LANES);
}

/// NaN lanes of the extreme rows (counts 8, 31, 32, 33, 64, 65 and 128) on this AVX2 host: the
/// vector body overflows at two of every three pairs and the scalar tail is `std::fmod`; the F32
/// and F64 vector widths differ in where the body ends.
const EXPECTED_NAN_LANES: [(&str, usize); 14] = [
    ("f32", 0),
    ("f32", 11),
    ("f32", 22),
    ("f32", 22),
    ("f32", 43),
    ("f32", 43),
    ("f32", 86),
    ("f64", 6),
    ("f64", 16),
    ("f64", 22),
    ("f64", 22),
    ("f64", 43),
    ("f64", 43),
    ("f64", 86),
];

fn is_nan(dtype: &str, bytes: &[u8]) -> bool {
    match dtype {
        "f32" => f32::from_le_bytes(bytes.try_into().unwrap()).is_nan(),
        _ => f64::from_le_bytes(bytes.try_into().unwrap()).is_nan(),
    }
}
